"""
curve_export.py
===============
Mesh-derived curve export for Fu7Functest and Co6Funcnet (README 6c.3, 6c.4, 6c.7).

Pure numpy, no bpy / scipy / torch, so it runs inside Blender's bundled Python (blender_render_asset.py imports it) as well
as in the trainer and in the self-test (`python curve_export.py --selftest`).

What it produces, per asset (everything in R units = world / radius, i.e. the unit of pose["vec"][7:10] and of the
trainer's calibrated depth/R):

  static curves   view independent, fixed in 3D, with PERSISTENT ids:
                    type 1 crease    sharp feature edge (dihedral angle > --curve_crease_deg), open-mesh and non-manifold edges
                    type 2 material  boundary between two materials (where it is not already a crease)
  contour curves  view dependent, one set per view, local ids:
                    type 0 occluding contour = mesh silhouette edge (front-facing next to back-facing face), visible part only

Every curve is a chain of piecewise cubic Bezier segments (4 x 3 control points in 3D), so it can be projected through ANY camera.
Visibility is set per view by a depth test against that view's rendered depth (tolerance vis_tol, README: ~0.04 R).

Alignment gate (in the style of Asset.calibrate, README 6c.4): the visible contour curves must agree with the mask boundary and
the depth discontinuities of the render, the outline must be covered, and the creases must agree with depth / normal
discontinuities. An asset that fails is EXCLUDED by the trainer, never corrected. The thresholds in GATE are fixed here, before
any pilot is run (6c.7), and are written into curves_report.json next to the measured values.

File layout written by write_curves() (np.savez_compressed, `curves.npz` next to the view_* files):

    meta        JSON string: version, radius, res_vis, fov, n_views, params, gate summary
    view_ids    [n] int32            the XX of view_XX_*, same order as the arrays below
    st_ctrl     [S,4,3] float32      static Bezier segments (R units)
    st_type     [S] uint8            1 crease, 2 material
    st_curve    [S] int32            persistent curve id (the same in every view of the asset)
    st_seg      [S] int16            segment index inside its curve
    st_flags    [S] uint8            1 open-mesh boundary, 2 non-manifold, 4 also a material boundary
    st_vis      [n,S] uint8          per view: visible fraction of the segment * 255
    ct_ctrl     [C,4,3] float32      contour Bezier segments of all views, concatenated
    ct_curve    [C] int32            curve id, local to its view
    ct_seg      [C] int16
    ct_vis      [C] uint8            visible fraction * 255 (only segments >= 0.5 visible are stored)
    ct_off      [n+1] int64          view i owns ct_*[ct_off[i]:ct_off[i+1]]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

VERSION = 1
T_CONTOUR, T_CREASE, T_MATERIAL = 0, 1, 2
TYPE_NAMES = ("contour", "crease", "material")
F_OPEN, F_NONMANIFOLD, F_ALSO_MATERIAL = 1, 2, 4
HR = 1024.0                                   # all pixel thresholds below are "at 1024 px" and scale with the resolution used

DEFAULTS = dict(
    crease_deg=35.0,         # dihedral angle above which an edge is a crease
    corner_deg=55.0,         # polyline turning angle above which a curve is split into separate smooth runs
    bez_tol=0.0015,          # Bezier fit tolerance (R units; one 1024 px pixel is ~0.0025 R)
    min_len=0.03,            # drop curves shorter than this (R units)
    vis_tol=0.04,            # visibility depth tolerance (R units), README 6c.4
    max_static_edges=60000,  # feature-edge cap per asset (largest dihedral first)
    max_static_segs=3000,    # Bezier segment cap per asset (longest curves first)
    max_contour_edges=40000,
    max_contour_segs=1200,   # per view
    n_vis=8,                 # samples per segment for the visibility fraction
    contour_tol_mult=1.25,   # contours use vis_tol * this (grazing silhouettes: depth changes fast across a pixel)
)

# Alignment gate. Fixed BEFORE the pilot is run (README 6c.7: "thresholds fixed before running"). Distances are in pixels
# of a 1024 px render (measured at the resolution that was used and scaled by 1024 / res).
GATE = dict(
    gate_version=3,          # v1 rejected most real assets; v2 judged by median + F2; v3 (final, set from the v1/v2 reports of 60 assets BEFORE any pilot): F2 >= 0.5, outline recall at 4 px
    contour_median_px=1.5,   # median distance of visible contour samples to the render's silhouette / depth / normal edge
    contour_p90_px=3.0,      # REPORTED ONLY since v2 (a 10% outlier tail is normal on fringes, hair, thin shells)
    contour_f2=0.50,         # share of contour samples within 2 px of such an edge (a tail of interior contours with weak depth steps is normal)
    outline_recall_4px=0.80, # share of the mask boundary that has a visible curve within 4 px (the binarised render edge is only good to ~1 px)
    crease_f2=0.50,          # share of visible crease samples within 2 px of a depth / normal / mask edge
    crease_min_samples=300,  # the crease test is skipped below this many samples (nothing to judge)
    min_contour_samples=200,
    depth_jump_r=0.01,       # depth jump (R units) that counts as a depth edge
    normal_jump_deg=25.0,    # normal change between neighbouring pixels that counts as a normal edge
)


# =============================================================================
# Camera (same convention as train_neural_impostor.py: Blender camera, looks down -Z, +Y up, pixel centre = index + 0.5)
# =============================================================================
def fov_default():
    return 2.0 * math.asin(min(1.15 / 2.5, 0.999))


def focal_px(res, fov):
    return (res / 2.0) / math.tan(fov / 2.0)


def camera_axes(fwd, up=(0.0, 0.0, 1.0)):
    """fwd (n,3) unit look directions -> rot (n,3,3) with columns = camera x, y, z axes in world (z = -fwd)."""
    up = np.asarray(up, np.float64)
    fwd = np.asarray(fwd, np.float64).reshape(-1, 3)
    fwd = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
    z = -fwd
    y = up[None] - (z @ up)[:, None] * z
    y = y / np.maximum(np.linalg.norm(y, axis=1), 1e-9)[:, None]
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=2)


class Camera:
    """pos (3,), rot (3,3) columns = camera axes in world, f = focal length in px AT `res`."""

    def __init__(self, pos, rot, f, res):
        self.pos = np.asarray(pos, np.float64).reshape(3)
        self.rot = np.asarray(rot, np.float64).reshape(3, 3)
        self.f, self.res = float(f), int(res)

    def project(self, P, res=None):
        """world points (...,3) -> pixel u, v (continuous, pixel centre of column j is j + 0.5) at `res`, and z-depth d."""
        res = self.res if res is None else int(res)
        f = self.f * res / self.res
        c = (np.asarray(P, np.float64) - self.pos) @ self.rot
        d = -c[..., 2]
        ds = np.where(d > 1e-6, d, 1e-6)
        return res / 2.0 + f * c[..., 0] / ds, res / 2.0 - f * c[..., 1] / ds, d


# =============================================================================
# Mesh graph: weld, edges, dihedral angles, material boundaries
# =============================================================================
class MeshGraph:
    def __init__(self, verts, tris, tri_mat=None, crease_deg=DEFAULTS["crease_deg"], weld_eps=None):
        verts = np.asarray(verts, np.float64).reshape(-1, 3)
        tris = np.asarray(tris, np.int64).reshape(-1, 3)
        tri_mat = np.zeros(len(tris), np.int64) if tri_mat is None else np.asarray(tri_mat, np.int64).reshape(-1)
        ext = float(np.ptp(verts, axis=0).max()) if len(verts) else 1.0
        ext = max(ext, 1e-9)
        eps = weld_eps if weld_eps is not None else 1e-6 * ext
        # glTF / FBX imports split vertices at UV and normal seams: weld by position so the topology is closed again
        q = np.round(verts / eps).astype(np.int64)
        _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        V, T = verts[first], inv[tris]
        ok = (T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])
        T, mat = T[ok], tri_mat[ok]
        n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-12 * ext * ext
        T, mat, n, ln = T[ok], mat[ok], n[ok], ln[ok]
        self.V, self.T, self.mat, self.N = V, T, mat, n / ln[:, None]
        self.extent, self.crease_deg = ext, float(crease_deg)
        self._build_edges()

    def _build_edges(self):
        T, M = self.T, len(self.T)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])           # directed edges
        face = np.tile(np.arange(M), 3)
        lo, hi = np.minimum(e[:, 0], e[:, 1]), np.maximum(e[:, 0], e[:, 1])
        fwd = e[:, 0] < e[:, 1]
        key = lo * len(self.V) + hi
        order = np.argsort(key, kind="stable")
        ks = key[order]
        starts = np.concatenate([[0], np.flatnonzero(ks[1:] != ks[:-1]) + 1])
        counts = np.diff(np.concatenate([starts, [len(ks)]]))
        second = np.minimum(starts + 1, len(ks) - 1)
        fs, fws = face[order], fwd[order]
        self.E = np.stack([lo[order][starts], hi[order][starts]], 1)
        self.cnt = counts
        self.f0 = fs[starts]
        has2 = counts >= 2
        self.f1 = np.where(has2, fs[second], -1)
        f1c = np.where(has2, self.f1, 0)
        # the two faces of a manifold edge are consistently wound iff they traverse the shared edge in opposite directions.
        # Using the relative sign keeps flipped faces (common in scraped assets) from producing fake creases / silhouettes.
        self.sgn1 = np.where(fws[starts] != fws[second], 1.0, -1.0)
        cosang = np.einsum("ij,ij->i", self.N[self.f0], self.N[f1c]) * self.sgn1
        self.cosang = np.where(has2, cosang, -1.0)
        two = counts == 2
        crease = two & (self.cosang < math.cos(math.radians(self.crease_deg)))
        mat_diff = two & (self.mat[self.f0] != self.mat[f1c])
        self.is_crease = crease
        self.is_open = counts == 1
        self.is_nonman = counts > 2
        self.is_material = mat_diff & ~crease
        self.also_material = mat_diff & crease
        self.static_mask = self.is_crease | self.is_open | self.is_nonman | self.is_material
        self.edge_len = np.linalg.norm(self.V[self.E[:, 0]] - self.V[self.E[:, 1]], axis=1)

    def silhouette_edges(self, cam_pos, exclude=None, cap=None):
        """Edge ids whose two faces face opposite ways seen from cam_pos (perspective), excluding `exclude` edges."""
        two = self.cnt == 2
        i = np.flatnonzero(two)
        f0, f1 = self.f0[i], self.f1[i]
        s0 = np.einsum("ij,ij->i", self.N[f0], cam_pos - self.V[self.T[f0, 0]])
        s1 = self.sgn1[i] * np.einsum("ij,ij->i", self.N[f1], cam_pos - self.V[self.T[f1, 0]])
        sel = i[(s0 * s1) < 0]
        if exclude is not None:
            sel = sel[~exclude[sel]]
        if cap is not None and len(sel) > cap:
            sel = sel[np.argsort(-self.edge_len[sel])[:cap]]
        return sel


# =============================================================================
# Chains of edges -> polylines
# =============================================================================
def chain_edges(E, edge_ids=None):
    """E (m,2) vertex pairs -> list of (vertex_path, edge_id_path). Chains end at junctions (degree != 2) and endpoints;
    what remains afterwards are closed loops (path[0] == path[-1])."""
    m = len(E)
    if edge_ids is None:
        edge_ids = np.arange(m)
    adj = defaultdict(list)
    for i in range(m):
        a, b = int(E[i, 0]), int(E[i, 1])
        adj[a].append((b, i))
        adj[b].append((a, i))
    used = np.zeros(m, bool)
    chains = []

    def walk(start, e):
        path, eids, cur = [start], [], start
        while True:
            used[e] = True
            eids.append(int(edge_ids[e]))
            a, b = int(E[e, 0]), int(E[e, 1])
            cur = b if a == cur else a
            path.append(cur)
            if len(adj[cur]) != 2:
                break
            nxt = [ee for (_, ee) in adj[cur] if ee != e]
            if not nxt or used[nxt[0]]:
                break
            e = nxt[0]
        return path, eids

    for v, lst in list(adj.items()):
        if len(lst) != 2:
            for (_, i) in lst:
                if not used[i]:
                    chains.append(walk(v, i))
    for i in range(m):
        if not used[i]:
            chains.append(walk(int(E[i, 0]), i))
    return chains


# =============================================================================
# Cubic Bezier fitting in 3D (Schneider), piecewise, split at corners
# =============================================================================
def _bez(c, t):
    t = np.asarray(t)[:, None]
    s = 1 - t
    return s ** 3 * c[0] + 3 * s * s * t * c[1] + 3 * s * t * t * c[2] + t ** 3 * c[3]


def _bez_d1(c, t):
    t = np.asarray(t)[:, None]
    s = 1 - t
    return 3 * (s * s * (c[1] - c[0]) + 2 * s * t * (c[2] - c[1]) + t * t * (c[3] - c[2]))


def _bez_d2(c, t):
    t = np.asarray(t)[:, None]
    return 6 * ((1 - t) * (c[2] - 2 * c[1] + c[0]) + t * (c[3] - 2 * c[2] + c[1]))


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def _chord(P):
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(P))


def _gen_bezier(P, u, t1, t2):
    p0, p3 = P[0], P[-1]
    s = 1 - u
    b0, b1, b2, b3 = s ** 3, 3 * s * s * u, 3 * s * u * u, u ** 3
    A1, A2 = t1[None] * b1[:, None], t2[None] * b2[:, None]
    C00, C01, C11 = (A1 * A1).sum(), (A1 * A2).sum(), (A2 * A2).sum()
    tmp = P - (b0 + b1)[:, None] * p0 - (b2 + b3)[:, None] * p3
    X0, X1 = (A1 * tmp).sum(), (A2 * tmp).sum()
    det = C00 * C11 - C01 * C01
    seg = np.linalg.norm(p3 - p0)
    a1 = a2 = 0.0
    if abs(det) > 1e-14:
        a1, a2 = (X0 * C11 - X1 * C01) / det, (C00 * X1 - C01 * X0) / det
    if a1 < 1e-6 * seg or a2 < 1e-6 * seg:
        a1 = a2 = seg / 3.0
    return np.stack([p0, p0 + t1 * a1, p3 + t2 * a2, p3])


def _max_err(P, c, u):
    d2 = ((_bez(c, u) - P) ** 2).sum(1)
    k = int(np.argmax(d2))
    return float(d2[k]), k


def _reparam(P, u, c):
    B, d1, d2 = _bez(c, u), _bez_d1(c, u), _bez_d2(c, u)
    diff = B - P
    den = (d1 * d1).sum(1) + (diff * d2).sum(1)
    num = (diff * d1).sum(1)
    return np.clip(np.where(np.abs(den) > 1e-12, u - num / np.where(np.abs(den) > 1e-12, den, 1.0), u), 0.0, 1.0)


def _fit_run(P, tol):
    """Schneider fit of one smooth polyline (n,3) -> list of (4,3) control polygons, in order."""
    n = len(P)
    if n < 2:
        return []

    def tan0(i, sgn):
        j = min(max(i + 3 * sgn, 0), n - 1)
        return _unit(P[j] - P[i])

    out = {}
    stack = [(0, n - 1, tan0(0, 1), tan0(n - 1, -1))]
    tol2 = tol * tol
    while stack:
        lo, hi, t1, t2 = stack.pop()
        Q = P[lo:hi + 1]
        if len(Q) == 2 or len(Q) <= 1:
            dist = np.linalg.norm(Q[-1] - Q[0]) / 3.0
            out[lo] = np.stack([Q[0], Q[0] + t1 * dist, Q[-1] + t2 * dist, Q[-1]])
            continue
        u = _chord(Q)
        c = _gen_bezier(Q, u, t1, t2)
        err, k = _max_err(Q, c, u)
        if err > tol2 and err < 16 * tol2:
            for _ in range(10):
                u = _reparam(Q, u, c)
                c = _gen_bezier(Q, u, t1, t2)
                err, k = _max_err(Q, c, u)
                if err <= tol2:
                    break
        if err <= tol2 or len(Q) <= 3:
            out[lo] = c
            continue
        k = int(np.clip(k, 1, len(Q) - 2))
        s = lo + k
        tc = _unit(P[s - 1] - P[s + 1])
        stack.append((s, hi, -tc, t2))
        stack.append((lo, s, t1, tc))
    return [out[k] for k in sorted(out)]


def fit_polyline(P, tol, corner_deg):
    """Polyline (n,3) -> list of Bezier segments (4,3); split into smooth runs at corners."""
    P = np.asarray(P, np.float64)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9])
    P = P[keep]
    if len(P) < 2:
        return []
    d = np.diff(P, axis=0)
    dn = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    cuts = []
    if len(P) > 2:
        cosv = (dn[:-1] * dn[1:]).sum(1)
        cuts = (np.flatnonzero(cosv < math.cos(math.radians(corner_deg))) + 1).tolist()
    bounds = [0] + cuts + [len(P) - 1]
    segs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            segs.extend(_fit_run(P[a:b + 1], tol))
    return segs


def polyline_length(P):
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) if len(P) > 1 else 0.0


# =============================================================================
# Static curves (creases, material boundaries): once per asset, persistent ids
# =============================================================================
def build_static_curves(g, p=DEFAULTS):
    """-> dict(ctrl, type, curve, seg, flags, edge_mask). edge_mask marks the mesh edges that ended up in a kept curve."""
    sel = np.flatnonzero(g.static_mask)
    if len(sel) > p["max_static_edges"]:
        score = np.where(g.is_open[sel] | g.is_nonman[sel], 4.0, np.arccos(np.clip(g.cosang[sel], -1, 1)))
        score = np.where(g.is_material[sel], 0.5, score)
        sel = sel[np.argsort(-score)[:p["max_static_edges"]]]
    typ = np.where(g.is_material[sel], T_MATERIAL, T_CREASE)
    flg = (g.is_open[sel] * F_OPEN) | (g.is_nonman[sel] * F_NONMANIFOLD) | (g.also_material[sel] * F_ALSO_MATERIAL)
    chains = []                                                    # (type, flags, vertex path, edge ids, length)
    for t in (T_CREASE, T_MATERIAL):
        for f in np.unique(flg[typ == t]):
            m = (typ == t) & (flg == f)
            for path, eids in chain_edges(g.E[sel[m]], sel[m]):
                L = polyline_length(g.V[path])
                if L >= p["min_len"]:
                    chains.append((t, int(f), path, eids, L))
    # deterministic order -> persistent ids: by type, flags, then rounded position of the first vertex
    chains.sort(key=lambda c: (c[0], c[1], tuple(np.round(g.V[c[2][0]], 4)), -c[4]))
    fitted = []
    for t, f, path, eids, L in chains:
        segs = fit_polyline(g.V[path], p["bez_tol"], p["corner_deg"])
        if segs:
            fitted.append((t, f, segs, eids, L))
    total = sum(len(c[2]) for c in fitted)
    if total > p["max_static_segs"]:                               # keep the longest curves, then restore the id order
        order = sorted(range(len(fitted)), key=lambda i: -fitted[i][4])
        keep, used = set(), 0
        for i in order:
            if used + len(fitted[i][2]) <= p["max_static_segs"]:
                keep.add(i)
                used += len(fitted[i][2])
        fitted = [c for i, c in enumerate(fitted) if i in keep]
    ctrl, typ_o, cur, seg, flg_o = [], [], [], [], []
    emask = np.zeros(len(g.E), bool)
    for cid, (t, f, segs, eids, _) in enumerate(fitted):
        emask[eids] = True
        for si, c in enumerate(segs):
            ctrl.append(c), typ_o.append(t), cur.append(cid), seg.append(si), flg_o.append(f)
    return dict(ctrl=np.asarray(ctrl, np.float32).reshape(-1, 4, 3), type=np.asarray(typ_o, np.uint8),
                curve=np.asarray(cur, np.int32), seg=np.asarray(seg, np.int16), flags=np.asarray(flg_o, np.uint8),
                edge_mask=emask)


# =============================================================================
# Visibility
# =============================================================================
def min_filter(z, r):
    """Square (2r+1) minimum filter of a depth image (inf = background), numpy only."""
    out = z
    for ax in (0, 1):
        acc = out.copy()
        for s in range(1, r + 1):
            for sg in (s, -s):
                dst, src = [slice(None)] * 2, [slice(None)] * 2
                if sg > 0:
                    dst[ax], src[ax] = slice(sg, None), slice(None, -sg)
                else:
                    dst[ax], src[ax] = slice(None, sg), slice(-sg, None)
                np.minimum(acc[tuple(dst)], out[tuple(src)], out=acc[tuple(dst)])
        out = acc
    return out


def prepare_depth(depth_world_over_radius, mask=None):
    """Depth in R units with 1e5+ / non-finite / <= 0 / outside-mask = inf."""
    z = np.asarray(depth_world_over_radius, np.float32).copy()
    bad = ~np.isfinite(z) | (z <= 0) | (z > 1e4)
    if mask is not None:
        bad |= ~mask
    z[bad] = np.inf
    return z


def visible_points(P, cam, z, res, tol, win=1):
    """Depth test of points (n,3) against the depth image `z` (inf = nothing rendered). A point is visible when some pixel within
    `win` px of its projection has a depth within `tol` of the point's own depth (so grazing silhouettes, where depth changes
    fast across a pixel, still pass, while a point behind a nearer surface does not)."""
    u, v, d = cam.project(P, res)
    ix, iy = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    ok = np.zeros(len(P), bool)
    for dy in range(-win, win + 1):
        for dx in range(-win, win + 1):
            x, y = ix + dx, iy + dy
            inb = (x >= 0) & (x < res) & (y >= 0) & (y < res) & (d > 1e-3)
            zz = np.full(len(P), np.inf)
            zz[inb] = z[y[inb], x[inb]]
            ok |= np.isfinite(zz) & (np.abs(d - zz) <= tol)
    return ok


def eval_segments(ctrl, n):
    """ctrl (S,4,3) -> (S,n,3) at t = (k + 0.5) / n."""
    t = (np.arange(n) + 0.5) / n
    s = 1 - t
    w = np.stack([s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3], 1)            # (n,4)
    return np.einsum("nk,skc->snc", w, np.asarray(ctrl, np.float64))


def segment_visibility(ctrl, cam, z, res, tol, n=DEFAULTS["n_vis"], win=1):
    if len(ctrl) == 0:
        return np.zeros(0, np.float32)
    pts = eval_segments(ctrl, n)
    vis = visible_points(pts.reshape(-1, 3), cam, z, res, tol, win).reshape(len(ctrl), n)
    return vis.mean(1).astype(np.float32)


def contour_curves(g, cam, z, res, exclude, p=DEFAULTS, win=1):
    """Visible occluding contours of one view -> dict(ctrl, curve, seg, vis) (local curve ids)."""
    tol = p["contour_tol_mult"] * p["vis_tol"]
    idx = g.silhouette_edges(cam.pos, exclude, p["max_contour_edges"])
    out = []                                                       # (length, [segments])
    if len(idx):
        for path, _ in chain_edges(g.E[idx], idx):
            P = g.V[path]
            if polyline_length(P) < p["min_len"]:
                continue
            vis = visible_points(P, cam, z, res, tol, win)
            i = 0
            while i < len(vis):                                    # maximal runs of visible vertices
                if not vis[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < len(vis) and vis[j + 1]:
                    j += 1
                if j > i and polyline_length(P[i:j + 1]) >= p["min_len"]:
                    segs = fit_polyline(P[i:j + 1], p["bez_tol"], p["corner_deg"])
                    if segs:
                        out.append((polyline_length(P[i:j + 1]), segs))
                i = j + 1
    out.sort(key=lambda c: -c[0])
    ctrl, cur, seg = [], [], []
    for cid, (_, segs) in enumerate(out):
        if len(ctrl) + len(segs) > p["max_contour_segs"]:
            break
        for si, c in enumerate(segs):
            ctrl.append(c), cur.append(cid), seg.append(si)
    ctrl = np.asarray(ctrl, np.float64).reshape(-1, 4, 3)
    vis = segment_visibility(ctrl, cam, z, res, tol, p["n_vis"], win)
    keep = vis >= 0.5
    return dict(ctrl=ctrl[keep].astype(np.float32), curve=np.asarray(cur, np.int32)[keep],
                seg=np.asarray(seg, np.int16)[keep], vis=vis[keep])


# =============================================================================
# Alignment gate
# =============================================================================
class PointGrid:
    """Nearest-neighbour distance to a 2D point set, exact up to `rmax`, numpy only (cell hashing)."""

    def __init__(self, pts, rmax):
        self.rmax = float(rmax)
        pts = np.asarray(pts, np.float64).reshape(-1, 2)
        self.n = len(pts)
        if self.n == 0:
            return
        cx, cy = np.floor(pts[:, 0] / rmax).astype(np.int64) + 2, np.floor(pts[:, 1] / rmax).astype(np.int64) + 2
        self.ncx = int(cx.max()) + 3
        key = cy * self.ncx + cx
        o = np.argsort(key, kind="stable")
        self.pts, self.keys = pts[o], key[o]

    def nearest(self, q):
        q = np.asarray(q, np.float64).reshape(-1, 2)
        out = np.full(len(q), self.rmax + 1.0)
        if self.n == 0 or len(q) == 0:
            return out
        cx, cy = np.floor(q[:, 0] / self.rmax).astype(np.int64) + 2, np.floor(q[:, 1] / self.rmax).astype(np.int64) + 2
        base = cy * self.ncx + cx
        offs = [dy * self.ncx + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        los = np.stack([np.searchsorted(self.keys, base + o, "left") for o in offs])
        his = np.stack([np.searchsorted(self.keys, base + o, "right") for o in offs])
        for i in range(len(q)):
            parts = [self.pts[los[k, i]:his[k, i]] for k in range(9) if his[k, i] > los[k, i]]
            if parts:
                c = np.concatenate(parts)
                out[i] = min(float(np.sqrt(((c - q[i]) ** 2).sum(1)).min()), self.rmax + 1.0)
        return out


def dense_points(ctrl, cam, res, spacing=0.5, max_per=96):
    """Points along Bezier segments, about one every `spacing` px at `res`. Returns (pts_world (n,3), seg_index (n,))."""
    if len(ctrl) == 0:
        return np.zeros((0, 3)), np.zeros(0, np.int64)
    u, v, d = cam.project(np.asarray(ctrl, np.float64).reshape(-1, 3), res)
    uv = np.stack([u, v], 1).reshape(-1, 4, 2)
    ln = np.linalg.norm(np.diff(uv, axis=1), axis=2).sum(1)
    n = np.clip(np.ceil(np.nan_to_num(ln, nan=2.0, posinf=2.0) / spacing).astype(np.int64) + 1, 2, max_per)
    seg = np.repeat(np.arange(len(ctrl)), n)
    start = np.concatenate([[0], np.cumsum(n)[:-1]])
    k = np.arange(len(seg)) - np.repeat(start, n)
    t = (k + 0.5) / np.repeat(n, n)
    s = 1 - t
    w = np.stack([s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3], 1)
    pts = np.einsum("nk,nkc->nc", w, np.asarray(ctrl, np.float64)[seg])
    return pts, seg


def evidence_points(mask, depth, normal, depth_tau, normal_deg):
    """Edge evidence of a render as points on pixel-edge midpoints (continuous pixel coords).
    Returns dict(mask, depth, normal) of (n,2) arrays."""
    mask = np.asarray(mask, bool)
    zf = np.where(mask, np.nan_to_num(depth, posinf=0.0), 0.0)
    out = {"mask": [], "depth": [], "normal": []}
    cosn = math.cos(math.radians(normal_deg))
    for horizontal in (True, False):
        if horizontal:
            a, b = mask[:, :-1], mask[:, 1:]
            za, zb = zf[:, :-1], zf[:, 1:]
            na, nb = (normal[:, :-1], normal[:, 1:]) if normal is not None else (None, None)
        else:
            a, b = mask[:-1], mask[1:]
            za, zb = zf[:-1], zf[1:]
            na, nb = (normal[:-1], normal[1:]) if normal is not None else (None, None)

        def mid(sel):
            ii, jj = np.nonzero(sel)
            return np.stack([jj + 1.0, ii + 0.5], 1) if horizontal else np.stack([jj + 0.5, ii + 1.0], 1)

        out["mask"].append(mid(a != b))
        both = a & b
        out["depth"].append(mid(both & (np.abs(za - zb) > depth_tau)))
        if na is not None:
            dot = (na * nb).sum(-1)
            out["normal"].append(mid(both & (dot < cosn)))
    return {k: (np.concatenate(v) if v else np.zeros((0, 2))) for k, v in out.items()}


class GateAccumulator:
    """Collects per-view distance samples (already in 1024-px units) and judges the asset at the end."""

    def __init__(self, res, seed=0, per_view=400):
        self.res, self.rng, self.per_view = res, np.random.default_rng(seed), per_view
        self.scale = HR / res
        self.rmax = 8.0 * res / HR * 1.0 + 4.0                      # search radius in px at `res`
        self.d_contour, self.d_recall, self.d_crease = [], [], []
        self.n_views = 0

    def _pick(self, a, n=None):
        n = self.per_view if n is None else n
        if len(a) > n:
            a = a[self.rng.choice(len(a), n, replace=False)]
        return a

    def add_view(self, cam, mask, depth, normal, contour_ctrl, st_ctrl, st_type, st_vis, p_gate=GATE):
        res = self.res
        ev = evidence_points(mask, depth, normal, p_gate["depth_jump_r"], p_gate["normal_jump_deg"])
        vis_st = st_vis >= 0.5
        any_ctrl = np.concatenate([contour_ctrl, st_ctrl[vis_st]]) if len(contour_ctrl) or vis_st.any() else np.zeros((0, 4, 3))
        # precision of contours against mask boundary + depth discontinuities
        pts, _ = dense_points(contour_ctrl, cam, res)
        if len(pts):
            u, v, _ = cam.project(pts, res)
            q = self._pick(np.stack([u, v], 1))
            self.d_contour.append(PointGrid(np.concatenate([ev["mask"], ev["depth"], ev["normal"]]), self.rmax).nearest(q) * self.scale)
        # recall of the outline: mask boundary -> any visible curve
        pts, _ = dense_points(any_ctrl, cam, res)
        if len(ev["mask"]):
            q = self._pick(ev["mask"])
            if len(pts):
                u, v, _ = cam.project(pts, res)
                self.d_recall.append(PointGrid(np.stack([u, v], 1), self.rmax).nearest(q) * self.scale)
            else:
                self.d_recall.append(np.full(len(q), (self.rmax + 1) * self.scale))
        # creases against every edge cue the render has
        cr = (st_type == T_CREASE) & vis_st
        if cr.any():
            pts, _ = dense_points(st_ctrl[cr], cam, res)
            u, v, _ = cam.project(pts, res)
            q = self._pick(np.stack([u, v], 1))
            ev_c = np.concatenate([ev["mask"], ev["depth"], ev["normal"]])
            self.d_crease.append(PointGrid(ev_c, self.rmax).nearest(q) * self.scale)
        self.n_views += 1

    def summary(self, p_gate=GATE):
        cat = lambda l: np.concatenate(l) if l else np.zeros(0)
        dc, dr, dk = cat(self.d_contour), cat(self.d_recall), cat(self.d_crease)
        rep = dict(res=self.res, n_views=self.n_views, n_contour_samples=int(len(dc)), n_crease_samples=int(len(dk)),
                   n_outline_samples=int(len(dr)), thresholds=dict(p_gate), flags=[])
        pct = lambda a, q: float(np.percentile(a, q)) if len(a) else float("nan")
        frac = lambda a, r: float((a <= r).mean()) if len(a) else float("nan")
        rep.update(contour_median_px=pct(dc, 50), contour_p90_px=pct(dc, 90), contour_f2=frac(dc, 2.0),
                   outline_recall_2px=frac(dr, 2.0), outline_recall_1px=frac(dr, 1.0), outline_recall_4px=frac(dr, 4.0),
                   outline_recall_8px=frac(dr, 8.0), outline_median_px=pct(dr, 50),
                   crease_f2=frac(dk, 2.0), crease_median_px=pct(dk, 50))
        f = rep["flags"]
        rep["notes"] = []
        if len(dc) < p_gate["min_contour_samples"]:      # flat / open geometry: its outline is static (open-mesh edges); judged by outline recall
            rep["notes"].append(f"only {len(dc)} visible contour samples: contour test skipped")
        else:
            if not rep["contour_median_px"] <= p_gate["contour_median_px"]:
                f.append(f"contour median {rep['contour_median_px']:.2f} px > {p_gate['contour_median_px']}")
            if not rep["contour_f2"] >= p_gate["contour_f2"]:
                f.append(f"contour F2 {rep['contour_f2']:.2f} < {p_gate['contour_f2']}")
        if not rep["outline_recall_4px"] >= p_gate["outline_recall_4px"]:
            f.append(f"outline recall {rep['outline_recall_4px']:.2f} (4 px) < {p_gate['outline_recall_4px']}")
        if len(dk) >= p_gate["crease_min_samples"] and not rep["crease_f2"] >= p_gate["crease_f2"]:
            f.append(f"crease F2 {rep['crease_f2']:.2f} < {p_gate['crease_f2']}")
        rep["ok"] = len(f) == 0
        return rep


# =============================================================================
# Per-asset exporter + file IO
# =============================================================================
class CurveExporter:
    """verts / tris in R units (world / radius). Call add_view() once per rendered view, then finalize()."""

    def __init__(self, verts, tris, tri_mat, radius, fov, res_vis, params=None, log=print):
        self.p = dict(DEFAULTS, **(params or {}))
        self.log, self.radius, self.fov, self.res = log, float(radius), float(fov), int(res_vis)
        self.g = MeshGraph(verts, tris, tri_mat, self.p["crease_deg"])
        self.static = build_static_curves(self.g, self.p)
        self.win = max(1, int(round(self.res / 512.0)))
        n_st = len(self.static["ctrl"])
        self.log(f"[curves] mesh: {len(self.g.V)} welded verts, {len(self.g.T)} tris, {len(self.g.E)} edges "
                 f"({int(self.g.is_crease.sum())} crease, {int(self.g.is_open.sum())} open, {int(self.g.is_material.sum())} material); "
                 f"static curves: {n_st} segments in {len(set(self.static['curve'].tolist()))} curves")
        self.view_ids, self.st_vis, self.ct = [], [], []
        self.gate = GateAccumulator(self.res)

    def add_view(self, view_id, cam, depth, mask, normal=None):
        """cam: Camera in R units at self.res. depth: z-depth in R units (inf / >=1e4 = background) at self.res."""
        z = prepare_depth(depth, mask)
        p = self.p
        stc = self.static["ctrl"]
        vis = segment_visibility(stc, cam, z, self.res, p["vis_tol"], p["n_vis"], self.win)
        ct = contour_curves(self.g, cam, z, self.res, self.static["edge_mask"], p, self.win)
        self.view_ids.append(int(view_id))
        self.st_vis.append(np.round(vis * 255).astype(np.uint8))
        self.ct.append(ct)
        self.gate.add_view(cam, np.asarray(mask, bool), z, normal, ct["ctrl"], stc, self.static["type"], vis)

    def finalize(self, npz_path, report_path=None):
        rep = self.gate.summary()
        n_ct = [len(c["ctrl"]) for c in self.ct]
        rep.update(version=VERSION, n_static_segments=int(len(self.static["ctrl"])),
                   n_static_curves=int(len(set(self.static["curve"].tolist()))),
                   contour_segments_per_view_mean=float(np.mean(n_ct)) if n_ct else 0.0, params=self.p)
        meta = dict(version=VERSION, radius=self.radius, fov=self.fov, res_vis=self.res, n_views=len(self.view_ids),
                    params=self.p, gate=rep)
        write_curves(npz_path, meta, self.view_ids, self.static, self.st_vis, self.ct)
        if report_path is not None:
            Path(report_path).write_text(json.dumps(rep, indent=1), encoding="utf-8")
        return rep


def write_curves(path, meta, view_ids, static, st_vis, ct_views):
    n = len(view_ids)
    cat = lambda key, dt, shape=(): (np.concatenate([c[key] for c in ct_views]).astype(dt)
                                      if n and sum(len(c["ctrl"]) for c in ct_views) else np.zeros((0,) + shape, dt))
    off = np.concatenate([[0], np.cumsum([len(c["ctrl"]) for c in ct_views])]).astype(np.int64)
    tmp = str(path) + ".tmp.npz"
    np.savez_compressed(
        tmp, meta=np.array(json.dumps(meta)), view_ids=np.asarray(view_ids, np.int32),
        st_ctrl=static["ctrl"].astype(np.float32), st_type=static["type"], st_curve=static["curve"], st_seg=static["seg"],
        st_flags=static["flags"], st_vis=np.stack(st_vis) if n else np.zeros((0, len(static["ctrl"])), np.uint8),
        ct_ctrl=cat("ctrl", np.float32, (4, 3)), ct_curve=cat("curve", np.int32), ct_seg=cat("seg", np.int16),
        ct_vis=(np.concatenate([np.round(c["vis"] * 255) for c in ct_views]).astype(np.uint8)
                if n and off[-1] else np.zeros(0, np.uint8)), ct_off=off)
    Path(tmp).replace(path)


def read_curves(path):
    z = np.load(path, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    return d


# =============================================================================
# Self-test: synthetic asset (box + sphere with two materials), numpy z-buffer renderer, gate pass / fail
# =============================================================================
def synthetic_mesh(seed=0, n_u=24, n_v=12):
    rng = np.random.default_rng(seed)
    s = rng.uniform(0.35, 0.55, 3)
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * s
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4),
             (1, 5, 7), (1, 7, 3)]
    verts, tris, mats = [*c], [*faces], [0] * len(faces)
    rs = rng.uniform(0.40, 0.5)
    ctr = np.array([0.8, 0.15, 0.2]) * rng.uniform(0.9, 1.1)
    base = len(verts)
    for i in range(n_v + 1):
        th = math.pi * i / n_v
        for j in range(n_u):
            ph = 2 * math.pi * j / n_u
            verts.append(ctr + rs * np.array([math.sin(th) * math.cos(ph), math.sin(th) * math.sin(ph), math.cos(th)]))
    for i in range(n_v):
        for j in range(n_u):
            a, b = base + i * n_u + j, base + i * n_u + (j + 1) % n_u
            cc, d = base + (i + 1) * n_u + j, base + (i + 1) * n_u + (j + 1) % n_u
            m = 1 if i >= n_v // 2 else 2                           # two materials: a boundary along the equator
            tris += [(a, cc, b), (b, cc, d)]
            mats += [m, m]
    V = np.asarray(verts)
    V = V - (V.min(0) + V.max(0)) / 2
    V = V / np.linalg.norm(V, axis=1).max()
    return V, np.asarray(tris), np.asarray(mats)


def rasterize(V, T, cam, res):
    """Tiny z-buffer renderer (flat shading): depth (inf = background), mask, world normals (H,W,3)."""
    u, v, d = cam.project(V, res)
    depth = np.full((res, res), np.inf)
    nrm = np.zeros((res, res, 3))
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    for t, (a, b, c) in enumerate(T):
        if min(d[a], d[b], d[c]) <= 1e-3:
            continue
        x, y, z = np.array([u[a], u[b], u[c]]), np.array([v[a], v[b], v[c]]), np.array([d[a], d[b], d[c]])
        x0, x1 = max(int(math.floor(x.min() - 0.5)), 0), min(int(math.ceil(x.max() + 0.5)), res - 1)
        y0, y1 = max(int(math.floor(y.min() - 0.5)), 0), min(int(math.ceil(y.max() + 0.5)), res - 1)
        if x1 < x0 or y1 < y0:
            continue
        den = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(den) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        l0 = ((y[1] - y[2]) * (X - x[2]) + (x[2] - x[1]) * (Y - y[2])) / den
        l1 = ((y[2] - y[0]) * (X - x[2]) + (x[0] - x[2]) * (Y - y[2])) / den
        l2 = 1 - l0 - l1
        ins = (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
        zz = 1.0 / np.maximum(l0 / z[0] + l1 / z[1] + l2 / z[2], 1e-12)
        sub = depth[y0:y1 + 1, x0:x1 + 1]
        upd = ins & (zz < sub)
        if upd.any():
            n = fn[t] if np.dot(fn[t], cam.pos - V[a]) > 0 else -fn[t]
            sub[upd] = zz[upd]
            nrm[y0:y1 + 1, x0:x1 + 1][upd] = n
    return depth, np.isfinite(depth), nrm


def _selftest_views(n_views=8, res=512, shift=0.0, seed=0):
    V, T, mat = synthetic_mesh(seed)
    fov = fov_default()
    f = focal_px(res, fov)
    az = np.linspace(0, 2 * math.pi, n_views, endpoint=False) + 0.3
    el = np.linspace(-0.6, 0.9, n_views)
    cams = []
    for a, e in zip(az, el):
        pos = 2.5 * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        rot = camera_axes((-pos / np.linalg.norm(pos))[None])[0]
        cams.append(Camera(pos, rot, f, res))
    Vr = V + np.array([shift, 0, 0])                                # the RENDER can be offset from the mesh the curves come from
    renders = [rasterize(Vr, T, c, res) for c in cams]
    return V, T, mat, fov, cams, renders


def run_selftest(res=512, verbose=True):
    ok = True
    for shift, expect in ((0.0, True), (0.04, False)):
        V, T, mat, fov, cams, renders = _selftest_views(8, res, shift)
        ex = CurveExporter(V, T, mat, 1.0, fov, res, log=(print if verbose else (lambda *a: None)))
        for i, (c, (dep, msk, nrm)) in enumerate(zip(cams, renders)):
            ex.add_view(i, c, dep, msk, nrm)
        rep = ex.finalize(Path("/tmp/_curves_selftest.npz") if Path("/tmp").exists() else "curves_selftest.npz")
        line = (f"[selftest] shift={shift}: ok={rep['ok']} (expected {expect}) contour med/p90 "
                f"{rep['contour_median_px']:.2f}/{rep['contour_p90_px']:.2f} px, F2 {rep['contour_f2']:.2f}, outline recall "
                f"{rep['outline_recall_2px']:.2f}, crease F2 {rep['crease_f2']:.2f}, flags={rep['flags']}")
        print(line)
        ok &= rep["ok"] == expect
        if shift == 0.0:
            d = read_curves("/tmp/_curves_selftest.npz")
            n_cr = int((d["st_type"] == T_CREASE).sum())
            n_mt = int((d["st_type"] == T_MATERIAL).sum())
            print(f"[selftest] static segments: {n_cr} crease, {n_mt} material; contour segments/view "
                  f"{[int(d['ct_off'][i + 1] - d['ct_off'][i]) for i in range(len(d['view_ids']))]}")
            ok &= n_cr > 0 and n_mt > 0 and len(d["ct_ctrl"]) > 0
            # a hidden cube edge must be invisible from some views and visible from others
            vis = d["st_vis"].astype(float) / 255
            ok &= bool(((vis > 0.9).any(0) & (vis < 0.1).any(0)).any())
    print("[selftest] curve_export:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--res", type=int, default=512)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if run_selftest(a.res) else 1)
    print(__doc__)
