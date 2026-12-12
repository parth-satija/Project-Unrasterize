"""
rebuild_targets.py
==================
Step 1 of the Fu7 target redesign. Builds curves2.npz next to curves.npz from files that already exist (no re-render):
curves.npz (gated), hr.gzc (1024 px depth + mask) and the pose files. curves.npz is never modified.

Why: the v1 contours are mesh silhouette edges. On a triangulated mesh that set changes combinatorially from view to view
(flicker), the edges are jagged (so they get cut into many short straight Bezier pieces), the true outline of boxy assets is
typed "crease" (not contour), and every fold counts as an interior contour.

New contour types (the static crease / material curves are copied unchanged):
  type 0  silhouette  the boundary of the 1024 px mask, every loop (outer boundaries AND holes) as ONE closed, smoothed curve:
                      closed by construction, continuous from view to view. Lifted to 3D with the hi-res depth so it can be projected
                      into other views. ct_flags bit0 = closed loop.
  type 3  interior    the v1 contour chains that are NOT on the silhouette, re-fitted as long smooth curves: only chains with a real
                      depth step across them, merged by chain, duplicates removed, capped per view.

Approximations to keep in mind: the silhouette depth is the mean depth of the surface pixels around the boundary (smoothed along
the loop), which is good to a couple of hundredths of R at grazing silhouettes; and the temporal number below measures how well a
neighbouring view's silhouette lands on this view's silhouette, which includes real silhouette change, so read it relative to v1.

  python rebuild_targets.py --data_root assets3 --workers 4
  python rebuild_targets.py --data_root assets3 --assets asset1 asset14 --dry_run
Trainer: --curve_file auto (default) uses curves2.npz when it exists; --curve_file curves.npz forces the old targets.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter

import curve_export as CE
from regate_curves import _hr_depth_reader

T_SIL, T_INT = 0, 3
SIL_TOL_PX, SIL_CORNER = 3.0, 60.0       # silhouette is fitted in the image plane: tolerance in px at 1024, corner angle in degrees
INT_TOL, INT_CORNER = 0.004, 70.0
INT_MIN_LEN, INT_MAX, INT_STEP = 0.08, 30, 0.03   # min length (R), max interior curves per view, min median depth step (R)
SIL_MIN_PX = 60.0                          # loops shorter than this (px at 1024) are dropped
DUP_PX = 4.0


def crack_loops(mask):
    """Boundary of a binary mask as closed loops of pixel-corner vertices (x, y), foreground on the left of the travel direction."""
    nxt = {}
    add = lambda a, b: nxt.setdefault(a, []).append(b)
    a, b = mask[:, :-1], mask[:, 1:]
    for i, j in zip(*[x.tolist() for x in np.nonzero(a & ~b)]):
        add((j + 1, i + 1), (j + 1, i))
    for i, j in zip(*[x.tolist() for x in np.nonzero(~a & b)]):
        add((j + 1, i), (j + 1, i + 1))
    a, b = mask[:-1], mask[1:]
    for i, j in zip(*[x.tolist() for x in np.nonzero(a & ~b)]):
        add((j, i + 1), (j + 1, i + 1))
    for i, j in zip(*[x.tolist() for x in np.nonzero(~a & b)]):
        add((j + 1, i + 1), (j, i + 1))
    loops = []
    while nxt:
        start = next(iter(nxt))
        path, cur = [start], start
        while True:
            outs = nxt.get(cur)
            if not outs:
                break
            n = outs.pop()
            if not outs:
                del nxt[cur]
            path.append(n)
            cur = n
            if cur == start:
                break
        if len(path) > 4 and path[0] == path[-1]:
            loops.append(np.asarray(path[:-1], np.float64))
    return loops


def smooth_loop(P, spacing=1.0, sigma=2.5):
    Q = np.vstack([P, P[:1]])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
    L = float(s[-1])
    n = max(int(L / spacing), 16)
    t = np.linspace(0, L, n, endpoint=False)
    R = np.stack([np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])], 1)
    return gaussian_filter1d(R, sigma / spacing, axis=0, mode="wrap"), L


def lift(cam, u, v, d):
    c = np.stack([(u - cam.res / 2) / cam.f * d, -(v - cam.res / 2) / cam.f * d, -d], 1)
    return cam.pos + c @ cam.rot.T


def rebuild_asset(adir, dry_run=False, sil_tol_px=SIL_TOL_PX, sil_sigma=4.0):
    adir = Path(adir)
    if not (adir / "curves.npz").exists() or not (adir / "hr.gzc").exists():
        return adir.name, None, "needs curves.npz and hr.gzc"
    try:
        if not json.loads((adir / "curves_report.json").read_text(encoding="utf-8")).get("ok"):
            return adir.name, None, "excluded by the alignment gate"
    except Exception:
        return adir.name, None, "no readable curves_report.json"
    d = CE.read_curves(adir / "curves.npz")
    meta, fov, off = d["meta"], float(d["meta"]["fov"]), d["ct_off"]
    read, res, _ = _hr_depth_reader(adir / "hr.gzc")
    sc = res / 1024.0
    cams, sil2, sil3, n_int, n_v1, n_v1c, n_loops = [], [], [], [], [], [], []
    ct = dict(ctrl=[], curve=[], seg=[], typ=[], flags=[], off=[0])
    for r, vid in enumerate(d["view_ids"]):
        pose = json.loads((adir / f"view_{int(vid):02d}_pose.json").read_text())["vec"]
        cam = CE.Camera(np.asarray(pose[7:10], float), CE.camera_axes(np.asarray(pose[4:7], float)[None])[0], CE.focal_px(res, fov), res)
        dep = read(vid)
        mask = dep > 0
        zm = uniform_filter(np.where(mask, dep, 0).astype(np.float32), 5) / np.maximum(uniform_filter(mask.astype(np.float32), 5), 1e-3)
        rows, cid, pts2, pts3 = [], 0, [], []
        for loop in crack_loops(mask):
            if len(loop) < SIL_MIN_PX * sc:
                continue
            Q, L = smooth_loop(loop, sigma=sil_sigma)
            if L < SIL_MIN_PX * sc:
                continue
            ix, iy = np.clip(Q[:, 0].astype(int), 0, res - 1), np.clip(Q[:, 1].astype(int), 0, res - 1)
            z = gaussian_filter1d(median_filter(zm[iy, ix].astype(np.float64), size=15, mode="wrap"), 25.0, mode="wrap")
            if (z <= 0).any():
                continue
            st = max(1, int(round(4 * sc)))
            P2 = np.vstack([Q[::st], Q[:1]])
            segs2 = CE.fit_polyline(np.concatenate([P2, np.zeros((len(P2), 1))], 1), sil_tol_px * sc, SIL_CORNER)
            if not segs2:
                continue
            cp = np.stack(segs2)                                   # (S,4,3): 2D control points (z = 0) of the closed loop
            nn = np.linalg.norm(cp[:, :, None, :2] - Q[None, None], axis=-1).argmin(-1)   # nearest boundary sample of each control point
            c3 = lift(cam, cp[..., 0].ravel(), cp[..., 1].ravel(), z[nn].ravel()).reshape(-1, 4, 3)
            for si, c in enumerate(c3):
                rows.append((c, cid, si, T_SIL, 1))
            cid += 1
            P3 = lift(cam, Q[:, 0], Q[:, 1], z)
            pts2.append(Q)
            pts3.append(P3[::max(1, int(8 * sc))])
        S2 = np.concatenate(pts2) if pts2 else np.zeros((0, 2))
        sil2.append(S2)
        n_loops.append(len(pts2))
        sil3.append(np.concatenate(pts3) if pts3 else np.zeros((0, 3)))
        cams.append(cam)
        # interior: v1 contour chains, merged, smoothed, de-duplicated
        a, b = int(off[r]), int(off[r + 1])
        n_v1.append(b - a)
        n_v1c.append(len(np.unique(d["ct_curve"][a:b])))
        ids, cc = d["ct_curve"][a:b], d["ct_ctrl"][a:b].astype(np.float64)
        cand = []
        for c in np.unique(ids):
            pts = CE.eval_segments(cc[ids == c], 6).reshape(-1, 3)
            L = CE.polyline_length(pts)
            if L >= INT_MIN_LEN:
                cand.append((L, pts))
        cand.sort(key=lambda x: -x[0])
        gs = CE.PointGrid(S2, 8 * sc + 4) if len(S2) else None
        kept_uv, n_ic = [], 0
        for L, pts in cand:
            if n_ic >= INT_MAX:
                break
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            t = np.linspace(0, s[-1], max(int(s[-1] / 0.01), 8))
            R3 = gaussian_filter1d(np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], 1), 2.0, axis=0, mode="nearest")
            u, v, _ = cam.project(R3, res)
            uv = np.stack([u, v], 1)
            tg = np.gradient(uv, axis=0)
            nr = np.stack([-tg[:, 1], tg[:, 0]], 1)
            nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)

            def zat(p):
                z = dep[np.clip(p[:, 1].astype(int), 0, res - 1), np.clip(p[:, 0].astype(int), 0, res - 1)]
                return np.where(z > 0, z, np.inf)

            z1, z2 = zat(uv + 3 * sc * nr), zat(uv - 3 * sc * nr)
            with np.errstate(invalid="ignore"):
                step = np.where(np.isfinite(z1) & np.isfinite(z2), np.abs(z1 - z2), 1.0)
            if np.median(step) < INT_STEP:
                continue
            if gs is not None and (gs.nearest(uv) <= DUP_PX * sc).mean() >= 0.7:
                continue
            if kept_uv and (CE.PointGrid(np.concatenate(kept_uv), 8 * sc + 4).nearest(uv) <= 1.5 * DUP_PX * sc).mean() >= 0.7:
                continue
            segs = CE.fit_polyline(R3, INT_TOL, INT_CORNER)
            if not segs:
                continue
            for si, c in enumerate(segs):
                rows.append((c, cid, si, T_INT, 0))
            cid += 1
            n_ic += 1
            kept_uv.append(uv)
        n_int.append(n_ic)
        for c, k, si, ty, fl in rows:
            ct["ctrl"].append(c), ct["curve"].append(k), ct["seg"].append(si), ct["typ"].append(ty), ct["flags"].append(fl)
        ct["off"].append(len(ct["ctrl"]))
    # temporal consistency of the targets: nearest view by camera direction
    dirs = np.stack([c.pos / np.linalg.norm(c.pos) for c in cams])
    sim = dirs @ dirs.T
    np.fill_diagonal(sim, -1)
    nb = sim.argmax(1)
    dists, jit_new, jit_old = [], [], []
    for v, w in enumerate(nb):
        jit_new.append(abs(n_int[v] - n_int[w]))
        jit_old.append(abs(n_v1c[v] - n_v1c[w]))
        if len(sil2[v]) and len(sil3[w]):
            u, vv, _ = cams[v].project(sil3[w], res)
            dists.append(CE.PointGrid(sil2[v], 16 * sc + 4).nearest(np.stack([u, vv], 1)) / sc)
    dd = np.concatenate(dists) if dists else np.zeros(0)
    n_sil_segs = [sum(1 for k in range(ct["off"][i], ct["off"][i + 1]) if ct["typ"][k] == T_SIL) for i in range(len(cams))]
    rep = dict(version=2, n_views=len(cams), silhouette_segments_per_view=float(np.mean(n_sil_segs)),
               silhouette_loops_per_view=float(np.mean(n_loops)),
               interior_curves_per_view=float(np.mean(n_int)), v1_contour_segments_per_view=float(np.mean(n_v1)),
               v1_contour_curves_per_view=float(np.mean(n_v1c)),
               v2_contour_segments_per_view=float(np.mean(np.diff(ct["off"]))),
               count_jitter_v1=float(np.mean(jit_old)), count_jitter_v2_interior=float(np.mean(jit_new)),
               silhouette_to_neighbour_median_px=float(np.median(dd)) if len(dd) else None,
               silhouette_to_neighbour_p90_px=float(np.percentile(dd, 90)) if len(dd) else None)
    if not dry_run:
        out = {k: v for k, v in d.items() if not k.startswith("ct_") and k != "meta"}
        meta = dict(meta, targets=dict(version=2, sil_tol_px=sil_tol_px, sil_sigma=sil_sigma, int_tol=INT_TOL, int_step=INT_STEP, int_max=INT_MAX))
        tmp = str(adir / "curves2.tmp.npz")
        np.savez_compressed(tmp, meta=np.array(json.dumps(meta)), **out,
                            ct_ctrl=np.asarray(ct["ctrl"], np.float32).reshape(-1, 4, 3), ct_curve=np.asarray(ct["curve"], np.int32),
                            ct_seg=np.asarray(ct["seg"], np.int16), ct_vis=np.full(len(ct["ctrl"]), 255, np.uint8),
                            ct_off=np.asarray(ct["off"], np.int64), ct_type=np.asarray(ct["typ"], np.uint8),
                            ct_flags=np.asarray(ct["flags"], np.uint8))
        Path(tmp).replace(adir / "curves2.npz")
        (adir / "targets_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return adir.name, rep, ""


def _job(a):
    try:
        return rebuild_asset(*a)
    except Exception as e:
        return Path(a[0]).name, None, f"{type(e).__name__}: {e}"


def _line(r):
    if not r[1]:
        return f"skipped: {r[2]}"
    x = r[1]
    return (f"contour segments/view {x['v1_contour_segments_per_view']:.0f} -> {x['v2_contour_segments_per_view']:.0f} "
            f"(silhouette {x['silhouette_segments_per_view']:.1f} segs in {x['silhouette_loops_per_view']:.1f} loops, interior curves {x['interior_curves_per_view']:.1f}) | "
            f"count jitter (curves, v1 -> v2 interior) {x['count_jitter_v1']:.1f} -> {x['count_jitter_v2_interior']:.1f} | silhouette to neighbour view "
            f"median {x['silhouette_to_neighbour_median_px']:.1f} px, p90 {x['silhouette_to_neighbour_p90_px']:.1f} px")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--assets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--sil_tol_px", type=float, default=SIL_TOL_PX, help="silhouette fit tolerance in px at 1024: higher = fewer, smoother segments")
    ap.add_argument("--sil_sigma", type=float, default=4.0, help="Gaussian smoothing of the mask boundary in px before fitting")
    a = ap.parse_args()
    dirs = [p for p in sorted(Path(a.data_root).iterdir(), key=lambda p: (len(p.name), p.name))
            if p.is_dir() and (a.assets is None or p.name in a.assets)]
    jobs = [(p, a.dry_run, a.sil_tol_px, a.sil_sigma) for p in dirs]
    print(f"[rebuild] {len(jobs)} assets, {a.workers} worker(s); results print as they finish", flush=True)
    res = []
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            for k, fu in enumerate(as_completed([ex.submit(_job, j) for j in jobs]), 1):
                r = fu.result()
                res.append(r)
                print(f"[{k}/{len(jobs)}] {r[0]:10s} {_line(r)}", flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            r = _job(j)
            res.append(r)
            print(f"[{k}/{len(jobs)}] {r[0]:10s} {_line(r)}", flush=True)
    print(f"\n{sum(1 for r in res if r[1])}/{len(res)} assets rebuilt" + ("  (dry run: nothing written)" if a.dry_run else ""))


if __name__ == "__main__":
    sys.exit(main())
