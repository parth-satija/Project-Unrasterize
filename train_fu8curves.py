"""
train_fu8curves.py
==================
Fu8Curves (README 6c.7b): the curve-structured successor of Fu7Functest. Same data, warp, depth test, calibration, splits, optimizer / EMA / controller glue as
train_fu7functest.py (imported from it), but the OUTPUT is curves instead of independently gated points.

Targets: use curves2.npz (rebuild_targets.py): type 0 silhouette = closed loops, type 3 interior contours, types 1/2 static creases and
material boundaries. Types 1/2 are projected exactly, so they keep the point head (keep-or-drop gate + offset, step 0 = the visibility
test); the silhouette and the interior contours are now predicted as CURVES:

  * a set-decoder (learned slot queries + cross-attention over the warped source points) emits n_sil silhouette slots and n_int
    interior slots, each with a presence logit and control points (normalised target-frame x, y and a camera depth)
  * silhouette slot = CLOSED uniform cubic B-spline (k_sil control points): closed and smooth by construction, several slots = several loops
  * interior slot = OPEN clamped cubic B-spline (k_int control points): a few control points cannot draw a chain of straight pieces
  Curve loss:
  * every target curve is matched one-to-one to a slot (Hungarian) and supervised point by point in order, with no distance cap;
    matched slots are labelled present, the rest absent
  * where a target curve end touches another target curve, the predicted curves are pulled together (w_junction)
  * w_smooth penalises the dimensionless third difference (jerk) of the sampled curve: constant-curvature arcs are free, wiggles are not
  Temporal consistency: every sample is trained TOGETHER with its nearest neighbouring view (pairs). The predicted curves of one view are
  lifted to 3D with the predicted depth, re-projected into the neighbour and must land on the neighbour's curves; the loss is a hinge on how
  much worse that discrepancy is than the same discrepancy measured on the ground-truth curves (--temporal_margin), so real silhouette
  change is not punished, flicker is.

  python train_fu8curves.py --data_root assets3 --cache_dir ./assets3_zstd --data_mode gpuzstd --steps 50000 --compile \\
         --out_dir runs/fu8curves --calib_dir <calib_cache of the cache conversion>
Compared with train_fu7functest.py: no CUDA graph here (the pair batches and set losses are not captured), everything else is shared.
"""
from __future__ import annotations

import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

import train_fu7functest as fu
import train_neural_impostor as co1
from train_neural_impostor import NAN, fail, fmt_eta, norm_path

BIG = 1e4
JUNCTION_PX = 10.0          # a target curve end this close (px) to another target curve is a junction the prediction must keep
LOG_COLUMNS = ["train_step", "loss", "pts", "sil_rec", "int_rec", "count", "smooth", "temp", "lr", "img_per_s", "vram_gb",
               "val_f1_1_learn", "val_f1_2_learn", "val_p90_learn", "val_f1_2_b3", "val_f1_2_contour", "val_f1_2_interior",
               "val_f1_2_crease", "val_f1_2_material", "val_n_sil", "val_n_int", "val_temp_sil", "val_temp_gt"]
DASH_WIDGETS = [("loss", "curve"), ("val_f1_2_learn", "curve"), ("val_temp_sil", "curve"), ("val_n_int", "graph"),
                ("lr", "box"), ("img_per_s", "box"), ("vram_gb", "box")]


def extra_args(p):
    p.add_argument("--n_sil", type=int, default=6, help="silhouette slots (closed loops per view)")
    p.add_argument("--n_int", type=int, default=32, help="interior curve slots")
    p.add_argument("--k_sil", type=int, default=48, help="control points of a closed silhouette B-spline")
    p.add_argument("--k_int", type=int, default=12, help="control points of an open interior B-spline")
    p.add_argument("--samples", type=int, default=96, help="points sampled along every predicted curve")
    p.add_argument("--layers", type=int, default=2, help="slot decoder layers")
    p.add_argument("--w_slots", type=float, default=1.0)
    p.add_argument("--w_pres", type=float, default=0.5, help="presence BCE")
    p.add_argument("--w_count", type=float, default=0.0, help="extra cost per present curve; interior x1.5 (matching already removes duplicates)")
    p.add_argument("--w_smooth", type=float, default=0.1, help="jerk penalty")
    p.add_argument("--w_curv", type=float, default=0.3, help="L1 second difference of the sampled curve in px: removes zig-zag, keeps real corners")
    p.add_argument("--w_junction", type=float, default=0.5, help="keep curve ends attached where the targets touch")
    p.add_argument("--w_depth", type=float, default=1.0)
    p.add_argument("--w_temporal", type=float, default=2.0, help="0 disables the neighbour pairs (halves the cost per step)")
    p.add_argument("--temporal_margin", type=float, default=1.0, help="px of discrepancy beyond the ground truth's own that is free")
    p.add_argument("--min_support", type=int, default=4, help="target curves with fewer points than this are ignored")


# =============================================================================
# B-spline bases (constants)
# =============================================================================
def closed_basis(K, T):
    t = np.arange(T) * K / T
    i, u = np.floor(t).astype(int), t - np.floor(t)
    w = np.stack([(1 - u) ** 3 / 6, (3 * u ** 3 - 6 * u ** 2 + 4) / 6, (-3 * u ** 3 + 3 * u ** 2 + 3 * u + 1) / 6, u ** 3 / 6], 1)
    B = np.zeros((T, K))
    for k in range(4):
        np.add.at(B, (np.arange(T), (i - 1 + k) % K), w[:, k])
    return B


def _N(i, p, t, kn):
    if p == 0:
        return 1.0 if kn[i] <= t < kn[i + 1] else 0.0
    a = 0.0 if kn[i + p] == kn[i] else (t - kn[i]) / (kn[i + p] - kn[i]) * _N(i, p - 1, t, kn)
    b = 0.0 if kn[i + p + 1] == kn[i + 1] else (kn[i + p + 1] - t) / (kn[i + p + 1] - kn[i + 1]) * _N(i + 1, p - 1, t, kn)
    return a + b


def open_basis(K, T, p=3):
    kn = np.concatenate([np.zeros(p), np.linspace(0, 1, K - p + 1), np.ones(p)])
    ts = np.linspace(0, 1, T)
    ts[-1] = 1 - 1e-9
    return np.array([[_N(i, p, t, kn) for i in range(K)] for t in ts])


# =============================================================================
# Neighbour pairs: the nearest view (by camera direction) of every sample, same asset
# =============================================================================
class CurveStoreN(fu.CurveStore):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if not torch.equal(self.tgt, torch.arange(len(self.tgt), device=self.device)):
            raise RuntimeError("CurveStoreN needs stride 1 (sample index == view index)")
        nbr = torch.empty_like(self.tgt)
        for a_ in self.asset_of.unique():
            idx = (self.asset_of == a_).nonzero().squeeze(1)
            dirs = F.normalize(self.cpos[idx], dim=-1)
            sim = dirs @ dirs.T
            sim.fill_diagonal_(-2.0)
            nbr[idx] = idx[sim.argmax(1)]
        self.nbr = nbr

    def gather(self, ids, K):
        d = super().gather(ids, K)
        d["gt_cid"] = self.cid[self.tgt[ids]]                     # which curve every target point belongs to (points are in curve order)
        return d


# =============================================================================
# Model
# =============================================================================
class DecLayer(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(c), nn.LayerNorm(c), nn.LayerNorm(c)
        self.sa = nn.MultiheadAttention(c, heads, batch_first=True)
        self.ca = nn.MultiheadAttention(c, heads, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(c, 2 * c), nn.SiLU(), nn.Linear(2 * c, c))

    def forward(self, q, mem, kpm):
        x = self.n1(q)
        q = q + self.sa(x, x, x, need_weights=False)[0]
        q = q + self.ca(self.n2(q), mem, mem, key_padding_mask=kpm, need_weights=False)[0]
        return q + self.ff(self.n3(q))


class Fu8CurveNet(fu.Fu7Net):
    def __init__(self, f_in, cfg):
        super().__init__(f_in, cfg.base_ch, cfg.grid, cfg.max_off)
        c, self.cfg = self.c, cfg
        self.q = nn.Parameter(torch.randn(cfg.n_sil + cfg.n_int, c) * 0.2)
        self.kv = nn.Linear(3 * c, c)
        self.dec = nn.ModuleList([DecLayer(c) for _ in range(cfg.layers)])
        mk = lambda k: nn.Sequential(nn.LayerNorm(c), nn.Linear(c, c), nn.SiLU(), nn.Linear(c, 1 + 3 * k))
        self.sil_head, self.int_head = mk(cfg.k_sil), mk(cfg.k_int)
        for hd in (self.sil_head, self.int_head):
            nn.init.constant_(hd[-1].bias[:1], 0.0)
        # ordered starting shapes (a counter-clockwise circle / a short stroke), so point i of a slot has a meaning from step 0
        with torch.no_grad():
            for hd, k, closed in ((self.sil_head, cfg.k_sil, True), (self.int_head, cfg.k_int, False)):
                a = torch.arange(k) * (2 * math.pi / k)
                xy0 = torch.stack([a.cos(), a.sin()], -1) * 0.5 if closed else \
                    torch.stack([torch.linspace(-0.2, 0.2, k), torch.zeros(k)], -1)
                hd[-1].weight[1:] *= 0.5
                b0 = hd[-1].bias[1:].view(k, 3)
                b0.zero_()
                b0[:, :2] = torch.atanh(xy0 / 1.2)
        self.register_buffer("B_sil", torch.tensor(closed_basis(cfg.k_sil, cfg.samples), dtype=torch.float32))
        self.register_buffer("B_int", torch.tensor(open_basis(cfg.k_int, cfg.samples), dtype=torch.float32))

    def encode(self, x, xy, valid):                              # same encoder as Fu7Net.forward up to the head
        B, N, _ = x.shape
        g, c = self.g, self.c
        f = self.mlp(x)
        fv = f.float() * valid.unsqueeze(-1)
        ix = ((xy[..., 0] * 0.5 + 0.5) * g).floor().clamp(0, g - 1).long()
        iy = ((0.5 - xy[..., 1] * 0.5) * g).floor().clamp(0, g - 1).long()
        cell = torch.where(valid, iy * g + ix, torch.full_like(ix, g * g))
        grid = torch.zeros(B, g * g + 1, c, device=x.device).scatter_add_(1, cell.unsqueeze(-1).expand(-1, -1, c), fv)
        cnt = torch.zeros(B, g * g + 1, device=x.device).scatter_add_(1, cell, valid.float())
        grid = (grid / cnt.clamp_min(1.0).unsqueeze(-1))[:, :g * g].transpose(1, 2).reshape(B, c, g, g)
        gf = self.conv(grid.to(f.dtype)).float()
        samp = F.grid_sample(gf, torch.stack([xy[..., 0], -xy[..., 1]], -1).unsqueeze(2).float(), mode="bilinear",
                             padding_mode="border", align_corners=False)[..., 0].transpose(1, 2)
        gmax = fv.masked_fill(~valid.unsqueeze(-1), -10.0).amax(1, keepdim=True).clamp_min(-10.0).expand(-1, N, -1)
        return f, samp, gmax

    def forward(self, x, xy, valid):
        B = x.shape[0]
        f, samp, gmax = self.encode(x, xy, valid)
        feat = torch.cat([f.float(), samp, gmax], -1)
        h = self.head(feat).float()
        dl, off = h[..., 0], torch.tanh(h[..., 1:3]) * self.max_off
        mem = self.kv(feat)
        kpm = (~valid).clone()
        kpm[:, 0] = False                                        # never mask every key of a row
        q = self.q.unsqueeze(0).expand(B, -1, -1)
        for layer in self.dec:
            q = layer(q, mem, kpm)
        ns = self.cfg.n_sil

        def curve(o, K, Bm):
            o = o.float()
            r = o[..., 1:].reshape(B, -1, K, 3)
            ctrl = torch.cat([1.2 * torch.tanh(r[..., :2]), 2.5 + torch.tanh(r[..., 2:3])], -1)
            return o[..., 0], torch.einsum("tk,bjkc->bjtc", Bm, ctrl)

        ps, Ys = curve(self.sil_head(q[:, :ns]), self.cfg.k_sil, self.B_sil)
        pi, Yi = curve(self.int_head(q[:, ns:]), self.cfg.k_int, self.B_int)
        return dl, off, ps, Ys, pi, Yi


# =============================================================================
# Losses
# =============================================================================
def world_to_px(P, cp, cR, h, sc):
    c = torch.bmm(P - cp[:, None, :], cR)
    d = (-c[..., 2]).clamp_min(1e-3)
    return torch.stack([c[..., 0], c[..., 1]], -1) / (d * h).unsqueeze(-1) * sc


def lift(Y, cp, cR, h):
    d = Y[..., 2]
    c = torch.stack([Y[..., 0] * d * h, Y[..., 1] * d * h, -d], -1)
    return cp[:, None, :] + torch.bmm(c, cR.transpose(1, 2))


def soft_chamfer(A, wa, Bp, wb, lam, cap):
    d = (torch.cdist(A, Bp) + lam * (1.0 - wb).unsqueeze(1)).min(2).values.clamp(max=cap)
    return (wa * d).sum(1) / wa.sum(1).clamp_min(1e-3)


def target_curves(xy, z, valid, cid, T, closed, min_pts, max_curves):
    """Ordered target points of one view and one type -> [G,T,3] (x px, y px, depth), every curve resampled by arc length.
    The longest `max_curves` curves are kept."""
    xy, z, cid = xy[valid], z[valid], cid[valid]
    out = []
    for c in np.unique(cid):
        m = cid == c
        if m.sum() < min_pts:
            continue
        P = np.concatenate([xy[m], z[m, None]], 1)
        if closed:
            P = np.concatenate([P, P[:1]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))])
        t = np.linspace(0, s[-1], T, endpoint=not closed)
        out.append((s[-1], np.stack([np.interp(t, s, P[:, k]) for k in range(3)], 1)))
    out.sort(key=lambda q: -q[0])
    return np.stack([q[1] for q in out[:max_curves]]) if out else np.zeros((0, T, 3))


def orderings(G, closed):
    """Every equivalent point order of [G,T,3] curves -> [G,V,T,3]: all start points and both directions (closed), or both directions."""
    T = G.shape[1]
    if not closed:
        return torch.stack([G, G.flip(1)], 1)
    i = torch.arange(T, device=G.device)
    idx = (i[None, :] + i[:, None]) % T
    return G[:, torch.cat([idx, idx.flip(1)])]


def slot_loss(Y, logit, w, gd, cid, ty, cfg, other=None):
    """One curve family, matched one-to-one: every target curve is assigned to exactly one slot and supervised point by point in order.
    No distance cap, so a slot far from its edge is still pulled to it. Y (B,J,T,3) = normalised xy + depth, logit (B,J).
    Returns the losses and, per view, the matched targets (used to attach interior curve ends to the silhouette)."""
    B, J, T, _ = Y.shape
    dev = Y.device
    p = torch.sigmoid(logit)
    P = Y[..., :2] * w["sc"].view(B, 1, 1, 1)
    gxy = (w["gt_xy"] * w["sc"]).float().cpu().numpy()
    gz = gd.float().cpu().numpy()
    gm = (w["gt_valid"] & (w["gt_typ"] == ty)).cpu().numpy()
    gc = cid.cpu().numpy()
    zero = P.sum() * 0.0
    prec, rec, depth, junc = zero, zero, zero, zero
    n_c, n_j = 0, 0
    label = torch.zeros_like(logit)
    matched = []
    for b in range(B):
        G = torch.from_numpy(target_curves(gxy[b], gz[b], gm[b], gc[b], T, ty == 0, cfg.min_support, J)).to(dev, torch.float32)
        if not len(G):
            matched.append(None)
            continue
        with torch.no_grad():
            V = orderings(G, ty == 0)                              # [G,V,T,3]
            n, nv = V.shape[:2]
            cost = torch.cdist(P[b].reshape(J, -1), V[..., :2].reshape(n * nv, -1), p=1).view(J, n, nv) / T
            cost, best = cost.min(2)
            row, col = linear_sum_assignment((cost - 2.0 * p[b].detach()[:, None]).cpu().numpy())
            row, col = torch.as_tensor(row, device=dev), torch.as_tensor(col, device=dev)
            tgt = V[col, best[row, col]]                           # [M,T,3] in the slot's own point order
        pr = P[b, row]
        label[b, row] = 1.0
        rec = rec + fu.huber((pr - tgt[..., :2]).norm(dim=-1), cfg.huber_px).mean(1).sum()
        D = torch.cdist(pr, tgt[..., :2])                          # tightens the curve onto the edge between the ordered points
        prec = prec + 0.5 * (D.min(2).values.mean(1) + D.min(1).values.mean(1)).sum()
        depth = depth + fu.huber(((Y[b, row, :, 2] - tgt[..., 2]) / 0.05).abs(), 1.0).mean(1).sum()
        n_c += len(row)
        matched.append((pr, tgt[..., :2]))
        if ty == 0:
            continue
        # junctions: a target end that touches another target curve keeps the two predicted curves touching
        sil = other[b] if other is not None else None
        allp = torch.cat([pr, sil[0]]) if sil is not None else pr
        allg = torch.cat([tgt[..., :2], sil[1]]) if sil is not None else tgt[..., :2]
        M = len(row)
        ends = [0, T - 1]
        d = torch.cdist(tgt[:, ends, :2].reshape(M * 2, 2), allg.reshape(-1, 2))
        own = torch.arange(M, device=dev).repeat_interleave(2)
        d = d.masked_fill(own[:, None] == torch.arange(len(allg), device=dev).repeat_interleave(T)[None], BIG)
        dmin, at = d.min(1)
        hit = dmin < JUNCTION_PX
        if hit.any():
            e = pr[:, ends].reshape(M * 2, 2)[hit]
            junc = junc + fu.huber((e - allp.reshape(-1, 2)[at[hit]]).norm(dim=-1), cfg.huber_px).sum()
            n_j += int(hit.sum())
    prec, rec, depth, junc = prec / max(n_c, 1), rec / max(n_c, 1), depth / max(n_c, 1), junc / max(n_j, 1)
    pres = F.binary_cross_entropy_with_logits(logit, label)
    count = p.sum(1).mean()
    a = P
    if ty == 0:
        d1 = torch.roll(a, -1, 2) - a
        d3 = torch.roll(a, -3, 2) - 3 * torch.roll(a, -2, 2) + 3 * torch.roll(a, -1, 2) - a
    else:
        d1 = a[:, :, 1:] - a[:, :, :-1]
        d3 = a[:, :, 3:] - 3 * a[:, :, 2:-1] + 3 * a[:, :, 1:-2] - a[:, :, :-3]
    jerk = d3.norm(dim=-1).mean(2) / (d1.norm(dim=-1).mean(2) + 1.0)
    pd = p.detach()
    smooth = (pd * jerk).sum() / pd.sum().clamp_min(1.0)
    # zig-zag killer: L1 (not squared) second difference in px. Noise on the control points costs at every sample, a real corner costs once.
    d2 = (torch.roll(a, -1, 2) - 2 * a + torch.roll(a, 1, 2)) if ty == 0 else (a[:, :, 2:] - 2 * a[:, :, 1:-1] + a[:, :, :-2])
    curv = (pd * d2.norm(dim=-1).mean(2)).sum() / pd.sum().clamp_min(1.0)
    return dict(prec=prec, rec=rec, pres=pres, count=count, smooth=smooth, depth=depth, junc=junc, curv=curv), matched


def pair_disc(Yt, pt, Yw, pw, g, cfg):
    """Discrepancy (px) between predicted curves of view t re-projected into view w and the curves predicted in w (both ways)."""
    B = Yt.shape[0]
    wt, ww = pt.unsqueeze(-1).expand(*pt.shape, Yt.shape[2]).reshape(B, -1), pw.unsqueeze(-1).expand(*pw.shape, Yw.shape[2]).reshape(B, -1)
    Pt = (Yt[..., :2] * g["sct"].view(B, 1, 1, 1)).reshape(B, -1, 2)
    Pw = (Yw[..., :2] * g["scw"].view(B, 1, 1, 1)).reshape(B, -1, 2)
    A = world_to_px(lift(Yt.reshape(B, -1, 3), g["tp"], g["tR"], g["ht"]), g["wp"], g["wR"], g["hw"], g["scw"])
    A2 = world_to_px(lift(Yw.reshape(B, -1, 3), g["wp"], g["wR"], g["hw"]), g["tp"], g["tR"], g["ht"], g["sct"])
    return 0.5 * (soft_chamfer(A, wt, Pw, ww, cfg.drop_pen, cfg.cap_px) + soft_chamfer(A2, ww, Pt, wt, cfg.drop_pen, cfg.cap_px))


def gt_disc(b, w, g, ty, cfg):
    B = g["tp"].shape[0]
    ma, mb = (w["gt_valid"] & (w["gt_typ"] == ty))[:B], (w["gt_valid"] & (w["gt_typ"] == ty))[B:]
    A = world_to_px(b["gt_pos"][:B], g["wp"], g["wR"], g["hw"], g["scw"])
    A2 = world_to_px(b["gt_pos"][B:], g["tp"], g["tR"], g["ht"], g["sct"])
    Bw, Bt = w["gt_xy"][B:] * g["scw"], w["gt_xy"][:B] * g["sct"]
    d = 0.5 * (soft_chamfer(A, ma.float(), Bw, mb.float(), BIG, cfg.cap_px) + soft_chamfer(A2, mb.float(), Bt, ma.float(), BIG, cfg.cap_px))
    return d, ma.any(1) & mb.any(1)


def pair_geo(b, w):
    B = b["tgt_h"].shape[0] // 2
    return dict(tp=b["tgt_cpos"][:B], tR=b["tgt_crot"][:B], ht=b["tgt_h"][:B].view(B, 1), sct=w["sc"][:B],
                wp=b["tgt_cpos"][B:], wR=b["tgt_crot"][B:], hw=b["tgt_h"][B:].view(B, 1), scw=w["sc"][B:])


def forward_losses(model, b, cfg, geom, h_full, amp, dev_type, pairs):
    w = fu.build_inputs(b, cfg, geom, h_full)
    with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
        dl, off, ps, Ys, pi, Yi = model(w["x"], w["xy"], w["pvalid"])
    static = (w["typ"] == 1) | (w["typ"] == 2)
    w_pt = dict(w)
    w_pt["pvalid"] = w["pvalid"] & static
    w_pt["gt_valid"] = w["gt_valid"] & ((w["gt_typ"] == 1) | (w["gt_typ"] == 2))
    logit = torch.where(w_pt["pvalid"], 4.0 * (w["keep0"] - 0.5) + dl, torch.full_like(dl, -20.0))
    Lp = fu.compute_loss(logit, (w["xy"] + off) * w["sc"], w_pt, cfg)
    c = fu._proj(b["tgt_cpos"], b["tgt_crot"], b["gt_pos"])
    gd = (-c[..., 2])
    Ls, sil_matched = slot_loss(Ys, ps, w, gd, b["gt_cid"], 0, cfg)
    Li, _ = slot_loss(Yi, pi, w, gd, b["gt_cid"], 3, cfg, other=sil_matched)
    tot = Lp["total"]
    for L, mult in ((Ls, 1.0), (Li, 1.5)):
        tot = tot + cfg.w_slots * (cfg.w_prec * L["prec"] + cfg.w_rec * L["rec"] + cfg.w_pres * L["pres"] +
                                   cfg.w_count * mult * L["count"] + cfg.w_smooth * L["smooth"] + cfg.w_depth * L["depth"] +
                                   cfg.w_junction * L["junc"] + cfg.w_curv * L["curv"])
    temp = torch.zeros((), device=Ys.device)
    if pairs and cfg.w_temporal > 0:
        B = Ys.shape[0] // 2
        g = pair_geo(b, w)
        for Y, lg, ty in ((Ys, ps, 0), (Yi, pi, 3)):
            p = torch.sigmoid(lg).detach()                         # presence is learned from the matching only
            dp = pair_disc(Y[:B], p[:B], Y[B:], p[B:], g, cfg)
            dg, has = gt_disc(b, w, g, ty, cfg)
            temp = temp + ((dp - dg.detach() - cfg.temporal_margin).clamp_min(0.0) * has.float()).sum() / has.float().sum().clamp_min(1.0)
        tot = tot + cfg.w_temporal * temp
    out = dict(total=tot, pts=Lp["total"], sil_rec=Ls["rec"], int_rec=Li["rec"], count=Ls["count"] + Li["count"],
               smooth=Ls["smooth"] + Li["smooth"], temp=temp)
    return out, (w, off, dl, ps, Ys, pi, Yi)


# =============================================================================
# Validation: edge metrics of the combined prediction + curve counts + temporal discrepancy
# =============================================================================
@torch.no_grad()
def evaluate(model, store, cfg, geom, h_full, dev, amp, max_batches):
    model.eval()
    acc, nsil, nint, tp_, tg_ = {}, [], [], [], []
    ids_all = torch.arange(0, store.n_samples, cfg.val_stride, device=dev)
    bs = max(1, cfg.batch_size // 2)
    for i in range(0, min(len(ids_all), max_batches * bs), bs):
        ids = ids_all[i:i + bs]
        b = store.gather(torch.cat([ids, store.nbr[ids]]), 3)
        out, (w, off, dl, ps, Ys, pi, Yi) = forward_losses(model, b, cfg, geom, h_full, amp, dev.type, True)
        B = len(ids)
        w1 = {k: v[:B] for k, v in w.items()}
        base = w1["xy"] * w1["sc"]
        fu.edge_stats(acc, "b3", w1["keep0"] > 0.5, base, w1)
        fu.edge_stats(acc, "b2", (w1["slot"] == w1["near"][:, None]) & w1["src_ok"], base, w1)
        static = (w1["typ"] == 1) | (w1["typ"] == 2)
        px_pts = (w1["xy"] + off[:B]) * w1["sc"]
        keep_pts = (torch.sigmoid(4.0 * (w1["keep0"] - 0.5) + dl[:B]) > 0.5) & static
        parts_px, parts_typ, parts_keep, parts_valid = [px_pts], [w1["typ"]], [keep_pts], [w1["pvalid"] & static]
        for Y, lg, ty in ((Ys, ps, 0), (Yi, pi, 3)):
            J, T = Y.shape[1], Y.shape[2]
            parts_px.append((Y[:B, ..., :2] * w1["sc"].view(B, 1, 1, 1)).reshape(B, J * T, 2))
            parts_typ.append(torch.full((B, J * T), ty, device=dev, dtype=torch.long))
            parts_keep.append((torch.sigmoid(lg[:B]) > 0.5).unsqueeze(-1).expand(B, J, T).reshape(B, J * T))
            parts_valid.append(torch.ones(B, J * T, device=dev, dtype=torch.bool))
        w2 = dict(w1)
        w2["typ"], w2["pvalid"] = torch.cat(parts_typ, 1), torch.cat(parts_valid, 1)
        fu.edge_stats(acc, "learn", torch.cat(parts_keep, 1), torch.cat(parts_px, 1), w2)
        nsil.append((torch.sigmoid(ps[:B]) > 0.5).sum(1).float().cpu())
        nint.append((torch.sigmoid(pi[:B]) > 0.5).sum(1).float().cpu())
        g = pair_geo(b, w)
        dp = pair_disc(Ys[:B], torch.sigmoid(ps[:B]), Ys[B:], torch.sigmoid(ps[B:]), g, cfg)
        dg, has = gt_disc(b, w, g, 0, cfg)
        tp_.append(dp[has].cpu())
        tg_.append(dg[has].cpu())
    model.train()
    cat = lambda l: torch.cat(l) if l else torch.zeros(0)
    m = {k: fu.summarize(v) for k, v in acc.items()}
    m["extra"] = dict(n_sil=float(cat(nsil).mean()) if nsil else NAN, n_int=float(cat(nint).mean()) if nint else NAN,
                      temp_sil=float(cat(tp_).median()) if len(cat(tp_)) else NAN, temp_gt=float(cat(tg_).median()) if len(cat(tg_)) else NAN)
    return m


# =============================================================================
# Training
# =============================================================================
def run_train(cfg):
    tc = fu.tc
    dev = co1.setup_device(cfg)
    amp = dev.type == "cuda" and not cfg.no_amp
    import random
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.cpu_threads))
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    pause_requested = threading.Event()

    def pause():
        print("[pause] pause method called: finishing the current step, then storing a checkpoint")
        pause_requested.set()

    if not tc.register_pause(pause):
        print("[log] not started by the controller: /pause cannot reach this script")
    print(f"[log] experiment #{tc.init_log(*LOG_COLUMNS)}")
    tc.init_training_dashboard(*[x for w_ in DASH_WIDGETS for x in w_])
    tc.update_hero_text("Preparing run: calibrating assets and building curve sets...")
    tc.test(f"Fu8Curves: {cfg.steps} steps, batch {cfg.batch_size} (pairs {'on' if cfg.w_temporal > 0 else 'off'}), lr {cfg.lr}")

    assets = fu.build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    if len(usable) < 2:
        fail("Need at least 2 calibrated assets.")
    order = np.random.default_rng(cfg.seed).permutation(len(usable))
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    val_a, tr_a = [usable[i] for i in order[:nval]], [usable[i] for i in order[nval:]]
    n0 = len(tr_a) + len(val_a)
    val_a, tr_a = [a for a in val_a if fu.curves_ok(a)], [a for a in tr_a if fu.curves_ok(a)]
    print(f"[data] curves gate: dropped {n0 - len(val_a) - len(tr_a)} of {n0} assets; train={len(tr_a)}  val={[a.name for a in val_a]}")
    if not tr_a or not val_a:
        fail("No training or validation asset with curves.")
    tr_plans, va_plans = [co1.AssetPlan(a, cfg) for a in tr_a], [co1.AssetPlan(a, cfg) for a in val_a]

    def depth_src(plans):
        if cfg.data_mode == "none":
            return None
        if cfg.data_mode == "png" or dev.type != "cuda":
            return fu.PngDepth(plans, cfg, dev)
        if not cfg.cache_dir:
            fail("--data_mode gpuzstd needs --cache_dir")
        try:
            return fu.ZstdDepth(plans, cfg, dev, norm_path(cfg.cache_dir))
        except RuntimeError as e:
            fail(str(e))

    t0 = time.time()
    store = CurveStoreN(tr_plans, cfg, dev, depth_src(tr_plans))
    vstore = CurveStoreN(va_plans, cfg, dev, fu.PngDepth(va_plans, cfg, dev) if cfg.data_mode != "none" else None)
    print(f"[data] {store.n_samples} train / {vstore.n_samples} val samples resident in {dev.type}, ready in {time.time() - t0:.1f}s")
    nt = sum(int((p.asset.dir / 'curves2.npz').exists()) for p in tr_plans)
    if nt < len(tr_plans) and cfg.curve_file == "auto":
        print(f"[warn] only {nt}/{len(tr_plans)} training assets have curves2.npz: the others fall back to the old contour targets "
              f"(type 0 = mesh contours, no interior class). Run rebuild_targets.py first.")
    geom = co1.Geom(cfg.resolution, co1.focal_px(cfg.resolution, math.radians(cfg.fov_deg) if cfg.fov_deg else co1.fov_default()), dev)
    h_full = (geom.H / 2.0) / geom.f

    model = Fu8CurveNet(24, cfg).to(dev)
    ema = co1.EMA(model, cfg.ema)
    opt, _ = co1.make_optimizer(model, cfg, dev, False)
    fwd = torch.compile(model) if cfg.compile else model
    print(f"[model] fu8curves: {co1.count_params(model):.3f} M params, {cfg.n_sil} silhouette + {cfg.n_int} interior slots, amp={amp}")

    step, best = 0, -1e9
    if cfg.resume or cfg.resume_from:
        ck_path = cfg.resume_from or tc.latest_checkpoint()
        if ck_path:
            try:
                ck = torch.load(ck_path, map_location=dev, weights_only=False)
                model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
            except Exception as e:
                fail(f"cannot resume from {ck_path}: {type(e).__name__}: {e}")
            step, best = ck["step"], ck.get("best", best)
            print(f"[log] resuming from {ck_path}: continuing after step {step}")
    last_saved, last_loss, last_f1 = step, NAN, NAN
    tmp = out / "_checkpoint_tmp.pt"

    def save_ckpt(is_best, why):
        nonlocal last_saved
        torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(), step=step, best=best, args=vars(cfg)), tmp)
        try:
            stored = tc.save_checkpoint_file(str(tmp), is_best, step=step, move_file=True,
                                             metrics={k: v for k, v in {"loss": last_loss, "val_f1_2_learn": last_f1}.items() if math.isfinite(v)})
        finally:
            tmp.unlink(missing_ok=True)
        last_saved = step
        print(f"[checkpoint] step {step} ({why}{', best' if is_best else ''}): " + (f"stored {stored}" if stored else "not stored (checkpoint settings)"))

    model.train()
    pairs = cfg.w_temporal > 0
    half = max(1, cfg.batch_size // 2) if pairs else cfg.batch_size
    t_log, n_img, run = time.time(), 0, {}
    finite_flag, skipped, sec_per_step = co1.FiniteFlag(dev), 0, NAN
    step_hist, sleep_note = deque(maxlen=64), False
    dash = {n: NAN for n, _ in DASH_WIDGETS}
    tc.update_hero_text(f"Starting training at step {step}/{cfg.steps}...")
    try:
        while step < cfg.steps and not pause_requested.is_set():
            t_step = time.perf_counter()
            co1.set_lr(opt, co1.cosine_lr(step, cfg))
            ids = store.sample_ids(half)
            b = store.gather(torch.cat([ids, store.nbr[ids]]) if pairs else ids, 3)
            L, _ = forward_losses(fwd, b, cfg, geom, h_full, amp, dev.type, pairs)
            L["total"].backward()
            n_img += len(ids)
            for k, v in L.items():
                run[k] = run.get(k, 0.0) + v.detach() / cfg.log_every
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            finite = finite_flag(torch.isfinite(gn))
            if finite:
                opt.step()
            opt.zero_grad(set_to_none=True)
            ema.update(model)
            if not finite:
                skipped += 1
                if skipped <= 5 or skipped % 50 == 0:
                    print(f"[error] step {step + 1}: non-finite gradient norm, optimizer step skipped ({skipped} so far)")
            step += 1
            step_hist.append(time.perf_counter() - t_step)
            if cfg.step_sleep_ms > 0:
                s = cfg.step_sleep_ms / 1000.0
                if len(step_hist) >= 10:
                    cap = cfg.max_sleep_frac * sorted(step_hist)[len(step_hist) // 2]
                    if cap < s:
                        if not sleep_note:
                            print(f"[train] --step_sleep_ms clamped to {cap * 1000:.1f} ms (--max_sleep_frac)")
                            sleep_note = True
                        s = cap
                time.sleep(s)
            row = None
            if step % cfg.log_every == 0:
                run = {k: float(v) for k, v in run.items()}
                window = max(time.time() - t_log, 1e-9)
                ips, cur_lr = n_img / window, float(opt.param_groups[0]["lr"])
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                sec_per_step = window / cfg.log_every
                print(f"[train] step {step:6d} " + " ".join(f"{k}={v:.3f}" for k, v in run.items()) +
                      f" | lr={cur_lr:.2e} {ips:.1f} samples/s vram={mem:.2f}G | {sec_per_step * 1000:.0f} ms/step")
                row = dict(train_step=step, loss=run.get("total", NAN), lr=cur_lr, img_per_s=ips, vram_gb=mem,
                           **{k: run.get(k, NAN) for k in ("pts", "sil_rec", "int_rec", "count", "smooth", "temp")})
                last_loss = row["loss"]
                if not math.isfinite(last_loss):
                    print(f"[error] step {step}: the loss is {last_loss}; training has probably diverged")
                run, t_log, n_img = {}, time.time(), 0
            if step % cfg.val_every == 0 or step == cfg.steps:
                m = evaluate(ema.model, vstore, cfg, geom, h_full, dev, amp, cfg.val_batches)
                for k in ("b2", "b3", "learn"):
                    s = m[k]
                    print(f"[val] step {step} {k:5s} F1@1 {s['f1_1']:.3f} F1@2 {s['f1_2']:.3f} p90 {s['p90']:.2f}px | F1@2 silhouette "
                          f"{s['f1_2_contour']:.3f} interior {s['f1_2_interior']:.3f} crease {s['f1_2_crease']:.3f} material {s['f1_2_material']:.3f}")
                e, L_ = m["extra"], m["learn"]
                print(f"[val] step {step} curves per view: {e['n_sil']:.1f} silhouette, {e['n_int']:.1f} interior | temporal discrepancy of the "
                      f"silhouette to the neighbour view: predicted {e['temp_sil']:.2f} px vs ground truth {e['temp_gt']:.2f} px")
                row = row if row is not None else dict(train_step=step)
                row.update(val_f1_1_learn=L_["f1_1"], val_f1_2_learn=L_["f1_2"], val_p90_learn=L_["p90"], val_f1_2_b3=m["b3"]["f1_2"],
                           val_f1_2_contour=L_["f1_2_contour"], val_f1_2_interior=L_["f1_2_interior"], val_f1_2_crease=L_["f1_2_crease"],
                           val_f1_2_material=L_["f1_2_material"], val_n_sil=e["n_sil"], val_n_int=e["n_int"],
                           val_temp_sil=e["temp_sil"], val_temp_gt=e["temp_gt"])
                last_f1 = L_["f1_2"]
                if last_f1 > best:
                    best = last_f1
                    save_ckpt(True, "new best validation F1@2px")
            if step % cfg.save_every == 0 and last_saved != step:
                save_ckpt(False, "periodic")
            if row is not None:
                tc.log(*[row.get(c, NAN) for c in LOG_COLUMNS])
                dash.update({k: v for k, v in row.items() if k in dash})
                tc.update_training_dashboard(*[dash[n] for n, _ in DASH_WIDGETS])
                hero = f"Training at step {step}/{cfg.steps}, loss {last_loss:.3f}"
                if math.isfinite(last_f1):
                    hero += f", val F1@2px {last_f1:.3f}"
                tc.update_hero_text(hero + f", ETA {fmt_eta((cfg.steps - step) * sec_per_step)}")
    except KeyboardInterrupt:
        print("[log] interrupted (Ctrl+C): storing a checkpoint before exiting")
        raise
    except Exception:
        tc.update_hero_text(f"Failed at step {step}")
        print(f"[error] training failed at step {step}")
        raise
    finally:
        if step > last_saved:
            try:
                save_ckpt(False, "final")
            except Exception as e:  # noqa
                print(f"[error] could not store the final checkpoint: {type(e).__name__}: {e}")
    if pause_requested.is_set() and step < cfg.steps:
        tc.update_hero_text(f"Paused at step {step}/{cfg.steps}")
        print(f"[pause] paused at step {step}; /resume continues from the stored checkpoint")
        return
    tc.update_hero_text(f"Finished: {step} steps, best val F1@2px {best:.3f}")
    print(f"[log] training finished at step {step}")
    tc.test(f"Fu8Curves finished at step {step}; best validation F1@2px {best:.3f}")


def main():
    cfg = fu.parse_args(extra=extra_args)
    try:
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except (AttributeError, ValueError):
        pass
    if fu.tc is None:
        fu.tc = co1.StandaloneTC(norm_path(cfg.out_dir))
        print("[warn] training_controller is not importable (normal under WSL2): running standalone (metrics.jsonl, ckpt_last.pt, kill -USR1 to pause)")
    cfg.data_root, cfg.out_dir = norm_path(cfg.data_root), norm_path(cfg.out_dir)
    if cfg.resolution % 8:
        fail("--resolution must be divisible by 8")
    if cfg.mode == "validate":
        fu.run_validate(cfg)
    else:
        run_train(cfg)


if __name__ == "__main__":
    main()
