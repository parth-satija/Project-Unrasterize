"""
train_fu7functest.py
====================
Fu7Functest (README 6c.7): the curve-only pilot of Co6Funcnet. K source curve sets + the target camera -> the target curve set.
No rgb, no normals. It reuses the Co1Impostor machinery (train_neural_impostor.py) and its training optimizations.

Data: curves.npz + curves_report.json per asset, written by blender_render_asset.py --curves (the curator does this by default).
Assets whose alignment gate failed, or that have no curves, are EXCLUDED (never corrected). The held-out assets are the same
ones Co1Impostor holds out (same seed, same permutation of the calibration-ok assets), so the numbers are comparable.

Pipeline per sample (same leave-one-out source selection as Co1: the K=3 views of the spherical Delaunay triangle)
  1. every source view contributes a fixed-size point set sampled along its visible curves (contours + visible static curves);
     variant B also adds the static per-asset 3D skeleton (creases + material boundaries) as one more "source"
  2. non-learned warp: the 3D points are projected through the TARGET camera; the source depth maps are forward-splatted
     into the target (Co1's Geom.splat + close_holes) so each point gets a visibility test against the warped target depth
  3. learned: a small point MLP + coarse-grid conv context predicts per point a keep-or-drop gate and a 2D offset.
     Heads are zero-initialised and the gate logit starts from the non-learned prior, so step 0 IS baseline 3
     (union of the sources' curves that pass the visibility test); the net can only improve on it.
  Loss: per edge type, Chamfer-style distance in pixels of a 1024 px render against the exact target curves (precision of kept
  points, recall of target points with a soft penalty for dropped points) + BCE on the gate.

Baseline ladder reported at every validation (README 6c.7): b2 = nearest source only, no learning; b3 = all sources + visibility
test, no learning; learn = the model. Baseline 1 (Model 1's own contour) needs a Co1 forward pass and is NOT included here:
feed its contour points to `edge_stats` to add it.

Co1 optimizations reused: calibration cache + AssetPlan view selection, GPU-resident data (curves are KB per view, so the whole set
sits in VRAM, no decode), nvCOMP-decoded source depth from the same .gzc cache (--data_mode gpuzstd, depth planes only), bf16
autocast, --compile, fused AdamW, torch._foreach EMA, blocking-event finite check, optional CUDA graph step (--cuda_graph),
--step_sleep_ms thermal throttle, controller glue (log / dashboard / pause / resume) with a standalone fallback.

Usage (from D:\\project; WSL paths are accepted like in Co1)
  python train_fu7functest.py --mode validate                      # which assets have curves, which passed the gate
  python train_fu7functest.py --data_root assets2 --data_mode gpuzstd --cache_dir gpu_cache --compile --variant A
  python train_fu7functest.py ... --variant B                      # + static 3D skeleton
Checkpoint naming convention: fu7functest_s<steps>k_a<assets>_r<revision>.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import training_controller as tc
except ImportError:
    tc = None

import curve_export as CE
import train_neural_impostor as co1
from train_neural_impostor import NAN, fail, fmt_eta, norm_path

BIG = 1e4
LOG_COLUMNS = ["train_step", "loss", "gate", "prec", "rec", "grad", "lr", "img_per_s", "vram_gb",
               "val_f1_1_learn", "val_f1_2_learn", "val_med_learn", "val_p90_learn", "val_f1_2_b2", "val_f1_2_b3",
               "val_f1_1_b3", "val_p90_b3", "val_f1_2_contour", "val_f1_2_crease", "val_f1_2_material", "val_f1_2_corner"]
DASH_WIDGETS = [("loss", "curve"), ("val_f1_2_learn", "curve"), ("val_p90_learn", "curve"), ("val_f1_2_b3", "graph"),
                ("lr", "box"), ("img_per_s", "box"), ("vram_gb", "box")]


# =============================================================================
# Args
# =============================================================================
def parse_args(argv=None, extra=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", default="train", choices=["train", "validate"])
    p.add_argument("--data_root", default=r"D:\project\assets2")
    p.add_argument("--out_dir", default=r"D:\project\runs\fu7functest")
    p.add_argument("--calib_dir", default=None, help="calibration cache to share with a Co1 run (its <out_dir>/calib_cache)")
    p.add_argument("--resolution", type=int, default=256, help="source depth resolution (as Co1)")
    p.add_argument("--fov_deg", type=float, default=None)
    p.add_argument("--k_max", type=int, default=3, choices=[3])
    p.add_argument("--vis_tol", type=float, default=0.04, help="visibility tolerance in R units (contours get 2x, grazing)")
    p.add_argument("--variant", default="A", choices=["A", "B"], help="A: per-view curves only; B: + static 3D skeleton")
    p.add_argument("--pts", type=int, default=1024, help="points sampled per view (targets use all, sources every --src_stride-th)")
    p.add_argument("--src_stride", type=int, default=2)
    p.add_argument("--skel_pts", type=int, default=1024)
    p.add_argument("--skel_stride", type=int, default=2)
    p.add_argument("--curve_cache", default=None, help="resampled point cache (default <out_dir>/curve_cache)")
    p.add_argument("--curve_file", default="auto", help="auto = curves2.npz (rebuild_targets.py: closed silhouette loops + pruned interior curves) "
                   "when present, else curves.npz; or name a file explicitly")
    p.add_argument("--base_ch", type=int, default=64)
    p.add_argument("--grid", type=int, default=32, help="coarse context grid over the target frame")
    p.add_argument("--max_off", type=float, default=0.05, help="max offset, normalised frame units (1 = half frame)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--cpu_threads", type=int, default=2)
    p.add_argument("--step_sleep_ms", type=float, default=0.0)
    p.add_argument("--max_sleep_frac", type=float, default=0.30)
    p.add_argument("--cuda_graph", action="store_true", help="needs --accum 1, no --compile; falls back if capture fails")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_mode", default="gpuzstd", choices=["gpuzstd", "png", "none"],
                   help="source depth for the visibility test: gpuzstd = depth planes of the Co1 .gzc cache decoded with nvCOMP; "
                        "png = depth_npy files resident in VRAM; none = no depth (visibility = source flags only)")
    p.add_argument("--cache_dir", default=None, help="folder with the .gzc files (--data_mode gpuzstd)")
    p.add_argument("--gpu_budget_gb", type=float, default=3.0)
    # loss
    p.add_argument("--w_gate", type=float, default=0.5)
    p.add_argument("--w_prec", type=float, default=1.0)
    p.add_argument("--w_rec", type=float, default=1.0)
    p.add_argument("--tau_gate", type=float, default=3.0, help="px (1024 px render): a point is a positive if a same-type target curve is this close")
    p.add_argument("--drop_pen", type=float, default=4.0, help="px penalty in the recall term for relying on a dropped point")
    p.add_argument("--huber_px", type=float, default=2.0)
    p.add_argument("--cap_px", type=float, default=32.0)
    # validation / bookkeeping
    p.add_argument("--val_assets", type=int, default=3)
    p.add_argument("--val_stride", type=int, default=5)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=40)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume_from", default=None)
    p.add_argument("--no_filter", action="store_true", help="also train on assets that failed the calibration check")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--rebuild_curve_cache", action="store_true")
    p.add_argument("--pose_resid_max", type=float, default=0.05)
    p.add_argument("--reproj_err_max", type=float, default=0.05)
    p.add_argument("--min_views", type=int, default=20)
    if extra is not None:                  # train_fu7curves.py adds its own flags to the same parser
        extra(p)
    return p.parse_args(argv)


# =============================================================================
# Curves -> fixed-size point sets (CPU, cached per asset)
# =============================================================================
def _bez_eval(c, t):
    s = 1 - t
    w = np.stack([s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3], 1)
    pos = np.einsum("nk,nkc->nc", w, c)
    d1 = 3 * (s[:, None] ** 2 * (c[:, 1] - c[:, 0]) + 2 * (s * t)[:, None] * (c[:, 2] - c[:, 1]) + (t * t)[:, None] * (c[:, 3] - c[:, 2]))
    return pos, d1 / np.maximum(np.linalg.norm(d1, axis=1, keepdims=True), 1e-9)


def resample(ctrl, typ, cid, vis, P):
    """Bezier segments -> P points spread by arc length. Returns dict of arrays of length P (valid = 0 for padding)."""
    out = dict(pos=np.zeros((P, 3), np.float32), tan=np.zeros((P, 3), np.float16), typ=np.zeros(P, np.uint8),
               vis=np.zeros(P, np.uint8), cid=np.full(P, -1, np.int32), corner=np.zeros(P, np.uint8), valid=np.zeros(P, np.uint8))
    S = len(ctrl)
    if S == 0:
        return out
    ctrl = np.asarray(ctrl, np.float64)
    ln = np.maximum(np.linalg.norm(np.diff(CE.eval_segments(ctrl, 8), axis=1), axis=2).sum(1), 1e-9)
    want = P * ln / ln.sum()
    alloc = np.floor(want).astype(np.int64)
    rem = P - int(alloc.sum())
    if rem > 0:
        alloc[np.argsort(-(want - alloc))[:rem]] += 1
    seg = np.repeat(np.arange(S), alloc)
    k = np.arange(P) - np.repeat(np.concatenate([[0], np.cumsum(alloc)[:-1]]), alloc)
    t = (k + 0.5) / np.repeat(alloc, alloc)
    pos, tan = _bez_eval(ctrl[seg], t)
    # corners: junction of two segments of the same curve whose tangents differ by > 40 deg
    te = ctrl[:, 3] - ctrl[:, 2]
    ts = ctrl[:, 1] - ctrl[:, 0]
    te /= np.maximum(np.linalg.norm(te, axis=1, keepdims=True), 1e-9)
    ts /= np.maximum(np.linalg.norm(ts, axis=1, keepdims=True), 1e-9)
    cor = (cid[1:] == cid[:-1]) & ((te[:-1] * ts[1:]).sum(1) < math.cos(math.radians(40)))
    start_c, end_c = np.zeros(S, bool), np.zeros(S, bool)
    start_c[1:], end_c[:-1] = cor, cor
    out.update(pos=pos.astype(np.float32), tan=tan.astype(np.float16), typ=np.asarray(typ, np.uint8)[seg],
               vis=np.asarray(vis, np.uint8)[seg], cid=np.asarray(cid, np.int32)[seg],
               corner=(((t < 0.1) & start_c[seg]) | ((t > 0.9) & end_c[seg])).astype(np.uint8), valid=np.ones(P, np.uint8))
    return out


def curves_ok(asset):
    try:
        return bool(json.loads((asset.dir / "curves_report.json").read_text(encoding="utf-8")).get("ok")) and (asset.dir / "curves.npz").exists()
    except Exception:
        return False


def curves_status(asset):
    """'OK', or why the asset is excluded: no curves / export error / the failed gate flags."""
    f = asset.dir / "curves_report.json"
    if not (asset.dir / "curves.npz").exists() and not f.exists():
        return "none (not rendered with --curves)"
    try:
        r = json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return "no readable curves_report.json"
    if r.get("ok") and (asset.dir / "curves.npz").exists():
        return "OK"
    return "export error" if r.get("error") else "gate failed: " + "; ".join(r.get("flags", []))


def asset_points(asset, plan, cfg):
    """Per kept view: dict of [n,P,...] arrays; plus the static skeleton [Ps,...]. Cached next to the run."""
    cdir = Path(norm_path(cfg.curve_cache or Path(cfg.out_dir) / "curve_cache"))
    cdir.mkdir(parents=True, exist_ok=True)
    src = asset.dir / ("curves.npz" if cfg.curve_file == "auto" and not (asset.dir / "curves2.npz").exists() else
                       "curves2.npz" if cfg.curve_file == "auto" else cfg.curve_file)
    st = src.stat()
    tag = f"{src.name}_{st.st_size}_{st.st_mtime_ns}_{cfg.pts}_{cfg.skel_pts}_{len(plan.kept)}"
    cf = cdir / f"{asset.name}.fu7pts.npz"
    if cf.exists() and not cfg.rebuild_curve_cache:
        z = np.load(cf, allow_pickle=False)
        if str(z["tag"]) == tag:
            return {k: z[k] for k in z.files if k != "tag"}
    d = CE.read_curves(src)
    row = {int(v): i for i, v in enumerate(d["view_ids"])}
    miss = [int(asset.ids[i]) for i in plan.kept if int(asset.ids[i]) not in row]
    if miss:
        raise RuntimeError(f"{asset.name}: curves.npz has no data for views {miss[:5]}...")
    off = d["ct_off"]
    views = []
    for i in plan.kept:
        r = row[int(asset.ids[i])]
        a, b = int(off[r]), int(off[r + 1])
        vis_st = d["st_vis"][r]
        m = vis_st >= 128
        ctrl = np.concatenate([d["ct_ctrl"][a:b], d["st_ctrl"][m]])
        typ = np.concatenate([d["ct_type"][a:b] if "ct_type" in d else np.zeros(b - a, np.uint8), d["st_type"][m]])
        cid = np.concatenate([-1 - d["ct_curve"][a:b].astype(np.int64), d["st_curve"][m].astype(np.int64)])
        vis = np.concatenate([d["ct_vis"][a:b], vis_st[m]])
        views.append(resample(ctrl, typ, cid, vis, cfg.pts))
    out = {k: np.stack([v[k] for v in views]) for k in views[0]}
    sk = resample(d["st_ctrl"], d["st_type"], d["st_curve"], np.full(len(d["st_ctrl"]), 255, np.uint8), cfg.skel_pts)
    out.update({"sk_" + k: v for k, v in sk.items()})
    np.savez(cf, tag=np.array(tag), **out)
    return out


# =============================================================================
# Source depth for the visibility test
# =============================================================================
class PngDepth:
    """depth_npy of every kept view, in R units, resident in VRAM as fp16 (--data_mode png)."""

    def __init__(self, plans, cfg, device):
        H = cfg.resolution
        arrs = [(co1.load_depth_mask(p.asset.dir, int(p.asset.ids[i]), H)[0] / p.asset.R).astype(np.float16) for p in plans for i in p.kept]
        self.t = torch.from_numpy(np.stack(arrs)).to(device)

    def get(self, idx):
        return self.t[idx]


class ZstdDepth:
    """Only the depth planes (9, 10) of the Co1 .gzc cache are uploaded and decoded per step with nvCOMP (same frames, same
    codec setup and bit-exactness self-test as gpu_zstd_data.GpuZstdStore)."""

    def __init__(self, plans, cfg, device, cache_dir):
        import gpu_zstd_data as gz
        import gzc_format as GF
        self.gz, self.H, self.device = gz, cfg.resolution, device
        nv = sum(p.n for p in plans)
        self.off, self.size = np.zeros((nv, 2), np.int64), np.zeros((nv, 2), np.int64)
        chunks, pos, v0, problems = [], 0, 0, []
        for p in plans:
            path = Path(cache_dir) / f"{p.asset.name}.gzc"
            try:
                h, ds = GF.read_header(path)
            except Exception as e:
                problems.append(f"{p.asset.name}: cannot read {path} ({e})")
                continue
            bad = GF.header_problem(h, self.H, p.asset.R, p.asset.ids[p.kept]) or (None if h["n"] == p.n else "view count differs")
            if bad:
                problems.append(f"{p.asset.name}: {bad}")
                continue
            data = np.fromfile(path, dtype=np.uint8, count=h["data_len"], offset=ds)
            for v in range(p.n):
                for j, pl in enumerate((9, 10)):
                    o, s = h["offsets"][v][pl], h["sizes"][v][pl]
                    self.off[v0 + v, j], self.size[v0 + v, j] = pos, s
                    chunks.append(data[o:o + s])
                    pad = (-s) % GF.ALIGN
                    chunks.append(np.zeros(pad, np.uint8))
                    pos += s + pad
            v0 += p.n
        if problems:
            raise RuntimeError("GPU cache is missing or stale, run convert_gpu_cache.py:\n  " + "\n  ".join(problems[:12]))
        if pos > cfg.gpu_budget_gb * 2 ** 30:
            raise RuntimeError(f"depth frames are {pos / 2 ** 30:.2f} GiB, above --gpu_budget_gb")
        self.buf = torch.from_numpy(np.concatenate(chunks)).to(device)
        self.nv = gz._import_nvcomp()
        self.codec, self.bound = gz._make_codec(self.nv, torch.cuda.current_stream().cuda_stream)
        ref = self.get(torch.zeros(1, dtype=torch.long, device=device))          # smoke test: decodes and has the right shape
        if tuple(ref.shape) != (1, self.H, self.H):
            raise RuntimeError(f"nvCOMP depth decode returned {tuple(ref.shape)}")
        print(f"[data] depth planes of {len(plans)} assets: {pos / 2 ** 20:.0f} MiB compressed in VRAM (nvCOMP {getattr(self.nv, '__version__', '?')})")

    def get(self, idx):
        gz, H = self.gz, self.H
        i = idx.detach().cpu().numpy()
        offs, sizes = self.off[i].reshape(-1), self.size[i].reshape(-1)
        out = self.codec.decode(gz._make_batch(self.nv, self.buf, offs, sizes))
        if not self.bound:
            torch.cuda.synchronize()
        x = torch.stack([gz._to_torch(e, self.device).reshape(-1) for e in gz._elems(out)]).view(len(i), 2, H, H)
        return torch.stack([x[:, 0], x[:, 1]], -1).contiguous().view(torch.float16)[..., 0].contiguous()


# =============================================================================
# GPU-resident curve store (the analogue of GpuZstdStore: curves are KB per view, nothing to decode)
# =============================================================================
class CurveStore:
    def __init__(self, plans, cfg, device, depth, stride=1):
        self.device, self.cfg, self.depth, self.variant_b = device, cfg, depth, cfg.variant == "B"
        pts = [asset_points(p.asset, p, cfg) for p in plans]
        cat = lambda k, dt: torch.from_numpy(np.concatenate([q[k] for q in pts])).to(device=device, dtype=dt)
        self.pos, self.tan = cat("pos", torch.float32), cat("tan", torch.float16)
        self.typ, self.vis, self.cid = cat("typ", torch.uint8), cat("vis", torch.uint8), cat("cid", torch.int32)
        self.corner, self.pvalid = cat("corner", torch.uint8), cat("valid", torch.uint8)
        stk = lambda k, dt: torch.from_numpy(np.stack([q["sk_" + k] for q in pts])).to(device=device, dtype=dt)
        self.sk_pos, self.sk_tan, self.sk_typ, self.sk_valid = stk("pos", torch.float32), stk("tan", torch.float16), stk("typ", torch.uint8), stk("valid", torch.uint8)
        tgt, src, bary, valid, hh, aov, v0 = [], [], [], [], [], [], 0
        for a, p in enumerate(plans):
            ts = np.arange(0, p.n, stride)
            tgt.append(v0 + ts); src.append(v0 + p.src[ts]); bary.append(p.bary[ts]); valid.append(p.valid[ts])
            hh.append(np.full(len(ts), p.half_ext)); aov.append(np.full(p.n, a))
            v0 += p.n
        to = lambda x, dt: torch.from_numpy(np.concatenate(x)).to(device=device, dtype=dt)
        self.cpos, self.crot = to([p.pos for p in plans], torch.float32), to([p.rot for p in plans], torch.float32)
        self.tgt, self.src = to(tgt, torch.long), to(src, torch.long)
        self.bary, self.valid, self.h = to(bary, torch.float32), to(valid, torch.bool), to(hh, torch.float32)
        self.asset_of = to(aov, torch.long)
        self.n_samples = len(self.tgt)
        self._perm, self._ptr = torch.randperm(self.n_samples, device=device), 0
        self.nbytes = sum(t.numel() * t.element_size() for t in (self.pos, self.tan, self.typ, self.vis, self.cid, self.corner, self.pvalid))

    def sample_ids(self, B):
        if B > self.n_samples:
            return torch.randint(0, self.n_samples, (B,), device=self.device)
        if self._ptr + B > self.n_samples:
            self._perm, self._ptr = torch.randperm(self.n_samples, device=self.device), 0
        ids = self._perm[self._ptr:self._ptr + B]
        self._ptr += B
        return ids

    def gather(self, ids, K):
        B = len(ids)
        t, s = self.tgt[ids], self.src[ids][:, :K]
        d = dict(src_cpos=self.cpos[s], src_crot=self.crot[s], src_bary=self.bary[ids][:, :K], src_valid=self.valid[ids][:, :K],
                 tgt_cpos=self.cpos[t], tgt_crot=self.crot[t], tgt_h=self.h[ids],
                 sp_pos=self.pos[s], sp_tan=self.tan[s], sp_typ=self.typ[s], sp_vis=self.vis[s], sp_valid=self.pvalid[s],
                 sp_corner=self.corner[s], gt_pos=self.pos[t], gt_typ=self.typ[t], gt_valid=self.pvalid[t], gt_corner=self.corner[t])
        if self.variant_b:
            a = self.asset_of[t]
            d.update(sk_pos=self.sk_pos[a], sk_tan=self.sk_tan[a], sk_typ=self.sk_typ[a], sk_valid=self.sk_valid[a])
        if self.depth is not None:
            H = self.cfg.resolution
            d["src_depth"] = self.depth.get(s.reshape(-1)).view(B, K, H, H)
        return d

    def batch(self, B, K):
        return self.gather(self.sample_ids(B), K)

    def eval_batches(self, B, K=3):
        for i in range(0, self.n_samples, B):
            yield self.gather(torch.arange(i, min(i + B, self.n_samples), device=self.device), K)


# =============================================================================
# Non-learned warp: project curve points into the target camera + visibility against the warped target depth
# =============================================================================
def _proj(cpos, crot, p):
    return torch.bmm(p - cpos[:, None, :], crot)               # camera coords, camera looks down -z


@torch.no_grad()
def build_inputs(b, cfg, geom, h_full):
    K, S = 3, cfg.src_stride
    B = b["tgt_h"].shape[0]
    dev = b["tgt_h"].device
    tp, tR, h = b["tgt_cpos"], b["tgt_crot"], b["tgt_h"].view(B, 1)
    sp = b["sp_pos"][:, :, ::S]
    Ps = sp.shape[2]
    sl = lambda k: b[k][:, :, ::S]
    typ, vis = sl("sp_typ").long(), sl("sp_vis").float() / 255.0
    pv = (sl("sp_valid") > 0) & b["src_valid"][:, :, None]
    xs = []
    for k in range(K):                                         # where the point sits in its own source image
        cs = _proj(b["src_cpos"][:, k], b["src_crot"][:, k], sp[:, k])
        xs.append(torch.stack([cs[..., 0], cs[..., 1]], -1) / ((-cs[..., 2]).clamp_min(1e-3).unsqueeze(-1) * h_full))
    ang = torch.acos((F.normalize(b["src_cpos"], dim=-1) * F.normalize(tp, dim=-1)[:, None]).sum(-1).clamp(-1, 1)) / 0.5
    rep = lambda x: x[:, :, None].expand(-1, -1, Ps).reshape(B, K * Ps)
    pos, tan = sp.reshape(B, K * Ps, 3), sl("sp_tan").float().reshape(B, K * Ps, 3)
    cat = [typ.reshape(B, -1), vis.reshape(B, -1), pv.reshape(B, -1), sl("sp_corner").float().reshape(B, -1),
           rep(torch.arange(K, device=dev)[None].expand(B, -1)), rep(ang), rep(b["src_bary"][:, :K]), torch.zeros(B, K * Ps, device=dev)]
    src_xy = torch.cat(xs, 1)
    if cfg.variant == "B":
        Q = cfg.skel_stride
        n = b["sk_pos"][:, ::Q].shape[1]
        pos = torch.cat([pos, b["sk_pos"][:, ::Q]], 1)
        tan = torch.cat([tan, b["sk_tan"][:, ::Q].float()], 1)
        z = torch.zeros(B, n, device=dev)
        extra = [b["sk_typ"][:, ::Q].long(), z + 1.0, b["sk_valid"][:, ::Q] > 0, z, z + K, z, z, z + 1.0]
        cat = [torch.cat([c, e.to(c.dtype)], 1) for c, e in zip(cat, extra)]
        src_xy = torch.cat([src_xy, torch.zeros(B, n, 2, device=dev)], 1)
    typ, vis, pv, cor, slot, angf, bary, skel = cat
    c = _proj(tp, tR, pos)
    d = (-c[..., 2]).clamp_min(1e-3)
    xy = torch.stack([c[..., 0], c[..., 1]], -1) / (d.unsqueeze(-1) * h.unsqueeze(-1))
    tc_ = torch.bmm(tan, tR)
    d2 = torch.stack([tc_[..., 0] / d + c[..., 0] * tc_[..., 2] / d ** 2, tc_[..., 1] / d + c[..., 1] * tc_[..., 2] / d ** 2], -1)
    d2 = F.normalize(d2 / h.unsqueeze(-1), dim=-1, eps=1e-9)
    inb = (xy.abs() < 1.0).all(-1) & (c[..., 2] < -1e-3)
    pvalid = pv & inb
    src_ok = vis > 0.5
    if "src_depth" in b:                                       # warped target depth, exactly Co1's splat + hole closing
        sd = b["src_depth"][:, :K].float()
        N, H = B * K, sd.shape[-1]
        ok = (sd > 0) & b["src_valid"][:, :, None, None]
        D = geom.splat(sd.reshape(N, H, H), ok.reshape(N, H, H), b["src_crot"].reshape(N, 3, 3), b["src_cpos"].reshape(N, 3),
                       tR.repeat_interleave(K, 0), tp.repeat_interleave(K, 0))
        D = co1.close_holes(D.unsqueeze(1)).view(B, K, H, H).amin(1)
        Dm = -F.max_pool2d(-D.unsqueeze(1), 3, 1, 1).view(B, -1)
        u = geom.cx + geom.f * c[..., 0] / d
        v = geom.cy - geom.f * c[..., 1] / d
        inim = (u >= 0) & (u < H) & (v >= 0) & (v < H)
        Dp = Dm.gather(1, (v.floor().clamp(0, H - 1).long() * H + u.floor().clamp(0, H - 1).long()))
        have = inim & torch.isfinite(Dp)
        dz = torch.where(have, d - Dp, torch.zeros_like(d))
        tol = cfg.vis_tol * (1.0 + ((typ == 0) | (typ == 3)).float())
        vis_t = (have & (dz <= tol)).float()
        dz_c = (dz / cfg.vis_tol).clamp(-2, 2)
        havef = have.float()
    else:
        vis_t, dz_c, havef = torch.ones_like(d), torch.zeros_like(d), torch.zeros_like(d)
    oh = F.one_hot(slot.long().clamp(0, K), K + 1).float()
    x = torch.cat([xy, ((d - 2.5)).unsqueeze(-1), d2, F.one_hot(typ.clamp(0, 3), 4).float(), src_ok.float().unsqueeze(-1),
                   dz_c.unsqueeze(-1), havef.unsqueeze(-1), vis_t.unsqueeze(-1), inb.float().unsqueeze(-1), angf.unsqueeze(-1),
                   bary.unsqueeze(-1), skel.unsqueeze(-1), src_xy.clamp(-3, 3), cor.unsqueeze(-1), oh], -1)
    x = x * pvalid.unsqueeze(-1)
    keep0 = (src_ok & (vis_t > 0.5) & pvalid).float()
    gc = _proj(tp, tR, b["gt_pos"])
    gxy = torch.stack([gc[..., 0], gc[..., 1]], -1) / ((-gc[..., 2]).clamp_min(1e-3).unsqueeze(-1) * h.unsqueeze(-1))
    near = b["src_bary"][:, :K].argmax(1)
    return dict(x=x, xy=xy, pvalid=pvalid, typ=typ.long(), keep0=keep0, slot=slot.long(), near=near, sc=(512.0 * h / h_full).view(B, 1, 1),
                gt_xy=gxy, gt_typ=b["gt_typ"].long(), gt_valid=b["gt_valid"] > 0, gt_corner=b["gt_corner"] > 0, src_ok=src_ok)


# =============================================================================
# Model: point MLP + coarse-grid conv context -> gate residual and 2D offset
# =============================================================================
class Fu7Net(nn.Module):
    def __init__(self, f_in, c=64, grid=32, max_off=0.05):
        super().__init__()
        self.c, self.g, self.max_off = c, grid, max_off
        self.mlp = nn.Sequential(nn.Linear(f_in, c), nn.SiLU(), nn.Linear(c, c), nn.SiLU())
        blk = lambda: [nn.Conv2d(c, c, 3, 1, 1), nn.GroupNorm(8, c), nn.SiLU()]
        self.conv = nn.Sequential(*blk(), *blk(), *blk())
        self.head = nn.Sequential(nn.Linear(3 * c, c), nn.SiLU(), nn.Linear(c, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x, xy, valid):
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
        h = self.head(torch.cat([f.float(), samp, gmax], -1)).float()
        return h[..., 0], torch.tanh(h[..., 1:3]) * self.max_off


def predict(model, w, amp, dev_type):
    with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
        dl, off = model(w["x"], w["xy"], w["pvalid"])
    logit = 4.0 * (w["keep0"] - 0.5) + dl                                  # step 0 = non-learned baseline 3
    logit = torch.where(w["pvalid"], logit, torch.full_like(logit, -20.0))
    return logit, (w["xy"] + off) * w["sc"]


# =============================================================================
# Loss and metrics (pixels of a 1024 px render of the full frame)
# =============================================================================
def _dists(pred_px, typ, pvalid, gt_px, gt_typ, gt_valid):
    D = torch.cdist(pred_px.float(), gt_px.float())
    ok = (typ.unsqueeze(2) == gt_typ.unsqueeze(1)) & pvalid.unsqueeze(2) & gt_valid.unsqueeze(1)
    return D, ok


def huber(x, beta):
    return torch.where(x < beta, 0.5 * x * x / beta, x - 0.5 * beta)


def compute_loss(logit, pred_px, w, cfg):
    D, ok = _dists(pred_px, w["typ"], w["pvalid"], w["gt_xy"] * w["sc"], w["gt_typ"], w["gt_valid"])
    Dm = torch.where(ok, D, torch.full_like(D, BIG))
    dp = Dm.min(2).values.clamp(max=cfg.cap_px)                           # each point -> nearest same-type target curve
    g = torch.sigmoid(logit)
    pv = w["pvalid"].float()
    y = (dp.detach() < cfg.tau_gate).float()
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * pv).sum() / pv.sum().clamp_min(1.0)
    gd = g.detach() * pv
    prec = (gd * huber(dp, cfg.huber_px)).sum() / gd.sum().clamp_min(1.0)
    pen = cfg.drop_pen * (1.0 - g) + (1.0 - pv) * BIG                      # a target point may lean on a dropped point at a price
    r = (huber(Dm.clamp(max=cfg.cap_px), cfg.huber_px) + pen.unsqueeze(2)).min(1).values
    has = (ok.any(1)).float()
    rec = (r.clamp(max=cfg.cap_px) * has).sum() / has.sum().clamp_min(1.0)
    total = cfg.w_gate * bce + cfg.w_prec * prec + cfg.w_rec * rec
    return dict(total=total, gate=bce, prec=prec, rec=rec)


@torch.no_grad()
def edge_stats(acc, key, keep, pred_px, w):
    """Accumulate per-type precision / recall distances (px, capped at 64) of a kept point set against the target curves."""
    D, ok = _dists(pred_px, w["typ"], w["pvalid"] & keep, w["gt_xy"] * w["sc"], w["gt_typ"], w["gt_valid"])
    dp = torch.where(ok, D, torch.full_like(D, BIG)).min(2).values.clamp(max=64)
    ok_r = (w["typ"].unsqueeze(2) == w["gt_typ"].unsqueeze(1)) & (w["pvalid"] & keep).unsqueeze(2) & w["gt_valid"].unsqueeze(1)
    dr = torch.where(ok_r, D, torch.full_like(D, BIG)).min(1).values.clamp(max=64)
    s = acc.setdefault(key, {"prec": {t: [] for t in range(4)}, "rec": {t: [] for t in range(4)}, "cor": []})
    kt = w["pvalid"] & keep
    for t in range(4):
        s["prec"][t].append(dp[kt & (w["typ"] == t)].cpu())
        s["rec"][t].append(dr[w["gt_valid"] & (w["gt_typ"] == t)].cpu())
    s["cor"].append(dr[w["gt_valid"] & w["gt_corner"]].cpu())


def summarize(s):
    cat = lambda l: torch.cat(l) if l else torch.zeros(0)
    f1 = lambda p, r, px: (lambda P, R: float(2 * P * R / max(P + R, 1e-9)))(float((p <= px).float().mean()) if len(p) else 0.0,
                                                                          float((r <= px).float().mean()) if len(r) else 0.0)
    P, R = cat([x for t in range(4) for x in s["prec"][t]]), cat([x for t in range(4) for x in s["rec"][t]])
    out = dict(f1_1=f1(P, R, 1.0), f1_2=f1(P, R, 2.0), med=float(R.median()) if len(R) else NAN,
               p90=float(R.quantile(0.9)) if len(R) else NAN, f1_2_corner=f1(cat(s["prec"][0] + s["prec"][1] + s["prec"][2] + s["prec"][3]), cat(s["cor"]), 2.0))
    for t, n in enumerate(("contour", "crease", "material", "interior")):
        out["f1_2_" + n] = f1(cat(s["prec"][t]), cat(s["rec"][t]), 2.0)
        out["p90_" + n] = float(cat(s["rec"][t]).quantile(0.9)) if len(cat(s["rec"][t])) else NAN
        out["f1_1_" + n] = f1(cat(s["prec"][t]), cat(s["rec"][t]), 1.0)
    return out


@torch.no_grad()
def evaluate(model, store, cfg, geom, h_full, dev, amp, max_batches):
    model.eval()
    acc = {}
    for i, b in enumerate(store.eval_batches(cfg.batch_size, 3)):
        if i >= max_batches:
            break
        w = build_inputs(b, cfg, geom, h_full)
        logit, pred = predict(model, w, amp, dev.type)
        base = w["xy"] * w["sc"]
        edge_stats(acc, "b3", w["keep0"] > 0.5, base, w)
        edge_stats(acc, "b2", (w["slot"] == w["near"][:, None]) & w["src_ok"], base, w)
        edge_stats(acc, "learn", torch.sigmoid(logit) > 0.5, pred, w)
    model.train()
    return {k: summarize(v) for k, v in acc.items()}


# =============================================================================
# Optional CUDA-graph step (same two-graph scheme as cuda_graph_step.GraphedStep, for this pipeline)
# =============================================================================
class GraphedFu7:
    def __init__(self, model, ema, opt, cfg, dev, fwd_bwd, example):
        from cuda_graph_step import _restore_opt, _snapshot_opt
        params = [p for p in model.parameters() if p.requires_grad]
        self.static_b = {k: v.clone() for k, v in example.items()}
        self.flag_host = torch.zeros(1, dtype=torch.bool).pin_memory()
        self.ev = torch.cuda.Event(blocking=True)
        snap, osnap = [p.detach().clone() for p in params], _snapshot_opt(opt, params)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(side):
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    L = fwd_bwd(self.static_b)
                    torch.nn.utils.clip_grad_norm_(params, cfg.clip)
                    opt.step()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            keys = list(L)
        finally:
            with torch.no_grad():
                for p, s in zip(params, snap):
                    p.copy_(s)
            _restore_opt(opt, params, osnap)
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        self.run_buf = {k: torch.zeros((), device=dev) for k in keys}
        self.g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g1):
            L = fwd_bwd(self.static_b)
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            self.finite = torch.isfinite(gn)
            for k in keys:
                self.run_buf[k].add_(L[k].detach() / cfg.log_every)
        self.g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g2):
            opt.step()
            ema.update(model)
        torch.cuda.synchronize()

    def step(self, batch):
        for k, v in self.static_b.items():
            v.copy_(batch[k], non_blocking=True)
        self.g1.replay()
        self.flag_host.copy_(self.finite.reshape(1), non_blocking=True)
        self.ev.record()
        self.ev.synchronize()
        ok = bool(self.flag_host[0])
        if ok:
            self.g2.replay()
        return ok

    def read_run(self):
        out = {k: float(v) for k, v in self.run_buf.items()}
        for v in self.run_buf.values():
            v.zero_()
        return out


# =============================================================================
# Assets / modes
# =============================================================================
def build_assets(cfg):
    root = Path(cfg.data_root)
    dirs = sorted([p for p in root.iterdir() if p.is_dir() and any(p.glob("view_*_pose.json"))], key=lambda p: (len(p.name), p.name))
    cache = Path(norm_path(cfg.calib_dir)) if cfg.calib_dir else Path(cfg.out_dir) / "calib_cache"
    out = []
    for p in dirs:
        a = co1.Asset(p, cfg, cache)
        print(f"[asset] {a.name:10s} views={len(a.ids):3d} R={a.R:.3f} calib={'OK' if a.ok else 'FLAGGED'} curves={curves_status(a)}")
        out.append(a)
    return out


def run_validate(cfg):
    assets = build_assets(cfg)
    n = sum(curves_ok(a) for a in assets)
    print(f"\n[validate] {n}/{len(assets)} assets have curves that passed the alignment gate (the rest are excluded from Fu7Functest)")


def run_train(cfg):
    dev = co1.setup_device(cfg)
    amp = dev.type == "cuda" and not cfg.no_amp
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
    tc.test(f"Fu7Functest training (variant {cfg.variant}): {cfg.steps} steps, batch {cfg.batch_size}x{cfg.accum}, lr {cfg.lr}")

    assets = build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    if len(usable) < 2:
        fail("Need at least 2 calibrated assets.")
    order = np.random.default_rng(cfg.seed).permutation(len(usable))          # the SAME split as Co1Impostor
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    val_a, tr_a = [usable[i] for i in order[:nval]], [usable[i] for i in order[nval:]]
    n0 = len(tr_a) + len(val_a)
    val_a, tr_a = [a for a in val_a if curves_ok(a)], [a for a in tr_a if curves_ok(a)]
    print(f"[data] curves gate: dropped {n0 - len(val_a) - len(tr_a)} of {n0} assets; train={len(tr_a)}  val={[a.name for a in val_a]}")
    if not tr_a or not val_a:
        fail("No training or validation asset with curves. Render with blender_render_asset.py --curves (the curator does) and run --mode validate.")
    tr_plans, va_plans = [co1.AssetPlan(a, cfg) for a in tr_a], [co1.AssetPlan(a, cfg) for a in val_a]

    def depth_src(plans):
        if cfg.data_mode == "none":
            return None
        if cfg.data_mode == "png" or dev.type != "cuda":
            return PngDepth(plans, cfg, dev)
        if not cfg.cache_dir:
            fail("--data_mode gpuzstd needs --cache_dir (the folder written by convert_gpu_cache.py)")
        try:
            return ZstdDepth(plans, cfg, dev, norm_path(cfg.cache_dir))
        except RuntimeError as e:
            fail(str(e))

    t0 = time.time()
    store = CurveStore(tr_plans, cfg, dev, depth_src(tr_plans))
    vstore = CurveStore(va_plans, cfg, dev, PngDepth(va_plans, cfg, dev) if cfg.data_mode != "none" else None, stride=cfg.val_stride)
    print(f"[data] curve sets resident in {dev.type}: {store.n_samples} train samples ({store.nbytes / 2 ** 20:.0f} MiB), "
          f"{vstore.n_samples} val samples, ready in {time.time() - t0:.1f}s")
    geom = co1.Geom(cfg.resolution, co1.focal_px(cfg.resolution, math.radians(cfg.fov_deg) if cfg.fov_deg else co1.fov_default()), dev)
    h_full = (geom.H / 2.0) / geom.f

    f_in = 20 + 4
    model = Fu7Net(f_in, cfg.base_ch, cfg.grid, cfg.max_off).to(dev)
    ema = co1.EMA(model, cfg.ema)
    use_graph = cfg.cuda_graph
    if use_graph:
        why = "needs CUDA" if dev.type != "cuda" else "needs --accum 1" if cfg.accum != 1 else "cannot be combined with --compile" if cfg.compile else ""
        if why:
            print(f"[warn] --cuda_graph disabled: {why}")
            use_graph = False
    opt, graph_ok = co1.make_optimizer(model, cfg, dev, use_graph)
    use_graph = use_graph and graph_ok
    fwd = torch.compile(model) if cfg.compile else model
    print(f"[model] fu7functest variant {cfg.variant}: {co1.count_params(model):.3f} M params  amp={amp}")

    def fwd_bwd(b):
        w = build_inputs(b, cfg, geom, h_full)
        logit, pred = predict(fwd, w, amp, dev.type)
        L = compute_loss(logit, pred, w, cfg)
        (L["total"] / cfg.accum).backward()
        return L

    step, best = 0, -1e9
    if cfg.resume or cfg.resume_from:
        ck_path = cfg.resume_from or tc.latest_checkpoint()
        if ck_path:
            try:
                ck = torch.load(ck_path, map_location=dev, weights_only=False)
                if ck.get("args", {}).get("variant", cfg.variant) != cfg.variant:
                    raise ValueError("checkpoint variant differs from --variant")
                model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
            except Exception as e:
                fail(f"cannot resume from {ck_path}: {type(e).__name__}: {e}")
            step, best = ck["step"], ck.get("best", best)
            if use_graph:
                co1.norm_graph_lr(opt, dev)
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

    rng_step = np.random.default_rng(cfg.seed + step)  # noqa: F841 (kept for parity with Co1)
    model.train()
    t_log, n_img, run = time.time(), 0, {}
    th0 = time.thread_time()
    skipped, sec_per_step = 0, NAN
    finite_flag = co1.FiniteFlag(dev)
    step_hist, sleep_note = deque(maxlen=64), False
    dash = {n: NAN for n, _ in DASH_WIDGETS}
    graphed = None
    if use_graph:
        try:
            tg = time.time()
            graphed = GraphedFu7(model, ema, opt, cfg, dev, fwd_bwd, store.batch(cfg.batch_size, 3))
            print(f"[graph] CUDA graphs captured in {time.time() - tg:.1f}s")
        except Exception as e:  # noqa
            print(f"[warn] CUDA graph capture failed ({type(e).__name__}: {e}); using the normal loop")
            opt.zero_grad(set_to_none=True)
            graphed = None
    print(f"[train] loop: {'CUDA graphs' if graphed is not None else 'eager'}, finite-gradient check via blocking event")
    tc.update_hero_text(f"Starting training at step {step}/{cfg.steps}...")
    try:
        while step < cfg.steps and not pause_requested.is_set():
            t_step = time.perf_counter()
            co1.set_lr(opt, co1.cosine_lr(step, cfg))
            if graphed is not None:
                finite = graphed.step(store.batch(cfg.batch_size, 3))
                n_img += cfg.batch_size
            else:
                for _ in range(cfg.accum):
                    L = fwd_bwd(store.batch(cfg.batch_size, 3))
                    n_img += cfg.batch_size
                    for k, v in L.items():
                        run[k] = run.get(k, 0.0) + v.detach() / (cfg.accum * cfg.log_every)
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
                run = graphed.read_run() if graphed is not None else {k: float(v) for k, v in run.items()}
                window = max(time.time() - t_log, 1e-9)
                ips, cur_lr = n_img / window, float(opt.param_groups[0][ "lr"])
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                sec_per_step = window / cfg.log_every
                print(f"[train] step {step:6d} " + " ".join(f"{k}={v:.4f}" for k, v in run.items())
                      + f" | lr={cur_lr:.2e} {ips:.1f} img/s vram={mem:.2f}G | {sec_per_step * 1000:.0f} ms/step, "
                        f"trainer-thread CPU {100.0 * (time.thread_time() - th0) / window:.0f}%")
                row = dict(train_step=step, loss=run.get("total", NAN), gate=run.get("gate", NAN), prec=run.get("prec", NAN),
                           rec=run.get("rec", NAN), lr=cur_lr, img_per_s=ips, vram_gb=mem)
                last_loss = row["loss"]
                if not math.isfinite(last_loss):
                    print(f"[error] step {step}: the loss is {last_loss}; training has probably diverged")
                run, t_log, n_img, th0 = {}, time.time(), 0, time.thread_time()
            if step % cfg.val_every == 0 or step == cfg.steps:
                m = evaluate(ema.model, vstore, cfg, geom, h_full, dev, amp, cfg.val_batches)
                for k, s in m.items():
                    print(f"[val] step {step} {k:5s} F1@1 {s['f1_1']:.3f} F1@2 {s['f1_2']:.3f} med {s['med']:.2f}px p90 {s['p90']:.2f}px | "
                          f"F1@2 contour {s['f1_2_contour']:.3f} crease {s['f1_2_crease']:.3f} material {s['f1_2_material']:.3f} corner {s['f1_2_corner']:.3f}")
                L_, B3 = m["learn"], m["b3"]
                g1 = L_["p90_contour"] < B3["p90_contour"] and L_["f1_1_contour"] > B3["f1_1_contour"]
                print(f"[val] step {step} go/no-go gate 2 (contours): learned p90 {L_['p90_contour']:.2f} vs b3 {B3['p90_contour']:.2f}, "
                      f"F1@1 {L_['f1_1_contour']:.3f} vs {B3['f1_1_contour']:.3f} -> {'beats baseline 3' if g1 else 'does NOT beat baseline 3'}")
                row = row if row is not None else dict(train_step=step)
                row.update(val_f1_1_learn=L_["f1_1"], val_f1_2_learn=L_["f1_2"], val_med_learn=L_["med"], val_p90_learn=L_["p90"],
                           val_f1_2_b2=m["b2"]["f1_2"], val_f1_2_b3=B3["f1_2"], val_f1_1_b3=B3["f1_1"], val_p90_b3=B3["p90"],
                           val_f1_2_contour=L_["f1_2_contour"], val_f1_2_crease=L_["f1_2_crease"],
                           val_f1_2_material=L_["f1_2_material"], val_f1_2_corner=L_["f1_2_corner"])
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
                hero = f"Training at step {step}/{cfg.steps}, loss {last_loss:.4f}"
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
        tc.update_hero_text(f"Paused at step {step}/{cfg.steps}, loss {last_loss:.4f}")
        print(f"[pause] paused at step {step}; /resume continues from the stored checkpoint")
        return
    tc.update_hero_text(f"Finished: {step} steps, loss {last_loss:.4f}, best val F1@2px {best:.3f}")
    print(f"[log] training finished at step {step}")
    tc.test(f"Fu7Functest training finished at step {step}; best validation F1@2px {best:.3f}")


def main():
    cfg = parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except (AttributeError, ValueError):
        pass
    global tc
    if cfg.mode == "train" and tc is None:
        tc = co1.StandaloneTC(norm_path(cfg.out_dir))
        print("[warn] training_controller is not importable (normal under WSL2): running standalone (metrics.jsonl, ckpt_last.pt, kill -USR1 to pause)")
    cfg.data_root, cfg.out_dir = norm_path(cfg.data_root), norm_path(cfg.out_dir)
    if cfg.resolution % 8:
        fail("--resolution must be divisible by 8")
    {"train": run_train, "validate": run_validate}[cfg.mode](cfg)


if __name__ == "__main__":
    main()
