r"""
re4sharpedge.py  -  M4 (model ID `re4edge`): the edge refiner
=============================================================
Makes the silhouette and the depth discontinuities of a Model 1 sprite crisp. Model 1 stays the renderer; M4 is a
separate, deferrable pass (README 6b.2 / 6b.4):

    input   Model 1's G-buffer at the sprite's LOD resolution: alpha logit, depth, normals (+ rgb with --use_rgb)
    output  refined alpha and depth (rgb and normals are left alone)

How it trains (everything else is shared with train_neural_impostor.py, which this file imports)
  1. a batch is drawn exactly like Model 1's (leave-one-out: 3 bracketing source views + the held-out target view)
  2. a random LOD "r_in:scale" is picked. Model 1 (frozen, EMA weights, no_grad, bf16) renders the target at r_in px
     with a tight or loose crop, so M4 trains on Model 1's REAL errors, not on idealised inputs. With scale 2 or 4 the
     sprite is bilinearly magnified to r_out = r_in * scale first (the "edges above 256 px" case, README 6b.4)
  3. the ground-truth coverage (soft alpha) and foreground depth are box-filtered to r_out
  4. --ppi random patches of --patch px are cut from every frame, centred on ground-truth edge pixels, and the tiny
     fully convolutional EdgeNet (no normalisation layers, so it behaves the same on a 64 px patch and a 1024 px frame)
     is trained on them. Its heads are zero-initialised: at step 0 the output IS Model 1's alpha and depth.
     alpha_logit = exp(gain) * model1_logit + bias   (gain/bias are per-pixel: it learns a steeper, edge-aware sigmoid)
     depth       = model1_depth + 0.3 * tanh(head)

Validation (held-out assets = the SAME ones Model 1 held out: same --seed / --val_assets / usable-asset order) reports
the learned result next to the two baselines README 6b.8 demands: (a) plain bilinear magnification of Model 1
("bilin_") and (b) Model 1 + the non-learned steeper alpha sigmoid ("sharp_", --base_sharp).

DATA: WHAT IS NEW
-----------------
The renders in assets2 have a BINARY mask (only 0 and 255, written by thresholding) and single-sample depth, so there
is no soft alpha anywhere on disk. Without extra data this script still runs (--gt_pack not given): the soft target is
then the box-filtered 256 px binary mask, which is only meaningful for LODs of roughly 128 px and below (the tight crops
make 192 / 256 px targets effectively binary). For crisp edges at 192 px and above, and for the magnified "256:2" case,
it needs a high-resolution ground-truth pack:

    1. re-render assets at 1024 px with the SAME --n_views, --seed and camera settings as assets2 (so poses match):
           blender --background --python blender_render_asset.py -- --input_dir <glbs> --out_dir D:\renders1024 \
                  --n_views 120 --resolution 1024
    2. python re4sharpedge.py --mode build_gt --hires_root D:\renders1024 --gt_pack D:\project\edge_gt --gt_res 512
       (box-filters mask -> 8-bit coverage and depth -> foreground-mean depth, checks poses and consistency with the
       256 px renders, writes <asset>.cov.npy / <asset>.dep.npy / <asset>.json; copy the folder to ext4 under WSL)
    3. train with --gt_pack D:\project\edge_gt --gt_res 512
Assets without a pack are skipped. Model 1's 3 held-out assets are needed for validation: --mode validate prints them.

TRAINING CONTROLLER (same wiring as the impostor script)
--------------------------------------------------------
    /add_scripts re4edge D:\project\re4sharpedge.py
    /open_script re4edge
    /add_config quick --steps 2000 --val_every 500 --save_every 500
    /run_script quick
    /dashboard training      # loss, val alpha/depth edge error, val IoU, lr, img/s, VRAM, ETA
    /panel train | val | checkpoint | data | pause | error
    /graph 1 loss + val_alpha_edge_l1 + val_sharp_alpha_edge_l1     # learned vs the non-learned baseline
    /pause    /resume          # checkpoint on pause, continue with the same flags plus --resume
Checkpoint dict: model, ema, opt, step, best (lowest val alpha_edge_l1 + depth_edge_l1), args, m1 (which Model 1).

STANDALONE / WSL2 (no controller, no venv)
------------------------------------------
Falls back to the impostor script's stand-in: metrics -> <out_dir>/metrics.jsonl, checkpoints -> ckpt_last.pt and
ckpt_best.pt, pause with `kill -USR1 <pid>`. Windows paths (D:\x) are converted to /mnt/d/x. Same fast path:
    python re4sharpedge.py --data_root ~/data/assets2 --out_dir ~/runs/re4edge --calib_from ~/runs/impostor \
        --m1_ckpt ~/models/s50k_a60_r2.pt --data_mode gpuzstd --cache_dir ~/data/impostor_gpucache \
        --gt_pack ~/data/edge_gt --gt_res 512 --step_sleep_ms 25 --cuda_graph
--cuda_graph captures one no-grad "prepare" graph per LOD (warp + Model 1 + patch cut) plus the usual 2 training graphs
(needs --accum 1, --view_dropout 0, no --compile; falls back to the normal loop if capture fails). Compare the first
200 steps' loss with and without it before trusting a long run.

Modes: train | validate (assets, Model 1 checkpoint, edge-GT pack) | selftest (no data) | bench (no data) | build_gt
"""
from __future__ import annotations

import argparse
import collections
import copy
import json
import math
import os
import random
import sys
import threading
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import train_neural_impostor as T1          # data tiers, warp, Model 1, helpers (this file adds only what M4 needs)

try:                                         # selftest / validate / bench / build_gt also work without the controller
    import training_controller as tc
except ImportError:
    tc = None

NAN = float("nan")
BG_DEPTH = 1e5                               # renderer writes 1e10 for background; >= 1e5 means "no surface"
fail, fmt_eta, norm_path = T1.fail, T1.fmt_eta, T1.norm_path

# =============================================================================
# training_controller glue
# =============================================================================
# SQLite log columns (tc.init_log). One row every --log_every steps plus one at every validation; NaN = not measured.
# `step` and `time` are reserved /graph quantities, so the optimizer step is called train_step.
LOG_COLUMNS = ["train_step", "loss", "bce", "a_l1", "depth", "grad", "dgrad", "lr", "img_per_s", "vram_gb",
               "val_alpha_edge_l1", "val_iou", "val_depth_l1", "val_depth_edge_l1",
               "val_bilin_alpha_edge_l1", "val_bilin_iou", "val_sharp_alpha_edge_l1", "val_sharp_iou",
               "val_bilin_depth_l1"]
# Dashboard widgets (name, type); every name is also a key of the log row.
DASH_WIDGETS = [("loss", "curve"), ("val_alpha_edge_l1", "curve"), ("val_depth_edge_l1", "curve"),
                ("val_iou", "graph"), ("lr", "box"), ("img_per_s", "box"), ("vram_gb", "box")]

AUTO_LODS = "64:1,96:1,128:1,192:1,256:1,256:2"     # entries above the ground-truth resolution are dropped silently


# =============================================================================
# Args
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", default="train", choices=["train", "validate", "bench", "selftest", "build_gt"])
    # --- data / Model 1 --------------------------------------------------------------------------------------------
    p.add_argument("--data_root", default=r"D:\project\assets2")
    p.add_argument("--out_dir", default=r"D:\project\runs\re4edge")
    p.add_argument("--calib_from", default=r"D:\project\runs\impostor",
                   help="run folder that holds Model 1's calib_cache (shares R, normal space and crop extents; avoids recalibrating)")
    p.add_argument("--resolution", type=int, default=256, help="resolution of the source views = Model 1's (divisible by 8)")
    p.add_argument("--fov_deg", type=float, default=None)
    p.add_argument("--vis_tol", type=float, default=0.04)
    p.add_argument("--m1_ckpt", default=r"D:\project\models\s50k_a60_r2.pt", help="Model 1 checkpoint (co1impostor)")
    p.add_argument("--m1_weights", default="ema", choices=["ema", "model"])
    # --- edge ground truth -----------------------------------------------------------------------------------------
    p.add_argument("--gt_pack", default=None, help="folder written by --mode build_gt (soft coverage + foreground depth at --gt_res)")
    p.add_argument("--gt_res", type=int, default=512, help="resolution of the --gt_pack (multiple of --resolution)")
    p.add_argument("--hires_root", default=None, help="--mode build_gt: folder with the high-resolution renders (same asset names)")
    # --- LOD / patches ---------------------------------------------------------------------------------------------
    p.add_argument("--lods", default=None,
                   help="comma list of r_in:scale. Model 1 renders r_in px; scale 2/4 magnifies it to r_out = r_in*scale (needs a "
                        f"--gt_pack that is at least that big). Default: {AUTO_LODS} (entries the ground truth cannot supply are dropped)")
    p.add_argument("--patch", type=int, default=64, help="training patch size; every r_in*scale must be >= it")
    p.add_argument("--ppi", type=int, default=2, help="patches cut from every rendered frame")
    p.add_argument("--p_loose", type=float, default=0.3, help="chance of a looser-than-tight crop (as Model 1's multires)")
    p.add_argument("--use_rgb", action="store_true", help="also feed Model 1's rgb (the sprite slot has it); the design uses alpha/depth/normals only")
    p.add_argument("--base_sharp", type=float, default=2.0, help="logit multiplier of the non-learned baseline 'sharp_'")
    # --- model / loss ----------------------------------------------------------------------------------------------
    p.add_argument("--base_ch", type=int, default=24)
    p.add_argument("--w_alpha", type=float, default=1.0, help="soft-target BCE on the alpha logit")
    p.add_argument("--w_l1", type=float, default=2.0, help="L1 on alpha")
    p.add_argument("--w_depth", type=float, default=4.0, help="L1 on foreground depth (R units; small numbers, so a larger weight)")
    p.add_argument("--w_grad", type=float, default=0.5, help="alpha gradient loss (edge sharpness)")
    p.add_argument("--w_dgrad", type=float, default=1.0, help="depth gradient loss (depth discontinuities)")
    p.add_argument("--edge_w", type=float, default=4.0, help="extra weight on the band around ground-truth edges")
    # --- optimisation (same meaning as in the impostor script) -----------------------------------------------------
    p.add_argument("--batch_size", type=int, default=8, help="frames per step (x --ppi patches)")
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--warmup", type=int, default=300)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--view_dropout", type=float, default=0.0,
                   help="chance of hiding one source view of Model 1 (harder, more held-out-like inputs); not with --cuda_graph")
    p.add_argument("--seed", type=int, default=0, help="keep equal to Model 1's seed: it decides the train/validation asset split")
    # --- data tiers / cool path ------------------------------------------------------------------------------------
    p.add_argument("--data_mode", default="gpu", choices=["gpu", "gpuzstd"])
    p.add_argument("--cache_dir", default=r"D:\project\gpu_cache", help="--data_mode gpuzstd: the .gzc folder of convert_gpu_cache.py (use a WSL path)")
    p.add_argument("--gpu_budget_gb", type=float, default=3.0)
    p.add_argument("--ram_budget_gb", type=float, default=8.0)
    p.add_argument("--decode_workers", type=int, default=2)
    p.add_argument("--cpu_threads", type=int, default=2)
    p.add_argument("--step_sleep_ms", type=float, default=0.0, help="real idle time per step, never above --max_sleep_frac of the median step")
    p.add_argument("--max_sleep_frac", type=float, default=0.30)
    p.add_argument("--cuda_graph", action="store_true")
    p.add_argument("--chunk_steps", type=int, default=0)
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the EdgeNet (needs Triton)")
    # --- validation / checkpoints / logging ------------------------------------------------------------------------
    p.add_argument("--val_assets", type=int, default=3)
    p.add_argument("--val_stride", type=int, default=5)
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=20)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint (the controller's /resume adds this)")
    p.add_argument("--resume_from", default=None)
    p.add_argument("--no_filter", action="store_true")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--pose_resid_max", type=float, default=0.05)
    p.add_argument("--reproj_err_max", type=float, default=0.05)
    p.add_argument("--min_views", type=int, default=20)
    return p.parse_args()


def parse_lods(spec, S, patch, res, strict):
    """'64:1,256:2' -> [(64, 1), (256, 2)]. strict: an unusable entry is an error; otherwise it is dropped."""
    lods = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, _, b = tok.partition(":")
        try:
            r_in, sc = int(a), int(b or 1)
        except ValueError:
            fail(f"--lods: cannot parse {tok!r} (use r_in:scale, e.g. 128:1,256:2)")
        r_out, why = r_in * sc, None
        if sc not in (1, 2, 4):
            why = "scale must be 1, 2 or 4"
        elif r_in > res:
            why = f"input resolution is above the source views ({res})"
        elif r_out < patch:
            why = f"output {r_out} px is below --patch {patch}"
        elif r_out > S:
            why = f"output {r_out} px is above the ground-truth resolution {S}" + (" (build a --gt_pack)" if S == res else "")
        if why:
            if strict:
                fail(f"--lods {tok}: {why}")
            continue
        if (r_in, sc) not in lods:
            lods.append((r_in, sc))
    if not lods:
        fail("no usable LOD left in --lods (check --patch, --gt_res and --resolution)")
    return lods


def in_channels(cfg):
    return 7 + (3 if cfg.use_rgb else 0)         # logit/4, alpha, depth, normals(3), [rgb(3)], lod


# =============================================================================
# Assets and the train / validation split (identical to Model 1's)
# =============================================================================
def build_assets(cfg):
    acfg = copy.copy(cfg)
    calib = Path(cfg.calib_from) if cfg.calib_from else None
    if calib is not None and (calib / "calib_cache").is_dir():
        acfg.out_dir = str(calib)                # Model 1's calibration: same R, normal space and crop extents
    else:
        print("[data] no calib_cache in --calib_from: calibrating here (slow over /mnt/..., and R may differ from Model 1's)")
    return T1.build_assets(acfg)


def split_assets(cfg, assets):
    """Same rule as Model 1's run_train: with the same --seed / --val_assets the validation assets are the ones Model 1 never saw."""
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    if len(usable) < len(assets):
        print(f"[data] skipping {len(assets) - len(usable)} flagged assets (use --no_filter to keep them)")
    if len(usable) < 2:
        fail("Need at least 2 usable assets. Run --mode validate and inspect the report.")
    order = np.random.default_rng(cfg.seed).permutation(len(usable))
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    return usable, [usable[i] for i in order[:nval]], [usable[i] for i in order[nval:]]


# =============================================================================
# Edge ground-truth pack (the new data): soft coverage + foreground depth at --gt_res
#   <asset>.cov.npy  uint8   [n_kept, S, S]  box-filtered mask, 0..255
#   <asset>.dep.npy  float16 [n_kept, S, S]  foreground-mean depth / R minus 2.5; NaN where the box holds no foreground
#   <asset>.json     res, R (Model 1's calibration), view_ids (the kept views, in order), hires
# The depth is stored relative to 2.5 (the camera distance in R units) because fp16 is much finer near zero.
# =============================================================================
def _pack_worker(job):
    """Top-level (picklable): one asset's high-resolution renders -> its pack files."""
    name, hires_dir, out_dir, vids, R, S = job
    n, out = len(vids), Path(out_dir)
    cov = np.lib.format.open_memmap(out / f"{name}.cov.npy", mode="w+", dtype=np.uint8, shape=(n, S, S))
    dep = np.lib.format.open_memmap(out / f"{name}.dep.npy", mode="w+", dtype=np.float16, shape=(n, S, S))
    H0 = 0
    for i, vid in enumerate(vids):
        stem = str(Path(hires_dir) / f"view_{int(vid):02d}")
        mk = np.array(Image.open(stem + "_mask.png").convert("L"))
        dp = np.load(stem + "_depth.npy").astype(np.float32)
        H = mk.shape[0]
        if mk.shape != (H, H) or dp.shape != (H, H) or H < S or H % S:
            raise ValueError(f"{name} view {vid}: mask {mk.shape} / depth {dp.shape} cannot be box-filtered to {S} px "
                             f"(need square renders whose size is a multiple of {S})")
        f, H0 = H // S, H
        c = mk.astype(np.float32).reshape(S, f, S, f).mean((1, 3))
        ok = (mk > 127) & np.isfinite(dp) & (dp > 0) & (dp < BG_DEPTH)          # foreground pixels with a real depth
        num = np.where(ok, dp, 0.0).reshape(S, f, S, f).sum((1, 3))
        den = ok.reshape(S, f, S, f).sum((1, 3))
        cov[i] = np.rint(c).astype(np.uint8)
        dep[i] = np.where(den > 0, num / np.maximum(den, 1) / R - 2.5, np.nan).astype(np.float16)
    cov.flush()
    dep.flush()
    del cov, dep
    with open(out / f"{name}.json", "w") as fh:
        json.dump(dict(asset=name, res=int(S), R=float(R), view_ids=[int(v) for v in vids], hires=int(H0)), fh)
    return name


class EdgePack:
    """Memory-mapped edge ground truth. Per step only the batch's target views are read (a few MB), so the pack can be
    much larger than VRAM or RAM. Keep it on the WSL ext4 filesystem: reads through /mnt/... go over the slow 9p bridge."""

    def __init__(self, root, S):
        self.root, self.S, self.maps = Path(root), int(S), {}

    def problem(self, asset):
        """None if the pack holds a usable entry for this asset, else why not."""
        name = asset.name
        if not all((self.root / f"{name}{e}").exists() for e in (".cov.npy", ".dep.npy", ".json")):
            return "no edge-GT files"
        try:
            with open(self.root / f"{name}.json") as fh:
                meta = json.load(fh)
        except Exception as e:  # noqa
            return f"unreadable meta ({type(e).__name__})"
        if meta.get("res") != self.S:
            return f"built at {meta.get('res')} px but --gt_res is {self.S}"
        if abs(meta["R"] - asset.R) > 1e-6 * max(1.0, abs(asset.R)):
            return f"baked R={meta['R']:.6f} but the asset is calibrated to R={asset.R:.6f}"
        if meta["view_ids"] != [int(v) for v in asset.ids[asset.keep]]:
            return "kept view ids differ from the current asset"
        return None

    def open(self, asset):
        name = asset.name
        if name not in self.maps:
            cov = np.load(self.root / f"{name}.cov.npy", mmap_mode="r")
            dep = np.load(self.root / f"{name}.dep.npy", mmap_mode="r")
            n = int(asset.keep.sum())
            if cov.shape != (n, self.S, self.S) or dep.shape != cov.shape:
                raise RuntimeError(f"{name}: pack arrays {cov.shape}/{dep.shape}, expected {(n, self.S, self.S)}")
            self.maps[name] = (cov, dep)

    def fetch(self, items, dev):
        """items: [(asset name, kept-view-local index)] -> (coverage uint8 [B,S,S], depth fp16 [B,S,S]) on dev."""
        cov = np.stack([self.maps[n][0][k] for n, k in items])
        dep = np.stack([self.maps[n][1][k] for n, k in items])
        return torch.from_numpy(cov).to(dev, non_blocking=True), torch.from_numpy(dep).to(dev, non_blocking=True)


def check_pack_asset(pack, asset, cfg, stride=10):
    """Consistency of a pack entry with the 256 px renders: (mean IoU of coverage>0.5 vs the 256 mask,
    median |depth difference| in R units over views sampled every `stride`)."""
    cov, dep = pack.maps[asset.name]
    S, res = pack.S, cfg.resolution
    if S % res:
        return NAN, NAN
    f, kept = S // res, np.flatnonzero(asset.keep)
    ious, dd = [], []
    for k in range(0, len(kept), stride):
        d_lo, m_lo = T1.load_depth_mask(asset.dir, asset.ids[kept[k]], res)
        c = cov[k].astype(np.float32) / 255.0
        c_lo = c.reshape(res, f, res, f).mean((1, 3)) if f > 1 else c
        a = c_lo > 0.5
        ious.append(float((a & m_lo).sum() / max((a | m_lo).sum(), 1)))
        d_hi = dep[k].astype(np.float32)[::f, ::f] + 2.5
        both = (d_lo > 0) & np.isfinite(d_hi)
        if both.any():
            dd.append(float(np.median(np.abs(d_hi - d_lo / asset.R)[both])))
    return float(np.mean(ious)) if ious else NAN, float(np.median(dd)) if dd else NAN


def pose_mismatch(lo_dir, hi_dir, ids):
    """View ids whose camera pose differs between the 256 px and the high-resolution render (or whose files are missing)."""
    bad = []
    for i in ids:
        try:
            with open(Path(lo_dir) / f"view_{int(i):02d}_pose.json") as fa, open(Path(hi_dir) / f"view_{int(i):02d}_pose.json") as fb:
                a, b = np.array(json.load(fa)["vec"], np.float64), np.array(json.load(fb)["vec"], np.float64)
            if a.shape != b.shape or np.abs(a - b).max() > 1e-3:
                bad.append(int(i))
        except Exception:  # noqa
            bad.append(int(i))
    return bad


def run_build_gt(cfg):
    if not cfg.hires_root or not cfg.gt_pack:
        fail("--mode build_gt needs --hires_root (the high-resolution renders) and --gt_pack (output folder)")
    S = cfg.gt_res
    if S % cfg.resolution:
        fail(f"--gt_res {S} must be a multiple of --resolution {cfg.resolution}")
    assets = build_assets(cfg)
    usable, val_a, _ = split_assets(cfg, assets)
    print(f"[data] Model 1's held-out (validation) assets: {[a.name for a in val_a]}  <- render these first")
    root, out = Path(cfg.hires_root), Path(cfg.gt_pack)
    out.mkdir(parents=True, exist_ok=True)
    jobs, missing, flagged = [], [], []
    for a in usable:
        hd = root / a.name
        if not hd.is_dir():
            missing.append(a.name)
            continue
        vids = [int(v) for v in a.ids[a.keep]]
        bad = pose_mismatch(a.dir, hd, vids)
        if bad:
            flagged.append(a.name)
            print(f"[error] {a.name}: {len(bad)} views have a different pose (or missing files) in {hd}, first ids {bad[:6]}; "
                  f"re-render with the same --n_views / --seed / camera settings. Skipped.")
            continue
        jobs.append((a.name, str(hd), str(out), vids, float(a.R), S))
    print(f"[data] {len(jobs)} assets to build, {len(missing)} without high-resolution renders, {len(flagged)} with mismatching poses")
    if not jobs:
        fail("nothing to build")
    t0, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=max(1, cfg.decode_workers), mp_context=mp.get_context("spawn"),
                             initializer=T1._low_priority_worker) as pool:
        for name in pool.map(_pack_worker, jobs):
            done += 1
            print(f"[data] built {name} ({done}/{len(jobs)}, {time.time() - t0:.0f}s)")
    pack, bad_assets = EdgePack(out, S), []
    by_name = {a.name: a for a in usable}
    for j in jobs:
        a = by_name[j[0]]
        why = pack.problem(a)
        if why:
            bad_assets.append(a.name)
            print(f"[error] {a.name}: {why}")
            continue
        pack.open(a)
        iou, dd = check_pack_asset(pack, a, cfg)
        ok = iou >= 0.95 and not (dd > 0.02)
        print(f"[data] check {a.name:9s} IoU(coverage vs 256 mask)={iou:.3f}  median depth diff={dd:.4f} R  {'OK' if ok else 'SUSPICIOUS (poses/R/convention?)'}")
        if not ok:
            bad_assets.append(a.name)
    print(f"[data] pack written to {out}: {len(jobs) - len(bad_assets)} good, {len(bad_assets)} flagged {bad_assets}")
    return not bad_assets


# =============================================================================
# Data sources: Model 1's chunk / gpuzstd tiers, plus the ground truth of the target view
# =============================================================================
class EdgeStreamer(T1.ChunkStreamer):
    """ChunkStreamer whose chunks also remember which (asset, view) each target is and sample on the CPU, so the edge-GT
    pack can be read for exactly the views of a batch without a GPU-to-CPU sync in the training loop."""

    def _upload(self, g, arrays):
        chunk = super()._upload(g, arrays)
        chunk.plans_ = [self.plans[a] for a in g]
        chunk.view_off = np.cumsum([0] + [p.n for p in chunk.plans_])
        chunk.tgt_cpu = chunk.tgt.cpu().numpy()
        chunk.rng = np.random.default_rng(int(self.rng.integers(1 << 30)))
        chunk.cperm, chunk.cptr = chunk.rng.permutation(chunk.n_samples), 0
        return chunk


def draw_ids(chunk, B):
    n = chunk.n_samples
    if B > n:
        return chunk.rng.integers(0, n, B)
    if chunk.cptr + B > n:
        chunk.cperm, chunk.cptr = chunk.rng.permutation(n), 0
    ids = chunk.cperm[chunk.cptr:chunk.cptr + B]
    chunk.cptr += B
    return ids


def items_of(plans, view_off, t_idx):
    """Global target-view indices of a chunk / store -> [(asset name, kept-view-local index)]."""
    ai = np.searchsorted(view_off, t_idx, side="right") - 1
    return [(plans[a].asset.name, int(t - view_off[a])) for a, t in zip(ai, t_idx)]


def with_gt(b, items, pack, dev):
    """Add gt_cov (uint8 coverage) and gt_dep (fp16, depth/R - 2.5, NaN = no foreground) of the target view to a batch.
    Without a pack they come from the 256 px binary mask and depth that are already in the batch."""
    if pack is None:
        d = b["tgt_depth"].float()
        b["gt_cov"] = b["tgt_mask"] * 255
        b["gt_dep"] = torch.where(d > 0, d - 2.5, torch.full_like(d, float("nan"))).half()
    else:
        b["gt_cov"], b["gt_dep"] = pack.fetch(items, dev)
    return b


class Source:
    """Training batches: `next_batch()` returns Model 1's batch dict + gt_cov, gt_dep and the crop-looseness `loose`."""

    def __init__(self, cfg, dev, tr_a, pack):
        self.cfg, self.dev, self.pack = cfg, dev, pack
        self.streamer = self.store = self.chunk = None
        self.used = self.length = 0
        if cfg.data_mode == "gpu":
            self.streamer = EdgeStreamer(tr_a, cfg, dev)
            self.plans = self.streamer.plans
            self.chunk = self.streamer.next_chunk()
            self._new_chunk()
        else:
            if dev.type != "cuda":
                fail("--data_mode gpuzstd needs a CUDA device")
            if not cfg.cache_dir:
                fail("--data_mode gpuzstd needs --cache_dir (the folder written by convert_gpu_cache.py)")
            from gpu_zstd_data import GpuZstdStore
            self.plans = [T1.AssetPlan(a, cfg) for a in tr_a]
            try:
                self.store = GpuZstdStore(self.plans, cfg, dev, cfg.cache_dir)
            except RuntimeError as e:
                fail(str(e))
            self.view_off = np.cumsum([0] + [p.n for p in self.plans])
            self.last_t = None
            orig = self.store._sample_ids

            def spy(B):                                    # remember which target views the store just drew
                ids = orig(B)
                self.last_t = self.store.tgt_np[ids]
                return ids

            self.store._sample_ids = spy

    def _new_chunk(self):
        self.used = 0
        self.length = self.cfg.chunk_steps or max(1, self.chunk.n_samples // (self.cfg.batch_size * self.cfg.accum))

    def next_batch(self):
        cfg, dev, B, K = self.cfg, self.dev, self.cfg.batch_size, 3
        items = None
        if self.store is not None:
            b = self.store.batch(B, K)
            if self.pack is not None:
                items = items_of(self.plans, self.view_off, self.last_t)
        else:
            ids = draw_ids(self.chunk, B)
            b = self.chunk.gather(torch.from_numpy(ids).to(dev), K)
            if self.pack is not None:
                items = items_of(self.chunk.plans_, self.chunk.view_off, self.chunk.tgt_cpu[ids])
        b = with_gt(b, items, self.pack, dev)
        b["loose"] = (torch.rand(B, device=dev) < cfg.p_loose).float() * torch.rand(B, device=dev)
        return b

    def after_step(self):
        if self.streamer is not None and self.streamer.chunked:
            self.used += 1
            if self.used >= self.length:
                self.chunk = self.streamer.swap(self.chunk)
                self._new_chunk()

    def close(self):
        if self.streamer is not None:
            self.streamer.close()


class ValSource:
    """Validation batches from the held-out assets (every --val_stride-th view), resident on the device."""

    def __init__(self, cfg, dev, val_a, pack):
        self.cfg, self.dev, self.pack = cfg, dev, pack
        self.plans = [T1.AssetPlan(a, cfg) for a in val_a]
        self.chunk = T1.Chunk(self.plans, [T1.decode_asset(T1.plan_args(p, cfg)) for p in self.plans], cfg, dev,
                              stride=cfg.val_stride)
        self.tgt_cpu = self.chunk.tgt.cpu().numpy()
        self.view_off = np.cumsum([0] + [p.n for p in self.plans])
        self.n_samples = self.chunk.n_samples

    def batches(self, B):
        for i in range(0, self.n_samples, B):
            ids = np.arange(i, min(i + B, self.n_samples))
            b = self.chunk.gather(torch.from_numpy(ids).to(self.dev), 3)
            items = items_of(self.plans, self.view_off, self.tgt_cpu[ids]) if self.pack is not None else None
            b = with_gt(b, items, self.pack, self.dev)
            b["loose"] = torch.zeros(len(ids), device=self.dev)       # tight crops: deterministic validation
            yield b


# =============================================================================
# Model: EdgeNet
# =============================================================================
class EBlock(nn.Module):
    """3x3 conv + SiLU, deliberately without normalisation: the statistics of a 64 px patch and of a whole 1024 px frame
    differ (mostly background), and M4 must behave identically on both."""

    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c = nn.Conv2d(cin, cout, 3, stride, 1)
        self.a = nn.SiLU()

    def forward(self, x):
        return self.a(self.c(x))


class EdgeNet(nn.Module):
    """Small fully convolutional U-Net (2 downsamplings). Input channels: 0 = alpha logit / 4, 1 = alpha, 2 = (depth-2.5)*2,
    3-5 = normals, [rgb], last = LOD cue. Output: refined alpha logit and depth; the heads are zero-initialised, so at
    step 0 the result equals Model 1's."""

    def __init__(self, cin, base=24):
        super().__init__()
        b1 = b2 = 2 * base
        self.s0 = nn.Sequential(EBlock(cin, base), EBlock(base, base))
        self.d1 = nn.Sequential(EBlock(base, b1, 2), EBlock(b1, b1))
        self.d2 = nn.Sequential(EBlock(b1, b2, 2), EBlock(b2, b2))
        self.u1 = EBlock(b2 + b1, b1)
        self.u0 = EBlock(b1 + base, base)
        self.h_gain, self.h_bias, self.h_depth = (nn.Conv2d(base, 1, 1) for _ in range(3))
        for m in (self.h_gain, self.h_bias, self.h_depth):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        f0 = self.s0(x)
        f1 = self.d1(f0)
        f2 = self.d2(f1)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        y1 = self.u1(torch.cat([up(f2, f1), f1], 1))
        y0 = self.u0(torch.cat([up(y1, f0), f0], 1))
        la = x[:, 0:1].float() * 4.0                                     # Model 1's alpha logit
        d0 = x[:, 2:3].float() * 0.5 + 2.5                               # Model 1's depth (R units)
        gain = torch.tanh(self.h_gain(y0).float())                       # steeper / flatter, per pixel
        bias = 6.0 * torch.tanh(self.h_bias(y0).float())
        dd = 0.3 * torch.tanh(self.h_depth(y0).float())
        return dict(alpha_logit=torch.exp(gain) * la + bias, depth=d0 + dd)


# =============================================================================
# Prepare: batch -> (Model 1 -> M4 input) frame -> patches. All under no_grad, so --cuda_graph can capture it per LOD.
# =============================================================================
class Prep:
    def __init__(self, cfg, m1, geom, cams, h_min, S, dev, amp):
        self.cfg, self.m1, self.cams, self.h_min, self.S, self.dev, self.amp = cfg, m1, cams, h_min, S, dev, amp
        self.h_full = (geom.H / 2.0) / geom.f
        self.cam_s = T1._cam_of(geom)                                    # built here, before any CUDA-graph capture

    @torch.no_grad()
    def frame(self, b, lod, vdrop=None):
        """Full frame at r_out = r_in * scale: M4 input x, soft coverage gcov, foreground depth gdep (R units) and its validity gval."""
        r_in, sc = lod
        r_out = r_in * sc
        cfg, h_full, S = self.cfg, self.h_full, self.S
        g = T1.prepare_batch(b, self.dev)
        if vdrop is not None:
            T1.apply_view_dropout(g, 3, cfg.view_dropout, vdrop)
        B = g["tgt_pos"].shape[0]
        # crop: Model 1's tight / loose crop, but never tighter than the ground truth can resolve (one GT pixel per output pixel)
        h_lo = h_full * r_out / S
        h_t = (g["tgt_h"] + b["loose"] * (h_full - g["tgt_h"])).clamp(min=h_lo)
        rel = h_t / h_full
        # ground truth at r_out: coverage = box-filtered mask; depth = mean over the FOREGROUND samples only (never across background)
        ss = math.ceil(S / r_out)
        cov = T1.crop_resize(b["gt_cov"].unsqueeze(1).float() / 255.0, rel, r_out, ss)
        gd = b["gt_dep"].unsqueeze(1).float()
        okf = torch.isfinite(gd).float()
        num = T1.crop_resize(torch.where(okf > 0, gd, torch.zeros_like(gd)), rel, r_out, ss)
        den = T1.crop_resize(okf, rel, r_out, ss)
        gdep = num / den.clamp_min(1e-6) + 2.5
        gval = (den > 0.25).float()
        # Model 1 at r_in px
        hole_iters = max(2, math.ceil(2 * r_in * h_full / (cfg.resolution * max(self.h_min, h_lo))))
        w = T1.warp_sources_cam(g, 3, self.cam_s, self.cams[r_in], h_full, h_t, cfg.vis_tol, hole_iters=hole_iters)
        with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp, cache_enabled=False):
            o = self.m1(w)
        up = (lambda t: t) if sc == 1 else (lambda t: F.interpolate(t, size=(r_out, r_out), mode="bilinear", align_corners=False))
        la = up(o["alpha_logit"].float().clamp(-12.0, 12.0))
        dz = up(o["depth"].float())
        nr = F.normalize(up(o["nrm"].float()), dim=1, eps=1e-4)
        lodc = ((torch.log2(2.0 * h_t / r_out) - math.log2(2.0 * h_full / 256.0)).clamp(-3.0, 3.0) * 0.5)
        chans = [la * 0.25, torch.sigmoid(la), (dz - 2.5) * 2.0, nr]
        if cfg.use_rgb:
            chans.append((up(o["rgb"].float()) - 0.5) * 2.0)
        chans.append(lodc.view(B, 1, 1, 1).expand(B, 1, r_out, r_out))
        return dict(x=torch.cat(chans, 1), gcov=cov, gdep=gdep, gval=gval, h_t=h_t)

    @torch.no_grad()
    def patches(self, fr):
        """--ppi patches of --patch px per frame, each centred on a random ground-truth edge pixel (any pixel if there is none)."""
        cfg = self.cfg
        x, gcov, gdep, gval = fr["x"], fr["gcov"], fr["gdep"], fr["gval"]
        B, r, P = x.shape[0], x.shape[-1], cfg.patch
        dev = x.device
        bidx = torch.arange(B, device=dev).repeat_interleave(cfg.ppi)                  # [B*ppi] frame of each patch
        e = (edge_band(gcov, 3) > 0.05).float().flatten(1)                             # [B, r*r]
        idx = (torch.rand(B * cfg.ppi, r * r, device=dev) + 2.0 * e[bidx]).argmax(1)   # a random edge pixel
        cy, cx = torch.div(idx, r, rounding_mode="floor"), idx % r
        oy, ox = (cy - P // 2).clamp(0, r - P), (cx - P // 2).clamp(0, r - P)
        ar = torch.arange(P, device=dev)
        rows, cols, bi = (oy[:, None] + ar)[:, :, None], (ox[:, None] + ar)[:, None, :], bidx[:, None, None]
        take = lambda t: t.permute(0, 2, 3, 1)[bi, rows, cols].permute(0, 3, 1, 2).contiguous()
        return dict(x=take(x), gcov=take(gcov), gdep=take(gdep), gval=take(gval))

    def __call__(self, b, lod, vdrop=None):
        return self.patches(self.frame(b, lod, vdrop))


# =============================================================================
# Losses / metrics
# =============================================================================
def edge_band(cov, k=5):
    """1 within k/2 px of a coverage change, 0 in flat regions (local max - local min of the coverage)."""
    return (F.max_pool2d(cov, k, 1, k // 2) + F.max_pool2d(-cov, k, 1, k // 2)).clamp(0, 1)


def compute_losses(out, gcov, gdep, gval, cfg):
    la = out["alpha_logit"]
    alpha = torch.sigmoid(la)
    band = edge_band(gcov)
    wgt = 1.0 + cfg.edge_w * band
    L = {}
    L["bce"] = (F.binary_cross_entropy_with_logits(la, gcov, reduction="none") * wgt).mean()      # soft targets are fine
    L["a_l1"] = ((alpha - gcov).abs() * wgt).mean()
    wd = gval * wgt
    L["depth"] = ((out["depth"] - gdep).abs() * wd).sum() / (wd.sum() + 1.0)
    gx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    gy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    L["grad"] = (gx(alpha) - gx(gcov)).abs().mean() + (gy(alpha) - gy(gcov)).abs().mean()
    vx, vy = gval[..., :, 1:] * gval[..., :, :-1], gval[..., 1:, :] * gval[..., :-1, :]           # both neighbours foreground
    L["dgrad"] = (((gx(out["depth"]) - gx(gdep)).abs() * vx).sum() / (vx.sum() + 1.0)
                  + ((gy(out["depth"]) - gy(gdep)).abs() * vy).sum() / (vy.sum() + 1.0))
    L["total"] = (cfg.w_alpha * L["bce"] + cfg.w_l1 * L["a_l1"] + cfg.w_depth * L["depth"]
                  + cfg.w_grad * L["grad"] + cfg.w_dgrad * L["dgrad"])
    return L


@torch.no_grad()
def frame_metrics(alpha, depth, gcov, gdep, gval):
    """Per-sample metrics [B]: alpha error in the edge band, alpha IoU, depth error (everywhere / in the edge band)."""
    band = edge_band(gcov)
    mean = lambda x, m: (x * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1.0)
    de = (depth - gdep).abs()
    return dict(alpha_edge_l1=mean((alpha - gcov).abs(), band), iou=T1.iou(alpha, gcov),
                depth_l1=mean(de, gval), depth_edge_l1=mean(de, gval * band))


@torch.no_grad()
def evaluate(model, prep, val, cfg, lods, amp, max_batches, save_path=None):
    """Learned vs bilinear (Model 1 magnified, no refinement) vs sharp (Model 1 + steeper sigmoid), per LOD and averaged."""
    dev = prep.dev
    acc = {lod: collections.defaultdict(list) for lod in lods}
    big, shown = max(lods, key=lambda l: l[0] * l[1]), False
    for bi, b in enumerate(val.batches(cfg.batch_size)):
        if bi >= max_batches:
            break
        for lod in lods:
            fr = prep.frame(b, lod)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                out = model(fr["x"])
            la0, d0 = fr["x"][:, 0:1] * 4.0, fr["x"][:, 2:3] * 0.5 + 2.5
            variants = {"": (torch.sigmoid(out["alpha_logit"]), out["depth"]),
                        "bilin_": (torch.sigmoid(la0), d0),
                        "sharp_": (torch.sigmoid(cfg.base_sharp * la0), d0)}
            for tag, (al, de) in variants.items():
                for k, v in frame_metrics(al, de, fr["gcov"], fr["gdep"], fr["gval"]).items():
                    acc[lod][tag + k].append(v.cpu())
            if save_path is not None and not shown and lod == big:
                n = min(4, fr["gcov"].shape[0])
                gray = lambda t: t[:n].clamp(0, 1).repeat(1, 3, 1, 1)
                err = (variants[""][0] - fr["gcov"]).abs() * 4.0
                rows = torch.cat([gray(fr["gcov"]), gray(variants["bilin_"][0]), gray(variants["sharp_"][0]),
                                  gray(variants[""][0]), gray(err)], 3)          # GT | bilinear | sharp | learned | |learned-GT| x4
                img = (rows.permute(0, 2, 3, 1).reshape(-1, rows.shape[3], 3).cpu().numpy() * 255).astype(np.uint8)
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img).save(save_path)
                shown = True
    per_lod = {lod: {k: float(torch.cat(v).mean()) for k, v in a.items()} for lod, a in acc.items() if a}
    if not per_lod:
        return {}, {}
    keys = next(iter(per_lod.values())).keys()
    return {k: float(np.mean([m[k] for m in per_lod.values()])) for k in keys}, per_lod


# =============================================================================
# CUDA graphs: one no-grad "prepare" graph per LOD, then the same 2 training graphs as the impostor script
# =============================================================================
class EdgeGraphs:
    """Per optimizer step: copy the batch into static buffers, replay the prepare graph of the chosen LOD (warp + Model 1 +
    patch cut, writes the shared static patch buffers), replay graph 1 (forward, losses, backward, clip, finite flag), wait on
    a blocking event (the thread sleeps), replay graph 2 (AdamW + EMA) only if the gradient norm was finite."""

    def __init__(self, model, ema, opt, cfg, prep, lods, dev, amp, example):
        from cuda_graph_step import _snapshot_opt, _restore_opt
        self.cfg = cfg
        self.static_b = {k: v.clone() for k, v in example.items()}
        self.flag_host = torch.zeros(1, dtype=torch.bool).pin_memory()
        self.ev = torch.cuda.Event(blocking=True)
        params = [p for p in model.parameters() if p.requires_grad]

        def fwd_bwd(pt):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp, cache_enabled=False):
                o = model(pt["x"])
            L = compute_losses(o, pt["gcov"], pt["gdep"], pt["gval"], cfg)
            L["total"].backward()
            return L

        # warm-up on a side stream (cudnn autotune, lazy init, optimizer state); weights and optimizer state are restored
        model_snap = [p.detach().clone() for p in params]
        opt_snap = _snapshot_opt(opt, params)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        try:
            with torch.cuda.stream(side):
                for lod in lods:
                    pt = prep(self.static_b, lod)
                self.pbuf = {k: torch.zeros_like(v) for k, v in pt.items()}
                for _ in range(3):
                    opt.zero_grad(set_to_none=True)
                    L = fwd_bwd(pt)
                    torch.nn.utils.clip_grad_norm_(params, cfg.clip)
                    opt.step()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            keys = list(L)
        finally:
            with torch.no_grad():
                for p, s in zip(params, model_snap):
                    p.copy_(s)
            _restore_opt(opt, params, opt_snap)
            opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

        # capture: one prepare graph per LOD (all write the same patch buffers) ...
        self.prep_graphs = {}
        for lod in lods:
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                pt = prep(self.static_b, lod)
                for k, buf in self.pbuf.items():
                    buf.copy_(pt[k])
            self.prep_graphs[lod] = gr
        # ... then the training step
        self.run_buf = {k: torch.zeros((), device=dev) for k in keys}
        self.g1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g1):
            L = fwd_bwd(self.pbuf)
            gn = torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            self.finite = torch.isfinite(gn)
            for k in keys:
                self.run_buf[k].add_(L[k].detach() / cfg.log_every)
        self.g2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g2):
            opt.step()
            ema.update(model)
        torch.cuda.synchronize()

    def step(self, batch, lod):
        """One optimizer step. Returns False if it was skipped (non-finite gradient)."""
        for k, v in self.static_b.items():
            v.copy_(batch[k], non_blocking=True)
        self.prep_graphs[lod].replay()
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


def graph_blockers(cfg, dev):
    if dev.type != "cuda":
        return "needs a CUDA device"
    if cfg.accum != 1:
        return "needs --accum 1"
    if cfg.view_dropout > 0:
        return "needs --view_dropout 0"
    if cfg.compile:
        return "cannot be combined with --compile"
    return ""


# =============================================================================
# Model 1 (frozen)
# =============================================================================
def load_m1(cfg, dev):
    path = norm_path(cfg.m1_ckpt)
    if not Path(path).exists():
        fail(f"Model 1 checkpoint not found: {path} (--m1_ckpt)")
    ck = torch.load(path, map_location=dev, weights_only=False)
    a = ck.get("args", {})
    if a.get("resolution") not in (None, cfg.resolution):
        fail(f"Model 1 was trained on {a.get('resolution')} px views but --resolution is {cfg.resolution}")
    net = T1.ImpostorNet(base=a.get("base_ch", 32)).to(dev)
    net.load_state_dict(ck[cfg.m1_weights] if cfg.m1_weights in ck else ck["model"])
    net.eval().requires_grad_(False)
    note = (f"step {ck.get('step')}, base_ch {a.get('base_ch', 32)}, multires={a.get('multires')}, "
            f"seed {a.get('seed')}, val_assets {a.get('val_assets')}")
    if a.get("seed") is not None and (a.get("seed") != cfg.seed or a.get("val_assets") != cfg.val_assets):
        print(f"[warn] Model 1 used seed {a.get('seed')} / val_assets {a.get('val_assets')} but this run uses {cfg.seed} / {cfg.val_assets}: "
              f"the validation assets differ, so M4 would be validated on assets Model 1 trained on")
    return net, dict(path=str(path), step=ck.get("step"), note=note)


def setup_prep(cfg, m1, geom, lods, tr_a, S, dev, amp):
    h_full = (geom.H / 2.0) / geom.f
    ratios = np.array([a.half_ext / h_full for a in tr_a])
    h_min = float(ratios.min() * h_full)
    cams = {r: T1.Cam(r, dev) for r in {l[0] for l in lods}}
    return Prep(cfg, m1, geom, cams, h_min, S, dev, amp)


def make_geom(cfg, dev):
    f = T1.focal_px(cfg.resolution, math.radians(cfg.fov_deg) if cfg.fov_deg else T1.fov_default())
    return T1.Geom(cfg.resolution, f, dev), f


# =============================================================================
# Modes
# =============================================================================
def run_selftest(cfg):
    dev = T1.setup_device(cfg)
    amp = False                                                            # fp32: exact identity check
    res = 256 if dev.type == "cuda" else 128
    cfg.resolution, cfg.patch, cfg.ppi, cfg.batch_size = res, 64, 2, 4
    lods = [(64, 1), (96, 1)] + ([(128, 1)] if res >= 256 else [])
    geom, f = make_geom(cfg, dev)
    h_full = (geom.H / 2.0) / geom.f
    b = {k: v.to(dev) for k, v in T1.synthetic_batch(cfg.batch_size, 3, res, f, seed=1).items()}
    b = with_gt(b, None, None, dev)
    b["loose"] = torch.zeros(cfg.batch_size, device=dev)
    m1 = T1.ImpostorNet(base=16).to(dev).eval().requires_grad_(False)     # random-init stand-in: its zero-init heads still give the warp
    cams = {r: T1.Cam(r, dev) for r in {l[0] for l in lods}}
    prep = Prep(cfg, m1, geom, cams, 0.5 * h_full, res, dev, amp)
    ok = True
    fr = prep.frame(b, lods[0])
    r0 = lods[0][0] * lods[0][1]
    shape_ok = fr["x"].shape == (cfg.batch_size, in_channels(cfg), r0, r0) and fr["gcov"].shape == (cfg.batch_size, 1, r0, r0)
    cov_ok = bool(((fr["gcov"] > 0.02) & (fr["gcov"] < 0.98)).any())
    print(f"[selftest] frame {tuple(fr['x'].shape)}  soft coverage present={cov_ok}  ", "PASS" if shape_ok and cov_ok else "FAIL")
    ok &= shape_ok and cov_ok
    pt = prep.patches(fr)
    n_edge = (edge_band(pt["gcov"], 3) > 0.05).flatten(1).any(1).float().mean().item()
    pat_ok = pt["x"].shape == (cfg.batch_size * cfg.ppi, in_channels(cfg), cfg.patch, cfg.patch) and n_edge >= 0.9
    print(f"[selftest] patches {tuple(pt['x'].shape)}: {n_edge:.0%} contain a ground-truth edge  ", "PASS" if pat_ok else "FAIL")
    ok &= pat_ok
    net = EdgeNet(in_channels(cfg), cfg.base_ch).to(dev)
    with torch.no_grad():
        o = net(fr["x"])
    d_a = (o["alpha_logit"] - fr["x"][:, 0:1] * 4.0).abs().max().item()
    d_d = (o["depth"] - (fr["x"][:, 2:3] * 0.5 + 2.5)).abs().max().item()
    id_ok = d_a < 1e-4 and d_d < 1e-5
    print(f"[selftest] identity at init (EdgeNet == Model 1 output): max |dlogit|={d_a:.1e}  max |ddepth|={d_d:.1e}  ", "PASS" if id_ok else "FAIL")
    ok &= id_ok
    print(f"[selftest] EdgeNet params: {T1.count_params(net):.3f} M")
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    first = last = None
    for _ in range(60):
        L = compute_losses(net(pt["x"]), pt["gcov"], pt["gdep"], pt["gval"], cfg)
        opt.zero_grad()
        L["total"].backward()
        opt.step()
        first = first if first is not None else L["total"].item()
        last = L["total"].item()
    fit_ok = last < first * 0.8
    print(f"[selftest] overfit 60 steps on a fixed patch batch: loss {first:.3f} -> {last:.3f}  ", "PASS" if fit_ok else "FAIL")
    ok &= fit_ok
    if dev.type == "cuda" and cfg.cuda_graph:
        net = EdgeNet(in_channels(cfg), cfg.base_ch).to(dev)
        ema, cfg.lr = T1.EMA(net, 0.99), 1e-3
        opt, graph_ok = T1.make_optimizer(net, cfg, dev, True)
        if not graph_ok:
            print("[selftest] CUDA graph: no capturable AdamW  FAIL")
            ok = False
        else:
            try:
                gs = EdgeGraphs(net, ema, opt, cfg, prep, lods, dev, False, b)
                losses = []
                for i in range(30):
                    T1.set_lr(opt, 1e-3)
                    fin = gs.step(b, lods[i % len(lods)])
                    losses.append(fin)
                run = gs.read_run()
                g_ok = all(losses) and all(math.isfinite(v) for v in run.values())
                print(f"[selftest] CUDA graphs: 30 steps, all finite={g_ok}, running loss {run.get('total', NAN):.3f}  ", "PASS" if g_ok else "FAIL")
                ok &= g_ok
            except Exception as e:  # noqa
                print(f"[selftest] CUDA graph capture failed ({type(e).__name__}: {e})  FAIL")
                ok = False
    print("[selftest] overall:", "PASS" if ok else "FAIL")
    return bool(ok)


def run_validate(cfg):
    assets = build_assets(cfg)
    usable, val_a, tr_a = split_assets(cfg, assets)
    print(f"[data] {len(usable)} usable assets; Model 1's held-out (validation) assets: {[a.name for a in val_a]}")
    try:
        _, info = load_m1(cfg, torch.device("cpu"))
        print(f"[model] Model 1 checkpoint OK: {info['path']} ({info['note']})")
    except SystemExit:
        raise
    except Exception as e:  # noqa
        fail(f"cannot load the Model 1 checkpoint: {type(e).__name__}: {e}")
    S = cfg.gt_res if cfg.gt_pack else cfg.resolution
    lods = parse_lods(cfg.lods or AUTO_LODS, S, cfg.patch, cfg.resolution, strict=bool(cfg.lods))
    print(f"[data] ground-truth resolution {S} px ({'--gt_pack' if cfg.gt_pack else 'the binary 256 px mask: no soft alpha above ~128 px'}); LODs {lods}")
    if not cfg.gt_pack:
        return True
    pack, good = EdgePack(norm_path(cfg.gt_pack), S), 0
    for a in usable:
        why = pack.problem(a)
        tag = "val" if a in val_a else "train"
        if why:
            print(f"[data] {a.name:9s} ({tag:5s}) not usable: {why}")
            continue
        pack.open(a)
        iou, dd = check_pack_asset(pack, a, cfg)
        ok = iou >= 0.95 and not (dd > 0.02)
        good += ok
        print(f"[data] {a.name:9s} ({tag:5s}) IoU={iou:.3f} depth diff={dd:.4f} R  {'OK' if ok else 'SUSPICIOUS'}")
    print(f"[validate] {good}/{len(usable)} assets have a consistent edge-GT pack; held-out with a pack: "
          f"{[a.name for a in val_a if pack.problem(a) is None]}")
    return good > 0


def run_bench(cfg):
    dev = T1.setup_device(cfg)
    amp = dev.type == "cuda" and not cfg.no_amp
    res = cfg.resolution
    geom, f = make_geom(cfg, dev)
    lods = parse_lods(cfg.lods or AUTO_LODS, res, cfg.patch, res, strict=False)         # synthetic GT is at the source resolution
    b = {k: v.to(dev) for k, v in T1.synthetic_batch(cfg.batch_size, 3, res, f, seed=2).items()}
    b = with_gt(b, None, None, dev)
    b["loose"] = torch.zeros(cfg.batch_size, device=dev)
    m1 = T1.ImpostorNet(base=32).to(dev).eval().requires_grad_(False)      # random weights: timing only
    prep = setup_prep(cfg, m1, geom, lods, [type("A", (), {"half_ext": (res / 2) / f})()], res, dev, amp)
    net = EdgeNet(in_channels(cfg), cfg.base_ch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=dev.type == "cuda")
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    print(f"[bench] EdgeNet {T1.count_params(net):.3f} M params, batch {cfg.batch_size} frames x {cfg.ppi} patches of {cfg.patch} px, amp={amp}")
    for lod in lods:
        for i in range(13):
            if i == 3:
                sync()
                t0 = time.time()
            pt = prep(b, lod)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                o = net(pt["x"])
            L = compute_losses(o, pt["gcov"], pt["gdep"], pt["gval"], cfg)
            opt.zero_grad(set_to_none=True)
            L["total"].backward()
            opt.step()
        sync()
        print(f"[bench] LOD {lod[0]}:{lod[1]} -> {lod[0] * lod[1]} px: train step {(time.time() - t0) / 10 * 1000:.0f} ms (prepare + Model 1 + M4)")
    net.eval()
    with torch.no_grad():
        for r in (64, 128, 256, 512, 1024):
            x = torch.randn(1, in_channels(cfg), r, r, device=dev)
            for _ in range(3):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    net(x)
            sync()
            t0 = time.time()
            for _ in range(10):
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    net(x)
            sync()
            print(f"[bench] EdgeNet inference, one {r}x{r} frame (PyTorch eager): {(time.time() - t0) / 10 * 1000:.2f} ms")


def run_train(cfg):
    dev = T1.setup_device(cfg)
    amp = dev.type == "cuda" and not cfg.no_amp
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.cpu_threads))
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # --- training_controller: pause method, SQLite log columns, dashboard layout (same wiring as the impostor script) ----
    pause_requested = threading.Event()

    def pause():
        print("[pause] pause method called: finishing the current step, then storing a checkpoint")
        pause_requested.set()

    if not tc.register_pause(pause):
        print("[log] not started by the controller: /pause cannot reach this script")
    print(f"[log] experiment #{tc.init_log(*LOG_COLUMNS)}")
    tc.init_training_dashboard(*[x for widget in DASH_WIDGETS for x in widget])
    tc.update_hero_text("Preparing run: calibrating assets and loading data...")
    try:
        print(f"[checkpoint] folder: {tc.checkpoint_dir()}")
    except RuntimeError:
        pass
    tc.test(f"Edge refiner (re4edge) training: {cfg.steps} steps, batch {cfg.batch_size}x{cfg.accum} frames x {cfg.ppi} patches, lr {cfg.lr}")

    # --- assets, split, edge ground truth --------------------------------------------------------------------------
    assets = build_assets(cfg)
    usable, val_a, tr_a = split_assets(cfg, assets)
    print(f"[data] train assets={len(tr_a)}  val assets (held out by Model 1 too)={[a.name for a in val_a]}")
    pack, S = None, cfg.resolution
    if cfg.gt_pack:
        pack, S = EdgePack(cfg.gt_pack, cfg.gt_res), cfg.gt_res
        why = {a.name: pack.problem(a) for a in tr_a + val_a}
        skipped = [(n, w) for n, w in why.items() if w]
        if skipped:
            print(f"[data] {len(skipped)} assets without a usable edge-GT pack are skipped, e.g. "
                  + "; ".join(f"{n}: {w}" for n, w in skipped[:4]))
        tr_a, val_a = [a for a in tr_a if not why[a.name]], [a for a in val_a if not why[a.name]]
        if not val_a:
            fail("none of Model 1's held-out assets has an edge-GT pack; build them first (--mode build_gt, render those assets at high resolution)")
        if len(tr_a) < 2:
            fail(f"only {len(tr_a)} training assets have an edge-GT pack (need at least 2)")
        for a in tr_a + val_a:
            pack.open(a)
        print(f"[data] edge GT pack: {len(tr_a)} train + {len(val_a)} val assets at {S} px")
    else:
        print("[data] no --gt_pack: soft targets come from the binary 256 px mask (meaningful up to roughly 128 px only)")
    lods = parse_lods(cfg.lods or AUTO_LODS, S, cfg.patch, cfg.resolution, strict=bool(cfg.lods))
    print(f"[data] LODs (r_in:scale -> r_out): " + ", ".join(f"{a}:{s}->{a * s}" for a, s in lods))

    src = None
    try:
        src = Source(cfg, dev, tr_a, pack)
        val = ValSource(cfg, dev, val_a, pack)
        print(f"[data] val samples={val.n_samples} (resident in {dev.type})")
        geom, _ = make_geom(cfg, dev)
        m1, m1_info = load_m1(cfg, dev)
        print(f"[model] Model 1 (frozen, {cfg.m1_weights}): {m1_info['note']}")
        prep = setup_prep(cfg, m1, geom, lods, tr_a, S, dev, amp)
        model = EdgeNet(in_channels(cfg), cfg.base_ch).to(dev)
        ema = T1.EMA(model, cfg.ema)
        use_graph = cfg.cuda_graph
        if use_graph:
            why_not = graph_blockers(cfg, dev)
            if why_not:
                print(f"[warn] --cuda_graph disabled: {why_not}")
                use_graph = False
        opt, graph_ok = T1.make_optimizer(model, cfg, dev, use_graph)
        use_graph = use_graph and graph_ok
        print(f"[model] EdgeNet {T1.count_params(model):.3f} M params  amp={amp}  batch={cfg.batch_size}x{cfg.accum} frames x {cfg.ppi} patches of {cfg.patch} px")
        fwd = torch.compile(model) if cfg.compile else model

        step, best = 0, 1e9                                  # best = lowest val alpha_edge_l1 + depth_edge_l1
        if cfg.resume or cfg.resume_from:
            ck_path = cfg.resume_from or tc.latest_checkpoint()
            if ck_path:
                try:
                    ck = torch.load(ck_path, map_location=dev, weights_only=False)
                    model.load_state_dict(ck["model"])
                    ema.model.load_state_dict(ck["ema"])
                    opt.load_state_dict(ck["opt"])
                except Exception as e:  # noqa
                    fail(f"cannot resume from {ck_path}: {type(e).__name__}: {e}")
                step, best = ck["step"], ck.get("best", best)
                if use_graph:
                    T1.norm_graph_lr(opt, dev)
                print(f"[log] resuming from {ck_path}: continuing after step {step}")
            else:
                print("[log] --resume was given but there is no checkpoint; starting at step 0")
        else:
            previous = tc.latest_checkpoint()
            if previous:
                print(f"[checkpoint] newest stored checkpoint (could resume from it): {previous}")

        last_saved_step = step
        last_loss, last_val = NAN, NAN
        ckpt_tmp = out / "_checkpoint_tmp.pt"

        def save_ckpt(is_best, why_):
            """Hand a checkpoint to the controller, which applies the keep_last / keep_every / best / size rules."""
            nonlocal last_saved_step
            torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(), step=step, best=best,
                            args=vars(cfg), m1=m1_info), ckpt_tmp)
            metrics = {"loss": last_loss, "val_score": last_val}
            try:
                stored = tc.save_checkpoint_file(str(ckpt_tmp), is_best, step=step, move_file=True,
                                                 metrics={k: v for k, v in metrics.items() if math.isfinite(v)})
            finally:
                ckpt_tmp.unlink(missing_ok=True)
            last_saved_step = step
            print(f"[checkpoint] step {step} ({why_}{', best' if is_best else ''}): "
                  + (f"stored {stored}" if stored else "not stored (checkpoint settings)"))

        rng = np.random.default_rng(cfg.seed + step)
        model.train()
        t0, n_img, run = time.time(), 0, {}
        th0 = time.thread_time()
        skipped_steps, sec_per_step = 0, NAN
        finite_flag = T1.FiniteFlag(dev)
        step_hist, sleep_note = deque(maxlen=64), False
        dash = {name: NAN for name, _ in DASH_WIDGETS}
        tc.update_hero_text(f"Resuming at step {step}/{cfg.steps}..." if step else "Starting training...")
        pick = lambda: lods[int(rng.integers(len(lods)))]

        graphs = None
        if use_graph:
            try:
                t_cap = time.time()
                graphs = EdgeGraphs(model, ema, opt, cfg, prep, lods, dev, amp, src.next_batch())
                print(f"[graph] CUDA graphs captured in {time.time() - t_cap:.1f}s ({len(lods)} prepare graphs + 2 training graphs; "
                      f"a step = 3 graph launches + 1 blocking sync)")
            except Exception as e:  # noqa - fall back to the normal loop, never lose the run
                print(f"[warn] CUDA graph capture failed ({type(e).__name__}: {e}); using the normal loop")
                opt.zero_grad(set_to_none=True)
                graphs = None
        print(f"[train] loop: {'CUDA graphs' if graphs is not None else 'eager'}, finite-gradient check via blocking event, "
              f"step_sleep_ms={cfg.step_sleep_ms} (max {cfg.max_sleep_frac:.0%} of the step time)")
        try:
            while step < cfg.steps and not pause_requested.is_set():
                t_step0 = time.perf_counter()
                T1.set_lr(opt, T1.cosine_lr(step, cfg))
                if graphs is not None:
                    finite = graphs.step(src.next_batch(), pick())
                    n_img += cfg.batch_size
                else:
                    for _ in range(cfg.accum):
                        pt = prep(src.next_batch(), pick(), rng if cfg.view_dropout > 0 else None)
                        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                            o = fwd(pt["x"])
                        L = compute_losses(o, pt["gcov"], pt["gdep"], pt["gval"], cfg)
                        (L["total"] / cfg.accum).backward()
                        n_img += cfg.batch_size
                        for k, v in L.items():
                            run[k] = run.get(k, 0.0) + v.detach() / (cfg.accum * cfg.log_every)    # stays on the GPU, no per-step sync
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                    finite = finite_flag(torch.isfinite(gn))
                    if finite:
                        opt.step()
                    opt.zero_grad(set_to_none=True)
                    ema.update(model)
                if not finite:
                    skipped_steps += 1
                    if skipped_steps <= 5 or skipped_steps % 50 == 0:
                        print(f"[error] step {step + 1}: non-finite gradient norm, optimizer step skipped ({skipped_steps} so far)")
                step += 1
                step_hist.append(time.perf_counter() - t_step0)
                if cfg.step_sleep_ms > 0:
                    sleep_s = cfg.step_sleep_ms / 1000.0
                    if len(step_hist) >= 10:
                        median_step = sorted(step_hist)[len(step_hist) // 2]
                        cap = cfg.max_sleep_frac * median_step
                        if cap < sleep_s:
                            if not sleep_note:
                                print(f"[train] --step_sleep_ms {cfg.step_sleep_ms:g} clamped to {cap * 1000:.1f} ms "
                                      f"({cfg.max_sleep_frac:.0%} of the {median_step * 1000:.0f} ms median step; see --max_sleep_frac)")
                                sleep_note = True
                            sleep_s = cap
                    time.sleep(sleep_s)
                src.after_step()
                row = None
                if step % cfg.log_every == 0:
                    run = graphs.read_run() if graphs is not None else {k: float(v) for k, v in run.items()}
                    window = max(time.time() - t0, 1e-9)
                    main_cpu = 100.0 * (time.thread_time() - th0) / window
                    ips, cur_lr = n_img / window, float(opt.param_groups[0]["lr"])
                    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                    sec_per_step = window / cfg.log_every
                    print(f"[train] step {step:6d} " + " ".join(f"{k}={v:.4f}" for k, v in run.items())
                          + f" | lr={cur_lr:.2e} {ips:.1f} img/s vram={mem:.2f}G | {sec_per_step * 1000:.0f} ms/step, "
                            f"trainer-thread CPU {main_cpu:.0f}%")
                    row = dict(train_step=step, loss=run.get("total", NAN), lr=cur_lr, img_per_s=ips, vram_gb=mem)
                    for k in ("bce", "a_l1", "depth", "grad", "dgrad"):
                        row[k] = run.get(k, NAN)
                    last_loss = row["loss"]
                    if not math.isfinite(last_loss):
                        print(f"[error] step {step}: the loss is {last_loss}; training has probably diverged")
                    run, t0, n_img = {}, time.time(), 0
                    th0 = time.thread_time()
                if step % cfg.val_every == 0 or step == cfg.steps:
                    m, per_lod = evaluate(ema.model, prep, val, cfg, lods, amp, cfg.val_batches, out / "samples" / f"step{step:06d}.png")
                    for (r_in, sc), mm in per_lod.items():
                        print(f"[val] step {step} lod {r_in}:{sc}->{r_in * sc} alpha_edge_l1 {mm['alpha_edge_l1']:.4f} "
                              f"(bilin {mm['bilin_alpha_edge_l1']:.4f}, sharp {mm['sharp_alpha_edge_l1']:.4f}) | "
                              f"iou {mm['iou']:.3f} (bilin {mm['bilin_iou']:.3f}, sharp {mm['sharp_iou']:.3f}) | "
                              f"depth_edge_l1 {mm['depth_edge_l1']:.4f} (bilin {mm['bilin_depth_edge_l1']:.4f})")
                    print(f"[val] step {step} mean over LODs: " + " ".join(f"{k}={v:.4f}" for k, v in m.items()))
                    row = row if row is not None else dict(train_step=step)
                    row.update(val_alpha_edge_l1=m["alpha_edge_l1"], val_iou=m["iou"], val_depth_l1=m["depth_l1"],
                               val_depth_edge_l1=m["depth_edge_l1"], val_bilin_alpha_edge_l1=m["bilin_alpha_edge_l1"],
                               val_bilin_iou=m["bilin_iou"], val_sharp_alpha_edge_l1=m["sharp_alpha_edge_l1"],
                               val_sharp_iou=m["sharp_iou"], val_bilin_depth_l1=m["bilin_depth_l1"])
                    last_val = m["alpha_edge_l1"] + m["depth_edge_l1"]
                    if last_val < best:
                        best = last_val
                        save_ckpt(True, "new best validation edge error")
                if step % cfg.save_every == 0 and last_saved_step != step:
                    save_ckpt(False, "periodic")
                if row is not None:
                    tc.log(*[row.get(c, NAN) for c in LOG_COLUMNS])
                    dash.update({k: v for k, v in row.items() if k in dash})
                    tc.update_training_dashboard(*[dash[name] for name, _ in DASH_WIDGETS])
                    hero = f"Training at step {step}/{cfg.steps}, loss {last_loss:.4f}"
                    if math.isfinite(last_val):
                        hero += f", val edge error {last_val:.4f}"
                    tc.update_hero_text(hero + f", ETA {fmt_eta((cfg.steps - step) * sec_per_step)}")
        except KeyboardInterrupt:
            print("[log] interrupted (Ctrl+C): storing a checkpoint before exiting")
            raise
        except Exception:
            tc.update_hero_text(f"Failed at step {step}")
            print(f"[error] training failed at step {step}")
            raise
        finally:
            if step > last_saved_step:
                try:
                    save_ckpt(False, "final")
                except Exception as e:  # noqa - never hide the original error
                    print(f"[error] could not store the final checkpoint: {type(e).__name__}: {e}")
    finally:
        if src is not None:
            src.close()

    if pause_requested.is_set() and step < cfg.steps:
        tc.update_hero_text(f"Paused at step {step}/{cfg.steps}, loss {last_loss:.4f}")
        print(f"[pause] paused at step {step}; /resume continues from the stored checkpoint")
        return
    best_txt = f"{best:.4f}" if best < 1e8 else "n/a"
    tc.update_hero_text(f"Finished: {step} steps, loss {last_loss:.4f}, best val edge error {best_txt}")
    print(f"[log] training finished at step {step}")
    tc.test(f"Edge refiner training finished at step {step}; best validation alpha+depth edge error {best_txt}")


def main():
    cfg = parse_args()
    try:                      # panels only update live if every line is flushed (stdout is a pipe under /run_script)
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except (AttributeError, ValueError):
        pass
    global tc
    if cfg.mode == "train" and tc is None:
        tc = T1.StandaloneTC(norm_path(cfg.out_dir))
        print("[warn] training_controller is not importable (normal under WSL2): running standalone, "
              "see STANDALONE in the module docstring")
    for k in ("data_root", "out_dir", "calib_from", "m1_ckpt", "gt_pack", "hires_root", "cache_dir", "resume_from"):
        if getattr(cfg, k, None):
            setattr(cfg, k, norm_path(getattr(cfg, k)))
    cfg.k_max = 3             # Model 1 always runs with its 3 bracketing views here (the shared data classes read k_max)
    if os.name == "posix" and cfg.data_root.startswith("/mnt/") and cfg.mode in ("train", "validate", "build_gt"):
        print("[warn] data_root is on a Windows drive (/mnt/...): the PNG/NPY reads go through the slow 9p bridge. With --data_mode gpuzstd "
              "only poses, calibration and the validation assets are read from it; otherwise copy the renders to ext4.")
    for k in ("gt_pack", "hires_root"):
        if os.name == "posix" and (getattr(cfg, k) or "").startswith("/mnt/") and cfg.mode == "train" and k == "gt_pack":
            print("[warn] --gt_pack is on a Windows drive (/mnt/...): per-step reads go through the slow 9p bridge; copy it to ext4.")
    if cfg.resolution % 8:
        fail("--resolution must be divisible by 8")
    if cfg.patch < 16 or cfg.ppi < 1:
        fail("--patch must be >= 16 and --ppi >= 1")
    try:
        ok = {"train": run_train, "validate": run_validate, "bench": run_bench, "selftest": run_selftest,
              "build_gt": run_build_gt}[cfg.mode](cfg)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        print(f"[error] --mode {cfg.mode} failed: {type(e).__name__}: {e}")
        raise
    if ok is False:           # selftest / validate / build_gt report their own failures; a non-zero exit code marks the run as failed
        sys.exit(1)


if __name__ == "__main__":
    main()
