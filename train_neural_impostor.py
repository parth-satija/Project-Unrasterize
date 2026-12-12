"""
train_neural_impostor.py
========================
Geometry-guided neural impostor: given the 3 (optionally 6) source views that
bracket a query direction (spherical Delaunay triangle over the Fibonacci view
set) it renders the object from that direction as a G-buffer-style output:
colour, world normal, depth and alpha.

Pipeline per sample
  1. select views: spherical Delaunay triangle containing the query (+ optional
     3 opposite vertices across the edges  ->  K=6)
  2. warp (non-learned, differentiable-free, under no_grad): forward-splat the
     source depths into the target camera (z-buffered), close small holes, then
     backward-sample colour / normal / mask from each source with a visibility
     test against the source depth
  3. blend (learned): small U-Net predicts per-view softmax blend weights + a
     hole slot, a small residual, alpha and refined depth

Conventions (derived from blender_render_asset.py, verified by `--mode validate`)
  * Blender camera: looks down -Z, +Y up, +X right (OpenGL style). Roll comes
    from track-quat with world +Z as up.
  * pose["vec"][4:7]  = camera look direction (world)
    pose["vec"][7:10] = camera position / R   (R = re-measured scene radius,
                        NOT stored; camera distance is always 2.5 R)
  * Depth is z-depth in world units (not ray distance), background = 1e10.
    It is divided by a per-asset scale R, recovered here by cross-view
    reprojection (see Asset.calibrate), so everything downstream is in R units.
  * FOV is fit in the renderer as 2*asin(1.15/2.5) = 54.8 deg (square frame).
  * Normal PNG: (n+1)/2.  The Blender pass may be world- or camera-space; the
    validator detects which from cross-view consistency and the dataset
    converts camera-space normals to world space automatically.

Usage (Windows, from D:\\project)
  python train_neural_impostor.py --mode selftest      # geometry + training smoke test, no data needed
  python train_neural_impostor.py --mode validate      # audit renders, writes validation_report.json
  python train_neural_impostor.py --mode bench         # VRAM / speed / latency on synthetic data
  python train_neural_impostor.py --mode train         # train (reports to the training_controller if importable, else standalone)

Requirements: torch (CUDA 12.8+ build for RTX 50-series / Blackwell), numpy,
scipy, pillow. Optional: lpips (perceptual loss; silently disabled if missing).

TRAINING CONTROLLER
-------------------
--mode train reports to the training_controller (python_sample.py in that project is the API
reference). Add the script once, then drive everything from the controller REPL:

    /add_scripts impostor D:\\project\\train_neural_impostor.py
    /open_script impostor
    /add_config quick --steps 2000 --val_every 500 --save_every 500
    /run_script quick                # starts in the background and returns at once

Watch it live (q / Esc / Ctrl+C closes a view and returns to the REPL):

    /dashboard training              # loss, validation PSNR / normal error / IoU, lr, img/s, VRAM, ETA
    /panel train                     # [train] lines: running loss terms every --log_every steps
    /panel val                       # [val] lines: validation metrics incl. the warp baselines
    /panel checkpoint                # [checkpoint] lines: what was stored, and why
    /panel data                      # dataset sizes, VRAM chunk swaps, data stalls
    /panel error                     # skipped steps, divergence, failures (red)
    /graph 1 loss + val_psnr_fg      # SQLite log of experiment 1 (x defaults to time)
    /graph 1,2 loss train_step       # overlay a paused run and its resume

The other modes print through the same panels, e.g. /add_config selftest --mode selftest

STANDALONE (e.g. WSL2, no venv, no controller)
----------------------------------------------
If training_controller cannot be imported, --mode train falls back to a built-in stand-in: output
stays on stdout, metrics go to <out_dir>/metrics.jsonl, checkpoints to <out_dir>/ckpt_last.pt and
ckpt_best.pt, and pause is  kill -USR1 <pid>  (the pid is printed). --resume (or --resume_from)
continues from ckpt_last.pt. Only torch, numpy, scipy and pillow are needed.

COOL / FAST PATH (WSL2, RTX laptop)
-----------------------------------
What keeps a CPU core hot in the normal loop is the trainer thread: thousands of kernel launches per step and a
spin-wait for the GPU. The finite-gradient check now waits on a blocking CUDA event (the thread sleeps), and the
[train] line shows `trainer-thread CPU xx%` so the effect is visible. Optional flags:

    --step_sleep_ms 25      real idle time per step; never more than --max_sleep_frac (30%) of the median step
    --cuda_graph            capture the step as 2 CUDA graphs (needs --accum 1 --k_max 3 --view_dropout 0, no --compile);
                            falls back to the normal loop if capture fails. Compare the first 200 steps' loss with and
                            without it before trusting a long run.
    --data_mode gpuzstd     whole training set compressed in VRAM, decoded per step with nvCOMP, batches sampled from
                            ALL assets. Build the cache once (low priority, parallel, self-checked). The converter runs
                            on Windows too, straight from the renders on D: (see convert_gpu_cache.py), and WSL can read
                            the .gzc files over /mnt/d at start-up, so the PNGs never need copying:

        python convert_gpu_cache.py --data_root ~/data/assets2 --out_dir ~/runs/impostor --cache_dir ~/data/impostor_gpucache
        python train_neural_impostor.py --data_root ~/data/assets2 --out_dir ~/runs/impostor --data_mode gpuzstd \
            --cache_dir ~/data/impostor_gpucache --step_sleep_ms 25 --cuda_graph

    Needs: pip install zstandard nvidia-nvcomp-cu12. Validation assets still come from the PNGs.
    The cache bakes depth/R: after a recalibration re-run convert_gpu_cache.py (only changed assets are redone with
    --only_missing).

SQLite log (tc.init_log): one row every --log_every steps plus one at every validation; NaN means
not measured at that row. Columns: train_step, loss (= total), comp, fg, alpha, depth, normal,
grad, lpips, lr, img_per_s, vram_gb, val_psnr_fg, val_psnr, val_iou, val_depth_l1,
val_normal_deg, val_blend_psnr_fg. The /graph quantity step is the log row index (and time the
seconds since the first row), so use train_step for the real optimizer step.

CHECKPOINTS
-----------
The controller stores them (ckpt_last.pt / ckpt_best.pt are no longer written to --out_dir). A
checkpoint is the same dict as before (model, ema, opt, step, best, args). It is stored every
--save_every steps, at every new best validation PSNR(fg) (is_best) and when the run stops.
Choose what is kept, per script:

    /checkpoint_preset last_and_best
    /checkpoints                     # ID, step, best/pin flags, size, metrics
    /export_checkpoint best D:\\project\\runs\\impostor     # copy the best one out for inference

PAUSE AND RESUME
----------------
    /pause       # finishes the current step, stores a checkpoint, exits with code 0 (run = paused)
    /panel pause # follow it ([pause] lines)
    /resume      # same flags as the last /run_script plus --resume: continues from the newest checkpoint

A plain /run_script always starts at step 0 and ignores stored checkpoints. Every resume is a new
experiment and restarts the dashboard. To continue the run made before the controller existed:

    /run_script quick --resume --resume_from D:\\project\\runs\\impostor\\ckpt_last.pt
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import contextlib
import multiprocessing as mp
import queue
import random
import shutil
import signal
import sys
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage
from scipy.spatial import ConvexHull
from torch.utils.data import DataLoader, Dataset

try:                                    # selftest / validate / bench also work without the controller
    import training_controller as tc
except ImportError:
    tc = None

BG_DEPTH = 1e5          # renderer writes 1e10 for background
UP = np.array([0.0, 0.0, 1.0])
N_VIEW_CH = 13          # rgb3 nrm3 vis1 mask1 dz1 bary1 ang1 cos_t1 cos_s1
N_GLOB_CH = 5           # depth1 valid1 ray3


# =============================================================================
# training_controller glue
# =============================================================================
NAN = float("nan")
# SQLite log columns (tc.init_log). One row per --log_every steps plus one at every validation; a value
# that does not exist at that row (val_* between validations, lpips when disabled) is NaN (stored as NULL).
# `step` and `time` are reserved /graph quantities, so the optimizer step is called train_step.
LOG_COLUMNS = ["train_step", "loss", "comp", "fg", "alpha", "depth", "normal", "grad", "lpips",
               "lr", "img_per_s", "vram_gb",
               "val_psnr_fg", "val_psnr", "val_iou", "val_depth_l1", "val_normal_deg", "val_blend_psnr_fg"]
# Training dashboard widgets as (name, type): curve = history line plot, graph = bars of the latest
# values, box = latest value block. The order is the order of the values given to
# tc.update_training_dashboard. Every name is also a key of the log row, so both show the same numbers.
DASH_WIDGETS = [("loss", "curve"), ("val_psnr_fg", "curve"), ("val_normal_deg", "curve"),
                ("val_iou", "graph"), ("lr", "box"), ("img_per_s", "box"), ("vram_gb", "box")]


def fail(msg):
    """Fatal problem: show it in the red [error] panel and exit with a non-zero code (run = failed)."""
    print(f"[error] {msg}")
    raise SystemExit(1)


def fmt_eta(sec):
    if not math.isfinite(sec) or sec < 0:
        return "?"
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


class StandaloneTC:
    """Stand-in for the training_controller module when it cannot be imported (e.g. WSL2, where the
    Windows module is unusable). Same calls; metrics and checkpoints go to out_dir, pause is SIGUSR1."""

    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cols = []

    def test(self, message):
        print(f"[training_controller] {message}")

    def init_training_dashboard(self, *args):
        pass

    def update_training_dashboard(self, *values):
        pass

    def update_hero_text(self, text):
        pass

    def init_log(self, *titles):
        self.cols = list(titles)
        (self.dir / "metrics.jsonl").write_text("", encoding="utf-8")
        return 0

    def log(self, *values):
        row = {c: (v if math.isfinite(v) else None) for c, v in zip(self.cols, values)}
        with open(self.dir / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def save_checkpoint_file(self, path, is_best, step=None, metrics=None, move_file=False):
        last = self.dir / "ckpt_last.pt"
        if is_best:
            shutil.copy2(path, self.dir / "ckpt_best.pt")
        (os.replace if move_file else shutil.copy2)(path, last)
        return str(last)

    def latest_checkpoint(self):
        p = self.dir / "ckpt_last.pt"
        return str(p) if p.exists() else None

    def checkpoint_dir(self):
        return str(self.dir)

    def register_pause(self, callback):
        if not hasattr(signal, "SIGUSR1"):
            return False
        signal.signal(signal.SIGUSR1, lambda *_: callback())
        print(f"[log] standalone run: pause with  kill -USR1 {os.getpid()}  (continue later with --resume)")
        return True


def norm_path(p):
    """Accept Windows paths (D:\\x\\y) when running under WSL2/Linux -> /mnt/d/x/y."""
    p = str(p)
    if os.name == "posix" and len(p) > 2 and p[1] == ":" and p[2] in "\\/":
        return "/mnt/" + p[0].lower() + "/" + p[3:].replace("\\", "/")
    return p


# =============================================================================
# Args
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", default="train", choices=["train", "validate", "bench", "selftest"])
    p.add_argument("--data_root", default=r"D:\project\renders")
    p.add_argument("--out_dir", default=r"D:\project\runs\impostor")
    p.add_argument("--resolution", type=int, default=256, help="must be divisible by 8")
    p.add_argument("--fov_deg", type=float, default=None,
                   help="default: 2*asin(1.15/2.5) as in blender_render_asset.py")
    # model / sampling
    p.add_argument("--k_max", type=int, default=3, choices=[3, 6],
                   help="3 = triangle, 6 = triangle + 3 opposite vertices")
    p.add_argument("--p_extra", type=float, default=0.5,
                   help="when k_max=6: probability a batch uses all 6 views")
    p.add_argument("--view_dropout", type=float, default=0.0,
                   help="probability of invalidating one random source view per batch")
    p.add_argument("--vis_tol", type=float, default=0.04, help="visibility depth tolerance (R units)")
    p.add_argument("--base_ch", type=int, default=32)
    p.add_argument("--fast", action="store_true",
                   help="ONE switch for the sub-millisecond architecture (OPTIMIZATION_PLAN.md B1+B2+B3): BatchNorm instead of "
                        "GroupNorm (folds into the conv at export), pixel-unshuffle stride-2 stem, U-Net and heads at H/2, "
                        "softmax blend + residuals composed at full resolution against the full-res warp. Changes the "
                        "architecture: a --fast checkpoint only resumes with --fast (and vice versa). Stored in the checkpoint args.")
    # optimisation (defaults sized for RTX 5070 mobile, 8 GB)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2,
                   help="each worker caches decoded views in RAM (~1.4 GB for 30 assets @256)")
    p.add_argument("--data_mode", default="gpu", choices=["gpu", "loader", "gpuzstd"],
                   help="gpu = decode once into RAM, keep chunks resident in VRAM, double-buffered; "
                        "loader = old per-step DataLoader path; "
                        "gpuzstd = whole training set compressed in VRAM (zstd frames made by convert_gpu_cache.py), "
                        "decoded per step on the GPU with nvCOMP, batches sampled from all assets (needs --cache_dir)")
    p.add_argument("--cache_dir", default=None,
                   help="folder with the <asset>.gzc files from convert_gpu_cache.py (--data_mode gpuzstd; use a WSL path)")
    p.add_argument("--gpu_budget_gb", type=float, default=3.0,
                   help="VRAM for dataset chunks. If the data fits it stays resident; otherwise two slots of "
                        "budget/2 are double-buffered (train on one while the next uploads)")
    p.add_argument("--ram_budget_gb", type=float, default=8.0, help="RAM cache for decoded assets (chunked mode)")
    p.add_argument("--decode_workers", type=int, default=2, help="processes that decode PNGs ahead of time (low priority)")
    p.add_argument("--cpu_threads", type=int, default=2, help="torch CPU threads in the trainer process (the GPU does the work)")
    p.add_argument("--step_sleep_ms", type=float, default=0.0,
                   help="optional thermal throttle: sleep this long after every optimizer step (0 = off)")
    p.add_argument("--max_sleep_frac", type=float, default=0.30,
                   help="never sleep longer than this fraction of the measured median step time, so the throttle "
                        "cannot slow training down by more than ~1/(1+frac) of the speed (use a large value to disable)")
    p.add_argument("--cuda_graph", action="store_true",
                   help="capture the training step as CUDA graphs (trainer thread almost idle). Needs --accum 1, "
                        "--k_max 3, --view_dropout 0, no --compile; falls back to the normal loop if capture fails")
    p.add_argument("--chunk_steps", type=int, default=0,
                   help="optimizer steps per VRAM chunk before swapping (0 = one pass over the chunk)")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the net (needs Triton)")
    p.add_argument("--seed", type=int, default=0)
    # resolution scaling / tight crops
    p.add_argument("--multires", action="store_true",
                   help="train the TARGET camera at random resolutions (--res_set) with a tight per-asset crop (half-extent "
                        "measured from the masks); the source views stay at --resolution. Cannot be combined with --cuda_graph "
                        "(static shapes)")
    p.add_argument("--res_set", default="64,96,128,192,256",
                   help="comma list of target resolutions sampled per step with --multires (each between 16 and --resolution)")
    p.add_argument("--p_loose", type=float, default=0.3,
                   help="--multires: probability that a sample uses a random looser crop (between the tight crop and the full frame)")
    # loss weights
    p.add_argument("--w_comp", type=float, default=0.5)
    p.add_argument("--w_fg", type=float, default=1.0)
    p.add_argument("--w_alpha", type=float, default=1.0)
    p.add_argument("--w_depth", type=float, default=0.2)
    p.add_argument("--w_normal", type=float, default=0.2)
    p.add_argument("--w_grad", type=float, default=0.1)
    p.add_argument("--w_lpips", type=float, default=0.05)
    p.add_argument("--edge_w", type=float, default=4.0, help="extra BCE weight on silhouette boundary")
    p.add_argument("--fg_perceptual", action="store_true",
                   help="sharper-RGB loss set: LPIPS on the foreground only (rgb composited on the GROUND-TRUTH mask, so alpha and "
                        "the white background no longer dilute it), + multi-scale gradient loss + extra L1 on the inner silhouette rim. "
                        "Off = the previous losses, bit for bit. Pair with a higher --w_lpips (try 0.2-0.3).")
    p.add_argument("--w_msgrad", type=float, default=0.1, help="--fg_perceptual: weight of the 3-scale foreground gradient loss")
    p.add_argument("--rim_w", type=float, default=1.0, help="--fg_perceptual: weight of the extra L1 on the inner rim (3 px band inside the silhouette)")
    p.add_argument("--halo_w", type=float, default=1.0,
                   help="--fg_perceptual: weight of the L1 that ties rgb in a 5 px band OUTSIDE the silhouette to the nearest object colour "
                        "(removes the bright edge fringe that shows as glow on non-white backgrounds); 0 disables")
    p.add_argument("--bg", type=float, nargs=3, default=[1.0, 1.0, 1.0],
                   help="background colour of the renders (current renders: white)")
    # data / validation
    p.add_argument("--val_assets", type=int, default=3)
    p.add_argument("--val_stride", type=int, default=5, help="use every Nth view of val assets")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=40)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--resume", action="store_true",
                   help="continue from the newest checkpoint stored by the controller (added by /resume)")
    p.add_argument("--resume_from", default=None,
                   help="continue from this .pt file instead (e.g. a ckpt_last.pt from before the controller)")
    p.add_argument("--no_filter", action="store_true", help="train on assets even if the validator flags them")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--pose_resid_max", type=float, default=0.05)
    p.add_argument("--reproj_err_max", type=float, default=0.05)
    p.add_argument("--min_views", type=int, default=20)
    return p.parse_args()


# =============================================================================
# Camera / hull math (numpy)
# =============================================================================
def fov_default():
    return 2.0 * math.asin(min(1.15 / 2.5, 0.999))


def focal_px(res, fov_rad):
    return (res / 2.0) / math.tan(fov_rad / 2.0)


def camera_axes(fwd, up=UP):
    """fwd (n,3) unit look directions -> rot (n,3,3) with columns = camera x,y,z
    axes in world (Blender: track -Z to fwd, Y toward world up), and a flag for
    views whose roll is ambiguous (camera exactly on the pole)."""
    fwd = fwd / np.linalg.norm(fwd, axis=1, keepdims=True)
    z = -fwd
    y = up[None] - (z @ up)[:, None] * z
    ny = np.linalg.norm(y, axis=1)
    degenerate = ny < 1e-3
    y = y / np.maximum(ny, 1e-9)[:, None]
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=2), degenerate


def select_views(dirs, q, k_max):
    """dirs (m,3) unit camera directions, q (3,) unit query.
    Returns (idx[k_max] into dirs, bary[k_max], valid[k_max])."""
    hull = ConvexHull(dirs)
    A = dirs[hull.simplices]                      # (S,3,3) rows = vertices
    try:
        inv = np.linalg.inv(A)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(A)
    w = np.einsum("j,sjk->sk", q, inv)            # q = w @ A
    s = int(np.argmax(w.min(axis=1)))
    tri = hull.simplices[s]
    bw = np.clip(w[s], 0.0, None)
    bw = bw / max(bw.sum(), 1e-9)
    idx = list(tri)
    bary = list(bw)
    valid = [True] * 3
    if k_max == 6:
        for j in range(3):
            nb = hull.neighbors[s][j]
            extra = [v for v in hull.simplices[nb] if v not in tri]
            if len(extra) == 1 and extra[0] not in idx:
                idx.append(extra[0]); bary.append(0.0); valid.append(True)
            else:
                idx.append(tri[0]); bary.append(0.0); valid.append(False)
    return np.array(idx), np.array(bary, np.float32), np.array(valid)


# =============================================================================
# Image IO
# =============================================================================
def _stem(d, i):
    return str(Path(d) / f"view_{i:02d}")


def load_depth_mask(d, i, res):
    dep = np.load(_stem(d, i) + "_depth.npy").astype(np.float32)
    mk = np.array(Image.open(_stem(d, i) + "_mask.png").convert("L")) > 127
    if dep.shape[0] != res:
        dep = np.array(Image.fromarray(dep).resize((res, res), Image.NEAREST))
        mk = np.array(Image.fromarray(mk.astype(np.uint8) * 255).resize((res, res), Image.NEAREST)) > 127
    valid = mk & np.isfinite(dep) & (dep > 0) & (dep < BG_DEPTH)
    return np.where(valid, dep, 0.0).astype(np.float32), mk


def load_normal_dec(d, i, res):
    im = Image.open(_stem(d, i) + "_normal.png").convert("RGB")
    if im.size[0] != res:
        im = im.resize((res, res), Image.NEAREST)
    n = np.asarray(im, np.float32) / 255.0 * 2.0 - 1.0
    return n


# =============================================================================
# Asset: poses, calibration, validation
# =============================================================================
class Asset:
    def __init__(self, path, cfg, cache_dir):
        self.dir = Path(path)
        self.name = self.dir.name
        self.res = cfg.resolution
        self.fov = math.radians(cfg.fov_deg) if cfg.fov_deg else fov_default()
        self.f = focal_px(self.res, self.fov)
        files = sorted(self.dir.glob("view_*_pose.json"))
        self.ids = np.array([int(p.name.split("_")[1]) for p in files])
        poses = [json.load(open(p))["vec"] for p in files]
        v = np.array(poses, np.float64)
        self.pos = v[:, 7:10]
        self.fwd = v[:, 4:7]
        self.rot, self.degenerate = camera_axes(self.fwd)
        self.dirs = self.pos / np.linalg.norm(self.pos, axis=1, keepdims=True)
        self.keep = ~self.degenerate
        self.report = {}
        self.R = 1.0
        self.normal_space = "world"
        cache = Path(cache_dir) / f"{self.name}.json"
        self.half_ext = None
        if cache.exists() and not cfg.recalibrate:
            c = json.load(open(cache))
            self.R, self.normal_space, self.report = c["R"], c["normal_space"], c["report"]
            self.half_ext = c.get("half_ext")
        else:
            self.calibrate(cfg)
        if self.half_ext is None:               # new asset, or a calibration cache from before the crop size existed
            self.half_ext = self.measure_extent()
            cache.parent.mkdir(parents=True, exist_ok=True)
            json.dump({"R": self.R, "normal_space": self.normal_space, "report": self.report,
                       "half_ext": self.half_ext}, open(cache, "w"), indent=1)
        self.ok = self.report.get("ok", False)

    def measure_extent(self, margin=1.03):
        """Tangent-space half-extent of the foreground over ALL kept views = the tight crop half-size h of this asset
        (a target camera frame spans +-h; the full frame is tan(fov/2))."""
        h_full = math.tan(self.fov / 2)
        e, n = 0.0, 1
        for i in self.ids[self.keep]:
            mk = np.array(Image.open(_stem(self.dir, i) + "_mask.png").convert("L")) > 127
            if not mk.any():
                continue
            n = mk.shape[0]
            ys, xs = np.nonzero(mk)
            e = max(e, float(np.abs(xs + 0.5 - n / 2).max()), float(np.abs(ys + 0.5 - n / 2).max()))
        return float(min(h_full, (e + 0.5) / (n / 2) * h_full * margin)) if e > 0 else float(h_full)

    # -- calibration ---------------------------------------------------------
    def _sample(self, i, rng, n=3000):
        depth, mask = load_depth_mask(self.dir, self.ids[i], self.res)
        ys, xs = np.nonzero(depth > 0)
        if len(ys) < 100:
            return None
        sel = rng.choice(len(ys), min(n, len(ys)), replace=False)
        ys, xs = ys[sel], xs[sel]
        return dict(i=i, depth=depth, mask=depth > 0, ys=ys, xs=xs, d0=depth[ys, xs].astype(np.float64))

    def _match(self, si, sj, R):
        H = W = self.res
        cx = cy = self.res / 2
        d = si["d0"] / R
        u, v = si["xs"] + 0.5, si["ys"] + 0.5
        cam = np.stack([(u - cx) / self.f * d, -(v - cy) / self.f * d, -d], 1)
        world = self.pos[si["i"]] + cam @ self.rot[si["i"]].T
        cj = (world - self.pos[sj["i"]]) @ self.rot[sj["i"]]
        dj = -cj[:, 2]
        ok = dj > 1e-3
        dj_s = np.where(ok, dj, 1.0)
        ix = np.floor(cx + self.f * cj[:, 0] / dj_s).astype(int)
        iy = np.floor(cy - self.f * cj[:, 1] / dj_s).astype(int)
        ok &= (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        ixc, iyc = ix.clip(0, W - 1), iy.clip(0, H - 1)
        ds = sj["depth"][iyc, ixc] / R
        ok &= sj["mask"][iyc, ixc] & (ds > 0)
        return ok, np.abs(dj - ds), ixc, iyc

    def _score(self, pairs, R):
        errs = []
        for si, sj in pairs:
            ok, err, _, _ = self._match(si, sj, R)
            if ok.sum() >= 30:
                errs.append(np.percentile(err[ok], 40))
        return float(np.mean(errs)) if errs else float("nan")

    def calibrate(self, cfg):
        rng = np.random.default_rng(0)
        n = len(self.ids)
        rep = {"n_views": int(n), "n_degenerate": int(self.degenerate.sum())}
        flags = []
        if n < cfg.min_views:
            flags.append(f"only {n} views")
        # 1. common look-at point c' (R units): least-squares ray intersection
        P = np.eye(3)[None] - self.fwd[:, :, None] * self.fwd[:, None, :]
        c = np.linalg.lstsq(P.sum(0), (P @ self.pos[:, :, None]).sum(0)[:, 0], rcond=None)[0]
        resid = np.linalg.norm((P @ (c - self.pos)[:, :, None])[:, :, 0], axis=1)
        rep["look_at"] = c.round(4).tolist()
        rep["pose_resid_rms"] = float(np.sqrt((resid ** 2).mean()))
        if rep["pose_resid_rms"] > cfg.pose_resid_max:
            flags.append(f"pose rays do not converge (rms {rep['pose_resid_rms']:.3f})")
        # 2. initial scale from median foreground depth / distance to c'
        cand = np.flatnonzero(self.keep)
        pick = cand[np.linspace(0, len(cand) - 1, min(12, len(cand))).astype(int)]
        samples = {}
        for i in pick:
            s = self._sample(i, rng)
            if s is not None:
                samples[i] = s
        ests = [np.median(s["d0"]) / max((c - self.pos[i]) @ self.fwd[i], 1e-3) for i, s in samples.items()]
        if not ests:
            self.R = 1.0
            rep.update(ok=False, flags=flags + ["no foreground pixels"])
            self.report = rep
            return
        R0 = float(np.median(ests))
        # 3. refine scale by cross-view reprojection consistency
        pairs = []
        keys = list(samples)
        for i in keys:
            others = [j for j in cand if j != i]
            j = others[int(np.argmax(self.dirs[others] @ self.dirs[i]))]
            sj = samples.get(j) or self._sample(j, rng)
            if sj is not None:
                samples[j] = sj
                pairs.append((samples[i], sj))
        grid = R0 * np.exp(np.linspace(math.log(0.4), math.log(2.5), 49))
        scores = [self._score(pairs, R) for R in grid]
        if np.all(np.isnan(scores)):
            self.R = R0
            rep.update(ok=False, flags=flags + ["reprojection scoring failed"], R0=R0)
            self.report = rep
            return
        Rb = grid[int(np.nanargmin(scores))]
        fine = Rb * np.linspace(0.92, 1.08, 17)
        fs = [self._score(pairs, R) for R in fine]
        self.R = float(fine[int(np.nanargmin(fs))])
        rep["R0"], rep["R"] = R0, self.R
        rep["reproj_err"] = float(np.nanmin(fs))
        if rep["reproj_err"] > cfg.reproj_err_max:
            flags.append(f"high reprojection error {rep['reproj_err']:.3f} (pose / depth convention?)")
        # 4. normal space (world vs camera) from matched surface points
        aw, ac = [], []
        for si, sj in pairs:
            ok, err, ixc, iyc = self._match(si, sj, self.R)
            ok &= err < 0.04
            if ok.sum() < 20:
                continue
            ni = load_normal_dec(self.dir, self.ids[si["i"]], self.res)[si["ys"][ok], si["xs"][ok]]
            nj = load_normal_dec(self.dir, self.ids[sj["i"]], self.res)[iyc[ok], ixc[ok]]
            ni /= np.linalg.norm(ni, axis=1, keepdims=True) + 1e-6
            nj /= np.linalg.norm(nj, axis=1, keepdims=True) + 1e-6
            aw.append(np.degrees(np.arccos(np.clip((ni * nj).sum(1), -1, 1))))
            wi, wj = ni @ self.rot[si["i"]].T, nj @ self.rot[sj["i"]].T
            ac.append(np.degrees(np.arccos(np.clip((wi * wj).sum(1), -1, 1))))
        if aw:
            mw, mc = float(np.median(np.concatenate(aw))), float(np.median(np.concatenate(ac)))
            rep["normal_angle_world_deg"], rep["normal_angle_camera_deg"] = mw, mc
            self.normal_space = "world" if mw <= mc else "camera"
            if min(mw, mc) > 25:
                flags.append("normals inconsistent across views in both hypotheses")
        # 5. per-view sanity
        fg, border, mism = [], [], []
        for i in pick:
            depth, mask = load_depth_mask(self.dir, self.ids[i], self.res)
            fg.append(mask.mean())
            border.append(bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()))
            mism.append(float(((depth > 0) != mask).mean()))
        rep.update(fg_frac_mean=float(np.mean(fg)), border_touch_frac=float(np.mean(border)),
                   depth_mask_mismatch=float(np.mean(mism)), normal_space=self.normal_space)
        if not (0.005 < rep["fg_frac_mean"] < 0.8):
            flags.append(f"foreground fraction {rep['fg_frac_mean']:.3f}")
        if rep["depth_mask_mismatch"] > 0.02:
            flags.append(f"depth/mask disagree on {rep['depth_mask_mismatch']:.3f} of pixels")
        rep["flags"] = flags
        rep["ok"] = len(flags) == 0
        self.report = rep


# =============================================================================
# Dataset (leave-one-out targets; K bracketing views as sources)
# =============================================================================
class ImpostorDataset(Dataset):
    def __init__(self, assets, cfg, stride=1):
        self.assets, self.cfg, self.res = assets, cfg, cfg.resolution
        self.items = []
        for a, asset in enumerate(assets):
            kept = np.flatnonzero(asset.keep)
            for v in kept[::stride]:
                self.items.append((a, int(v)))
        self.cache = {}

    def __len__(self):
        return len(self.items)

    def view(self, a, i):
        key = (a, i)
        if key in self.cache:
            return self.cache[key]
        asset = self.assets[a]
        d, vid = asset.dir, asset.ids[i]
        rgb = Image.open(_stem(d, vid) + "_rgb.png").convert("RGB")
        if rgb.size[0] != self.res:
            rgb = rgb.resize((self.res, self.res), Image.BILINEAR)
        rgb = np.asarray(rgb).transpose(2, 0, 1).copy()
        depth, mask = load_depth_mask(d, vid, self.res)
        nrm = (load_normal_dec(d, vid, self.res) * 0.5 + 0.5)
        nrm = (np.clip(nrm, 0, 1) * 255 + 0.5).astype(np.uint8).transpose(2, 0, 1).copy()
        # replicate nearest foreground colour into the background so bilinear sampling
        # at silhouettes does not bleed the (white) background into the object
        m = depth > 0
        if m.any() and (~m).any():
            idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
            pad = rgb[:, idx[0], idx[1]]
        else:
            pad = rgb
        rec = dict(rgb=rgb, pad=pad, nrm=nrm,
                   depth=(depth / asset.R).astype(np.float16), mask=m.astype(np.uint8))
        self.cache[key] = rec
        return rec

    def __getitem__(self, k):
        a, t = self.items[k]
        asset = self.assets[a]
        kept = np.flatnonzero(asset.keep)
        pool = kept[kept != t]
        sel, bary, valid = select_views(asset.dirs[pool], asset.dirs[t], self.cfg.k_max)
        src = pool[sel]
        recs = [self.view(a, int(i)) for i in src]
        tg = self.view(a, t)
        stack = lambda key: torch.from_numpy(np.stack([r[key] for r in recs]))
        return dict(
            src_rgb=stack("pad"), src_nrm=stack("nrm"), src_depth=stack("depth"), src_mask=stack("mask"),
            src_pos=torch.from_numpy(asset.pos[src]).float(),
            src_rot=torch.from_numpy(asset.rot[src]).float(),
            src_bary=torch.from_numpy(bary), src_valid=torch.from_numpy(valid),
            tgt_rgb=torch.from_numpy(tg["rgb"]), tgt_nrm=torch.from_numpy(tg["nrm"]),
            tgt_depth=torch.from_numpy(tg["depth"]), tgt_mask=torch.from_numpy(tg["mask"]),
            tgt_pos=torch.from_numpy(asset.pos[t]).float(), tgt_rot=torch.from_numpy(asset.rot[t]).float(),
            nrm_cam=torch.tensor(asset.normal_space == "camera"),
            tgt_h=torch.tensor(asset.half_ext, dtype=torch.float32),
        )


def build_assets(cfg):
    root = Path(cfg.data_root)
    dirs = sorted([p for p in root.iterdir() if p.is_dir() and any(p.glob("view_*_pose.json"))],
                  key=lambda p: (len(p.name), p.name))
    cache = Path(cfg.out_dir) / "calib_cache"
    assets = []
    for p in dirs:
        t0 = time.time()
        a = Asset(p, cfg, cache)
        print(f"[asset] {a.name:10s} views={len(a.ids):3d} R={a.R:.3f} normals={a.normal_space:6s} "
              f"{'OK' if a.ok else 'FLAGGED ' + '; '.join(a.report.get('flags', []))} ({time.time() - t0:.1f}s)")
        assets.append(a)
    return assets


# =============================================================================
# GPU-resident, chunk-streamed data  (RAM tier + VRAM tier, both double-buffered)
#
#   disk --(decode procs)--> RAM cache --(copy stream)--> VRAM chunk --> batches by index gather
#
# * Whole assets are the unit, so a target view and its source views are always in the same chunk.
# * If everything fits in --gpu_budget_gb it is uploaded once and stays resident (no swapping).
# * Otherwise two VRAM slots of budget/2 exist: the trainer uses one while a background thread
#   decodes (RAM) and uploads (VRAM, separate CUDA stream) the next chunk into the other.
# =============================================================================
def decode_view(d, vid, res, R):
    """One view -> uint8 / fp16 arrays (same preprocessing as ImpostorDataset.view)."""
    rgb = Image.open(_stem(d, vid) + "_rgb.png").convert("RGB")
    if rgb.size[0] != res:
        rgb = rgb.resize((res, res), Image.BILINEAR)
    rgb = np.asarray(rgb).transpose(2, 0, 1).copy()
    depth, _ = load_depth_mask(d, vid, res)
    nrm = np.clip(load_normal_dec(d, vid, res) * 0.5 + 0.5, 0, 1)
    nrm = (nrm * 255 + 0.5).astype(np.uint8).transpose(2, 0, 1).copy()
    m = depth > 0
    if m.any() and (~m).any():
        idx = ndimage.distance_transform_edt(~m, return_distances=False, return_indices=True)
        pad = rgb[:, idx[0], idx[1]]
    else:
        pad = rgb
    return dict(rgb=rgb, pad=pad, nrm=nrm, depth=(depth / R).astype(np.float16), mask=m.astype(np.uint8))


def _low_priority_worker():
    """Decode workers run at below-normal priority and single-threaded, so they yield CPU/boost headroom
    to the trainer and never fan out torch/BLAS threads across all cores."""
    try:
        torch.set_num_threads(1)
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        else:
            os.nice(10)
    except Exception:
        pass


def decode_asset(args):
    """Top-level (picklable) worker: all kept views of one asset -> stacked arrays."""
    d, vids, res, R = args
    recs = [decode_view(d, int(v), res, R) for v in vids]
    return {k: np.stack([r[k] for r in recs]) for k in recs[0]}


def plan_args(plan, cfg):
    return (str(plan.asset.dir), plan.asset.ids[plan.kept].tolist(), cfg.resolution, plan.asset.R)


class AssetPlan:
    """Per-asset leave-one-out selection table, in kept-view-local indices (computed once)."""

    def __init__(self, asset, cfg):
        self.asset = asset
        self.kept = np.flatnonzero(asset.keep)
        self.n = len(self.kept)
        self.pos = asset.pos[self.kept].astype(np.float32)
        self.rot = asset.rot[self.kept].astype(np.float32)
        dirs = asset.dirs[self.kept]
        K = cfg.k_max
        self.src = np.zeros((self.n, K), np.int64)
        self.bary = np.zeros((self.n, K), np.float32)
        self.valid = np.zeros((self.n, K), bool)
        for t in range(self.n):
            pool = np.delete(np.arange(self.n), t)
            sel, b, v = select_views(dirs[pool], dirs[t], K)
            self.src[t], self.bary[t], self.valid[t] = pool[sel], b, v
        self.nrm_cam = asset.normal_space == "camera"
        self.half_ext = float(asset.half_ext)
        self.bytes = self.n * 12 * cfg.resolution ** 2      # rgb+pad+nrm (3 each) + depth fp16 (2) + mask (1)


class RamTier:
    """Decodes whole assets in background processes; LRU cache bounded by a byte budget."""

    def __init__(self, plans, cfg):
        self.plans, self.cfg = plans, cfg
        self.budget = int(cfg.ram_budget_gb * 2 ** 30)
        self.pool = ProcessPoolExecutor(max_workers=max(1, cfg.decode_workers), mp_context=mp.get_context("spawn"),
                                        initializer=_low_priority_worker)
        self.cache, self.futs = OrderedDict(), {}

    def request(self, assets):                          # non-blocking: start decoding ahead of time
        for a in assets:
            if a not in self.cache and a not in self.futs:
                self.futs[a] = self.pool.submit(decode_asset, plan_args(self.plans[a], self.cfg))

    def get(self, a):
        if a in self.cache:
            self.cache.move_to_end(a)
            return self.cache[a]
        self.request([a])
        self.cache[a] = self.futs.pop(a).result()
        return self.cache[a]

    def trim(self, keep):                               # evict least-recently-used assets over budget
        used = sum(self.plans[a].bytes for a in self.cache)
        for a in list(self.cache):
            if used <= self.budget:
                break
            if a not in keep:
                used -= self.plans[a].bytes
                del self.cache[a]

    def drop_all(self):
        self.cache.clear()

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)


class Chunk:
    """A set of whole assets resident on `device`, plus a shuffled sampler over their target views."""
    _T = ("rgb", "pad", "nrm", "depth", "mask", "pos", "rot", "tgt", "src", "bary", "valid", "nrm_cam", "h", "_perm")

    def __init__(self, plans, arrays, cfg, device, stride=1):
        self.device, H = device, cfg.resolution
        n = sum(p.n for p in plans)
        new = lambda shape, dt: torch.empty(shape, dtype=dt, device=device)
        self.rgb, self.pad, self.nrm = (new((n, 3, H, H), torch.uint8) for _ in range(3))
        self.depth, self.mask = new((n, H, H), torch.float16), new((n, H, H), torch.uint8)
        off, tgt, src, bary, valid, nc, hh = 0, [], [], [], [], [], []
        for p, arr in zip(plans, arrays):
            for k in ("rgb", "pad", "nrm", "depth", "mask"):
                getattr(self, k)[off:off + p.n].copy_(torch.from_numpy(arr[k]), non_blocking=True)
            ts = np.arange(0, p.n, stride)
            tgt.append(off + ts); src.append(off + p.src[ts]); bary.append(p.bary[ts]); valid.append(p.valid[ts])
            nc.append(np.full(len(ts), p.nrm_cam))
            hh.append(np.full(len(ts), p.half_ext))
            off += p.n
        to = lambda x, dt: torch.from_numpy(np.concatenate(x)).to(device=device, dtype=dt)
        self.pos, self.rot = to([p.pos for p in plans], torch.float32), to([p.rot for p in plans], torch.float32)
        self.tgt, self.src = to(tgt, torch.long), to(src, torch.long)
        self.bary, self.valid, self.nrm_cam = to(bary, torch.float32), to(valid, torch.bool), to(nc, torch.bool)
        self.h = to(hh, torch.float32)                  # per-sample tight crop half-extent (tangent units)
        self.n_samples = len(self.tgt)
        self.nbytes = sum(getattr(self, k).numel() * getattr(self, k).element_size() for k in ("rgb", "pad", "nrm", "depth", "mask"))
        self._perm, self._ptr = torch.randperm(self.n_samples, device=device), 0

    def adopt(self):
        """Called by the consuming thread: tell the allocator these tensors are used on the current stream."""
        if self.device.type == "cuda":
            cs = torch.cuda.current_stream()
            for k in self._T:
                getattr(self, k).record_stream(cs)

    def release(self):
        for k in self._T:
            setattr(self, k, None)

    def sample_ids(self, B):
        if B > self.n_samples:
            return torch.randint(0, self.n_samples, (B,), device=self.device)
        if self._ptr + B > self.n_samples:
            self._perm, self._ptr = torch.randperm(self.n_samples, device=self.device), 0
        ids = self._perm[self._ptr:self._ptr + B]
        self._ptr += B
        return ids

    def gather(self, ids, K):
        t, s = self.tgt[ids], self.src[ids][:, :K]
        return dict(
            src_rgb=self.pad[s], src_nrm=self.nrm[s], src_depth=self.depth[s], src_mask=self.mask[s],
            src_pos=self.pos[s], src_rot=self.rot[s], src_bary=self.bary[ids][:, :K], src_valid=self.valid[ids][:, :K],
            tgt_rgb=self.rgb[t], tgt_nrm=self.nrm[t], tgt_depth=self.depth[t], tgt_mask=self.mask[t],
            tgt_pos=self.pos[t], tgt_rot=self.rot[t], nrm_cam=self.nrm_cam[ids], tgt_h=self.h[ids])

    def batch(self, B, K):
        return self.gather(self.sample_ids(B), K)

    def eval_batches(self, B, K=3):
        for i in range(0, self.n_samples, B):
            yield self.gather(torch.arange(i, min(i + B, self.n_samples), device=self.device), K)


class ValLoader:
    def __init__(self, chunk, B):
        self.chunk, self.B = chunk, B

    def __iter__(self):
        return self.chunk.eval_batches(self.B, 3)


class ChunkStreamer:
    def __init__(self, assets, cfg, device):
        self.cfg, self.device, self.wait_s, self.err = cfg, device, 0.0, None
        t0 = time.time()
        self.plans = [AssetPlan(a, cfg) for a in assets]
        total = sum(p.bytes for p in self.plans)
        budget = int(cfg.gpu_budget_gb * 2 ** 30)
        self.chunked = total > budget
        self.cap = budget // 2 if self.chunked else budget
        if max(p.bytes for p in self.plans) > self.cap:
            fail("A single asset exceeds the VRAM chunk size; raise --gpu_budget_gb or lower --resolution.")
        self.ram = RamTier(self.plans, cfg)
        self.slots = threading.Semaphore(2 if self.chunked else 1)     # VRAM slots in flight
        self.q, self.stop = queue.Queue(maxsize=2), threading.Event()
        self.rng = np.random.default_rng(cfg.seed)
        self.copy_stream = torch.cuda.Stream() if device.type == "cuda" else None
        mode = (f"chunked: 2 x {self.cap / 2 ** 30:.2f} GiB slots, double-buffered" if self.chunked
                else "resident (fits in budget, uploaded once)")
        print(f"[data] {len(self.plans)} train assets, {total / 2 ** 30:.2f} GiB, budget {budget / 2 ** 30:.2f} GiB -> {mode}"
              f"  (plans {time.time() - t0:.1f}s)")
        self.thread = threading.Thread(target=self._produce, daemon=True)
        self.thread.start()

    def _groups(self):
        n = len(self.plans)
        if not self.chunked:
            yield list(range(n))
            return
        while True:                                      # fresh random grouping every pass
            cur, used = [], 0
            for a in self.rng.permutation(n):
                b = self.plans[a].bytes
                if cur and used + b > self.cap:
                    yield cur
                    cur, used = [], 0
                cur.append(int(a)); used += b
            if cur:
                yield cur

    def _upload(self, g, arrays):
        ctx = torch.cuda.stream(self.copy_stream) if self.copy_stream is not None else contextlib.nullcontext()
        with ctx:
            chunk = Chunk([self.plans[a] for a in g], arrays, self.cfg, self.device)
            if self.copy_stream is not None:
                self.copy_stream.synchronize()
        return chunk

    def _produce(self):
        try:
            sched, ahead = self._groups(), deque()

            def fill():                                  # keep the next 2 groups decoding in worker processes
                while len(ahead) < 2:
                    g = next(sched, None)
                    if g is None:
                        break
                    ahead.append(g)
                    self.ram.request(g)

            fill()
            while ahead and not self.stop.is_set():
                g = ahead.popleft()
                fill()
                while not self.slots.acquire(timeout=0.5):   # wait for a free VRAM slot
                    if self.stop.is_set():
                        return
                chunk = self._upload(g, [self.ram.get(a) for a in g])
                if self.chunked:
                    self.ram.trim({a for grp in ahead for a in grp})
                else:
                    self.ram.drop_all()
                self.q.put(chunk)
        except BaseException as e:                       # surface worker / IO errors in the trainer
            self.err = e
            self.q.put(None)

    def next_chunk(self):
        t0 = time.time()
        c = self.q.get()
        self.wait_s += time.time() - t0
        if c is None:
            raise RuntimeError(f"data streamer failed: {self.err!r}") from self.err
        c.adopt()
        return c

    def swap(self, old):
        t0 = time.time()
        new = self.next_chunk()
        old.release()
        self.slots.release()
        w = time.time() - t0
        print(f"[data] chunk swap: {new.n_samples} samples, {new.nbytes / 2 ** 30:.2f} GiB, waited {w:.2f}s"
              + ("  <-- trainer stalled on data" if w > 1.0 else ""))
        return new

    def close(self):
        self.stop.set()
        self.ram.close()


# =============================================================================
# Geometry / warp (torch)
# =============================================================================
class Geom:
    def __init__(self, res, f, device):
        self.H = self.W = res
        self.f, self.cx, self.cy = f, res / 2.0, res / 2.0
        ys, xs = torch.meshgrid(torch.arange(res), torch.arange(res), indexing="ij")
        u = (xs.float() + 0.5).reshape(-1).to(device)
        v = (ys.float() + 0.5).reshape(-1).to(device)
        # unnormalised camera rays with z = -1: ray * z-depth = camera-space point
        self.rays = torch.stack([(u - self.cx) / f, -(v - self.cy) / f, -torch.ones_like(u)], 0)
        self.rays_unit = self.rays / self.rays.norm(dim=0, keepdim=True)

    def unproject(self, depth):                       # [N,H,W] -> [N,3,HW]
        return self.rays[None] * depth.reshape(depth.shape[0], 1, -1)

    def splat(self, depth, valid, R_s, p_s, R_t, p_t):
        """Z-buffered forward splat of source depth into the target camera."""
        N, H, W = depth.shape[0], self.H, self.W
        cam_s = self.unproject(depth)
        Rt_T = R_t.transpose(1, 2)
        cam_t = (Rt_T @ R_s) @ cam_s + Rt_T @ (p_s - p_t).unsqueeze(-1)
        dt = -cam_t[:, 2]
        ok = valid.reshape(N, -1) & (dt > 1e-3)
        dts = dt.clamp_min(1e-3)
        ix = (self.cx + self.f * cam_t[:, 0] / dts).floor().long()
        iy = (self.cy - self.f * cam_t[:, 1] / dts).floor().long()
        ok = ok & (ix >= 0) & (ix < W) & (iy >= 0) & (iy < H)
        idx = iy.clamp(0, H - 1) * W + ix.clamp(0, W - 1)
        src = torch.where(ok, dt, torch.full_like(dt, float("inf")))
        buf = torch.full((N, H * W), float("inf"), device=depth.device, dtype=depth.dtype)
        buf.scatter_reduce_(1, idx, src, reduce="amin", include_self=True)
        return buf.view(N, H, W)


def close_holes(d, iters=2):                          # d [N,1,H,W], inf = hole
    for _ in range(iters):
        pooled = -F.max_pool2d(-d, 3, 1, 1)
        d = torch.where(torch.isinf(d), pooled, d)
    return d


def prepare_batch(b, device):
    """Move to GPU and decode everything to float32 in R units."""
    g = {}
    g["src_pos"], g["src_rot"] = b["src_pos"].to(device), b["src_rot"].to(device)
    g["tgt_pos"], g["tgt_rot"] = b["tgt_pos"].to(device), b["tgt_rot"].to(device)
    g["src_bary"], g["src_valid"] = b["src_bary"].to(device), b["src_valid"].to(device)
    if "tgt_h" in b:                                   # per-sample tight crop half-extent (only --multires uses it)
        g["tgt_h"] = b["tgt_h"].to(device).float()
    g["src_rgb"] = b["src_rgb"].to(device).float() / 255.0
    g["src_depth"] = b["src_depth"].to(device).float()
    g["src_mask"] = b["src_mask"].to(device).float()
    g["tgt_rgb"] = b["tgt_rgb"].to(device).float() / 255.0
    g["tgt_depth"] = b["tgt_depth"].to(device).float()
    g["tgt_mask"] = b["tgt_mask"].to(device).float()
    cam = b["nrm_cam"].to(device)

    def nrm(u8, mask, rot):
        n = u8.to(device).float() / 255.0 * 2.0 - 1.0
        n = F.normalize(n, dim=-3, eps=1e-6)
        if True:                                       # camera-space -> world: n_w = R n_c (no cam.any(): avoids a GPU sync)
            if n.dim() == 5:
                nw = torch.einsum("bkij,bkjhw->bkihw", rot, n)
                n = torch.where(cam[:, None, None, None, None], nw, n)
            else:
                nw = torch.einsum("bij,bjhw->bihw", rot, n)
                n = torch.where(cam[:, None, None, None], nw, n)
        return n * mask.unsqueeze(-3)

    g["src_nrm"] = nrm(b["src_nrm"], g["src_mask"], g["src_rot"])
    g["tgt_nrm"] = nrm(b["tgt_nrm"], g["tgt_mask"], g["tgt_rot"])
    return g


@torch.no_grad()
def warp_sources_v1(g, K, geom, vis_tol):
    """Legacy single-camera warp, kept as the reference for the regression check in --mode selftest.
    Use warp_sources / warp_sources_cam below."""
    B = g["src_rgb"].shape[0]
    H, W = geom.H, geom.W
    HW, N = H * W, B * K
    sd, sm = g["src_depth"][:, :K], g["src_mask"][:, :K]
    sv = g["src_valid"][:, :K]
    sp, sR = g["src_pos"][:, :K], g["src_rot"][:, :K]
    tp, tR = g["tgt_pos"], g["tgt_rot"]
    bary = g["src_bary"][:, :K]

    # 1. forward splat -> fused target depth
    px_ok = (sd > 0) & (sm > 0.5) & sv[:, :, None, None]
    d = geom.splat(sd.reshape(N, H, W), px_ok.reshape(N, H, W), sR.reshape(N, 3, 3), sp.reshape(N, 3),
                   tR.repeat_interleave(K, 0), tp.repeat_interleave(K, 0))
    d = close_holes(d.unsqueeze(1)).view(B, K, H, W).amin(1)          # [B,H,W]
    valid_t = torch.isfinite(d)
    d0 = torch.where(valid_t, d, torch.zeros_like(d))

    # 2. backward sample every source at the target surface points
    world = tR @ geom.unproject(d0) + tp.unsqueeze(-1)                 # [B,3,HW]
    rel = world[:, None] - sp.unsqueeze(-1)                            # [B,K,3,HW]
    cam_s = torch.einsum("bkji,bkjn->bkin", sR, rel)
    zs = -cam_s[:, :, 2]
    zsc = zs.clamp_min(1e-3)
    u = geom.cx + geom.f * cam_s[:, :, 0] / zsc
    v = geom.cy - geom.f * cam_s[:, :, 1] / zsc
    inb = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (zs > 1e-3)
    grid = torch.stack([2 * u / W - 1, 2 * v / H - 1], -1).view(N, H, W, 2)
    packed = torch.cat([g["src_rgb"][:, :K], g["src_nrm"][:, :K], sm.unsqueeze(2)], 2).reshape(N, 7, H, W)
    samp = F.grid_sample(packed, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    dsamp = F.grid_sample(sd.reshape(N, 1, H, W), grid, mode="nearest", padding_mode="zeros",
                          align_corners=False).view(B, K, HW)
    samp = samp.view(B, K, 7, HW)
    wrgb, wnrm, wmask = samp[:, :, 0:3], samp[:, :, 3:6], samp[:, :, 6:7]
    dz = zs - dsamp
    have = inb & (dsamp > 0) & valid_t.view(B, 1, HW)
    vis = (have & (dz.abs() < vis_tol) & sv[:, :, None]).float()
    dz_c = torch.where(have, (dz / vis_tol).clamp(-2, 2), torch.zeros_like(dz))

    v_t = F.normalize(tp[:, None, :, None] - world[:, None], dim=2, eps=1e-6)
    v_s = F.normalize(sp.unsqueeze(-1) - world[:, None], dim=2, eps=1e-6)
    cos_t = (wnrm * v_t).sum(2).clamp(-1, 1)
    cos_s = (wnrm * v_s).sum(2).clamp(-1, 1)
    dir_s = F.normalize(sp, dim=-1)
    dir_t = F.normalize(tp, dim=-1)
    ang = torch.acos((dir_s * dir_t[:, None]).sum(-1).clamp(-1, 1)) / 0.5            # [B,K]
    one = torch.ones(B, K, 1, HW, device=d.device)
    vt = valid_t.view(B, 1, 1, HW).float()
    feats = torch.cat([wrgb, wnrm, vis.unsqueeze(2), wmask, dz_c.unsqueeze(2),
                       bary[:, :, None, None] * one, ang[:, :, None, None] * one,
                       cos_t.unsqueeze(2), cos_s.unsqueeze(2)], 2) * vt
    ray_w = tR @ geom.rays_unit[None].expand(B, 3, HW)
    glob = torch.cat([d0.view(B, 1, HW) / 3.0, valid_t.view(B, 1, HW).float(), ray_w], 1)
    return dict(
        feats=feats.view(B, K, N_VIEW_CH, H, W), glob=glob.view(B, N_GLOB_CH, H, W),
        wrgb=wrgb.reshape(B, K, 3, H, W), wnrm=wnrm.reshape(B, K, 3, H, W),
        vis=vis.view(B, K, 1, H, W), d0=d0.view(B, 1, H, W), valid_t=valid_t.view(B, 1, H, W),
        vv=sv.float(), bary=bary,
    )


# -----------------------------------------------------------------------------
# Resolution-independent target camera. A camera is (res, h): a res x res pixel grid whose frame spans +-h in
# tangent space (h = tan(fov/2) is the full frame, a smaller h is a tight crop). The SOURCE views always stay
# full-frame at --resolution. warp_sources(g, K, geom, vis_tol) is the old same-camera call, unchanged for callers.
# -----------------------------------------------------------------------------
class Cam:
    def __init__(self, res, device):
        self.res = res
        ys, xs = torch.meshgrid(torch.arange(res), torch.arange(res), indexing="ij")
        self.xn = ((xs.float() + 0.5) / res * 2 - 1).reshape(-1).to(device)      # x right, [-1, 1]
        self.yn = (1 - (ys.float() + 0.5) / res * 2).reshape(-1).to(device)      # y up,    [-1, 1]

    def rays(self, h):
        """h: float or [B] tensor -> [B,3,HW] camera-space points at z-depth 1 (the camera looks down -z)."""
        if not torch.is_tensor(h):
            h = torch.full((1,), float(h), device=self.xn.device)      # a fill kernel: safe inside CUDA-graph capture
        h = h.reshape(-1, 1).float()
        return torch.stack([self.xn * h, self.yn * h, -torch.ones_like(self.xn).expand(h.shape[0], -1)], 1)


def _cam_of(geom):
    """The Cam equivalent of a legacy Geom (cached on it, so it is built before any CUDA-graph capture)."""
    if getattr(geom, "_cam", None) is None:
        geom._cam = Cam(geom.H, geom.rays.device)
    return geom._cam


def splat_cam(cs, ct, depth, valid, R_s, p_s, R_t, p_t, h_s, h_t):
    """Z-buffered forward splat of source depth (cs camera, half-extent h_s) into the target camera (ct, h_t[N])."""
    N, Ht = depth.shape[0], ct.res
    cam_s = cs.rays(h_s) * depth.reshape(N, 1, -1)
    Rt_T = R_t.transpose(1, 2)
    cam_t = (Rt_T @ R_s) @ cam_s + Rt_T @ (p_s - p_t).unsqueeze(-1)
    dt = -cam_t[:, 2]
    ok = valid.reshape(N, -1) & (dt > 1e-3)
    dts = dt.clamp_min(1e-3)
    ix = (Ht / 2 * (1 + cam_t[:, 0] / (dts * h_t[:, None]))).floor().long()
    iy = (Ht / 2 * (1 - cam_t[:, 1] / (dts * h_t[:, None]))).floor().long()
    ok = ok & (ix >= 0) & (ix < Ht) & (iy >= 0) & (iy < Ht)
    idx = iy.clamp(0, Ht - 1) * Ht + ix.clamp(0, Ht - 1)
    src = torch.where(ok, dt, torch.full_like(dt, float("inf")))
    buf = torch.full((N, Ht * Ht), float("inf"), device=depth.device, dtype=depth.dtype)
    buf.scatter_reduce_(1, idx, src, reduce="amin", include_self=True)
    return buf.view(N, Ht, Ht)


@torch.no_grad()
def warp_sources_cam(g, K, cs, ct, h_s, h_t, vis_tol, hole_iters=2):
    """cs: source Cam (full frame, half-extent h_s = float); ct: target Cam at ANY resolution; h_t: [B] target
    half-extents (tangent units). hole_iters: close_holes passes; raise it when the target is denser than the sources."""
    B = g["src_rgb"].shape[0]
    Hs, Ht = cs.res, ct.res
    HWt, N = Ht * Ht, B * K
    sd, sm = g["src_depth"][:, :K], g["src_mask"][:, :K]
    sv = g["src_valid"][:, :K]
    sp, sR = g["src_pos"][:, :K], g["src_rot"][:, :K]
    tp, tR = g["tgt_pos"], g["tgt_rot"]
    bary = g["src_bary"][:, :K]

    # 1. forward splat -> fused target depth
    px_ok = (sd > 0) & (sm > 0.5) & sv[:, :, None, None]
    d = splat_cam(cs, ct, sd.reshape(N, Hs, Hs), px_ok.reshape(N, Hs, Hs), sR.reshape(N, 3, 3), sp.reshape(N, 3),
                  tR.repeat_interleave(K, 0), tp.repeat_interleave(K, 0), h_s, h_t.repeat_interleave(K))
    d = close_holes(d.unsqueeze(1), hole_iters).view(B, K, Ht, Ht).amin(1)       # [B,Ht,Ht]
    valid_t = torch.isfinite(d)
    d0 = torch.where(valid_t, d, torch.zeros_like(d))

    # 2. backward sample every source at the target surface points
    ray = ct.rays(h_t)                                                         # [B,3,HWt]
    world = tR @ (ray * d0.reshape(B, 1, -1)) + tp.unsqueeze(-1)
    rel = world[:, None] - sp.unsqueeze(-1)
    cam_s = torch.einsum("bkji,bkjn->bkin", sR, rel)
    zs = -cam_s[:, :, 2]
    zsc = zs.clamp_min(1e-3)
    u = Hs / 2 * (1 + cam_s[:, :, 0] / (zsc * h_s))
    v = Hs / 2 * (1 - cam_s[:, :, 1] / (zsc * h_s))
    inb = (u >= 0) & (u < Hs) & (v >= 0) & (v < Hs) & (zs > 1e-3)
    grid = torch.stack([2 * u / Hs - 1, 2 * v / Hs - 1], -1).view(N, Ht, Ht, 2)
    packed = torch.cat([g["src_rgb"][:, :K], g["src_nrm"][:, :K], sm.unsqueeze(2)], 2).reshape(N, 7, Hs, Hs)
    samp = F.grid_sample(packed, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    dsamp = F.grid_sample(sd.reshape(N, 1, Hs, Hs), grid, mode="nearest", padding_mode="zeros",
                          align_corners=False).view(B, K, HWt)
    samp = samp.view(B, K, 7, HWt)
    wrgb, wnrm, wmask = samp[:, :, 0:3], samp[:, :, 3:6], samp[:, :, 6:7]
    dz = zs - dsamp
    have = inb & (dsamp > 0) & valid_t.view(B, 1, HWt)
    vis = (have & (dz.abs() < vis_tol) & sv[:, :, None]).float()
    dz_c = torch.where(have, (dz / vis_tol).clamp(-2, 2), torch.zeros_like(dz))

    v_t = F.normalize(tp[:, None, :, None] - world[:, None], dim=2, eps=1e-6)
    v_s = F.normalize(sp.unsqueeze(-1) - world[:, None], dim=2, eps=1e-6)
    cos_t = (wnrm * v_t).sum(2).clamp(-1, 1)
    cos_s = (wnrm * v_s).sum(2).clamp(-1, 1)
    dir_s = F.normalize(sp, dim=-1)
    dir_t = F.normalize(tp, dim=-1)
    ang = torch.acos((dir_s * dir_t[:, None]).sum(-1).clamp(-1, 1)) / 0.5            # [B,K]
    one = torch.ones(B, K, 1, HWt, device=d.device)
    vt = valid_t.view(B, 1, 1, HWt).float()
    feats = torch.cat([wrgb, wnrm, vis.unsqueeze(2), wmask, dz_c.unsqueeze(2),
                       bary[:, :, None, None] * one, ang[:, :, None, None] * one,
                       cos_t.unsqueeze(2), cos_s.unsqueeze(2)], 2) * vt
    ray_w = tR @ (ray / ray.norm(dim=1, keepdim=True))
    glob = torch.cat([d0.view(B, 1, HWt) / 3.0, valid_t.view(B, 1, HWt).float(), ray_w], 1)
    return dict(
        feats=feats.view(B, K, N_VIEW_CH, Ht, Ht), glob=glob.view(B, N_GLOB_CH, Ht, Ht),
        wrgb=wrgb.reshape(B, K, 3, Ht, Ht), wnrm=wnrm.reshape(B, K, 3, Ht, Ht),
        vis=vis.view(B, K, 1, Ht, Ht), d0=d0.view(B, 1, Ht, Ht), valid_t=valid_t.view(B, 1, Ht, Ht),
        vv=sv.float(), bary=bary,
    )


def warp_sources(g, K, geom, vis_tol):
    """Source and target share one camera (training default, evaluation, the viewers, the TRT reference dump)."""
    B = g["src_rgb"].shape[0]
    h = (geom.H / 2.0) / geom.f
    cam = _cam_of(geom)
    return warp_sources_cam(g, K, cam, cam, h, torch.full((B,), h, device=geom.rays.device), vis_tol)


def crop_resize(x, rel, res, ss, nearest=False):
    """x [B,C,H,W] full frame; the window is the central fraction rel[B] of it -> [B,C,res,res]. Box-filtered by
    sampling res*ss points bilinearly and averaging ss x ss (ss=1 for nearest)."""
    B, n = x.shape[0], res * ss
    c = ((torch.arange(n, device=x.device, dtype=torch.float32) + 0.5) / n) * 2 - 1
    gx = (c[None, None, :] * rel[:, None, None]).expand(B, n, n)
    gy = (c[None, :, None] * rel[:, None, None]).expand(B, n, n)
    y = F.grid_sample(x, torch.stack([gx, gy], -1), mode="nearest" if nearest else "bilinear",
                      padding_mode="border", align_corners=False)
    return y if nearest else F.avg_pool2d(y, ss)


def retarget(g, r, h_t, h_full, ss):
    """Crop + resize the ground-truth target of a prepared batch to the target camera (res r, half-extent h_t[B])."""
    rel = h_t / h_full
    g["tgt_rgb"] = crop_resize(g["tgt_rgb"], rel, r, ss)
    g["tgt_mask"] = (crop_resize(g["tgt_mask"].unsqueeze(1), rel, r, ss) > 0.5).float().squeeze(1)
    g["tgt_depth"] = crop_resize(g["tgt_depth"].unsqueeze(1), rel, r, 1, nearest=True).squeeze(1)
    n = crop_resize(g["tgt_nrm"], rel, r, ss)
    g["tgt_nrm"] = F.normalize(n, dim=1, eps=1e-6) * g["tgt_mask"].unsqueeze(1)
    return g


# =============================================================================
# Model
# =============================================================================
def _gn(c):
    return max(1, min(8, c // 4))


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1, bn=False):
        super().__init__()
        self.c = nn.Conv2d(cin, cout, 3, stride, 1)
        # bn=True (--fast): BatchNorm folds into the conv at export, so conv + bias + SiLU fuse into one TensorRT kernel
        self.n = nn.BatchNorm2d(cout) if bn else nn.GroupNorm(_gn(cout), cout)
        self.a = nn.SiLU()

    def forward(self, x):
        return self.a(self.n(self.c(x)))


class ImpostorNet(nn.Module):
    """Shared per-view encoder -> masked mean/max over views -> small U-Net ->
    per-view softmax blend weights (+hole slot), residuals, alpha, depth."""

    def __init__(self, base=32, c=16, widths=(48, 64, 96), vis_prior=4.0, fast=False):
        super().__init__()
        w1, w2, w3 = widths
        self.vis_prior = vis_prior
        self.fast = fast
        bn = fast
        if fast:
            # stride-2 stem: pixel-unshuffle (13 -> 52 channels at H/2) so the 3 per-view encoders never run at full resolution
            self.stem = nn.PixelUnshuffle(2)
            self.enc = nn.Sequential(Block(4 * N_VIEW_CH, c, bn=bn), Block(c, c, bn=bn))
        else:
            self.enc = nn.Sequential(Block(N_VIEW_CH, c), Block(c, c))
        self.in0 = Block(2 * c + N_GLOB_CH, base, bn=bn)
        self.d1 = nn.Sequential(Block(base, w1, 2, bn), Block(w1, w1, bn=bn))
        self.d2 = nn.Sequential(Block(w1, w2, 2, bn), Block(w2, w2, bn=bn))
        self.d3 = nn.Sequential(Block(w2, w3, 2, bn), Block(w3, w3, bn=bn))
        self.u2 = Block(w3 + w2, w2, bn=bn)
        self.u1 = Block(w2 + w1, w1, bn=bn)
        self.u0 = Block(w1 + base, base, bn=bn)
        self.h_view = nn.Conv2d(c + base, 1, 1)
        self.h_hole = nn.Conv2d(base, 1, 1)
        self.h_hole_rgb = nn.Conv2d(base, 3, 1)
        self.h_hole_nrm = nn.Conv2d(base, 3, 1)
        self.h_rgb = nn.Conv2d(base, 3, 1)
        self.h_nrm = nn.Conv2d(base, 3, 1)
        self.h_alpha = nn.Conv2d(base, 1, 1)
        self.h_depth = nn.Conv2d(base, 1, 1)
        for m in (self.h_rgb, self.h_nrm, self.h_depth, self.h_alpha):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def _view_logits(self, f, g):
        """Per-view blend logits at the working resolution. A method so the ONNX export can swap in the equivalent split form
        (archs.patch_impostor_fast_for_export) that evaluates the decoder half of the 1x1 conv once instead of K times."""
        B, K, _, h, w = f.shape
        return self.h_view(torch.cat([f.flatten(0, 1), g.repeat_interleave(K, 0)], 1)).view(B, K, h, w)

    def _forward_fast(self, w):
        """--fast: encoder, U-Net and all heads run at H/2; the per-view softmax, the residuals and the compose against the
        warped source pixels run at full resolution, so detail still comes from the source pixels (not from the network)."""
        feats, vv = w["feats"], w["vv"]
        B, K, _, H, W = feats.shape
        if H % 2 or W % 2:
            raise ValueError(f"--fast needs an even H and W, got {H}x{W}")
        h2, w2 = H // 2, W // 2
        f = self.enc(self.stem(feats.flatten(0, 1))).view(B, K, -1, h2, w2)          # [B,K,c,H/2,W/2]
        m = vv[:, :, None, None, None]
        mean = (f * m).sum(1) / m.sum(1).clamp_min(1.0)
        mx = f.masked_fill(m == 0, -1e4).amax(1)
        glob = F.avg_pool2d(w["glob"].to(mean.dtype), 2)
        x0 = self.in0(torch.cat([mean, mx, glob], 1))
        x1 = self.d1(x0); x2 = self.d2(x1); x3 = self.d3(x2)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        y2 = self.u2(torch.cat([up(x3, x2), x2], 1))
        y1 = self.u1(torch.cat([up(y2, x1), x1], 1))
        g = self.u0(torch.cat([up(y1, x0), x0], 1))                                   # [B,base,H/2,W/2]

        # heads at H/2 on the pre-activation values, then ONE bilinear upsample; softmax / tanh / compose at full res
        lk = self._view_logits(f, g)
        heads = torch.cat([lk, self.h_hole(g), self.h_hole_rgb(g), self.h_hole_nrm(g),
                           self.h_rgb(g), self.h_nrm(g), self.h_alpha(g), self.h_depth(g)], 1)
        heads = F.interpolate(heads, size=(H, W), mode="bilinear", align_corners=False)
        lk, hl, hrgb, hnrm, rrgb, rnrm, al, dp = torch.split(heads, [K, 1, 3, 3, 3, 3, 1, 1], 1)
        lk = lk + self.vis_prior * (w["vis"][:, :, 0] - 1.0)
        lk = lk.masked_fill(vv[:, :, None, None] == 0, -1e4)
        wts = torch.softmax(torch.cat([lk, hl], 1).float(), 1).to(heads.dtype)
        wk, wh = wts[:, :K].unsqueeze(2), wts[:, K:]
        rgb = (wk * w["wrgb"].to(heads.dtype)).sum(1) + wh * hrgb + 0.2 * torch.tanh(rrgb)
        nrm = (wk * w["wnrm"].to(heads.dtype)).sum(1) + wh * hnrm + 0.3 * torch.tanh(rnrm)
        mask_cue = (w["feats"][:, :, 7] * m[:, :, 0]).sum(1, keepdim=True) / m[:, :, 0].sum(1, keepdim=True).clamp_min(1.0)
        alpha_logit = al + 3.0 * (mask_cue.to(heads.dtype) - 0.5)                     # full-res mask cue keeps the silhouette sharp
        d_base = torch.where(w["valid_t"], w["d0"], torch.full_like(w["d0"], 2.5)).to(heads.dtype)
        depth = d_base + 0.3 * torch.tanh(dp)
        return dict(rgb=rgb.float(), nrm=F.normalize(nrm.float(), dim=1, eps=1e-4),
                    alpha_logit=alpha_logit.float(), depth=depth.float(), weights=wts.float())

    def forward(self, w):
        if self.fast:
            return self._forward_fast(w)
        feats, vv = w["feats"], w["vv"]
        B, K, _, H, W = feats.shape
        # any H, W works: the decoder resizes its features to the size of the skip tensor (see `up`)
        f = self.enc(feats.flatten(0, 1)).view(B, K, -1, H, W)
        m = vv[:, :, None, None, None]
        mean = (f * m).sum(1) / m.sum(1).clamp_min(1.0)
        mx = f.masked_fill(m == 0, -1e4).amax(1)
        x0 = self.in0(torch.cat([mean, mx, w["glob"].to(mean.dtype)], 1))
        x1 = self.d1(x0); x2 = self.d2(x1); x3 = self.d3(x2)
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)
        y2 = self.u2(torch.cat([up(x3, x2), x2], 1))
        y1 = self.u1(torch.cat([up(y2, x1), x1], 1))
        g = self.u0(torch.cat([up(y1, x0), x0], 1))

        lk = self.h_view(torch.cat([f.flatten(0, 1), g.repeat_interleave(K, 0)], 1)).view(B, K, H, W)
        lk = lk + self.vis_prior * (w["vis"][:, :, 0] - 1.0)
        lk = lk.masked_fill(vv[:, :, None, None] == 0, -1e4)
        wts = torch.softmax(torch.cat([lk, self.h_hole(g)], 1).float(), 1).to(g.dtype)
        wk, wh = wts[:, :K].unsqueeze(2), wts[:, K:]
        rgb = (wk * w["wrgb"].to(g.dtype)).sum(1) + wh * self.h_hole_rgb(g) + 0.2 * torch.tanh(self.h_rgb(g))
        nrm = (wk * w["wnrm"].to(g.dtype)).sum(1) + wh * self.h_hole_nrm(g) + 0.3 * torch.tanh(self.h_nrm(g))
        mask_cue = (w["feats"][:, :, 7] * m[:, :, 0]).sum(1, keepdim=True) / m[:, :, 0].sum(1, keepdim=True).clamp_min(1.0)
        alpha_logit = self.h_alpha(g) + 3.0 * (mask_cue.to(g.dtype) - 0.5)
        d_base = torch.where(w["valid_t"], w["d0"], torch.full_like(w["d0"], 2.5)).to(g.dtype)
        depth = d_base + 0.3 * torch.tanh(self.h_depth(g))
        return dict(rgb=rgb.float(), nrm=F.normalize(nrm.float(), dim=1, eps=1e-4),
                    alpha_logit=alpha_logit.float(), depth=depth.float(), weights=wts.float())


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        torch._foreach_lerp_(list(self.model.parameters()), list(model.parameters()), 1.0 - self.decay)   # one fused launch
        # BatchNorm running statistics are buffers, not parameters: copy them (a no-op for the GroupNorm model, which has none)
        eb = [b for b in self.model.buffers() if b.dtype.is_floating_point]
        if eb:
            torch._foreach_copy_(eb, [b for b in model.buffers() if b.dtype.is_floating_point])


# =============================================================================
# Losses / metrics
# =============================================================================
_BG_CACHE = {}


def _bg_tensor(cfg, device):
    key = (tuple(cfg.bg), str(device))
    if key not in _BG_CACHE:
        _BG_CACHE[key] = torch.tensor(cfg.bg, device=device).view(1, 3, 1, 1)
    return _BG_CACHE[key]


def fg_pad(img, M, iters=5):
    """Extend the foreground colour of `img` outwards by `iters` px (nearest-colour fill, like the padded source colour).
    Seeded from the 1 px eroded mask so antialiased edge pixels (blended with the white background) do not leak.
    Returns (padded image, validity mask); the outside band is (validity - M)."""
    v = M * (1 - F.max_pool2d(1 - M, 3, 1, 1))
    c = img * v
    for _ in range(iters):
        den, num = F.avg_pool2d(v, 3, 1, 1), F.avg_pool2d(c, 3, 1, 1)
        new = (den > 1e-3).float() * (1 - v)
        c = c + new * num / den.clamp_min(1e-6)
        v = (v + new).clamp(max=1.0)
    return c, v


def compute_losses(out, g, cfg, lpips_fn=None):
    M = g["tgt_mask"].unsqueeze(1)
    gt, bg = g["tgt_rgb"], _bg_tensor(cfg, M.device)
    alpha = torch.sigmoid(out["alpha_logit"])
    comp = alpha * out["rgb"] + (1 - alpha) * bg
    L = {}
    L["comp"] = (comp - gt).abs().mean()
    L["fg"] = ((out["rgb"] - gt).abs() * M).sum() / (3 * M.sum() + 1)
    edge = (F.max_pool2d(M, 5, 1, 2) + F.max_pool2d(1 - M, 5, 1, 2) - 1).clamp(0, 1)
    bce = F.binary_cross_entropy_with_logits(out["alpha_logit"], M, weight=1 + cfg.edge_w * edge)
    inter = (alpha * M).flatten(1).sum(1)
    dice = 1 - (2 * inter + 1) / (alpha.flatten(1).sum(1) + M.flatten(1).sum(1) + 1)
    L["alpha"] = bce + dice.mean()
    Md = M * (g["tgt_depth"].unsqueeze(1) > 0).float()
    L["depth"] = ((out["depth"] - g["tgt_depth"].unsqueeze(1)).abs() * Md).sum() / (Md.sum() + 1)
    cos = (out["nrm"] * g["tgt_nrm"]).sum(1, keepdim=True)
    L["normal"] = ((1 - cos) * M).sum() / (M.sum() + 1) + 0.5 * ((out["nrm"] - g["tgt_nrm"]).abs() * M).sum() / (3 * M.sum() + 1)
    gx = lambda t: t[..., :, 1:] - t[..., :, :-1]
    gy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    L["grad"] = (gx(comp) - gx(gt)).abs().mean() + (gy(comp) - gy(gt)).abs().mean()
    total = (cfg.w_comp * L["comp"] + cfg.w_fg * L["fg"] + cfg.w_alpha * L["alpha"] + cfg.w_depth * L["depth"]
             + cfg.w_normal * L["normal"] + cfg.w_grad * L["grad"])
    fgp = getattr(cfg, "fg_perceptual", False)
    if lpips_fn is not None and cfg.w_lpips > 0:
        # --fg_perceptual: judge rgb on the ground-truth silhouette, independent of alpha and the white background
        lp_in = out["rgb"] * M + bg * (1 - M) if fgp else comp
        L["lpips"] = lpips_fn(lp_in * 2 - 1, gt * 2 - 1).mean()
        total = total + cfg.w_lpips * L["lpips"]
    if fgp:
        ms, a, b = 0.0, out["rgb"] * M + bg * (1 - M), gt
        for _ in range(3):
            ms = ms + (gx(a) - gx(b)).abs().mean() + (gy(a) - gy(b)).abs().mean()
            a, b = F.avg_pool2d(a, 2), F.avg_pool2d(b, 2)
        L["msgrad"] = ms / 3
        rim = M * F.max_pool2d(1 - M, 7, 1, 3)                      # fg pixels within 3 px of the silhouette edge
        L["rim"] = ((out["rgb"] - gt).abs() * rim).sum() / (3 * rim.sum() + 1)
        total = total + cfg.w_msgrad * L["msgrad"] + cfg.rim_w * L["rim"]
        if cfg.halo_w > 0:
            # root cause of edge glow: rgb OUTSIDE the silhouette is otherwise unsupervised (`fg` is masked, `comp` only sees
            # alpha*rgb + (1-alpha)*white), so soft-alpha edge pixels keep a near-white rgb that glows on any non-white background
            pad_gt, vb = fg_pad(gt, M)
            band = (vb - M).clamp(0, 1)
            L["halo"] = ((out["rgb"] - pad_gt).abs() * band).sum() / (3 * band.sum() + 1)
            total = total + cfg.halo_w * L["halo"]
    L["total"] = total
    return L, comp


def psnr(a, b, m=None):
    if m is None:
        mse = ((a - b) ** 2).flatten(1).mean(1)
    else:
        mse = (((a - b) ** 2) * m).flatten(1).sum(1) / (3 * m.flatten(1).sum(1) + 1)
    return (-10 * torch.log10(mse.clamp_min(1e-10)))


@torch.no_grad()
def baselines(w, g, K, cfg):
    """(a) nearest source image, un-warped; (b) barycentric visibility-weighted warp blend."""
    B = g["tgt_rgb"].shape[0]
    bg = torch.tensor(cfg.bg, device=w["d0"].device).view(1, 3, 1, 1)
    nearest = g["src_rgb"][torch.arange(B), g["src_bary"][:, :K].argmax(1)]
    wt = (w["bary"][:, :, None, None, None] * w["vis"])
    blend = (wt * w["wrgb"]).sum(1) / wt.sum(1).clamp_min(1e-6)
    has = wt.sum(1) > 1e-6
    blend = torch.where(has, blend, bg.expand_as(blend))
    return nearest, blend, has.float()


def iou(a, b):
    a, b = a > 0.5, b > 0.5
    return ((a & b).flatten(1).sum(1).float() / (a | b).flatten(1).sum(1).clamp_min(1).float())


@torch.no_grad()
def evaluate(model, loader, geom, cfg, device, K, max_batches, amp, save_path=None):
    model.eval()
    acc = {k: [] for k in ["psnr", "psnr_fg", "iou", "depth_l1", "normal_deg", "glow_core", "glow_rim", "glow_halo", "glow_gain",
                           "base_nearest_psnr", "base_nearest_psnr_fg", "base_blend_psnr", "base_blend_psnr_fg", "base_blend_iou"]}
    shown = None
    for bi, b in enumerate(loader):
        if bi >= max_batches:
            break
        g = prepare_batch(b, device)
        w = warp_sources(g, K, geom, cfg.vis_tol)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(w)
        M = g["tgt_mask"].unsqueeze(1)
        alpha = torch.sigmoid(out["alpha_logit"])
        bg = torch.tensor(cfg.bg, device=device).view(1, 3, 1, 1)
        comp = alpha * out["rgb"] + (1 - alpha) * bg
        near, blend, has = baselines(w, g, K, cfg)
        acc["psnr"].append(psnr(comp, g["tgt_rgb"]).cpu())
        acc["psnr_fg"].append(psnr(out["rgb"], g["tgt_rgb"], M).cpu())
        acc["iou"].append(iou(alpha, M).cpu())
        Md = M * (g["tgt_depth"].unsqueeze(1) > 0).float()
        acc["depth_l1"].append((((out["depth"] - g["tgt_depth"].unsqueeze(1)).abs() * Md).flatten(1).sum(1)
                                / Md.flatten(1).sum(1).clamp_min(1)).cpu())
        cos = (out["nrm"] * g["tgt_nrm"]).sum(1, keepdim=True).clamp(-1, 1)
        acc["normal_deg"].append(((torch.rad2deg(torch.acos(cos)) * M).flatten(1).sum(1) / M.flatten(1).sum(1).clamp_min(1)).cpu())
        # glow diagnostics (signed, + = prediction brighter than ground truth), luminance = channel mean:
        #   glow_core = deep inside the silhouette, glow_rim = within 3 px inside the edge, glow_halo = 5 px outside the edge (vs nearest object colour),
        #   glow_gain = predicted / true fg contrast (<1 = washed out)
        dl = out["rgb"].mean(1, keepdim=True) - g["tgt_rgb"].mean(1, keepdim=True)
        rim_m = M * F.max_pool2d(1 - M, 7, 1, 3)
        core_m = M - rim_m
        sb = lambda x, m: ((x * m).flatten(1).sum(1) / m.flatten(1).sum(1).clamp_min(1)).cpu()
        acc["glow_core"].append(sb(dl, core_m))
        acc["glow_rim"].append(sb(dl, rim_m))
        pad_gt, vb = fg_pad(g["tgt_rgb"], M)
        acc["glow_halo"].append(sb(out["rgb"].mean(1, keepdim=True) - pad_gt.mean(1, keepdim=True), (vb - M).clamp(0, 1)))
        lp, lt = out["rgb"].mean(1, keepdim=True), g["tgt_rgb"].mean(1, keepdim=True)
        sd = lambda x: ((((x - sb(x, M).to(x.device).view(-1, 1, 1, 1)) ** 2) * M).flatten(1).sum(1) / M.flatten(1).sum(1).clamp_min(1)).sqrt().cpu()
        acc["glow_gain"].append(sd(lp) / sd(lt).clamp_min(1e-4))
        acc["base_nearest_psnr"].append(psnr(near, g["tgt_rgb"]).cpu())
        acc["base_nearest_psnr_fg"].append(psnr(near, g["tgt_rgb"], M).cpu())
        acc["base_blend_psnr"].append(psnr(blend, g["tgt_rgb"]).cpu())
        acc["base_blend_psnr_fg"].append(psnr(blend, g["tgt_rgb"], M).cpu())
        acc["base_blend_iou"].append(iou(has, M).cpu())
        if shown is None and save_path is not None:
            n = min(4, comp.shape[0])
            col = lambda t: t[:n].clamp(0, 1)
            nv = lambda t: (t[:n] * 0.5 + 0.5).clamp(0, 1)
            rows = torch.cat([col(g["tgt_rgb"]), col(comp), col(near), col(blend), nv(out["nrm"]), nv(g["tgt_nrm"])], 3)
            img = (rows.permute(0, 2, 3, 1).reshape(-1, rows.shape[3], 3).cpu().numpy() * 255).astype(np.uint8)
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(save_path)
            shown = True
    model.train()
    return {k: float(torch.cat(v).mean()) for k, v in acc.items() if v}


@torch.no_grad()
def evaluate_crop(model, loader, geom, cfg, device, max_batches, amp, r):
    """Validation at target resolution r with the tight per-asset crop (what a scene renderer would request)."""
    model.eval()
    h_full, cs, ct = (geom.H / 2.0) / geom.f, _cam_of(geom), Cam(r, device)
    ss = math.ceil(cfg.resolution / r)
    acc = {k: [] for k in ("psnr_fg", "iou", "depth_l1", "normal_deg")}
    for bi, b in enumerate(loader):
        if bi >= max_batches:
            break
        g = prepare_batch(b, device)
        h_t = g["tgt_h"]
        g = retarget(g, r, h_t, h_full, ss)
        iters = max(2, math.ceil(2 * r * h_full / (cfg.resolution * float(h_t.min()))))
        w = warp_sources_cam(g, 3, cs, ct, h_full, h_t, cfg.vis_tol, hole_iters=iters)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(w)
        M = g["tgt_mask"].unsqueeze(1)
        alpha = torch.sigmoid(out["alpha_logit"])
        acc["psnr_fg"].append(psnr(out["rgb"], g["tgt_rgb"], M).cpu())
        acc["iou"].append(iou(alpha, M).cpu())
        Md = M * (g["tgt_depth"].unsqueeze(1) > 0).float()
        acc["depth_l1"].append((((out["depth"] - g["tgt_depth"].unsqueeze(1)).abs() * Md).flatten(1).sum(1)
                                / Md.flatten(1).sum(1).clamp_min(1)).cpu())
        cos = (out["nrm"] * g["tgt_nrm"]).sum(1, keepdim=True).clamp(-1, 1)
        acc["normal_deg"].append(((torch.rad2deg(torch.acos(cos)) * M).flatten(1).sum(1) / M.flatten(1).sum(1).clamp_min(1)).cpu())
    model.train()
    return {k: float(torch.cat(v).mean()) for k, v in acc.items() if v}


# =============================================================================
# Synthetic data (selftest / bench): analytic sphere, texture = f(world position)
# =============================================================================
def synthetic_batch(B, K, res, f, seed=0, spread_deg=15.0):
    rng = np.random.default_rng(seed)
    H = W = res
    cx = cy = res / 2
    ys, xs = np.mgrid[0:H, 0:W]
    rays = np.stack([(xs + 0.5 - cx) / f, -(ys + 0.5 - cy) / f, -np.ones((H, W))], -1)

    def render(dirn):
        pos = 2.5 * dirn
        rot, _ = camera_axes((-dirn)[None])
        rot = rot[0]
        dw = rays @ rot.T
        a = (dw ** 2).sum(-1)
        bq = 2 * (dw @ pos)
        c = pos @ pos - 0.8 ** 2
        disc = bq ** 2 - 4 * a * c
        hit = disc > 0
        t = np.where(hit, (-bq - np.sqrt(np.maximum(disc, 0))) / (2 * a), 0)
        p = pos + dw * t[..., None]
        n = p / 0.8
        rgb = 0.5 + 0.5 * np.sin(np.stack([6 * p[..., 0] + 1, 7 * p[..., 1] + 2, 5 * p[..., 2]], -1))
        rgb = np.where(hit[..., None], rgb, 1.0)
        nrm = np.where(hit[..., None], n, 0.0)
        return pos, rot, rgb, nrm, np.where(hit, t, 0), hit

    def enc_rgb(x): return (np.clip(x, 0, 1) * 255 + .5).astype(np.uint8).transpose(2, 0, 1)
    def enc_nrm(x): return (np.clip(x * .5 + .5, 0, 1) * 255 + .5).astype(np.uint8).transpose(2, 0, 1)

    items = []
    for _ in range(B):
        t = rng.normal(size=3); t /= np.linalg.norm(t)
        srcs = []
        for _k in range(K):
            d = t + rng.normal(size=3) * math.tan(math.radians(spread_deg)) * 0.7
            srcs.append(d / np.linalg.norm(d))
        recs = [render(d) for d in srcs]
        tg = render(t)
        bary = np.full(K, 1.0 / K, np.float32)
        items.append(dict(
            src_rgb=torch.from_numpy(np.stack([enc_rgb(r[2]) for r in recs])),
            src_nrm=torch.from_numpy(np.stack([enc_nrm(r[3]) for r in recs])),
            src_depth=torch.from_numpy(np.stack([r[4] for r in recs]).astype(np.float16)),
            src_mask=torch.from_numpy(np.stack([r[5] for r in recs]).astype(np.uint8)),
            src_pos=torch.from_numpy(np.stack([r[0] for r in recs])).float(),
            src_rot=torch.from_numpy(np.stack([r[1] for r in recs])).float(),
            src_bary=torch.from_numpy(bary), src_valid=torch.ones(K, dtype=torch.bool),
            tgt_rgb=torch.from_numpy(enc_rgb(tg[2])), tgt_nrm=torch.from_numpy(enc_nrm(tg[3])),
            tgt_depth=torch.from_numpy(tg[4].astype(np.float16)), tgt_mask=torch.from_numpy(tg[5].astype(np.uint8)),
            tgt_pos=torch.from_numpy(tg[0]).float(), tgt_rot=torch.from_numpy(tg[1]).float(),
            nrm_cam=torch.tensor(False), tgt_h=torch.tensor((res / 2) / f, dtype=torch.float32)))
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


# =============================================================================
# Helpers
# =============================================================================
def setup_device(cfg):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[env] torch {torch.__version__}  cuda_build={torch.version.cuda}  device={dev}")
    if dev.type == "cuda":
        name, cc = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
        total = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        print(f"[env] {name}  sm_{cc[0]}{cc[1]}  {total:.1f} GiB")
        if cc[0] >= 12 and torch.version.cuda and tuple(map(int, torch.version.cuda.split(".")[:2])) < (12, 8):
            print("[env] WARNING: Blackwell GPUs need a PyTorch build with CUDA >= 12.8")
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    return dev


def make_lpips(cfg, device):
    if cfg.w_lpips <= 0:
        return None
    try:
        import lpips
        return lpips.LPIPS(net="alex", verbose=False).to(device).eval().requires_grad_(False)
    except Exception as e:  # noqa
        print(f"[lpips] disabled ({type(e).__name__}); `pip install lpips` to enable")
        return None


def cosine_lr(step, cfg):
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    t = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


class FiniteFlag:
    """Reads a 0-d bool CUDA tensor on the host through a *blocking* CUDA event. `bool(tensor)` makes the CPU
    spin-wait on the GPU at 100% of a core (the cause of the single-core heat); event.synchronize() on a
    blocking-sync event sleeps in the driver instead, and the result is identical."""

    def __init__(self, dev):
        self.cuda = dev.type == "cuda"
        if self.cuda:
            self.host = torch.zeros(1, dtype=torch.bool).pin_memory()
            self.ev = torch.cuda.Event(blocking=True)

    def __call__(self, t):
        if not self.cuda:
            return bool(t)
        self.host.copy_(t.reshape(1), non_blocking=True)
        self.ev.record()
        self.ev.synchronize()
        return bool(self.host[0])


def set_lr(opt, v):
    """Set the learning rate; in place when it is a CUDA tensor (needed for CUDA graphs)."""
    for pg in opt.param_groups:
        if torch.is_tensor(pg["lr"]):
            pg["lr"].fill_(v)
        else:
            pg["lr"] = v


def make_optimizer(model, cfg, dev, graph):
    """AdamW. With graph=True a capturable one whose lr is a CUDA tensor. Returns (optimizer, graph_ok)."""
    kw = dict(betas=(0.9, 0.99), weight_decay=cfg.wd)
    if graph:
        last = None
        for extra in ({"fused": True}, {"foreach": True}):
            try:
                lr_t = torch.tensor(float(cfg.lr), device=dev)
                return torch.optim.AdamW(model.parameters(), lr=lr_t, capturable=True, **kw, **extra), True
            except Exception as e:  # noqa
                last = e
        print(f"[warn] a capturable AdamW is not available ({type(last).__name__}: {last}); --cuda_graph disabled")
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, **kw, fused=dev.type == "cuda"), False


def norm_graph_lr(opt, dev):
    """After opt.load_state_dict (a checkpoint may hold a float lr / capturable=False): make it capturable again."""
    for pg in opt.param_groups:
        pg["lr"] = torch.tensor(float(pg["lr"]), device=dev)
        pg["capturable"] = True


def cuda_graph_blockers(cfg, dev):
    if dev.type != "cuda":
        return "needs a CUDA device"
    if cfg.accum != 1:
        return "needs --accum 1"
    if cfg.k_max != 3:
        return "needs --k_max 3 (static shapes)"
    if cfg.view_dropout > 0:
        return "needs --view_dropout 0"
    if cfg.compile:
        return "cannot be combined with --compile"
    if getattr(cfg, "multires", False):
        return "cannot be combined with --multires (static shapes)"
    if cfg.data_mode == "loader":
        return "needs --data_mode gpu or gpuzstd"
    return ""


def pick_k(cfg, step_rng):
    k = 3
    if cfg.k_max == 6 and step_rng.random() < cfg.p_extra:
        k = 6
    return k


def apply_view_dropout(g, K, p, rng):
    if p > 0 and rng.random() < p and K >= 3:
        j = rng.integers(0, K)
        g["src_valid"] = g["src_valid"].clone()
        g["src_valid"][:, j] = False
        if not g["src_valid"].any(1).all():
            g["src_valid"][:, 0] = True


def count_params(m):
    return sum(p.numel() for p in m.parameters()) / 1e6


# =============================================================================
# Modes
# =============================================================================
def run_selftest(cfg):
    dev = setup_device(cfg)
    res = cfg.resolution if dev.type == "cuda" else 64
    f = focal_px(res, math.radians(cfg.fov_deg) if cfg.fov_deg else fov_default())
    geom = Geom(res, f, dev)
    b = synthetic_batch(4, 3, res, f, seed=1)
    g = prepare_batch(b, dev)
    w = warp_sources(g, 3, geom, cfg.vis_tol)
    near, blend, has = baselines(w, g, 3, cfg)
    M = g["tgt_mask"].unsqueeze(1)
    Mc = M * has                                       # target fg pixels covered by the warp
    p_n = psnr(near, g["tgt_rgb"], M).mean().item()
    p_b = psnr(blend, g["tgt_rgb"], Mc).mean().item()
    d_err = ((w["d0"] - g["tgt_depth"].unsqueeze(1)).abs() * M * w["valid_t"]).sum() / (M * w["valid_t"]).sum()
    cover = (has * M).sum() / M.sum()
    print(f"[selftest] warp: nearest-view PSNR(fg)={p_n:.1f} dB | warp-blend PSNR(covered fg)={p_b:.1f} dB | "
          f"splat depth L1={d_err.item():.4f} R | coverage of target fg={cover.item():.2f}")
    ok = p_b > 25 and d_err < 0.05 and cover > 0.8
    print("[selftest] geometry:", "PASS" if ok else "FAIL (check camera math)")
    if not ok:
        print("[error] selftest: geometry check failed (check camera math)")
    # the Cam-based warp must reproduce the legacy single-camera warp, and a tight low-res target must work
    w1 = warp_sources_v1(g, 3, geom, cfg.vis_tol)
    d_feat = (w["feats"] - w1["feats"]).abs().mean().item()
    reg_ok = d_feat < 5e-3
    print(f"[selftest] Cam warp vs legacy warp: mean |dfeat|={d_feat:.2e}  ", "PASS" if reg_ok else "FAIL")
    r2, B2 = res // 2, g["tgt_rgb"].shape[0]
    h_full = (geom.H / 2.0) / geom.f
    h_t = torch.full((B2,), 0.36, device=dev)          # the test sphere (radius 0.8 at distance 2.5) spans +-0.338
    g2 = retarget(prepare_batch(b, dev), r2, h_t, h_full, math.ceil(res / r2))
    w2 = warp_sources_cam(g2, 3, _cam_of(geom), Cam(r2, dev), h_full, h_t, cfg.vis_tol)
    M2 = g2["tgt_mask"].unsqueeze(1)
    wt2 = w2["bary"][:, :, None, None, None] * w2["vis"]
    has2 = (wt2.sum(1) > 1e-6).float()
    blend2 = (wt2 * w2["wrgb"]).sum(1) / wt2.sum(1).clamp_min(1e-6)
    p2 = psnr(blend2, g2["tgt_rgb"], M2 * has2).mean().item()
    d2 = ((w2["d0"] - g2["tgt_depth"].unsqueeze(1)).abs() * M2 * w2["valid_t"]).sum() / (M2 * w2["valid_t"]).sum()
    c2 = (has2 * M2).sum() / M2.sum()
    mr_ok = p2 > 22 and d2.item() < 0.05 and c2.item() > 0.8
    print(f"[selftest] tight crop {r2}px (h=0.36 of {h_full:.3f}): warp-blend PSNR(covered fg)={p2:.1f} dB | "
          f"depth L1={d2.item():.4f} R | coverage={c2.item():.2f}  ", "PASS" if mr_ok else "FAIL")
    ok = ok and reg_ok and mr_ok
    model = ImpostorNet(base=cfg.base_ch, fast=cfg.fast).to(dev)
    print(f"[selftest] model params: {count_params(model):.2f} M")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = last = None
    for it in range(60):
        L, _ = compute_losses(model(w), g, cfg)
        opt.zero_grad(); L["total"].backward(); opt.step()
        first = first if first is not None else L["total"].item()
        last = L["total"].item()
    overfit_ok = last < first * 0.7
    print(f"[selftest] overfit 60 steps: loss {first:.3f} -> {last:.3f}  ", "PASS" if overfit_ok else "FAIL")
    if not overfit_ok:
        print("[error] selftest: the model did not overfit 60 steps on a fixed batch")
    return bool(ok) and overfit_ok


def run_validate(cfg):
    assets = build_assets(cfg)
    rep = {a.name: {**a.report, "R": a.R, "normal_space": a.normal_space} for a in assets}
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    json.dump(rep, open(out / "validation_report.json", "w"), indent=1)
    bad = [a.name for a in assets if not a.ok]
    print(f"\n[validate] {len(assets) - len(bad)}/{len(assets)} assets pass. Flagged: {bad}")
    print(f"[validate] report -> {out / 'validation_report.json'}")


def run_bench(cfg):
    dev = setup_device(cfg)
    res = cfg.resolution
    f = focal_px(res, math.radians(cfg.fov_deg) if cfg.fov_deg else fov_default())
    geom = Geom(res, f, dev)
    K = cfg.k_max
    amp = dev.type == "cuda" and not cfg.no_amp
    g = prepare_batch(synthetic_batch(cfg.batch_size, K, res, f, seed=2), dev)
    model = ImpostorNet(base=cfg.base_ch, fast=cfg.fast).to(dev)
    print(f"[bench] params {count_params(model):.2f} M  batch={cfg.batch_size} K={K} res={res} amp={amp}")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=dev.type == "cuda")
    fwd = torch.compile(model) if cfg.compile else model
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(28):
        if i == 8:                                     # extra warm-up covers torch.compile
            sync(); t0 = time.time()
        w = warp_sources(g, K, geom, cfg.vis_tol)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            out = fwd(w)
        L, _ = compute_losses(out, g, cfg)
        opt.zero_grad(set_to_none=True); L["total"].backward(); opt.step()
    sync(); dt = (time.time() - t0) / 20
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")
    print(f"[bench] train step {dt * 1000:.0f} ms ({cfg.batch_size / dt:.1f} samples/s)  peak VRAM {peak:.2f} GiB")
    # per-phase breakdown (syncs between phases, so the total is slightly above the figure above)
    ph = dict(warp=0.0, forward=0.0, loss=0.0, backward=0.0, optim=0.0)
    for _ in range(10):
        sync(); t_a = time.time()
        w = warp_sources(g, K, geom, cfg.vis_tol); sync(); t_b = time.time()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            out = fwd(w)
        sync(); t_c = time.time()
        L, _ = compute_losses(out, g, cfg); sync(); t_d = time.time()
        opt.zero_grad(set_to_none=True); L["total"].backward(); sync(); t_e = time.time()
        opt.step(); sync(); t_f = time.time()
        for k, v in zip(ph, (t_b - t_a, t_c - t_b, t_d - t_c, t_e - t_d, t_f - t_e)):
            ph[k] += v
    print("[bench] train-step breakdown (ms): " + "  ".join(f"{k}={v / 10 * 1000:.1f}" for k, v in ph.items())
          + f"  (compile={'on' if cfg.compile else 'off'})")
    # inference latency, batch 1
    g1 = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in g.items()}
    model.eval()
    with torch.no_grad():
        for _ in range(5):
            w = warp_sources(g1, K, geom, cfg.vis_tol)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                model(w)
        sync(); t0 = time.time()
        for _ in range(20):
            w = warp_sources(g1, K, geom, cfg.vis_tol)
        sync(); t_w = (time.time() - t0) / 20
        t0 = time.time()
        for _ in range(20):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                model(w)
        sync(); t_n = (time.time() - t0) / 20
    print(f"[bench] inference batch=1 (PyTorch eager): warp {t_w * 1000:.1f} ms + net {t_n * 1000:.1f} ms "
          f"= {(t_w + t_n) * 1000:.1f} ms  (budget 20 ms; TensorRT/fused warp will be faster)")


def run_train(cfg):
    dev = setup_device(cfg)
    amp = dev.type == "cuda" and not cfg.no_amp
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.cpu_threads))
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)

    # --- training_controller: pause method, SQLite log columns, dashboard layout --------------------
    # `/pause` runs pause() on a background thread, so it only raises a flag. The loop checks it before
    # every optimizer step; once it is set, the loop ends, the checkpoint is stored (see `finally` below)
    # and the script exits with code 0, so the controller records the run as paused. `/resume` starts
    # it again with the same flags plus --resume.
    pause_requested = threading.Event()

    def pause():
        print("[pause] pause method called: finishing the current step, then storing a checkpoint")
        pause_requested.set()

    if not tc.register_pause(pause):
        print("[log] not started by the controller: /pause cannot reach this script")
    print(f"[log] experiment #{tc.init_log(*LOG_COLUMNS)}")
    tc.init_training_dashboard(*[x for widget in DASH_WIDGETS for x in widget])   # starts a fresh dashboard run
    tc.update_hero_text("Preparing run: calibrating assets and loading data...")
    try:
        print(f"[checkpoint] folder: {tc.checkpoint_dir()}")
    except RuntimeError:
        pass
    tc.test(f"Impostor training: {cfg.steps} steps, batch {cfg.batch_size}x{cfg.accum}, lr {cfg.lr}, resolution {cfg.resolution}")

    assets = build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    if len(usable) < len(assets):
        print(f"[data] skipping {len(assets) - len(usable)} flagged assets (use --no_filter to keep them)")
    if len(usable) < 2:
        fail("Need at least 2 usable assets. Run --mode validate and inspect the report.")
    order = np.random.default_rng(cfg.seed).permutation(len(usable))
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    val_a = [usable[i] for i in order[:nval]]
    tr_a = [usable[i] for i in order[nval:]]
    print(f"[data] train assets={len(tr_a)}  val assets={[a.name for a in val_a]}")
    streamer = chunk = store = None
    if cfg.data_mode in ("gpu", "gpuzstd"):
        if cfg.data_mode == "gpu":
            streamer = ChunkStreamer(tr_a, cfg, dev)
        else:
            if dev.type != "cuda":
                fail("--data_mode gpuzstd needs a CUDA device")
            if not cfg.cache_dir:
                fail("--data_mode gpuzstd needs --cache_dir (the folder written by convert_gpu_cache.py)")
            from gpu_zstd_data import GpuZstdStore
            try:
                store = GpuZstdStore([AssetPlan(a, cfg) for a in tr_a], cfg, dev, norm_path(cfg.cache_dir))
            except RuntimeError as e:
                fail(str(e))
        val_plans = [AssetPlan(a, cfg) for a in val_a]
        val_chunk = Chunk(val_plans, [decode_asset(plan_args(p, cfg)) for p in val_plans], cfg, dev,
                          stride=cfg.val_stride)
        dl_va = ValLoader(val_chunk, cfg.batch_size)
        print(f"[data] val samples={val_chunk.n_samples} (resident in {dev.type})")
    else:
        ds_tr, ds_va = ImpostorDataset(tr_a, cfg), ImpostorDataset(val_a, cfg, stride=cfg.val_stride)
        kw = dict(num_workers=cfg.num_workers, pin_memory=dev.type == "cuda",
                  persistent_workers=cfg.num_workers > 0, prefetch_factor=2 if cfg.num_workers > 0 else None)
        dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=True, **kw)
        dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False, **kw)
        print(f"[data] train samples/epoch={len(ds_tr)}  val samples={len(ds_va)}")

    geom = Geom(cfg.resolution, focal_px(cfg.resolution, math.radians(cfg.fov_deg) if cfg.fov_deg else fov_default()), dev)
    h_full = (geom.H / 2.0) / geom.f
    ratios = np.array([a.half_ext / h_full for a in tr_a])
    print(f"[data] tight crop half-extent / full frame: min {ratios.min():.2f} mean {ratios.mean():.2f} max {ratios.max():.2f}"
          f"  (mean pixel fraction kept {np.mean(ratios ** 2):.2f})")
    res_set = cams = h_min = None
    if cfg.multires:
        res_set = sorted({int(x) for x in cfg.res_set.split(",") if x.strip()})
        if not res_set or min(res_set) < 16 or max(res_set) > cfg.resolution:
            fail(f"--res_set must hold values between 16 and --resolution ({cfg.resolution}), got {cfg.res_set!r}")
        cams, h_min = {r: Cam(r, dev) for r in res_set}, float(ratios.min() * h_full)
        print(f"[data] multires: target resolutions {res_set}, tight crops, p_loose={cfg.p_loose}")
    model = ImpostorNet(base=cfg.base_ch, fast=cfg.fast).to(dev)
    ema = EMA(model, cfg.ema)
    use_graph = cfg.cuda_graph
    if use_graph:
        why = cuda_graph_blockers(cfg, dev)
        if why:
            print(f"[warn] --cuda_graph disabled: {why}")
            use_graph = False
    opt, graph_ok = make_optimizer(model, cfg, dev, use_graph)
    use_graph = use_graph and graph_ok
    lpips_fn = make_lpips(cfg, dev)
    print(f"[model] {'fast (BatchNorm, H/2 net + heads)' if cfg.fast else 'baseline (GroupNorm, full-res)'}  "
          f"{count_params(model):.2f} M params  amp={amp}  batch={cfg.batch_size}x{cfg.accum}")
    fwd = torch.compile(model) if cfg.compile else model

    step, best = 0, -1e9
    if cfg.resume or cfg.resume_from:
        ck_path = cfg.resume_from or tc.latest_checkpoint()          # a path, or None
        if ck_path:
            try:
                ck = torch.load(ck_path, map_location=dev, weights_only=False)
                if bool(ck.get("args", {}).get("fast", False)) != bool(cfg.fast):
                    raise ValueError(f"architecture mismatch: checkpoint was trained {'with' if ck['args'].get('fast') else 'without'} "
                                     f"--fast but this run is {'with' if cfg.fast else 'without'} it")
                model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
            except Exception as e:
                if streamer is not None:
                    streamer.close()
                fail(f"cannot resume from {ck_path}: {type(e).__name__}: {e}")
            step, best = ck["step"], ck.get("best", best)
            if use_graph:
                norm_graph_lr(opt, dev)
            print(f"[log] resuming from {ck_path}: continuing after step {step}")
        else:
            print("[log] --resume was given but there is no checkpoint; starting at step 0")
    else:
        previous = tc.latest_checkpoint()
        if previous:
            print(f"[checkpoint] newest stored checkpoint (could resume from it): {previous}")

    last_saved_step = step          # a resumed run starts at an already stored checkpoint
    last_loss, last_val_psnr = NAN, NAN
    ckpt_tmp = out / "_checkpoint_tmp.pt"

    def save_ckpt(is_best, why):
        """Hand a checkpoint to the controller, which applies the keep_last / keep_every / best / size rules."""
        nonlocal last_saved_step
        torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                        step=step, best=best, args=vars(cfg)), ckpt_tmp)
        metrics = {"loss": last_loss, "val_psnr_fg": last_val_psnr}
        try:
            stored = tc.save_checkpoint_file(str(ckpt_tmp), is_best, step=step, move_file=True,
                                             metrics={k: v for k, v in metrics.items() if math.isfinite(v)})
        finally:
            ckpt_tmp.unlink(missing_ok=True)      # still there when the settings chose not to store it
        last_saved_step = step
        print(f"[checkpoint] step {step} ({why}{', best' if is_best else ''}): "
              + (f"stored {stored}" if stored else "not stored (checkpoint settings)"))

    rng = np.random.default_rng(cfg.seed + step)
    model.train()
    t0, n_img, run = time.time(), 0, {}
    th0 = time.thread_time()                              # CPU time of THIS thread: shows how busy the trainer thread is
    skipped, sec_per_step = 0, NAN
    finite_flag = FiniteFlag(dev)
    step_hist, sleep_note = deque(maxlen=64), False
    dash = {name: NAN for name, _ in DASH_WIDGETS}        # latest value of every dashboard widget (carried forward)
    tc.update_hero_text(f"Resuming at step {step}/{cfg.steps}..." if step else "Starting training...")
    it = iter(dl_tr) if (streamer is None and store is None) else None
    chunk_used, chunk_len = 0, 0
    if streamer is not None:
        chunk = streamer.next_chunk()
        chunk_len = cfg.chunk_steps or max(1, chunk.n_samples // (cfg.batch_size * cfg.accum))

    def get_batch(K):
        nonlocal it
        if store is not None:
            return store.batch(cfg.batch_size, K)
        if streamer is not None:
            return chunk.batch(cfg.batch_size, K)
        try:
            return next(it)
        except StopIteration:
            it = iter(dl_tr)
            return next(it)

    graphed = None
    if use_graph:
        try:
            from cuda_graph_step import GraphedStep
            t_cap = time.time()
            graphed = GraphedStep(model, ema, opt, cfg, geom, dev, lpips_fn, amp,
                                  (prepare_batch, warp_sources, compute_losses), get_batch(cfg.k_max))
            print(f"[graph] CUDA graphs captured in {time.time() - t_cap:.1f}s (step = 2 graph launches + 1 blocking sync)")
        except Exception as e:  # noqa - fall back to the normal loop, never lose the run
            print(f"[warn] CUDA graph capture failed ({type(e).__name__}: {e}); using the normal loop")
            opt.zero_grad(set_to_none=True)
            graphed = None
    print(f"[train] loop: {'CUDA graphs' if graphed is not None else 'eager'}, finite-gradient check via blocking event, "
          f"step_sleep_ms={cfg.step_sleep_ms} (max {cfg.max_sleep_frac:.0%} of the step time)")
    try:
        while step < cfg.steps and not pause_requested.is_set():
            t_step0 = time.perf_counter()
            set_lr(opt, cosine_lr(step, cfg))
            if graphed is not None:
                finite = graphed.step(get_batch(cfg.k_max))      # 2 graph launches, 1 blocking (sleeping) sync
                n_img += cfg.batch_size
            else:
                for _ in range(cfg.accum):
                    K = pick_k(cfg, rng)
                    b = get_batch(K)
                    g = prepare_batch(b, dev)
                    apply_view_dropout(g, K, cfg.view_dropout, rng)
                    if cfg.multires:
                        r = int(rng.choice(res_set))
                        nb = g["tgt_h"].shape[0]
                        loose = (torch.rand(nb, device=dev) < cfg.p_loose).float() * torch.rand(nb, device=dev)
                        h_t = g["tgt_h"] + loose * (h_full - g["tgt_h"])
                        g = retarget(g, r, h_t, h_full, math.ceil(cfg.resolution / r))
                        w = warp_sources_cam(g, K, _cam_of(geom), cams[r], h_full, h_t, cfg.vis_tol,
                                             hole_iters=max(2, math.ceil(2 * r * h_full / (cfg.resolution * h_min))))
                    else:
                        w = warp_sources(g, K, geom, cfg.vis_tol)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                        o = fwd(w)
                    L, _ = compute_losses(o, g, cfg, lpips_fn)
                    (L["total"] / cfg.accum).backward()
                    n_img += g["tgt_rgb"].shape[0]
                    for k, v in L.items():
                        run[k] = run.get(k, 0.0) + v.detach() / (cfg.accum * cfg.log_every)   # stays on GPU, no per-step sync
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                finite = finite_flag(torch.isfinite(gn))         # blocking event: the thread sleeps instead of spinning
                if finite:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            if not finite:
                skipped += 1
                if skipped <= 5 or skipped % 50 == 0:
                    print(f"[error] step {step + 1}: non-finite gradient norm, optimizer step skipped ({skipped} so far)")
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
            if streamer is not None and streamer.chunked:
                chunk_used += 1
                if chunk_used >= chunk_len:
                    chunk = streamer.swap(chunk)
                    chunk_used = 0
                    chunk_len = cfg.chunk_steps or max(1, chunk.n_samples // (cfg.batch_size * cfg.accum))
            row = None                                   # what goes to the SQLite log / dashboard after this step
            if step % cfg.log_every == 0:
                run = graphed.read_run() if graphed is not None else {k: float(v) for k, v in run.items()}   # the one sync per log window
                window = max(time.time() - t0, 1e-9)
                main_cpu = 100.0 * (time.thread_time() - th0) / window      # trainer-thread CPU use (spinning counts)
                ips, cur_lr = n_img / window, float(opt.param_groups[0]["lr"])
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                sec_per_step = window / cfg.log_every
                print(f"[train] step {step:6d} " + " ".join(f"{k}={v:.4f}" for k, v in run.items())
                      + f" | lr={cur_lr:.2e} {ips:.1f} img/s vram={mem:.2f}G | {sec_per_step * 1000:.0f} ms/step, "
                      f"trainer-thread CPU {main_cpu:.0f}%")
                row = dict(train_step=step, loss=run.get("total", NAN), lr=cur_lr, img_per_s=ips, vram_gb=mem)
                for k in ("comp", "fg", "alpha", "depth", "normal", "grad", "lpips"):
                    row[k] = run.get(k, NAN)
                last_loss = row["loss"]
                if not math.isfinite(last_loss):
                    print(f"[error] step {step}: the loss is {last_loss}; training has probably diverged")
                run, t0, n_img = {}, time.time(), 0
                th0 = time.thread_time()
            if step % cfg.val_every == 0 or step == cfg.steps:
                m = evaluate(ema.model, dl_va, geom, cfg, dev, 3, cfg.val_batches, amp, out / "samples" / f"step{step:06d}.png")
                print(f"[val] step {step} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
                if cfg.multires:
                    r_val = min(res_set, key=lambda x: abs(x - 128))
                    mc = evaluate_crop(ema.model, dl_va, geom, cfg, dev, cfg.val_batches, amp, r_val)
                    print(f"[val] step {step} tight-crop@{r_val} " + " ".join(f"{k}={v:.3f}" for k, v in mc.items()))
                row = row if row is not None else dict(train_step=step)
                row.update(val_psnr_fg=m["psnr_fg"], val_psnr=m["psnr"], val_iou=m["iou"], val_depth_l1=m["depth_l1"],
                           val_normal_deg=m["normal_deg"], val_blend_psnr_fg=m["base_blend_psnr_fg"])
                last_val_psnr = m["psnr_fg"]
                if m["psnr_fg"] > best:
                    best = m["psnr_fg"]
                    save_ckpt(True, "new best validation PSNR")
            if step % cfg.save_every == 0 and last_saved_step != step:
                save_ckpt(False, "periodic")
            if row is not None:
                tc.log(*[row.get(c, NAN) for c in LOG_COLUMNS])          # one SQLite row; missing values are NaN
                dash.update({k: v for k, v in row.items() if k in dash})
                tc.update_training_dashboard(*[dash[name] for name, _ in DASH_WIDGETS])
                hero = f"Training at step {step}/{cfg.steps}, loss {last_loss:.4f}"
                if math.isfinite(last_val_psnr):
                    hero += f", val PSNR {last_val_psnr:.2f} dB"
                tc.update_hero_text(hero + f", ETA {fmt_eta((cfg.steps - step) * sec_per_step)}")
    except KeyboardInterrupt:
        print("[log] interrupted (Ctrl+C): storing a checkpoint before exiting")
        raise
    except Exception:
        tc.update_hero_text(f"Failed at step {step}")
        print(f"[error] training failed at step {step}")
        raise
    finally:
        if streamer is not None:
            streamer.close()
        if step > last_saved_step:       # periodic saves only cover every --save_every steps; this also covers /pause
            try:
                save_ckpt(False, "final")
            except Exception as e:  # noqa - never hide the original error
                print(f"[error] could not store the final checkpoint: {type(e).__name__}: {e}")

    if pause_requested.is_set() and step < cfg.steps:
        # Exiting normally (code 0) makes the controller record the run as paused.
        tc.update_hero_text(f"Paused at step {step}/{cfg.steps}, loss {last_loss:.4f}")
        print(f"[pause] paused at step {step}; /resume continues from the stored checkpoint")
        return
    best_txt = f"{best:.2f} dB" if best > -1e8 else "n/a"
    tc.update_hero_text(f"Finished: {step} steps, loss {last_loss:.4f}, best val PSNR {best_txt}")
    print(f"[log] training finished at step {step}")
    tc.test(f"Impostor training finished at step {step}; best validation PSNR(fg) {best_txt}")


def main():
    cfg = parse_args()
    try:                      # panels only update live if every line is flushed (stdout is a pipe under /run_script)
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except (AttributeError, ValueError):
        pass
    global tc
    if cfg.mode == "train" and tc is None:
        tc = StandaloneTC(norm_path(cfg.out_dir))
        print("[warn] training_controller is not importable (normal under WSL2): running standalone, "
              "see STANDALONE in the module docstring")
    cfg.data_root, cfg.out_dir = norm_path(cfg.data_root), norm_path(cfg.out_dir)
    if os.name == "posix" and cfg.data_root.startswith("/mnt/") and cfg.mode in ("train", "validate"):
        if cfg.mode == "train" and cfg.data_mode == "gpuzstd":
            print("[data] data_root is on a Windows drive (/mnt/...): with --data_mode gpuzstd only the pose files, "
                  "the calibration (copy <out_dir>/calib_cache to avoid recalibrating over 9p) and the validation "
                  "assets are read from it, so this is fine.")
        else:
            print("[warn] data_root is on a Windows drive (/mnt/...): file reads go through the slow 9p bridge. "
                  "Copy the renders to the WSL ext4 filesystem (e.g. ~/data/renders) and pass --data_root.")
    if cfg.resolution % 8:
        fail("--resolution must be divisible by 8")
    try:
        ok = {"train": run_train, "validate": run_validate, "bench": run_bench, "selftest": run_selftest}[cfg.mode](cfg)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        print(f"[error] --mode {cfg.mode} failed: {type(e).__name__}: {e}")
        raise
    if ok is False:               # selftest reports its own failures; a non-zero exit code marks the run as failed
        sys.exit(1)


if __name__ == "__main__":
    main()
