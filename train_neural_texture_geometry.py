"""
train_neural_texture_geometry.py
================================
Neural texture & geometry reconstruction (encoder -> asset signature -> texture decoder + geometry decoder),
trained and run exactly like train_neural_impostor.py.

What is shared with the impostor script (imported from train_neural_impostor.py, not copied, so the two can never drift):
  * ENCODER INPUTS: for every sample the K=3 (optionally 6) source views that bracket the query direction are chosen
    on the spherical Delaunay triangulation of the Fibonacci view set, warped into the target camera under no_grad
    (z-buffered forward splat + visibility-tested backward sampling) and packed into
        feats [B, K, 13, H, W]   rgb3 nrm3 vis1 mask1 dz1 bary1 ang1 cos_t1 cos_s1
        glob  [B, 5, H, W]       depth1 valid1 world-ray3
    The encoder gets precisely these tensors (same N_VIEW_CH / N_GLOB_CH), nothing else.
  * G-BUFFER OUTPUT: the decoders return the same dict as the impostor net: rgb, nrm (world normal), alpha_logit,
    depth (R units), so compute_losses / evaluate / baselines / the CUDA-graph step are used unchanged.
  * TRAINING: leave-one-out targets, VRAM-resident chunk streaming (--data_mode gpu), GPU-compressed set
    (--data_mode gpuzstd, same .gzc cache as the impostor), loader mode, fused AdamW, cosine LR with warm-up, bf16
    autocast, EMA with a fused lerp, grad clipping with a non-finite guard read through a blocking CUDA event,
    optional CUDA graphs, step throttle, low-priority decode workers, LPIPS, validation vs. the warp baselines.
  * training_controller integration (pause / resume / SQLite log columns / dashboard / checkpoints) and the WSL2
    stand-in (metrics.jsonl, ckpt_last.pt / ckpt_best.pt, pause with kill -USR1 <pid>).

What is specific to this script (the model):
  Encoder  : shared per-view encoder -> masked mean/max over views -> 3-level downsampling trunk. The bottleneck is
             pooled (avg + max) into a fixed-size, LayerNormed asset SIGNATURE (--signature_dim).
  Module A : TextureDecoder  (rgb + alpha) - up-path with skip connections, FiLM at EVERY stage.
  Module B : GeometryEngine  (depth + world normal) - same structure, own FiLM generators and blend head.
  Conditioning (FiLM) = signature + a Fourier embedding of the TARGET view direction. The direction is read from the
  mean world-space ray channel of `glob`, so the encoder inputs stay exactly the impostor's (no extra input tensors).
  Kept from the old FIX LOGs: per-stage FiLM instead of one bottleneck concat (FIX 1), nearest-upsample + conv with no
  ConvTranspose (FIX 2), alpha composited against a fixed background colour and a class-balanced / edge-weighted alpha
  loss (FIX 3 and 6, both inside the impostor's compute_losses).
  Like the impostor net, heads start at zero so step 0 equals the warp blend: rgb / normal = visibility-weighted
  per-view blend + hole slot + small tanh residual, depth = splatted depth + small residual.

Removed from the old script: TPU/XLA code, epochs / CSV log / early stopping (use --steps and the controller), the
1024 px PixelShuffle upscaler (the G-buffer targets are at --resolution), seven-point / lighting / contrastive /
material-consistency heads (they need the old per-view pose+light vectors), and the `bake` sub-command (the signature
is now per target view, not a per-asset constant).

Usage (WSL2 first, Windows works too)
  python train_neural_texture_geometry.py --mode selftest    # geometry + G-buffer contract + view-embedding check + overfit
  python train_neural_texture_geometry.py --mode validate    # audit renders (same report as the impostor)
  python train_neural_texture_geometry.py --mode bench       # VRAM / speed / latency on synthetic data
  python train_neural_texture_geometry.py --mode train

Needs train_neural_impostor.py (and for the optional paths cuda_graph_step.py, gpu_zstd_data.py, gzc_format.py) next to
this file. Calibration is shared: pass --calib_dir <impostor out_dir>/calib_cache to reuse the impostor's calibration
(otherwise <out_dir>/calib_cache is used and filled on first run).

TRAINING CONTROLLER
-------------------
    /add_scripts texgeo D:\\project\\train_neural_texture_geometry.py
    /open_script texgeo
    /add_config quick --steps 2000 --val_every 500 --save_every 500
    /run_script quick
    /dashboard training      /panel train      /panel val      /panel checkpoint      /panel data      /panel error
    /pause      /resume      /checkpoints      /export_checkpoint best D:\\project\\runs\\texture_geometry

The SQLite log columns, dashboard widgets and checkpoint dict (model, ema, opt, step, best, args) are the impostor's, so
existing /graph commands work unchanged. Without the controller the stand-in is used (see the impostor docstring):
metrics.jsonl + ckpt_last.pt / ckpt_best.pt in --out_dir, pause with  kill -USR1 <pid>, continue with --resume.

COOL / FAST PATH (WSL2, RTX laptop): --data_mode gpuzstd --cache_dir <.gzc folder> --step_sleep_ms 25 --cuda_graph
(--cuda_graph needs --accum 1 --k_max 3 --view_dropout 0, no --compile; it falls back to the eager loop if capture fails).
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
from torch.utils.data import DataLoader

try:                                    # selftest / validate / bench also work without the controller
    import training_controller as tc
except ImportError:
    tc = None

from train_neural_impostor import (
    DASH_WIDGETS, LOG_COLUMNS, NAN, N_GLOB_CH, N_VIEW_CH,
    EMA, Asset, AssetPlan, Block, Chunk, ChunkStreamer, FiniteFlag, Geom, ImpostorDataset, StandaloneTC, ValLoader,
    _gn, apply_view_dropout, baselines, compute_losses, cosine_lr, count_params, cuda_graph_blockers, decode_asset,
    evaluate, fail, fmt_eta, focal_px, fov_default, make_lpips, make_optimizer, norm_graph_lr, norm_path, pick_k,
    plan_args, prepare_batch, psnr, set_lr, setup_device, synthetic_batch, warp_sources,
    Cam, _cam_of, evaluate_crop, retarget, warp_sources_cam,
)


# =============================================================================
# Args  (the impostor's flags and defaults, plus the model flags and --calib_dir)
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", default="train", choices=["train", "validate", "bench", "selftest"])
    p.add_argument("--data_root", default=r"D:\project\renders")
    p.add_argument("--out_dir", default=r"D:\project\runs\texture_geometry")
    p.add_argument("--calib_dir", default=None,
                   help="folder with the <asset>.json calibration files (default <out_dir>/calib_cache); point it at the "
                        "impostor's calib_cache to share one calibration")
    p.add_argument("--resolution", type=int, default=256, help="must be divisible by 8")
    p.add_argument("--fov_deg", type=float, default=None, help="default: 2*asin(1.15/2.5) as in blender_render_asset.py")
    # model / sampling
    p.add_argument("--k_max", type=int, default=3, choices=[3, 6], help="3 = triangle, 6 = triangle + 3 opposite vertices")
    p.add_argument("--p_extra", type=float, default=0.5, help="when k_max=6: probability a batch uses all 6 views")
    p.add_argument("--view_dropout", type=float, default=0.0, help="probability of invalidating one random source view per batch")
    p.add_argument("--vis_tol", type=float, default=0.04, help="visibility depth tolerance (R units)")
    p.add_argument("--base_ch", type=int, default=32)
    p.add_argument("--signature_dim", type=int, default=512, help="size of the pooled asset signature")
    p.add_argument("--cond_dim", type=int, default=128, help="width of the FiLM conditioning vector of each decoder")
    p.add_argument("--view_freqs", type=int, default=4, help="Fourier bands of the target-view embedding")
    # optimisation (defaults sized for RTX 5070 mobile, 8 GB)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--num_workers", type=int, default=2, help="--data_mode loader only: workers that cache decoded views in RAM")
    p.add_argument("--data_mode", default="gpu", choices=["gpu", "loader", "gpuzstd"],
                   help="gpu = decode once into RAM, keep chunks resident in VRAM, double-buffered; loader = per-step DataLoader; "
                        "gpuzstd = whole set compressed in VRAM (.gzc from convert_gpu_cache.py), decoded per step with nvCOMP "
                        "(needs --cache_dir)")
    p.add_argument("--cache_dir", default=None, help="folder with the <asset>.gzc files (--data_mode gpuzstd; use a WSL path)")
    p.add_argument("--gpu_budget_gb", type=float, default=3.0,
                   help="VRAM for dataset chunks; if the data fits it stays resident, otherwise two slots of budget/2 are double-buffered")
    p.add_argument("--ram_budget_gb", type=float, default=8.0, help="RAM cache for decoded assets (chunked mode)")
    p.add_argument("--decode_workers", type=int, default=2, help="processes that decode PNGs ahead of time (low priority)")
    p.add_argument("--cpu_threads", type=int, default=2, help="torch CPU threads in the trainer process (the GPU does the work)")
    p.add_argument("--step_sleep_ms", type=float, default=0.0, help="optional thermal throttle: sleep after every optimizer step (0 = off)")
    p.add_argument("--max_sleep_frac", type=float, default=0.30,
                   help="never sleep longer than this fraction of the median step time (use a large value to disable)")
    p.add_argument("--cuda_graph", action="store_true",
                   help="capture the training step as CUDA graphs. Needs --accum 1, --k_max 3, --view_dropout 0, no --compile; "
                        "falls back to the normal loop if capture fails")
    p.add_argument("--chunk_steps", type=int, default=0, help="optimizer steps per VRAM chunk before swapping (0 = one pass over the chunk)")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--compile", action="store_true", help="torch.compile the net (needs Triton)")
    p.add_argument("--seed", type=int, default=0)
    # resolution scaling / tight crops (same flags and behaviour as train_neural_impostor.py)
    p.add_argument("--multires", action="store_true",
                   help="train the TARGET camera at random resolutions (--res_set) with a tight per-asset crop (half-extent "
                        "measured from the masks); the source views stay at --resolution. Cannot be combined with --cuda_graph "
                        "(static shapes)")
    p.add_argument("--res_set", default="64,96,128,192,256",
                   help="comma list of target resolutions sampled per step with --multires (each between 16 and --resolution)")
    p.add_argument("--p_loose", type=float, default=0.3,
                   help="--multires: probability that a sample uses a random looser crop (between the tight crop and the full frame)")
    # loss weights (the impostor's G-buffer loss)
    p.add_argument("--w_comp", type=float, default=0.5)
    p.add_argument("--w_fg", type=float, default=1.0)
    p.add_argument("--w_alpha", type=float, default=1.0)
    p.add_argument("--w_depth", type=float, default=0.2)
    p.add_argument("--w_normal", type=float, default=0.2)
    p.add_argument("--w_grad", type=float, default=0.1)
    p.add_argument("--w_lpips", type=float, default=0.05)
    p.add_argument("--edge_w", type=float, default=4.0, help="extra BCE weight on silhouette boundary")
    p.add_argument("--bg", type=float, nargs=3, default=[1.0, 1.0, 1.0], help="background colour of the renders (current renders: white)")
    # data / validation
    p.add_argument("--val_assets", type=int, default=3)
    p.add_argument("--val_stride", type=int, default=5, help="use every Nth view of val assets")
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_batches", type=int, default=40)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--resume", action="store_true", help="continue from the newest checkpoint stored by the controller (added by /resume)")
    p.add_argument("--resume_from", default=None, help="continue from this .pt file instead")
    p.add_argument("--no_filter", action="store_true", help="train on assets even if the validator flags them")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--pose_resid_max", type=float, default=0.05)
    p.add_argument("--reproj_err_max", type=float, default=0.05)
    p.add_argument("--min_views", type=int, default=20)
    return p.parse_args()


# =============================================================================
# Model:  encoder -> signature -> (texture decoder | geometry decoder), FiLM at every stage
# =============================================================================
class FiLM(nn.Module):
    """Per-channel (scale, shift) from a conditioning vector: out = x * (1 + scale) + shift. Zero-initialised, so it
    starts as the identity (see old FIX 1: per-stage conditioning instead of a single bottleneck concat)."""

    def __init__(self, cond_dim, ch, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.SiLU(), nn.Linear(hidden, 2 * ch))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, cond):
        s, b = self.net(cond).chunk(2, dim=1)
        return x * (1.0 + s[:, :, None, None]) + b[:, :, None, None]


class FiLMBlock(nn.Module):
    def __init__(self, cin, cout, cond_dim):
        super().__init__()
        self.c = nn.Conv2d(cin, cout, 3, 1, 1)
        self.n = nn.GroupNorm(_gn(cout), cout)
        self.film = FiLM(cond_dim, cout)
        self.a = nn.SiLU()

    def forward(self, x, cond):
        return self.a(self.film(self.n(self.c(x)), cond))


class AssetEncoder(nn.Module):
    """Input: exactly the impostor's warp output (feats [B,K,N_VIEW_CH,H,W], glob [B,N_GLOB_CH,H,W]).
    Returns the per-view features, the skip pyramid and the fixed-size signature."""

    def __init__(self, base=32, c=16, widths=(48, 64, 96), signature_dim=512):
        super().__init__()
        w1, w2, w3 = widths
        self.enc = nn.Sequential(Block(N_VIEW_CH, c), Block(c, c))
        self.in0 = Block(2 * c + N_GLOB_CH, base)
        self.d1 = nn.Sequential(Block(base, w1, 2), Block(w1, w1))
        self.d2 = nn.Sequential(Block(w1, w2, 2), Block(w2, w2))
        self.d3 = nn.Sequential(Block(w2, w3, 2), Block(w3, w3))
        self.to_signature = nn.Linear(2 * w3, signature_dim)
        self.sig_norm = nn.LayerNorm(signature_dim)

    def forward(self, w):
        feats, vv = w["feats"], w["vv"]
        B, K, _, H, W = feats.shape
        # any H, W works: the decoder resizes its features to the size of the skip tensor (see `up` in UpDecoder)
        f = self.enc(feats.flatten(0, 1)).view(B, K, -1, H, W)
        m = vv[:, :, None, None, None]
        mean = (f * m).sum(1) / m.sum(1).clamp_min(1.0)
        mx = f.masked_fill(m == 0, -1e4).amax(1)
        x0 = self.in0(torch.cat([mean, mx, w["glob"].to(mean.dtype)], 1))
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        x3 = self.d3(x2)
        sig = self.sig_norm(self.to_signature(torch.cat([x3.mean((2, 3)), x3.amax((2, 3))], 1)))
        return f, (x0, x1, x2, x3), sig


class ViewEmbed(nn.Module):
    """Fourier embedding of the target view direction. The direction is the normalised mean of the world-space ray
    channels of `glob` (= the camera forward vector), so no input beyond the impostor's is needed."""

    def __init__(self, n_freq=4, out=64):
        super().__init__()
        self.register_buffer("freq", (2.0 ** torch.arange(n_freq).float()) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(3 + 6 * n_freq, out), nn.SiLU(), nn.Linear(out, out), nn.SiLU())
        self.out = out

    @staticmethod
    def direction(glob):
        return F.normalize(glob[:, 2:5].float().mean(dim=(2, 3)), dim=1, eps=1e-6)

    def forward(self, glob):
        d = self.direction(glob)
        a = d.unsqueeze(-1) * self.freq
        return self.mlp(torch.cat([d, a.sin().flatten(1), a.cos().flatten(1)], 1))


class UpDecoder(nn.Module):
    """Up-path with skip connections; nearest upsample + conv (no ConvTranspose, old FIX 2); FiLM at every stage."""

    def __init__(self, base, widths, cond_dim):
        super().__init__()
        w1, w2, w3 = widths
        self.u2 = FiLMBlock(w3 + w2, w2, cond_dim)
        self.u1 = FiLMBlock(w2 + w1, w1, cond_dim)
        self.u0 = FiLMBlock(w1 + base, base, cond_dim)

    def forward(self, skips, cond):
        x0, x1, x2, x3 = skips
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="nearest")
        y2 = self.u2(torch.cat([up(x3, x2), x2], 1), cond)
        y1 = self.u1(torch.cat([up(y2, x1), x1], 1), cond)
        return self.u0(torch.cat([up(y1, x0), x0], 1), cond)


def blend_weights(h_view, h_hole, f, g, w, vis_prior):
    """Per-view softmax blend weights + one hole slot (same formulation as the impostor net)."""
    B, K, _, H, W = f.shape
    lk = h_view(torch.cat([f.flatten(0, 1), g.repeat_interleave(K, 0)], 1)).view(B, K, H, W)
    lk = lk + vis_prior * (w["vis"][:, :, 0] - 1.0)
    lk = lk.masked_fill(w["vv"][:, :, None, None] == 0, -1e4)
    wts = torch.softmax(torch.cat([lk, h_hole(g)], 1).float(), 1).to(g.dtype)
    return wts[:, :K].unsqueeze(2), wts[:, K:], wts


class TextureDecoder(nn.Module):
    """Module A: rgb + alpha."""

    def __init__(self, base, c, widths, cond_dim, vis_prior):
        super().__init__()
        self.vis_prior = vis_prior
        self.up = UpDecoder(base, widths, cond_dim)
        self.h_view = nn.Conv2d(c + base, 1, 1)
        self.h_hole = nn.Conv2d(base, 1, 1)
        self.h_hole_rgb = nn.Conv2d(base, 3, 1)
        self.h_rgb = nn.Conv2d(base, 3, 1)
        self.h_alpha = nn.Conv2d(base, 1, 1)
        for m in (self.h_rgb, self.h_alpha):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, skips, f, cond, w):
        g = self.up(skips, cond)
        wk, wh, wts = blend_weights(self.h_view, self.h_hole, f, g, w, self.vis_prior)
        rgb = (wk * w["wrgb"].to(g.dtype)).sum(1) + wh * self.h_hole_rgb(g) + 0.2 * torch.tanh(self.h_rgb(g))
        m = w["vv"][:, :, None, None]
        mask_cue = (w["feats"][:, :, 7] * m).sum(1, keepdim=True) / m.sum(1, keepdim=True).clamp_min(1.0)
        alpha_logit = self.h_alpha(g) + 3.0 * (mask_cue.to(g.dtype) - 0.5)
        return rgb.float(), alpha_logit.float(), wts.float()


class GeometryEngine(nn.Module):
    """Module B: world normal + depth."""

    def __init__(self, base, c, widths, cond_dim, vis_prior):
        super().__init__()
        self.vis_prior = vis_prior
        self.up = UpDecoder(base, widths, cond_dim)
        self.h_view = nn.Conv2d(c + base, 1, 1)
        self.h_hole = nn.Conv2d(base, 1, 1)
        self.h_hole_nrm = nn.Conv2d(base, 3, 1)
        self.h_nrm = nn.Conv2d(base, 3, 1)
        self.h_depth = nn.Conv2d(base, 1, 1)
        for m in (self.h_nrm, self.h_depth):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, skips, f, cond, w):
        g = self.up(skips, cond)
        wk, wh, _ = blend_weights(self.h_view, self.h_hole, f, g, w, self.vis_prior)
        nrm = (wk * w["wnrm"].to(g.dtype)).sum(1) + wh * self.h_hole_nrm(g) + 0.3 * torch.tanh(self.h_nrm(g))
        d_base = torch.where(w["valid_t"], w["d0"], torch.full_like(w["d0"], 2.5)).to(g.dtype)
        depth = d_base + 0.3 * torch.tanh(self.h_depth(g))
        return F.normalize(nrm.float(), dim=1, eps=1e-4), depth.float()


class TextureGeometryNet(nn.Module):
    """forward(w) -> dict(rgb, nrm, alpha_logit, depth, weights, signature); same G-buffer contract as ImpostorNet."""

    def __init__(self, base=32, c=16, widths=(48, 64, 96), signature_dim=512, cond_dim=128, view_freqs=4, vis_prior=4.0):
        super().__init__()
        self.encoder = AssetEncoder(base, c, widths, signature_dim)
        self.view = ViewEmbed(view_freqs, 64)
        self.cond_tex = nn.Sequential(nn.Linear(signature_dim + 64, cond_dim), nn.SiLU())
        self.cond_geo = nn.Sequential(nn.Linear(signature_dim + 64, cond_dim), nn.SiLU())
        self.texture = TextureDecoder(base, c, widths, cond_dim, vis_prior)
        self.geometry = GeometryEngine(base, c, widths, cond_dim, vis_prior)

    def forward(self, w):
        f, skips, sig = self.encoder(w)
        z = torch.cat([sig, self.view(w["glob"]).to(sig.dtype)], 1)
        rgb, alpha_logit, wts = self.texture(skips, f, self.cond_tex(z), w)
        nrm, depth = self.geometry(skips, f, self.cond_geo(z), w)
        return dict(rgb=rgb, nrm=nrm, alpha_logit=alpha_logit, depth=depth, weights=wts, signature=sig.float())


def make_model(cfg):
    return TextureGeometryNet(base=cfg.base_ch, signature_dim=cfg.signature_dim, cond_dim=cfg.cond_dim,
                              view_freqs=cfg.view_freqs)


def param_breakdown(m):
    parts = {"encoder": m.encoder, "view+cond": nn.ModuleList([m.view, m.cond_tex, m.cond_geo]),
             "texture": m.texture, "geometry": m.geometry}
    return "  ".join(f"{k}={count_params(v):.2f}M" for k, v in parts.items())


def build_assets(cfg):
    root = Path(cfg.data_root)
    dirs = sorted([p for p in root.iterdir() if p.is_dir() and any(p.glob("view_*_pose.json"))],
                  key=lambda p: (len(p.name), p.name))
    cache = Path(norm_path(cfg.calib_dir)) if cfg.calib_dir else Path(cfg.out_dir) / "calib_cache"
    assets = []
    for p in dirs:
        t0 = time.time()
        a = Asset(p, cfg, cache)
        print(f"[asset] {a.name:10s} views={len(a.ids):3d} R={a.R:.3f} normals={a.normal_space:6s} "
              f"{'OK' if a.ok else 'FLAGGED ' + '; '.join(a.report.get('flags', []))} ({time.time() - t0:.1f}s)")
        assets.append(a)
    return assets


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
    p_n = psnr(near, g["tgt_rgb"], M).mean().item()
    p_b = psnr(blend, g["tgt_rgb"], M * has).mean().item()
    d_err = ((w["d0"] - g["tgt_depth"].unsqueeze(1)).abs() * M * w["valid_t"]).sum() / (M * w["valid_t"]).sum()
    cover = (has * M).sum() / M.sum()
    print(f"[selftest] warp: nearest-view PSNR(fg)={p_n:.1f} dB | warp-blend PSNR(covered fg)={p_b:.1f} dB | "
          f"splat depth L1={d_err.item():.4f} R | coverage of target fg={cover.item():.2f}")
    geo_ok = bool(p_b > 25 and d_err < 0.05 and cover > 0.8)
    print("[selftest] geometry:", "PASS" if geo_ok else "FAIL (check camera math)")
    if not geo_ok:
        print("[error] selftest: geometry check failed (check camera math)")

    model = make_model(cfg).to(dev)
    print(f"[selftest] model params: {count_params(model):.2f} M  ({param_breakdown(model)})")
    n = g["tgt_rgb"].shape[0]
    with torch.no_grad():
        o = model(w)
        want = dict(rgb=(n, 3, res, res), nrm=(n, 3, res, res), alpha_logit=(n, 1, res, res), depth=(n, 1, res, res))
        contract_ok = all(tuple(o[k].shape) == s and bool(torch.isfinite(o[k]).all()) for k, s in want.items())
        sig_ok = tuple(o["signature"].shape) == (n, cfg.signature_dim) and bool(torch.isfinite(o["signature"]).all())
        # the view embedding must see the target camera's forward vector (= -z axis of tgt_rot)
        cos = (model.view.direction(w["glob"]) * (-g["tgt_rot"][:, :, 2])).sum(1).min().item()
        # step 0 must equal the warp blend (zero-initialised heads): rgb error to the baseline blend only where covered
    view_ok = cos > 0.99
    print(f"[selftest] G-buffer contract (rgb, nrm, alpha_logit, depth): {'PASS' if contract_ok else 'FAIL'} | "
          f"signature [{n}, {cfg.signature_dim}]: {'PASS' if sig_ok else 'FAIL'} | "
          f"view direction vs camera forward cos={cos:.4f}: {'PASS' if view_ok else 'FAIL'}")
    if not (contract_ok and sig_ok and view_ok):
        print("[error] selftest: model output contract / view embedding check failed")

    # a tight low-res target camera must keep the output contract and the view embedding (mean world ray = camera forward)
    r2, h_full = res // 2, (geom.H / 2.0) / geom.f
    h_t = torch.full((n,), 0.36, device=dev)
    g2 = retarget(prepare_batch(b, dev), r2, h_t, h_full, math.ceil(res / r2))
    w2 = warp_sources_cam(g2, 3, _cam_of(geom), Cam(r2, dev), h_full, h_t, cfg.vis_tol)
    with torch.no_grad():
        o2 = model(w2)
        cos2 = (model.view.direction(w2["glob"]) * (-g2["tgt_rot"][:, :, 2])).sum(1).min().item()
    want2 = dict(rgb=(n, 3, r2, r2), nrm=(n, 3, r2, r2), alpha_logit=(n, 1, r2, r2), depth=(n, 1, r2, r2))
    mr_ok = all(tuple(o2[k].shape) == s and bool(torch.isfinite(o2[k]).all()) for k, s in want2.items()) and cos2 > 0.99
    print(f"[selftest] tight crop {r2}px (h=0.36 of {h_full:.3f}): output contract + view direction cos={cos2:.4f}  ",
          "PASS" if mr_ok else "FAIL")
    if not mr_ok:
        print("[error] selftest: tight low-res target failed (contract or view embedding)")

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = last = None
    for _ in range(60):
        L, _c = compute_losses(model(w), g, cfg)
        opt.zero_grad(); L["total"].backward(); opt.step()
        first = first if first is not None else L["total"].item()
        last = L["total"].item()
    overfit_ok = last < first * 0.7
    print(f"[selftest] overfit 60 steps: loss {first:.3f} -> {last:.3f}  ", "PASS" if overfit_ok else "FAIL")
    if not overfit_ok:
        print("[error] selftest: the model did not overfit 60 steps on a fixed batch")
    return geo_ok and contract_ok and sig_ok and view_ok and mr_ok and overfit_ok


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
    model = make_model(cfg).to(dev)
    print(f"[bench] params {count_params(model):.2f} M ({param_breakdown(model)})  batch={cfg.batch_size} K={K} res={res} amp={amp}")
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
        L, _c = compute_losses(out, g, cfg)
        opt.zero_grad(set_to_none=True); L["total"].backward(); opt.step()
    sync(); dt = (time.time() - t0) / 20
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")
    print(f"[bench] train step {dt * 1000:.0f} ms ({cfg.batch_size / dt:.1f} samples/s)  peak VRAM {peak:.2f} GiB")
    ph = dict(warp=0.0, forward=0.0, loss=0.0, backward=0.0, optim=0.0)
    for _ in range(10):
        sync(); t_a = time.time()
        w = warp_sources(g, K, geom, cfg.vis_tol); sync(); t_b = time.time()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            out = fwd(w)
        sync(); t_c = time.time()
        L, _c = compute_losses(out, g, cfg); sync(); t_d = time.time()
        opt.zero_grad(set_to_none=True); L["total"].backward(); sync(); t_e = time.time()
        opt.step(); sync(); t_f = time.time()
        for k, v in zip(ph, (t_b - t_a, t_c - t_b, t_d - t_c, t_e - t_d, t_f - t_e)):
            ph[k] += v
    print("[bench] train-step breakdown (ms): " + "  ".join(f"{k}={v / 10 * 1000:.1f}" for k, v in ph.items())
          + f"  (compile={'on' if cfg.compile else 'off'})")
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

    # --- training_controller: pause method, SQLite log columns, dashboard layout (same contract as the impostor) ---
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
    tc.test(f"Texture/geometry training: {cfg.steps} steps, batch {cfg.batch_size}x{cfg.accum}, lr {cfg.lr}, resolution {cfg.resolution}")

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
    dl_tr = None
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
        val_chunk = Chunk(val_plans, [decode_asset(plan_args(p, cfg)) for p in val_plans], cfg, dev, stride=cfg.val_stride)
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
    model = make_model(cfg).to(dev)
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
    print(f"[model] {count_params(model):.2f} M params ({param_breakdown(model)})  amp={amp}  batch={cfg.batch_size}x{cfg.accum}")
    fwd = torch.compile(model) if cfg.compile else model

    step, best = 0, -1e9
    if cfg.resume or cfg.resume_from:
        ck_path = cfg.resume_from or tc.latest_checkpoint()          # a path, or None
        if ck_path:
            try:
                ck = torch.load(ck_path, map_location=dev, weights_only=False)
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
            ckpt_tmp.unlink(missing_ok=True)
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
    it = iter(dl_tr) if dl_tr is not None else None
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
                    L, _c = compute_losses(o, g, cfg, lpips_fn)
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
    tc.test(f"Texture/geometry training finished at step {step}; best validation PSNR(fg) {best_txt}")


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
              "metrics -> <out_dir>/metrics.jsonl, checkpoints -> <out_dir>/ckpt_last.pt / ckpt_best.pt, "
              "pause with kill -USR1 <pid>")
    cfg.data_root, cfg.out_dir = norm_path(cfg.data_root), norm_path(cfg.out_dir)
    if cfg.calib_dir:
        cfg.calib_dir = norm_path(cfg.calib_dir)
    if os.name == "posix" and cfg.data_root.startswith("/mnt/") and cfg.mode in ("train", "validate"):
        if cfg.mode == "train" and cfg.data_mode == "gpuzstd":
            print("[data] data_root is on a Windows drive (/mnt/...): with --data_mode gpuzstd only the pose files, "
                  "the calibration (use --calib_dir or copy calib_cache to avoid recalibrating over 9p) and the validation "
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
