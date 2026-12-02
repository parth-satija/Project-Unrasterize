"""
train_neural_texture_geometry_signature.py
==========================================
The LEGACY architecture of train_neural_texture_geometry_legacy.py (per-asset signature made by an encoder, decoded by a
texture decoder + a geometry engine + an edge-aware upscaler) trained and run exactly like train_neural_impostor.py /
train_neural_texture_geometry.py.

MODEL  (same modules, same layer shapes and same state-dict key names as the legacy Compositor)
  AssetEncoder  : RGB view -> 7x7 stem -> 3 strided convs + ResidualBlocks -> global avg-pool -> Linear -> SIGNATURE.
                  One signature per view; the K source views of a sample are encoded independently and POOLED (masked
                  mean) into ONE per-asset signature, which is what `bake_signature` did in the legacy script.
  TextureDecoder: signature -> Linear -> 8x8 seed -> FiLMUpBlocks (nearest upsample + conv + InstanceNorm + FiLM +
                  ResidualBlock) -> RGB (sigmoid) + alpha logit.   FiLM at EVERY stage (old FIX 1, FIX 2).
  UNetGeometryEngine: same structure -> depth + world normal.
  EdgeAwarePixelShuffleUpscaler (Module C): Sobel-guided PixelShuffle upscaler with fixed anti-alias blurs (old FIX 2).
  The decoders see NOTHING but the signature and the target camera: there is no warp feature, no skip connection from the
  source images. That is the point of the architecture (a fixed-size asset code, memorisation impossible by construction).

TRAINING / PIPELINE  (shared with the impostor, imported from train_neural_impostor.py, never copied)
  * data: leave-one-out targets, the K=3 (6) source views bracketing the target on the spherical Delaunay triangulation,
    VRAM-resident chunk streaming (--data_mode gpu), GPU-compressed set (--data_mode gpuzstd, same .gzc cache), loader mode
  * G-buffer output contract (rgb, nrm [world], alpha_logit, depth [R units]) -> the impostor's compute_losses / psnr / iou /
    baselines are used unchanged, validation also reports the warp-blend baseline
  * fused AdamW, cosine LR with warm-up, bf16 autocast, EMA with a fused lerp, grad clipping with a non-finite guard read
    through a blocking CUDA event, optional CUDA graphs, step throttle, low-priority decode workers, LPIPS
  * training_controller integration (pause / resume / SQLite log columns / dashboard / checkpoints) and the WSL2 stand-in
    (metrics.jsonl, ckpt_last.pt / ckpt_best.pt, pause with kill -USR1 <pid>)

WHAT THE ENCODER / DECODER GET  (the glue between the legacy model and the impostor data)
  encoder input : each source view composited back onto the render background (rgb * mask + bg * (1 - mask)), i.e. the plain
                  render the legacy encoder was trained on (the impostor's padded colour would hide the silhouette).
  viewpoint     : 16-d vector built from the TARGET camera pose: [dir(3), cam x(3), cam y(3), cam z(3), sin/cos elevation,
                  sin/cos azimuth] (legacy: pose["vec"][:16]; the renders' pose vec is not part of the impostor batch).
  geometry cond.: the legacy geometry engine was FiLM-conditioned on a 32-d "lighting" vector. The impostor data carries no
                  lighting, and depth / world normals at a given camera depend on the camera, so the geometry engine is
                  conditioned on the same 16-d viewpoint vector (its `lighting_dim` is set to 16).

DIFFERENCES FROM THE LEGACY SCRIPT (all forced by the shared pipeline, listed so nothing is silent)
  * output resolution = --resolution (G-buffer targets). The decoders generate at --low_res (default resolution // 4, the
    legacy 256 -> 1024 ratio) and Module C upscales by resolution / low_res. --low_res = --resolution makes Module C a
    refinement stage without upsampling (sharper silhouettes, a bit more compute). low_res must be 8 * 2^n, the ratio a power of 2.
  * alpha logit / world normal come out of the low-res decoders and are upsampled bilinearly (legacy did the same for alpha).
  * output heads: to_depth and the depth channel of to_rgbd start with bias 2.5 (the camera distance in R units); same layers.
  * dropped: seven-point head + loss, lighting-invariance loss, contrastive loss (needs asset ids, which the batch does not
    carry), the raw-background pinning loss, epochs / CSV / early stopping (use --steps and the controller), TPU/XLA, --multires
    (the decoder generates a fixed resolution).
  * losses = the impostor's G-buffer loss + w_material * material-consistency (the K per-view signatures of one asset must
    agree, legacy `material_consistency_loss`, masked by the valid views). `sig_div` is logged too: the std of the pooled
    signature over the batch, a collapse monitor (it going to ~0 means the signature carries no asset information).

Usage (WSL2 first, Windows works too)
  python train_neural_texture_geometry_signature.py --mode selftest   # warp sanity + contract + signature properties + overfit
  python train_neural_texture_geometry_signature.py --mode validate   # audit renders
  python train_neural_texture_geometry_signature.py --mode bench      # VRAM / speed; encode-once vs decode-per-view latency
  python train_neural_texture_geometry_signature.py --mode train
  python train_neural_texture_geometry_signature.py --mode bake --checkpoint <ckpt.pt>   # one signature per asset (EMA weights)
  python train_neural_texture_geometry_signature.py --mode train --auto_decoder --out_dir D:\\project\\runs\\texture_geometry_signature_ad

AUTO-DECODER TEST  (--auto_decoder)
  Diagnostic: "is the encoder (or --w_material) the bottleneck, or the decoders?". The encoder is removed and every TRAIN asset
  gets a FREE learnable signature (nn.Embedding [n_train_assets, signature_dim], random init, std --ad_init_std) trained jointly
  with the decoders under the same G-buffer losses. Reading the result:
    * train assets render sharply from free codes  -> the decoders are fine; the encoder / the material loss is what limits Model 3
    * train assets are still blobs                 -> decoders / view conditioning / losses are the limit; a longer signature
                                                      (or a better encoder) will not help
  Details: train on the same train split as a normal run (the held-out assets have no code, so the [val] lines are measured on
  TRAIN samples with the EMA weights); the K source views are never used, so training fetches K=1; --cuda_graph is disabled;
  material loss is 0 by construction. --mode bake on an auto-decoder checkpoint writes the codes to asset_signatures.pt.
  Use a separate --out_dir so the checkpoints / samples do not mix with a normal run.

Needs train_neural_impostor.py (and for the optional paths cuda_graph_step.py, gpu_zstd_data.py, gzc_format.py) next to this
file. Calibration is shared: pass --calib_dir <impostor out_dir>/calib_cache to reuse the impostor's calibration.

TRAINING CONTROLLER
-------------------
    /add_scripts texsig D:\\project\\train_neural_texture_geometry_signature.py
    /open_script texsig
    /add_config quick --steps 2000 --val_every 500 --save_every 500
    /run_script quick
    /dashboard training      /panel train      /panel val      /panel checkpoint      /panel data      /panel error
    /pause      /resume      /checkpoints      /export_checkpoint best D:\\project\\runs\\texture_geometry_signature

SQLite columns = the impostor's + material, sig_div (appended), checkpoint dict (model, ema, opt, step, best, args) as before.
Without the controller the stand-in is used: metrics.jsonl + ckpt_last.pt / ckpt_best.pt in --out_dir, pause with
kill -USR1 <pid>, continue with --resume.

COOL / FAST PATH (WSL2, RTX laptop): --data_mode gpuzstd --cache_dir <.gzc folder> --step_sleep_ms 25 --cuda_graph
(--cuda_graph needs --accum 1 --k_max 3 --view_dropout 0, no --compile; it falls back to the eager loop if capture fails).
Unlike the warp-based nets this model needs no warp at all at train or inference time, so the CUDA graph is just
encoder + decoders + loss.
"""
from __future__ import annotations

import argparse
import copy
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
from PIL import Image
from torch.utils.data import DataLoader

try:                                    # selftest / validate / bench / bake also work without the controller
    import training_controller as tc
except ImportError:
    tc = None

from train_neural_impostor import (
    DASH_WIDGETS, LOG_COLUMNS, NAN,
    EMA, Asset, AssetPlan, Chunk, ChunkStreamer, FiniteFlag, Geom, ImpostorDataset, StandaloneTC, ValLoader,
    _bg_tensor, apply_view_dropout, baselines, cosine_lr, count_params, cuda_graph_blockers, decode_asset,
    fail, fmt_eta, focal_px, fov_default, iou, make_lpips, make_optimizer, norm_graph_lr, norm_path, pick_k,
    plan_args, prepare_batch, psnr, set_lr, setup_device, synthetic_batch, warp_sources,
)
from train_neural_impostor import compute_losses as impostor_losses

VIEW_DIM = 16            # viewpoint vector size (legacy viewpoint_dim)
DEPTH_INIT = 2.5         # camera distance in R units: initial depth prediction
LOG_COLUMNS_SIG = LOG_COLUMNS + ["material", "sig_div"]
ARCH_KEYS = ("signature_dim", "low_res", "decoder_ch", "resolution")


# =============================================================================
# Args  (the impostor's flags and defaults, plus the model flags)
# =============================================================================
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--mode", default="train", choices=["train", "validate", "bench", "selftest", "bake"])
    p.add_argument("--data_root", default=r"D:\project\renders")
    p.add_argument("--out_dir", default=r"D:\project\runs\texture_geometry_signature")
    p.add_argument("--calib_dir", default=None,
                   help="folder with the <asset>.json calibration files (default <out_dir>/calib_cache); point it at the "
                        "impostor's calib_cache to share one calibration")
    p.add_argument("--resolution", type=int, default=256, help="output / target resolution, must be divisible by 8")
    p.add_argument("--fov_deg", type=float, default=None, help="default: 2*asin(1.15/2.5) as in blender_render_asset.py")
    # model (legacy Compositor)
    p.add_argument("--signature_dim", type=int, default=512, help="size of the asset signature")
    p.add_argument("--low_res", type=int, default=0,
                   help="resolution the decoders generate at (8 * 2^n; --resolution / low_res must be a power of 2). "
                        "0 = resolution // 4 (the legacy 256 -> 1024 ratio). Module C upscales low_res -> resolution")
    p.add_argument("--decoder_ch", type=int, default=512, help="channels of the 8x8 decoder seed (legacy base_channels)")
    p.add_argument("--auto_decoder", action="store_true",
                   help="diagnostic: no encoder; every TRAIN asset gets a free learnable signature (nn.Embedding) trained with the "
                        "decoders. Tests whether the decoders can render the assets from unconstrained codes (--mode train / bake)")
    p.add_argument("--ad_init_std", type=float, default=0.1,
                   help="--auto_decoder: std of the random initial signatures (baked encoder signatures have std ~0.13)")
    # sampling
    p.add_argument("--k_max", type=int, default=3, choices=[3, 6], help="source views per sample: 3 = triangle, 6 = + 3 opposite vertices")
    p.add_argument("--p_extra", type=float, default=0.5, help="when k_max=6: probability a batch uses all 6 views")
    p.add_argument("--view_dropout", type=float, default=0.0, help="probability of invalidating one random source view per batch")
    p.add_argument("--vis_tol", type=float, default=0.04, help="visibility depth tolerance (R units); only the validation baselines use the warp")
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
    # loss weights (the impostor's G-buffer loss + the legacy material-consistency term)
    p.add_argument("--w_comp", type=float, default=0.5)
    p.add_argument("--w_fg", type=float, default=1.0)
    p.add_argument("--w_alpha", type=float, default=1.0)
    p.add_argument("--w_depth", type=float, default=0.2)
    p.add_argument("--w_normal", type=float, default=0.2)
    p.add_argument("--w_grad", type=float, default=0.1)
    p.add_argument("--w_lpips", type=float, default=0.05)
    p.add_argument("--w_material", type=float, default=1.0,
                   help="weight of the cross-view signature consistency (the K views of one asset must give one signature)")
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
    p.add_argument("--checkpoint", default=None, help="--mode bake: the checkpoint whose EMA weights make the signatures")
    p.add_argument("--bake_batch", type=int, default=16, help="--mode bake: views encoded per forward pass")
    p.add_argument("--no_filter", action="store_true", help="train on assets even if the validator flags them")
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--pose_resid_max", type=float, default=0.05)
    p.add_argument("--reproj_err_max", type=float, default=0.05)
    p.add_argument("--min_views", type=int, default=20)
    return p.parse_args()


def resolve_low_res(cfg):
    return cfg.low_res if cfg.low_res > 0 else cfg.resolution // 4


def check_res(cfg):
    """'' if the resolution settings give a valid architecture, otherwise the reason."""
    r, low = cfg.resolution, resolve_low_res(cfg)
    pow2 = lambda n: n > 0 and n & (n - 1) == 0
    if r < 32:
        return "--resolution must be at least 32 (the encoder downsamples 16x)"
    if low < 8 or low % 8 or not pow2(low // 8):
        return f"low_res must be 8 * 2^n, got {low}"
    if low > r or r % low or not pow2(r // low):
        return f"--resolution ({r}) / low_res ({low}) must be a power of 2"
    return ""


def arch_cfg(cfg, res):
    """cfg for a model at another output resolution but the same low-res ratio (selftest on CPU uses 64 px)."""
    c = copy.copy(cfg)
    scale = cfg.resolution // resolve_low_res(cfg)
    c.resolution, c.low_res = res, max(8, res // scale)
    return c


# =============================================================================
# Model: the legacy Compositor (encoder -> signature -> texture decoder + geometry engine -> upscaler)
# =============================================================================
class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.InstanceNorm2d(channels, affine=True),
        )
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        return self.act(x + self.block(x))


class FiLMGenerator(nn.Module):
    """Per-channel (scale, shift) from a conditioning vector: out = x * (1 + scale) + shift, zero-initialised (identity)."""

    def __init__(self, cond_dim: int, channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.LeakyReLU(0.2, inplace=True), nn.Linear(hidden, channels * 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.channels = channels

    def forward(self, x, cond):
        scale, shift = self.net(cond).chunk(2, dim=1)
        return x * (1.0 + scale.view(-1, self.channels, 1, 1)) + shift.view(-1, self.channels, 1, 1)


class FiLMUpBlock(nn.Module):
    """nearest upsample -> conv -> InstanceNorm -> FiLM -> act -> ResidualBlock (old FIX 1 + FIX 2: no ConvTranspose)."""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.film = FiLMGenerator(cond_dim, out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.res = ResidualBlock(out_ch)

    def forward(self, x, cond):
        h = self.norm(self.conv(self.up(x)))
        return self.res(self.act(self.film(h, cond)))


class AssetEncoder(nn.Module):
    """RGB view [B,3,H,W] -> signature [B,signature_dim]. Fixed-size output (anti-memorisation)."""

    def __init__(self, in_channels: int = 3, signature_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_channels, 64, 7, stride=2, padding=3),
                                  nn.InstanceNorm2d(64, affine=True), nn.LeakyReLU(0.2, inplace=True))
        self.down = nn.Sequential(
            nn.Conv2d(64, 128, 4, stride=2, padding=1), nn.InstanceNorm2d(128, affine=True), nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(128),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), nn.InstanceNorm2d(256, affine=True), nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(256),
            nn.Conv2d(256, 512, 4, stride=2, padding=1), nn.InstanceNorm2d(512, affine=True), nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.to_signature = nn.Linear(512, signature_dim)

    def forward(self, x):
        return self.to_signature(self.pool(self.down(self.stem(x))).flatten(1))

    def forward_multiview(self, x):
        """x [B,K,3,H,W] -> [B,K,signature_dim]: every view encoded independently."""
        b, k = x.shape[:2]
        return self.forward(x.flatten(0, 1)).view(b, k, -1)


class TextureDecoder(nn.Module):
    """Module A: signature (+ FiLM on the viewpoint at every stage) -> rgb (sigmoid) + alpha logit at out_res."""

    def __init__(self, signature_dim, viewpoint_dim, base_res=8, out_res=256, base_channels=512):
        super().__init__()
        self.base_res, self.base_channels = base_res, base_channels
        self.fc = nn.Linear(signature_dim, base_channels * base_res * base_res)
        blocks, ch = [], base_channels
        for _ in range(int(math.log2(out_res // base_res))):
            out_ch = max(ch // 2, 32)
            blocks.append(FiLMUpBlock(ch, out_ch, cond_dim=viewpoint_dim))
            ch = out_ch
        self.up_blocks = nn.ModuleList(blocks)
        self.to_rgba = nn.Conv2d(ch, 4, 3, padding=1)

    def forward(self, signature, viewpoint):
        h = self.fc(signature).view(-1, self.base_channels, self.base_res, self.base_res)
        for block in self.up_blocks:
            h = block(h, viewpoint)
        out = self.to_rgba(h)
        return torch.sigmoid(out[:, :3]), out[:, 3:4]


class UNetGeometryEngine(nn.Module):
    """Module B: signature (+ FiLM at every stage) -> depth + unit normal at out_res. `lighting_dim` is the width of the
    conditioning vector; in this script it is the 16-d viewpoint (see the module docstring)."""

    def __init__(self, signature_dim, lighting_dim, out_res=256, base_res=8, base_channels=512):
        super().__init__()
        self.base_res, self.base_channels = base_res, base_channels
        self.fc = nn.Linear(signature_dim, base_channels * base_res * base_res)
        self.up_blocks = nn.ModuleList()
        ch = base_channels
        for _ in range(int(math.log2(out_res // base_res))):
            out_ch = max(ch // 2, 32)
            self.up_blocks.append(FiLMUpBlock(ch, out_ch, cond_dim=lighting_dim))
            ch = out_ch
        self.refine = nn.Sequential(ResidualBlock(ch), ResidualBlock(ch))
        self.to_depth = nn.Conv2d(ch, 1, 3, padding=1)
        self.to_normal = nn.Sequential(nn.Conv2d(ch, 3, 3, padding=1), nn.Tanh())

    def forward(self, signature, cond):
        h = self.fc(signature).view(-1, self.base_channels, self.base_res, self.base_res)
        for block in self.up_blocks:
            h = block(h, cond)
        h = self.refine(h)
        return self.to_depth(h), F.normalize(self.to_normal(h), dim=1, eps=1e-6)


class SobelEdgeGuide(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", kx.t().contiguous().view(1, 1, 3, 3))

    def forward(self, x):
        gray = x.mean(dim=1, keepdim=True)
        gx, gy = F.conv2d(gray, self.kx.to(gray.dtype), padding=1), F.conv2d(gray, self.ky.to(gray.dtype), padding=1)
        edge = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return edge / (edge.amax(dim=(2, 3), keepdim=True) + 1e-6)


class EdgeAwarePixelShuffleUpscaler(nn.Module):
    """Module C: rgb + depth (4 ch) + Sobel edge map -> residual stem -> PixelShuffle stages, each followed by a fixed 3x3
    box blur (kills the PixelShuffle grid) -> rgb (sigmoid) + depth. scale = 1 gives the stem + head without upsampling."""

    def __init__(self, in_channels=4, scale=4, mid_channels=64):
        super().__init__()
        self.edge_guide = SobelEdgeGuide()
        self.stem = nn.Sequential(nn.Conv2d(in_channels + 1, mid_channels, 3, padding=1), nn.LeakyReLU(0.2, inplace=True),
                                  ResidualBlock(mid_channels), ResidualBlock(mid_channels))
        stages, blurs, ch = [], [], mid_channels
        for _ in range(int(math.log2(scale))):
            stages.append(nn.Sequential(nn.Conv2d(ch, ch * 4, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(0.2, inplace=True)))
            blur = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
            with torch.no_grad():
                blur.weight.fill_(1.0 / 9.0)
            blur.weight.requires_grad_(False)
            blurs.append(blur)
        self.upsample_stages, self.antialias_blurs = nn.ModuleList(stages), nn.ModuleList(blurs)
        self.to_rgbd = nn.Conv2d(ch, in_channels, 3, padding=1)

    def forward(self, rgb, depth):
        fused = torch.cat([rgb, depth], dim=1)
        h = self.stem(torch.cat([fused, self.edge_guide(fused)], dim=1))
        for stage, blur in zip(self.upsample_stages, self.antialias_blurs):
            h = blur(stage(h))
        out = self.to_rgbd(h)
        return torch.sigmoid(out[:, :3]), out[:, 3:4]


def view_vector(pos, rot):
    """Target camera -> the 16-d viewpoint vector. pos [B,3] (R units), rot [B,3,3] (columns = camera x, y, z in world)."""
    d = F.normalize(pos, dim=1, eps=1e-6)
    el_s = d[:, 2].clamp(-1, 1)
    el_c = (1 - el_s ** 2).clamp_min(0).sqrt()
    az = torch.atan2(d[:, 1], d[:, 0])
    return torch.cat([d, rot[:, :, 0], rot[:, :, 1], rot[:, :, 2],
                      el_s[:, None], el_c[:, None], az.sin()[:, None], az.cos()[:, None]], 1)


class Compositor(nn.Module):
    """forward(w) -> dict(rgb, nrm, alpha_logit, depth, signature, signatures, vv, ...): the impostor's G-buffer contract.
    w = dict(src_img [B,K,3,H,W], vv [B,K] valid views, view [B,16] target viewpoint)  (see make_input_fn)."""

    def __init__(self, signature_dim=512, low_res=64, high_res=256, decoder_ch=512, n_codes=0, code_std=0.1):
        super().__init__()
        self.high_res, self.low_res = high_res, low_res
        self.n_codes = n_codes
        if n_codes:                       # --auto_decoder: a free signature per training asset instead of an encoder
            self.encoder = None
            self.codes = nn.Embedding(n_codes, signature_dim)
            nn.init.normal_(self.codes.weight, std=code_std)
        else:
            self.encoder = AssetEncoder(3, signature_dim)
        self.texture_decoder = TextureDecoder(signature_dim, VIEW_DIM, out_res=low_res, base_channels=decoder_ch)
        self.geometry_engine = UNetGeometryEngine(signature_dim, VIEW_DIM, out_res=low_res, base_channels=decoder_ch)
        self.upscaler = EdgeAwarePixelShuffleUpscaler(in_channels=4, scale=max(high_res // low_res, 1))
        nn.init.constant_(self.geometry_engine.to_depth.bias, DEPTH_INIT)       # depth starts at the camera distance
        with torch.no_grad():
            self.upscaler.to_rgbd.bias[3] = DEPTH_INIT

    def encode(self, img, vv=None):
        """img [B,K,3,H,W] source views of ONE asset per row -> (pooled signature [B,D], per-view signatures [B,K,D]).
        vv [B,K] marks the valid views (default: all). This pooled vector is the per-asset signature."""
        if self.encoder is None:
            raise RuntimeError("this model was built with --auto_decoder: it has no encoder (the signatures are model.codes)")
        sigs = self.encoder.forward_multiview(img)
        if vv is None:
            vv = torch.ones(sigs.shape[:2], device=sigs.device)
        m = vv.unsqueeze(-1).to(sigs.dtype)
        return (sigs * m).sum(1) / m.sum(1).clamp_min(1.0), sigs

    def decode(self, signature, view):
        """signature [B,D] (baked or encoded) + target viewpoint [B,16] -> G-buffer at the output resolution."""
        rgb_lo, alpha_lo = self.texture_decoder(signature, view)
        depth_lo, nrm_lo = self.geometry_engine(signature, view)
        rgb, depth = self.upscaler(rgb_lo, depth_lo)
        size = rgb.shape[-2:]
        if alpha_lo.shape[-2:] != size:
            alpha_lo = F.interpolate(alpha_lo, size=size, mode="bilinear", align_corners=False)
            nrm_lo = F.normalize(F.interpolate(nrm_lo, size=size, mode="bilinear", align_corners=False), dim=1, eps=1e-6)
        return dict(rgb=rgb.float(), nrm=nrm_lo.float(), alpha_logit=alpha_lo.float(), depth=depth.float())

    def forward(self, w):
        if self.n_codes:                  # --auto_decoder: look the signature up by asset index; no source view is used
            sig = self.codes(w["asset_idx"])
            out = self.decode(sig, w["view"])
            out.update(signature=sig.float(), signatures=sig.float().unsqueeze(1),
                       vv=torch.ones(sig.shape[0], 1, device=sig.device))      # one "view" -> material loss is exactly 0
            return out
        sig, sigs = self.encode(w["src_img"], w["vv"])
        out = self.decode(sig, w["view"])
        out.update(signature=sig.float(), signatures=sigs.float(), vv=w["vv"])
        return out


def make_model(cfg):
    n_codes = len(cfg.ad_assets) if getattr(cfg, "auto_decoder", False) else 0
    return Compositor(cfg.signature_dim, resolve_low_res(cfg), cfg.resolution, cfg.decoder_ch,
                      n_codes=n_codes, code_std=getattr(cfg, "ad_init_std", 0.1))


def param_breakdown(m):
    parts = {"encoder": m.encoder, "codes": m.codes if m.n_codes else None,
             "texture": m.texture_decoder, "geometry": m.geometry_engine, "upscaler": m.upscaler}
    return "  ".join(f"{k}={count_params(v):.2f}M" for k, v in parts.items() if v is not None)


def arch_note(cfg):
    low = resolve_low_res(cfg)
    note = f"decoders {low}px -> Module C x{cfg.resolution // low} -> {cfg.resolution}px, signature {cfg.signature_dim}"
    if getattr(cfg, "auto_decoder", False):
        note += f", AUTO-DECODER: {len(cfg.ad_assets)} free signatures, no encoder"
    return note


# =============================================================================
# Glue: impostor batch -> model inputs, losses
# =============================================================================
def make_input_fn(cfg):
    """Returns inputs(g, K, geom=None, vis_tol=None) -> the dict Compositor.forward takes. Same call signature as the
    impostor's warp_sources, so it drops into GraphedStep and the training loop; no warp is computed."""

    def inputs(g, K, geom=None, vis_tol=None):
        m = g["src_mask"][:, :K].unsqueeze(2)                              # [B,K,1,H,W]
        bg = _bg_tensor(cfg, m.device).view(1, 1, 3, 1, 1)
        img = g["src_rgb"][:, :K] * m + bg * (1 - m)                        # the plain render the encoder is meant to see
        x = dict(src_img=img, vv=g["src_valid"][:, :K].float(), view=view_vector(g["tgt_pos"], g["tgt_rot"]))
        if "asset_idx" in g:                                               # --auto_decoder: row of the code table
            x["asset_idx"] = g["asset_idx"]
        return x
    return inputs


def prep_batch(b, device):
    """The impostor's prepare_batch plus the asset index (--auto_decoder); the shared prepare_batch does not carry it."""
    g = prepare_batch(b, device)
    if "asset_idx" in b:
        g["asset_idx"] = b["asset_idx"].to(device).long()
    return g


def material_consistency_loss(sigs, vv):
    """Legacy material_consistency_loss: the per-view signatures of one asset must agree (variance across the valid views)."""
    m = vv.unsqueeze(-1)
    n = m.sum(1, keepdim=True).clamp_min(1.0)
    mean = (sigs * m).sum(1, keepdim=True) / n
    return ((((sigs - mean) ** 2) * m).sum(1) / n.squeeze(1)).mean()


def make_loss_fn():
    def loss_fn(out, g, cfg, lpips_fn=None):
        L, comp = impostor_losses(out, g, cfg, lpips_fn)
        L["material"] = material_consistency_loss(out["signatures"], out["vv"])
        L["total"] = L["total"] + cfg.w_material * L["material"]
        L["sig_div"] = out["signature"].detach().std(0, unbiased=False).mean()       # collapse monitor, no gradient
        return L, comp
    return loss_fn


@torch.no_grad()
def evaluate_sig(model, loader, geom, inputs_fn, cfg, device, K, max_batches, amp, save_path=None):
    """The impostor's evaluate(), with this model's inputs. The warp is computed only for the validation baselines."""
    model.eval()
    acc = {k: [] for k in ["psnr", "psnr_fg", "iou", "depth_l1", "normal_deg",
                           "base_nearest_psnr", "base_nearest_psnr_fg", "base_blend_psnr", "base_blend_psnr_fg", "base_blend_iou"]}
    shown = None
    bg = torch.tensor(cfg.bg, device=device).view(1, 3, 1, 1)
    for bi, b in enumerate(loader):
        if bi >= max_batches:
            break
        g = prep_batch(b, device)
        x = inputs_fn(g, K)
        w = warp_sources(g, K, geom, cfg.vis_tol)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(x)
        M = g["tgt_mask"].unsqueeze(1)
        alpha = torch.sigmoid(out["alpha_logit"])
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
# --auto_decoder: which TRAIN asset every sample belongs to (the shared pipeline's batches carry no asset id, and
# train_neural_impostor.py / gpu_zstd_data.py stay untouched: ids are attached here, per data mode)
# =============================================================================
class AdChunkStreamer(ChunkStreamer):
    """--data_mode gpu: a ChunkStreamer whose chunks know the train-asset index of every one of their views."""

    def _upload(self, g, arrays):
        chunk = super()._upload(g, arrays)
        sizes = [self.plans[a].n for a in g]                       # Chunk lays its views out asset after asset, in g order
        chunk.view_asset = torch.from_numpy(np.repeat(np.asarray(g, np.int64), sizes)).to(self.device)
        return chunk


class AdDataset(ImpostorDataset):
    """--data_mode loader: items also carry the index of their asset in the list the dataset was built from."""

    def __getitem__(self, k):
        d = super().__getitem__(k)
        d["asset_idx"] = torch.tensor(self.items[k][0], dtype=torch.long)
        return d


def hook_store_ids(store, plans):
    """--data_mode gpuzstd: remember the sample ids of every store.batch() so batch_with_ids can map them to assets."""
    store._ad_view_asset = np.repeat(np.arange(len(plans)), [p.n for p in plans])
    inner = store._sample_ids

    def record(B):
        ids = inner(B)
        store._ad_ids = ids
        return ids
    store._sample_ids = record


def batch_with_ids(source, kind, B, K, dev):
    """source.batch(B, K) plus b["asset_idx"] [B]: the train-asset index (= row of the code table) of every sample."""
    if kind == "chunk":                                            # same as Chunk.batch, keeping the sample ids
        ids = source.sample_ids(B)
        b = source.gather(ids, K)
        b["asset_idx"] = source.view_asset[source.tgt[ids]]
    else:                                                          # GpuZstdStore
        b = source.batch(B, K)
        b["asset_idx"] = torch.from_numpy(source._ad_view_asset[source.tgt_np[source._ad_ids]]).to(dev)
    return b


class CallableLoader:
    """Iterable of n batches from fn(): validation on TRAIN samples (--auto_decoder) for the VRAM-resident data modes."""

    def __init__(self, fn, n):
        self.fn, self.n = fn, n

    def __iter__(self):
        return (self.fn() for _ in range(self.n))


# =============================================================================
# Modes
# =============================================================================
def run_selftest(cfg):
    dev = setup_device(cfg)
    res = cfg.resolution if dev.type == "cuda" else 64
    scfg = arch_cfg(cfg, res)
    f = focal_px(res, math.radians(cfg.fov_deg) if cfg.fov_deg else fov_default())
    geom = Geom(res, f, dev)
    b = synthetic_batch(4, 3, res, f, seed=1)
    g = prepare_batch(b, dev)
    # 1. data / camera sanity (the warp only feeds the validation baselines here, but it checks the batch contract)
    w = warp_sources(g, 3, geom, cfg.vis_tol)
    near, blend, has = baselines(w, g, 3, cfg)
    M = g["tgt_mask"].unsqueeze(1)
    p_n = psnr(near, g["tgt_rgb"], M).mean().item()
    p_b = psnr(blend, g["tgt_rgb"], M * has).mean().item()
    d_err = ((w["d0"] - g["tgt_depth"].unsqueeze(1)).abs() * M * w["valid_t"]).sum() / (M * w["valid_t"]).sum()
    cover = (has * M).sum() / M.sum()
    print(f"[selftest] warp (baselines): nearest-view PSNR(fg)={p_n:.1f} dB | warp-blend PSNR(covered fg)={p_b:.1f} dB | "
          f"splat depth L1={d_err.item():.4f} R | coverage of target fg={cover.item():.2f}")
    geo_ok = bool(p_b > 25 and d_err < 0.05 and cover > 0.8)
    print("[selftest] geometry:", "PASS" if geo_ok else "FAIL (check camera math)")
    if not geo_ok:
        print("[error] selftest: geometry check failed (check camera math)")

    # 2. model: G-buffer contract + encoder inputs
    model = make_model(scfg).to(dev)
    inputs_fn, loss_fn = make_input_fn(cfg), make_loss_fn()
    print(f"[selftest] model params: {count_params(model):.2f} M  ({param_breakdown(model)})  [{arch_note(scfg)}]")
    n, K = g["tgt_rgb"].shape[0], 3
    x = inputs_fn(g, K)
    with torch.no_grad():
        o = model(x)
        want = dict(rgb=(n, 3, res, res), nrm=(n, 3, res, res), alpha_logit=(n, 1, res, res), depth=(n, 1, res, res))
        contract_ok = all(tuple(o[k].shape) == s and bool(torch.isfinite(o[k]).all()) for k, s in want.items())
        sig_ok = (tuple(o["signature"].shape) == (n, cfg.signature_dim) and tuple(o["signatures"].shape) == (n, K, cfg.signature_dim)
                  and bool(torch.isfinite(o["signature"]).all()))
        nrm_len = (o["nrm"].norm(dim=1) - 1).abs().max().item()
        vec_ok = tuple(x["view"].shape) == (n, VIEW_DIM) and bool(torch.isfinite(x["view"]).all())
    print(f"[selftest] G-buffer contract (rgb, nrm, alpha_logit, depth): {'PASS' if contract_ok and nrm_len < 1e-3 else 'FAIL'} | "
          f"signature [{n}, {cfg.signature_dim}] + per-view [{n}, {K}, {cfg.signature_dim}]: {'PASS' if sig_ok else 'FAIL'} | "
          f"viewpoint vector [{n}, {VIEW_DIM}]: {'PASS' if vec_ok else 'FAIL'}")
    contract_ok = contract_ok and nrm_len < 1e-3 and sig_ok and vec_ok
    if not contract_ok:
        print("[error] selftest: model output contract failed")

    # 3. the signature is a per-ASSET code: invariant to the view order, blind to invalid views, decode(sig) == forward
    model.eval()
    with torch.no_grad():
        perm = torch.tensor([2, 0, 1], device=dev)
        s_perm, _ = model.encode(x["src_img"][:, perm], x["vv"][:, perm])
        d_perm = (s_perm - o["signature"]).abs().max().item()
        vv_m = x["vv"].clone(); vv_m[:, 2] = 0
        img_a, img_b = x["src_img"].clone(), x["src_img"].clone()
        img_a[:, 2], img_b[:, 2] = torch.rand_like(img_a[:, 2]), torch.rand_like(img_b[:, 2])
        d_mask = (model.encode(img_a, vv_m)[0] - model.encode(img_b, vv_m)[0]).abs().max().item()
        d_dec = (model.decode(o["signature"], x["view"])["rgb"] - o["rgb"]).abs().max().item()
    inv_ok = d_perm < 1e-3 and d_mask < 1e-3 and d_dec < 1e-4
    print(f"[selftest] per-asset signature: view-order change {d_perm:.1e} | invalid-view change {d_mask:.1e} | "
          f"decode(baked signature) vs forward {d_dec:.1e}  ", "PASS" if inv_ok else "FAIL")
    if not inv_ok:
        print("[error] selftest: the pooled signature depends on view order / invalid views, or decode() differs from forward()")
    model.train()

    # 4. overfit a fixed batch
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    first = last = None
    for _ in range(60):
        L, _c = loss_fn(model(x), g, cfg)
        opt.zero_grad(); L["total"].backward(); opt.step()
        first = first if first is not None else L["total"].item()
        last = L["total"].item()
    overfit_ok = last < first * 0.8
    print(f"[selftest] overfit 60 steps: loss {first:.3f} -> {last:.3f}  ", "PASS" if overfit_ok else "FAIL")
    if not overfit_ok:
        print("[error] selftest: the model did not overfit 60 steps on a fixed batch")

    # 5. after a few steps the FiLM layers are live: a different target camera must change the output
    model.eval()
    with torch.no_grad():
        o1 = model(x)
        o2 = model(dict(x, view=x["view"].roll(1, 0)))
        d_view = max((o1["rgb"] - o2["rgb"]).abs().max().item(), (o1["depth"] - o2["depth"]).abs().max().item())
    view_ok = d_view > 1e-6
    print(f"[selftest] target-camera conditioning: max output change for another viewpoint {d_view:.1e}  ", "PASS" if view_ok else "FAIL")
    if not view_ok:
        print("[error] selftest: the output does not depend on the target viewpoint")

    # 6. --auto_decoder model: no encoder, one free code per asset, the same G-buffer contract, the codes receive gradients
    ad_cfg = copy.copy(scfg)
    ad_cfg.auto_decoder, ad_cfg.ad_assets = True, [f"a{i}" for i in range(n)]
    ad_model = make_model(ad_cfg).to(dev)
    ad_model.train()
    o_ad = ad_model(dict(x, asset_idx=torch.arange(n, device=dev)))
    L_ad, _c = loss_fn(o_ad, g, cfg)
    L_ad["total"].backward()
    gr = ad_model.codes.weight.grad
    ad_ok = (ad_model.encoder is None and tuple(ad_model.codes.weight.shape) == (n, cfg.signature_dim)
             and all(tuple(o_ad[k].shape) == s and bool(torch.isfinite(o_ad[k]).all()) for k, s in want.items())
             and gr is not None and bool(gr.abs().sum() > 0) and float(L_ad["material"].detach()) == 0.0)
    print(f"[selftest] auto-decoder model ({count_params(ad_model):.2f} M params, {param_breakdown(ad_model)}): contract + "
          f"gradient into the free codes + zero material loss: ", "PASS" if ad_ok else "FAIL")
    if not ad_ok:
        print("[error] selftest: the --auto_decoder model failed (no encoder / contract / code gradient)")
    return geo_ok and contract_ok and inv_ok and overfit_ok and view_ok and ad_ok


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
    K = cfg.k_max
    amp = dev.type == "cuda" and not cfg.no_amp
    g = prepare_batch(synthetic_batch(cfg.batch_size, K, res, f, seed=2), dev)
    inputs_fn, loss_fn = make_input_fn(cfg), make_loss_fn()
    model = make_model(cfg).to(dev)
    print(f"[bench] params {count_params(model):.2f} M ({param_breakdown(model)})  batch={cfg.batch_size} K={K} res={res} "
          f"amp={amp}  [{arch_note(cfg)}]")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=dev.type == "cuda")
    fwd = torch.compile(model) if cfg.compile else model
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for i in range(28):
        if i == 8:                                     # extra warm-up covers torch.compile
            sync(); t0 = time.time()
        x = inputs_fn(g, K)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            out = fwd(x)
        L, _c = loss_fn(out, g, cfg)
        opt.zero_grad(set_to_none=True); L["total"].backward(); opt.step()
    sync(); dt = (time.time() - t0) / 20
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else float("nan")
    print(f"[bench] train step {dt * 1000:.0f} ms ({cfg.batch_size / dt:.1f} samples/s)  peak VRAM {peak:.2f} GiB")
    ph = dict(inputs=0.0, forward=0.0, loss=0.0, backward=0.0, optim=0.0)
    for _ in range(10):
        sync(); t_a = time.time()
        x = inputs_fn(g, K); sync(); t_b = time.time()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            out = fwd(x)
        sync(); t_c = time.time()
        L, _c = loss_fn(out, g, cfg); sync(); t_d = time.time()
        opt.zero_grad(set_to_none=True); L["total"].backward(); sync(); t_e = time.time()
        opt.step(); sync(); t_f = time.time()
        for k, v in zip(ph, (t_b - t_a, t_c - t_b, t_d - t_c, t_e - t_d, t_f - t_e)):
            ph[k] += v
    print("[bench] train-step breakdown (ms): " + "  ".join(f"{k}={v / 10 * 1000:.1f}" for k, v in ph.items())
          + f"  (compile={'on' if cfg.compile else 'off'})")
    g1 = {k: (v[:1] if torch.is_tensor(v) else v) for k, v in g.items()}
    model.eval()
    with torch.no_grad():
        x1 = inputs_fn(g1, K)
        for _ in range(5):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                s, _ = model.encode(x1["src_img"], x1["vv"]); model.decode(s, x1["view"])
        sync(); t0 = time.time()
        for _ in range(20):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                s, _ = model.encode(x1["src_img"], x1["vv"])
        sync(); t_e = (time.time() - t0) / 20
        t0 = time.time()
        for _ in range(20):
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                model.decode(s, x1["view"])
        sync(); t_d = (time.time() - t0) / 20
    print(f"[bench] inference batch=1 (PyTorch eager): encode {K} views {t_e * 1000:.1f} ms (ONCE per asset, then baked) | "
          f"decode one view {t_d * 1000:.1f} ms (budget 20 ms; TensorRT will be faster)")


@torch.no_grad()
def run_bake(cfg):
    """One permanent signature per asset: the mean of the encoder signatures of ALL kept views (legacy bake_signature),
    made with the EMA weights of --checkpoint."""
    dev = setup_device(cfg)
    if not cfg.checkpoint:
        fail("--mode bake needs --checkpoint <ckpt.pt>")
    ck_path = norm_path(cfg.checkpoint)
    try:
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
    except Exception as e:
        fail(f"cannot load {ck_path}: {type(e).__name__}: {e}")
    if ck.get("args", {}).get("auto_decoder"):             # auto-decoder run: the signatures ARE the trained codes, no encoding
        names, codes = ck["args"]["ad_assets"], ck["ema"]["codes.weight"].float().cpu()
        out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
        path = out / "asset_signatures.pt"
        torch.save(dict(signatures={n: codes[i].clone() for i, n in enumerate(names)}, n_views={n: 0 for n in names},
                        step=ck.get("step"), args=ck["args"], auto_decoder=True), path)
        print(f"[bake] auto-decoder checkpoint: {len(names)} learned codes (EMA) -> {path}")
        return
    for k in ARCH_KEYS:                                   # rebuild the architecture the checkpoint was trained with
        if k in ck.get("args", {}):
            setattr(cfg, k, ck["args"][k])
    why = check_res(cfg)
    if why:
        fail(why)
    model = make_model(cfg).to(dev)
    model.load_state_dict(ck["ema"])
    model.eval()
    amp = dev.type == "cuda" and not cfg.no_amp
    assets = build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    bg = torch.tensor(cfg.bg, device=dev).view(1, 3, 1, 1)
    sigs, nviews = {}, {}
    for a in usable:
        kept = a.ids[a.keep].tolist()
        arr = decode_asset((str(a.dir), kept, cfg.resolution, a.R))
        total = torch.zeros(cfg.signature_dim, device=dev)
        for i in range(0, len(kept), cfg.bake_batch):
            rgb = torch.from_numpy(arr["pad"][i:i + cfg.bake_batch]).to(dev).float() / 255.0
            m = torch.from_numpy(arr["mask"][i:i + cfg.bake_batch]).to(dev).float().unsqueeze(1)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                s = model.encoder(rgb * m + bg * (1 - m))
            total += s.float().sum(0)
        sigs[a.name], nviews[a.name] = (total / len(kept)).cpu(), len(kept)
        print(f"[bake] {a.name}: {len(kept)} views -> signature [{cfg.signature_dim}]")
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    path = out / "asset_signatures.pt"
    torch.save(dict(signatures=sigs, n_views=nviews, step=ck.get("step"), args=vars(cfg)), path)
    print(f"[bake] {len(sigs)} signatures -> {path}")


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
    print(f"[log] experiment #{tc.init_log(*LOG_COLUMNS_SIG)}")
    tc.init_training_dashboard(*[x for widget in DASH_WIDGETS for x in widget])
    tc.update_hero_text("Preparing run: calibrating assets and loading data...")
    try:
        print(f"[checkpoint] folder: {tc.checkpoint_dir()}")
    except RuntimeError:
        pass
    tc.test(f"Texture/geometry signature training: {cfg.steps} steps, batch {cfg.batch_size}x{cfg.accum}, lr {cfg.lr}, "
            f"resolution {cfg.resolution}")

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
    ad = cfg.auto_decoder
    if ad:
        cfg.ad_assets = [a.name for a in tr_a]            # row i of the code table = train asset i (kept in the checkpoint args)
        print(f"[auto-decoder] {len(tr_a)} free {cfg.signature_dim}-d signatures (init std {cfg.ad_init_std}), no encoder, "
              f"K=1 source view fetched per sample. [val] lines are measured on TRAIN samples "
              f"(the {len(val_a)} held-out assets have no code)")
    streamer = chunk = store = None
    dl_tr = None
    if cfg.data_mode in ("gpu", "gpuzstd"):
        if cfg.data_mode == "gpu":
            streamer = (AdChunkStreamer if ad else ChunkStreamer)(tr_a, cfg, dev)
        else:
            if dev.type != "cuda":
                fail("--data_mode gpuzstd needs a CUDA device")
            if not cfg.cache_dir:
                fail("--data_mode gpuzstd needs --cache_dir (the folder written by convert_gpu_cache.py)")
            from gpu_zstd_data import GpuZstdStore
            try:
                tr_plans = [AssetPlan(a, cfg) for a in tr_a]
                store = GpuZstdStore(tr_plans, cfg, dev, norm_path(cfg.cache_dir))
            except RuntimeError as e:
                fail(str(e))
            if ad:
                hook_store_ids(store, tr_plans)
        if ad:
            dl_va = None                                   # set below, once get_batch exists: validation on train samples
        else:
            val_plans = [AssetPlan(a, cfg) for a in val_a]
            val_chunk = Chunk(val_plans, [decode_asset(plan_args(p, cfg)) for p in val_plans], cfg, dev, stride=cfg.val_stride)
            dl_va = ValLoader(val_chunk, cfg.batch_size)
            print(f"[data] val samples={val_chunk.n_samples} (resident in {dev.type})")
    else:
        DS = AdDataset if ad else ImpostorDataset
        ds_tr = DS(tr_a, cfg)
        ds_va = DS(tr_a, cfg, stride=cfg.val_stride) if ad else ImpostorDataset(val_a, cfg, stride=cfg.val_stride)
        kw = dict(num_workers=cfg.num_workers, pin_memory=dev.type == "cuda",
                  persistent_workers=cfg.num_workers > 0, prefetch_factor=2 if cfg.num_workers > 0 else None)
        dl_tr = DataLoader(ds_tr, batch_size=cfg.batch_size, shuffle=True, drop_last=True, **kw)
        dl_va = DataLoader(ds_va, batch_size=cfg.batch_size, shuffle=False, **kw)
        print(f"[data] train samples/epoch={len(ds_tr)}  val samples={len(ds_va)}")

    geom = Geom(cfg.resolution, focal_px(cfg.resolution, math.radians(cfg.fov_deg) if cfg.fov_deg else fov_default()), dev)
    inputs_fn, loss_fn = make_input_fn(cfg), make_loss_fn()
    model = make_model(cfg).to(dev)
    ema = EMA(model, cfg.ema)
    use_graph = cfg.cuda_graph
    if use_graph and ad:
        print("[warn] --cuda_graph disabled: --auto_decoder looks the codes up per sample (not captured)")
        use_graph = False
    if use_graph:
        why = cuda_graph_blockers(cfg, dev)
        if why:
            print(f"[warn] --cuda_graph disabled: {why}")
            use_graph = False
    opt, graph_ok = make_optimizer(model, cfg, dev, use_graph)
    use_graph = use_graph and graph_ok
    lpips_fn = make_lpips(cfg, dev)
    print(f"[model] {count_params(model):.2f} M params ({param_breakdown(model)})  amp={amp}  batch={cfg.batch_size}x{cfg.accum}"
          f"  [{arch_note(cfg)}]")
    fwd = torch.compile(model) if cfg.compile else model

    step, best = 0, -1e9
    if cfg.resume or cfg.resume_from:
        ck_path = cfg.resume_from or tc.latest_checkpoint()          # a path, or None
        if ck_path:
            try:
                ck = torch.load(ck_path, map_location=dev, weights_only=False)
                if ad and ck.get("args", {}).get("ad_assets") != cfg.ad_assets:
                    raise ValueError("the checkpoint's asset list differs from the current train split "
                                     "(the codes would be assigned to the wrong assets; same --seed / --val_assets / data needed)")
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
            return batch_with_ids(store, "store", cfg.batch_size, K, dev) if ad else store.batch(cfg.batch_size, K)
        if streamer is not None:
            return batch_with_ids(chunk, "chunk", cfg.batch_size, K, dev) if ad else chunk.batch(cfg.batch_size, K)
        try:
            return next(it)
        except StopIteration:
            it = iter(dl_tr)
            return next(it)

    if ad and dl_tr is None:                               # VRAM-resident modes: validate on random TRAIN batches
        dl_va = CallableLoader(lambda: get_batch(3), cfg.val_batches)

    graphed = None
    if use_graph:
        try:
            from cuda_graph_step import GraphedStep
            t_cap = time.time()
            graphed = GraphedStep(model, ema, opt, cfg, geom, dev, lpips_fn, amp,
                                  (prepare_batch, inputs_fn, loss_fn), get_batch(cfg.k_max))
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
                    K = 1 if ad else pick_k(cfg, rng)       # --auto_decoder: no source view is used, fetch just one
                    b = get_batch(K)
                    g = prep_batch(b, dev)
                    apply_view_dropout(g, K, cfg.view_dropout, rng)
                    x = inputs_fn(g, K)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                        o = fwd(x)
                    L, _c = loss_fn(o, g, cfg, lpips_fn)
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
                for k in ("comp", "fg", "alpha", "depth", "normal", "grad", "lpips", "material", "sig_div"):
                    row[k] = run.get(k, NAN)
                last_loss = row["loss"]
                if not math.isfinite(last_loss):
                    print(f"[error] step {step}: the loss is {last_loss}; training has probably diverged")
                if math.isfinite(row["sig_div"]) and row["sig_div"] < 1e-3:
                    print(f"[error] step {step}: sig_div={row['sig_div']:.2e}: the signature has collapsed "
                          f"(lower --w_material or check the data)")
                run, t0, n_img = {}, time.time(), 0
                th0 = time.thread_time()
            if step % cfg.val_every == 0 or step == cfg.steps:
                m = evaluate_sig(ema.model, dl_va, geom, inputs_fn, cfg, dev, 3, cfg.val_batches, amp,
                                 out / "samples" / f"step{step:06d}.png")
                print(f"[val] step {step} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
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
                tc.log(*[row.get(c, NAN) for c in LOG_COLUMNS_SIG])          # one SQLite row; missing values are NaN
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
    tc.test(f"Texture/geometry signature training finished at step {step}; best validation PSNR(fg) {best_txt}")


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
    if os.name == "posix" and cfg.data_root.startswith("/mnt/") and cfg.mode in ("train", "validate", "bake"):
        if cfg.mode == "train" and cfg.data_mode == "gpuzstd":
            print("[data] data_root is on a Windows drive (/mnt/...): with --data_mode gpuzstd only the pose files, "
                  "the calibration (use --calib_dir or copy calib_cache to avoid recalibrating over 9p) and the validation "
                  "assets are read from it, so this is fine.")
        else:
            print("[warn] data_root is on a Windows drive (/mnt/...): file reads go through the slow 9p bridge. "
                  "Copy the renders to the WSL ext4 filesystem (e.g. ~/data/renders) and pass --data_root.")
    if cfg.resolution % 8:
        fail("--resolution must be divisible by 8")
    if cfg.auto_decoder and cfg.mode not in ("train", "bake"):
        fail("--auto_decoder is for --mode train (bake detects an auto-decoder checkpoint by itself)")
    if cfg.mode in ("train", "bench", "selftest"):
        why = check_res(cfg)
        if why:
            fail(why)
    try:
        ok = {"train": run_train, "validate": run_validate, "bench": run_bench, "selftest": run_selftest,
              "bake": run_bake}[cfg.mode](cfg)
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        print(f"[error] --mode {cfg.mode} failed: {type(e).__name__}: {e}")
        raise
    if ok is False:               # selftest reports its own failures; a non-zero exit code marks the run as failed
        sys.exit(1)


if __name__ == "__main__":
    main()
