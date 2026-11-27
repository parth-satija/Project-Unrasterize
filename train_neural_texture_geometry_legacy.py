"""
Neural Texture & Geometry Reconstruction Pipeline
==================================================

Training script for the co-trained encoder / compositor pair described in
"Project Unrasterize" (Architecture & Research Document v0.1) and the
"Neural Texture & Geometry Reconstruction Pipeline" spec.

Implements:
  Module A - Neural Texture Decoder (RGB generator)
  Module B - Algorithmic Geometry Engine (Depth + Surface Normal U-Net)
  Module C - 4-Channel Concatenation + Edge-Aware (PixelShuffle) Upscaler

Target hardware: NVIDIA RTX 5070 (Blackwell, 5th-gen tensor cores).
Precision: mixed precision (bfloat16 autocast) with GradScaler for fp16 fallback.

This is Experiment-Zero-style training code: it trains an encoder + compositor
pair on multi-view renders of a mesh and evaluates novel-angle reconstruction
against held-out validation angles, per section 13/19 of the architecture doc.

=============================================================================
FIX LOG (multi-fish-ghosting / green-corner-blob / dotted-texture bug)
=============================================================================
Symptom: every generated frame looked like several ghosted/superimposed fish
silhouettes on top of each other, with the exact same green blobby pattern
sitting in the same four corners regardless of viewpoint, and a fine regular
dot-grid texture instead of real fish scale/fin detail.

Root causes and fixes, in order of impact:

1. WEAK VIEWPOINT CONDITIONING ("ghosted/averaged fish").
   The old TextureDecoder/UNetGeometryEngine only concatenated the viewpoint
   (and lighting) vector ONCE, at the very bottleneck, before a single
   Linear layer produced an 8x8 seed feature map. Every upsampling block
   after that saw no viewpoint signal at all. Combined with
   material_consistency_loss pulling all k per-asset signatures toward
   their mean, the cheapest way to reduce loss averaged over many angles
   was to output one blurry "average fish" that partially matches every
   angle a little, instead of a sharp, angle-specific silhouette -- which
   is exactly the multi-imprint/ghosting look.

   FIX: FiLM-style conditioning. A small hypernetwork (`FiLMGenerator`)
   predicts a per-channel (scale, shift) pair from the conditioning vector
   (viewpoint for the texture decoder, lighting for the geometry engine)
   and applies it after the InstanceNorm in EVERY upsampling block, not
   just at the bottleneck. This gives the network a strong, spatially-
   persistent reason to diverge per-angle instead of amortizing loss
   across all angles with one averaged blob.

2. CHECKERBOARD/DOT-GRID TEXTURE FROM ConvTranspose2d, AMPLIFIED BY THE
   ANTI-SWATCH LOSSES.
   Stride-2 `ConvTranspose2d(kernel=4)` is the textbook source of
   checkerboard/dot artifacts from uneven kernel overlap. That artifact
   alone would just look like mild noise -- but `masked_gradient_loss` and
   `local_variance_matching_loss` explicitly reward local variance/edges
   inside the foreground mask, so the network's cheapest way to raise
   local variance without learning real scale/fin texture is to lean
   INTO the periodic grid the deconv already produces. That's the fine
   regular dot pattern in the sample.

   FIX: replaced every `ConvTranspose2d(k=4, stride=2)` upsampling block in
   `TextureDecoder` and `UNetGeometryEngine` with
   `nn.Upsample(scale_factor=2, mode="nearest") -> Conv2d(k=3)`, which has
   no periodic overlap pattern to exploit. Added a small fixed 3x3 box-blur
   conv after the PixelShuffle stages in `EdgeAwarePixelShuffleUpscaler`
   for the same reason (PixelShuffle is also a known checkerboard source
   under this kind of edge/variance loss pressure).

3. UNCONSTRAINED, POSITION-CORRELATED BACKGROUND ("green blobs, same
   corners every time").
   `masked_pixel_loss` gives background pixels exactly zero direct
   supervision, and `composite_random_background` replaces background with
   a FRESH RANDOM color before the perceptual loss on every step -- so
   background pixels never have a consistent target of any kind, only a
   "don't perceptually clash with a random color" pressure. With nothing
   telling the network what background should look like, and no
   translation equivariance from the FC->8x8 seed (the seed's spatial
   layout is a fixed learned function of the *channels*, not natural image
   position), certain regions of that seed grid settle into "whatever
   background-ish activation is cheapest" and reliably map to the same
   image corners every time, regardless of input -- i.e. exactly the
   fixed-position green corner blobs.

   FIX: predicted alpha (`alpha_logits_lo`, already supervised via
   `l_alpha` against the ground-truth mask) is now used to hard-composite
   the RGB output against a FIXED neutral background color at both
   train-time forward passes and inference, instead of letting the raw
   generator paint arbitrary background content that only ever sees an
   unconstrained/random-target loss. See `Compositor.forward_from_signature`
   and the new `NEUTRAL_BG` constant. This removes the background as a
   degree of freedom the network can exploit at all.
=============================================================================

=============================================================================
FIX LOG 2 (val_novel_angle_l1 flat-lines around ~0.39-0.40 all run)
=============================================================================
Symptom: `total` train loss visibly decreases epoch over epoch, but
`val_novel_angle_l1` (pure foreground L1 at held-out camera angles -- the
number early stopping actually watches) never meaningfully improves past
its very first few epochs and just oscillates in a ~0.39-0.41 band until
early stopping gives up. Train-time `pixel` loss itself doesn't even
trend down consistently -- it goes 0.6914 -> 0.3674 -> 0.4136 -> 0.4302
across logged steps, i.e. gets WORSE at the same time `edge`/`alpha`
losses keep improving.

4. LOSS WEIGHTS DON'T MATCH THE METRIC BEING OPTIMIZED FOR.
   `validate()` / early stopping measure ONLY masked foreground pixel L1
   (`masked_pixel_loss(out["rgb_hi"], target, mask_hi)`) -- nothing else.
   But in `compute_losses`, that same quantity (`l_pixel`, weighted by
   `w_pixel`) was the SINGLE LOWEST-weighted term in the objective:
   w_geometry=10.0, w_alpha=2.0, w_edge=2.0, w_local_variance=1.5, vs.
   w_pixel=0.5. `masked_gradient_loss` / `local_variance_matching_loss`
   (the "anti-swatch" terms) are *designed* to reward high local
   contrast/edges independent of whether the actual colors are correct --
   with only 30 assets to learn from, and edge/local-variance weighted
   3-4x higher than raw pixel accuracy, the cheapest way for the network
   to reduce total loss is to sharpen/contrast-enhance rather than get
   colors right, actively trading away the metric that's actually
   tracked.

   FIX: rebalanced the default weights so the metric being validated
   (`w_pixel`) is no longer the most lightly-weighted term in the
   objective: `w_pixel` 0.5 -> 2.0, `w_edge` 2.0 -> 0.75, `w_local_variance`
   1.5 -> 0.75. Anti-swatch pressure is still present (so the "flat
   swatch" failure mode from FIX LOG 1 doesn't come back) but no longer
   outweighs the reconstruction term it's supposed to be a tie-breaker
   for. These are still just CLI-overridable defaults -- see
   `--w_pixel` / `--w_edge` / `--w_local_variance` in `parse_args`.

5. DEPTH TARGET WAS *ALWAYS* ZERO, REGARDLESS OF WHAT DATA EXISTED
   ("silent" depth-loss no-op).
   The old `_load_depth(path)` was called with a suffix-less path (e.g.
   ".../view_00_depth") and did:
       if path.exists():
           arr = np.load(path.with_suffix(".npy")) if ... else zeros
       else:
           arr = zeros
   `path` itself (no extension) essentially never exists as a literal
   file on disk -- real files are named "..._depth.exr" or
   "..._depth.npy" -- so `path.exists()` was False on every real dataset,
   and the function took the `else: arr = zeros` branch unconditionally.
   The depth half of `l_pixel` (`0.5 * masked_pixel_loss(depth_lo,
   depth_target, mask_lo)`, see compute_losses) was therefore ALWAYS
   being trained against an all-zero target, no matter what depth data
   you actually had -- silently eating part of the pixel-loss gradient
   budget on a target that carries no real signal.

   FIX: `_load_depth` now correctly checks `path.with_suffix(".exr")`
   and `path.with_suffix(".npy")` directly (matching what the dataset
   docstring says ships: `view_XX_depth.exr`), reads EXR via `imageio`
   when present, and only falls back to an all-zero depth map if neither
   file exists -- and that fallback now prints a one-time warning instead
   of silently degrading training. See `MultiViewAssetDataset._load_depth`.
=============================================================================

=============================================================================
FIX LOG 3 (val_novel_angle_l1 STILL flat at ~0.39-0.40 after FIX LOG 2)
=============================================================================
Symptom: after rebalancing loss weights and fixing the depth loader
(FIX LOG 2), val_novel_angle_l1 across a fresh run (exp5) is essentially
unchanged from before either fix -- still bouncing in the same ~0.39-0.40
band, best 0.3904 vs. the old 0.3901. Meanwhile `train_alpha` drops
smoothly and confidently every epoch (0.79 -> 0.60 -> 0.49 -> ... -> 0.08
by epoch 44) while `train_pixel` never gets meaningfully better (0.8-1.15
the whole run, occasionally worse). A loss weight rebalance changing the
*relative* importance of pixel-vs-edge-vs-alpha couldn't have produced
this pattern if all terms were actually competing on a level playing
field -- something is capping reconstruction quality upstream of the
pixel loss entirely, regardless of how it's weighted.

6. UNWEIGHTED BCE ON THE ALPHA HEAD LETS THE NETWORK "WIN" BY PREDICTING
   BACKGROUND EVERYWHERE, WHICH THEN OVERWRITES THE RGB OUTPUT.
   `l_alpha = F.binary_cross_entropy_with_logits(alpha_logits_lo, mask_lo)`
   had no class weighting. A typical render's foreground silhouette is a
   small minority of the frame's pixels (mask_lo is mostly 0s). The
   global optimum of *unweighted* BCE under that imbalance is "predict
   background with high confidence everywhere" -- a trivial, easy-to-find
   local minimum that a CNN can reach in a handful of epochs, which is
   exactly the smooth, confident drop in `train_alpha` seen in the log
   (that's the loss getting BETTER at being wrong about class balance,
   not better at finding the object).

   Critically, `forward_from_signature` HARD-COMPOSITES the visible RGB
   output using exactly this alpha:
       rgb = rgb_lo * alpha_lo + NEUTRAL_BG * (1 - alpha_lo)
   So once alpha_lo collapses to ~0 almost everywhere, the composited
   output is forced to ~NEUTRAL_BG (flat gray) essentially everywhere --
   REGARDLESS of what the RGB/texture decoder branch itself has learned.
   `masked_pixel_loss` and `val_novel_angle_l1` then measure |true
   foreground color - NEUTRAL_BG|, which lands right around the observed
   ~0.39 floor for typical image color distributions. No amount of
   w_pixel/w_edge/w_local_variance tuning can fix this: those losses
   have gradient with respect to `rgb_lo`, but the composite is being
   overwritten by a collapsed `alpha_lo` before it ever reaches the loss.
   This is why FIX LOG 2's weight rebalance moved the training-loss
   numbers around but left val_novel_angle_l1 untouched -- the actual
   bottleneck was one level upstream of anything those weights touch.

   FIX: `l_alpha` now uses a dynamic `pos_weight` (per-batch background-
   pixel-count / foreground-pixel-count ratio, clamped to [1, 50]) passed
   into `binary_cross_entropy_with_logits`, so predicting "all background"
   is no longer a free lunch and the alpha head has to actually separate
   the two classes to minimize its loss. See `compute_losses`.

   If val_novel_angle_l1 still doesn't move after this fix, check
   `train_alpha`/`train_background` in the new CSV log first -- if alpha
   is still collapsing (BCE dropping very fast, well below what balanced
   classification on your foreground fraction would predict), the
   pos_weight clamp range or the per-batch estimate itself may need
   adjusting for how small your foreground silhouettes actually are.
=============================================================================

Usage:
    # Train (k=4 views of the same asset per step, real identity-consistency loss)
    python train_neural_texture_geometry.py --data_root ./renders --out_dir ./runs/exp0

    # Resume training from a checkpoint
    python train_neural_texture_geometry.py --data_root ./renders --out_dir ./runs/exp0 \
        --resume ./runs/exp0/checkpoint_epoch0050.pt

    # After training: bake one permanent signature per asset (Section 6)
    python train_neural_texture_geometry.py bake \
        --checkpoint ./runs/exp0/checkpoint_epoch0199.pt \
        --data_root ./renders --out_path ./asset_signatures.pt
"""

import argparse
import csv
import math
import os
import random
import time
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

try:
    import torchvision.models as tv_models
except ImportError:
    tv_models = None

# Fixed neutral background color (mid-gray) used to hard-composite the
# generator's foreground against, everywhere the model is composited to a
# final RGB image (train-time forward and inference). See FIX #3 above.
NEUTRAL_BG = 0.5

# ---------------------------------------------------------------------------
# TPU (PyTorch/XLA) support
# ---------------------------------------------------------------------------
# Kaggle TPU notebooks ship torch_xla preinstalled (Kaggle's "TPU VM v3-8"
# accelerator exposes 8 XLA cores). All XLA-specific behaviour below is
# opt-in and no-ops cleanly on CUDA/CPU when torch_xla isn't present, so
# this script still runs unmodified on GPU or CPU.
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl_xla
    import torch_xla.distributed.xla_multiprocessing as xmp
    _XLA_AVAILABLE = True
except ImportError:
    _XLA_AVAILABLE = False

# torch_xla.runtime (xr) is the modern replacement for the xm.xrt_world_size()
# / xm.get_ordinal() APIs, which were removed in newer torch_xla releases
# (the ones Kaggle's TPU v5e image ships). Fall back to the old xm.* names
# on older installs so this keeps working either way.
if _XLA_AVAILABLE:
    try:
        import torch_xla.runtime as xr
    except ImportError:
        xr = None


def _xla_world_size() -> int:
    if _XLA_AVAILABLE and xr is not None and hasattr(xr, "world_size"):
        return xr.world_size()
    return xm.xrt_world_size()


def _xla_ordinal() -> int:
    if _XLA_AVAILABLE and xr is not None and hasattr(xr, "global_ordinal"):
        return xr.global_ordinal()
    return xm.get_ordinal()


def _resolve_amp(cfg: "TrainConfig", device: torch.device):
    """
    Returns (amp_dtype, autocast_device_type, autocast_enabled, use_scaler).

    IMPORTANT: torch.autocast(device_type="xla", ...) IS supported by
    torch_xla (registered since ~2.1) and is required to actually get
    bfloat16 matmuls on TPU -- XLA does NOT automatically downcast fp32
    ops to bf16 on its own. Skipping autocast on XLA (an earlier version
    of this script did, on the mistaken assumption that TPU "trains in
    bf16 natively") silently runs the whole model in fp32, which roughly
    doubles activation memory and is exactly what produces HBM OOMs like
    "Used 24.01G of 15.75G hbm" on a single TPU v5e chip.

    float16 (as opposed to bfloat16) is not usable on TPU, so amp_dtype is
    forced to bfloat16 whenever device.type == "xla" regardless of
    --amp_dtype.
    """
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
        return amp_dtype, "cuda", True, (amp_dtype == torch.float16)
    if device.type == "xla":
        return torch.bfloat16, "xla", True, False
    # cpu
    amp_dtype = torch.bfloat16 if cfg.amp_dtype == "bfloat16" else torch.float16
    return amp_dtype, "cpu", False, False


def _default_device() -> str:
    if _XLA_AVAILABLE:
        return "xla"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _is_master(device: torch.device) -> bool:
    """True on the single process for cuda/cpu, or the master XLA ordinal
    when running under xmp.spawn across multiple TPU cores. Used to gate
    printing/checkpointing/CSV writes so N cores don't race on the same
    file N times."""
    if device.type == "xla":
        return _xla_ordinal() == 0
    return True


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    data_root: str = "./renders"
    out_dir: str = "./runs/exp0"

    # Signature / latent dims
    signature_dim: int = 512          # geometry descriptor latent size
    viewpoint_dim: int = 16           # encoded viewpoint descriptor size
    lighting_dim: int = 32            # latent lighting vector size

    # Resolution
    low_res: int = 256                # base decoder output resolution
    high_res: int = 1024              # after edge-aware upscaler

    # Training
    batch_size: int = 8
    grad_accum_steps: int = 4
    epochs: int = 200
    lr: float = 2e-4
    weight_decay: float = 1e-5
    num_workers: int = 0
    seed: int = 42
    device: str = field(default_factory=_default_device)
    num_cores: int = 8                # TPU cores to use via xmp.spawn (Kaggle TPU v3-8 = 8);
                                       # ignored on cuda/cpu. Set to 1 to run single-core XLA.
    amp_dtype: str = "bfloat16"       # "bfloat16" or "float16" ("float16" is CUDA-only;
                                       # TPU always effectively trains in bfloat16)

    # Loss weights (Section 13.1)
    #
    # FIX (see module docstring FIX LOG 2, item 4): validate()/early
    # stopping track ONLY masked foreground pixel L1 (l_pixel below), but
    # w_pixel used to be the single lowest-weighted term in the objective
    # (0.5, vs. 2.0-10.0 for everything else). The anti-swatch terms
    # (w_edge, w_local_variance) actively reward local contrast/sharpness
    # independent of whether colors are correct, so with those weighted
    # 3-4x higher than w_pixel the optimizer had every incentive to trade
    # pixel accuracy away for sharpness -- which is exactly the pattern in
    # the original log (train `pixel` got WORSE while `edge`/`alpha` kept
    # improving, and val_novel_angle_l1 -- pure pixel L1 -- never moved).
    # w_pixel raised, w_edge/w_local_variance lowered so the metric you're
    # actually optimizing for is no longer the most starved term. All
    # three are still CLI-overridable (--w_pixel/--w_edge/--w_local_variance).
    w_geometry: float = 10.0
    w_novel_angle: float = 3.0
    w_perceptual: float = 1.0
    w_pixel: float = 2.0              # was 0.5 -- this is what validate() measures
    w_material_consistency: float = 2.0
    w_lighting_invariance: float = 2.0
    # NOTE: defaults to 0.0 (i.e. computed and logged every step for
    # visibility, but contributes NO gradient) -- kept off by default
    # rather than removed outright since some setups do want per-asset
    # signature separation. Pass --w_contrastive > 0 explicitly to enable
    # it; don't mistake the "contrastive" number dropping in the log for
    # evidence it's doing anything while this is 0.0.
    w_contrastive: float = 0.0
    w_alpha: float = 2.0              # BCE weight for the predicted alpha head
    # Anti-"swatch" terms. masked_pixel_loss (L1) and the VGG perceptual
    # loss are both satisfiable by painting a handful of flat, locally-
    # constant color patches that match the right AVERAGE color/features
    # per region without reproducing any real local texture -- that's
    # exactly the "blobs of color + silhouette" failure mode. These two
    # terms specifically penalise "flat where the target isn't". Lowered
    # from 2.0/1.5 -- still enough anti-swatch pressure to avoid FIX LOG 1's
    # flat-blob failure mode, but no longer strong enough to outweigh
    # w_pixel above (see the FIX note on w_pixel):
    w_edge: float = 0.75               # was 2.0 -- Sobel-gradient matching (de-blobbing)
    w_local_variance: float = 0.75     # was 1.5 -- local-patch variance matching (de-blobbing)

    log_every: int = 50
    ckpt_every: int = 10
    val_angles_holdout: int = 12      # of 60 total renders (Fibonacci sphere)
    train_angles: int = 48
    # Early stopping: monitored on val_novel_angle_l1 (masked, foreground-
    # only L1 at held-out angles -- see validate()). If it hasn't improved
    # by at least early_stop_min_delta for early_stop_patience consecutive
    # epochs, training stops and the best checkpoint so far (checkpoint_
    # best.pt) is what you should use -- past that point the model is
    # typically "mugging" the training identities rather than generalising
    # to novel angles, and further epochs only widen the train/val gap.
    # Set early_stop_patience to 0 to disable and always run the full
    # --epochs.
    early_stop_patience: int = 15
    early_stop_min_delta: float = 1e-4
    views_per_item: int = 4           # k views of the same asset per batch item,
                                       # needed for a real identity-consistency loss
    resume: Optional[str] = None      # path to a checkpoint to resume training from
    csv_log: str = ""                 # required at CLI; path to per-epoch metrics CSV
    dry_run_steps: int = 0            # if > 0, run this many steps and print timing, then exit


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MultiViewAssetDataset(Dataset):
    """
    Expects, per asset, a directory of pre-rendered views:
        <data_root>/<asset_id>/view_XX_rgb.png
        <data_root>/<asset_id>/view_XX_depth.exr
        <data_root>/<asset_id>/view_XX_normal.png
        <data_root>/<asset_id>/view_XX_pose.json   (camera/viewpoint descriptor)
        <data_root>/<asset_id>/view_XX_light.json  (lighting condition)

    60 views per asset via Fibonacci sphere sampling (Section 13.2):
    48 used for training, 12 held out for novel-angle validation.
    """

    def __init__(self, data_root: str, split: str = "train",
                 train_angles: int = 48, val_angles: int = 12,
                 image_size: int = 256, views_per_item: int = 4,
                 virtual_epoch_size: Optional[int] = None):
        """
        views_per_item (k): how many views of the SAME asset are returned per
        __getitem__ call. k >= 2 is required for a real (non-trivial) identity
        consistency loss -- the encoder needs at least two different views of
        one asset in the same step to learn that they should map to the same
        signature. k=1 reproduces the old (view-entangled) behaviour.

        virtual_epoch_size: with very few assets (e.g. a single-asset PoC),
        len(asset_dirs) can be smaller than --batch_size, which combined with
        drop_last=True silently produces an EMPTY dataloader (0 batches/epoch,
        nothing trains, no error). When set, __len__ reports this size instead
        of the raw asset count, and __getitem__ wraps around the asset list
        with a fresh random k-view sample each time -- so a 1-asset dataset
        can still be batched at, e.g., batch_size=8. Defaults to
        max(len(asset_view_pools), 8 * some minimum) if left as None -- see
        below after asset_view_pools is built.
        """
        self.root = Path(data_root)
        self.split = split
        self.image_size = image_size
        self.views_per_item = max(views_per_item, 1)
        self.asset_dirs = sorted([p for p in self.root.iterdir() if p.is_dir()])
        if not self.asset_dirs:
            raise FileNotFoundError(f"No asset directories found under {data_root}")

        # Stable integer asset id (not Python's hash(), which is randomised
        # per-process and breaks reproducibility / multi-worker consistency).
        self.asset_id_to_idx = {p.name: i for i, p in enumerate(self.asset_dirs)}

        # One "item" = one asset with its pool of available view indices for
        # this split. __getitem__ samples k views from that pool each call.
        self.asset_view_pools = []  # list of (asset_dir, [view_idx, ...])
        for asset_dir in self.asset_dirs:
            views = sorted(asset_dir.glob("view_*_rgb.png"))
            n = len(views)
            if n == 0:
                continue
            indices = list(range(n))
            rng = random.Random(hash(asset_dir.name) & 0xFFFFFFFF)
            rng.shuffle(indices)
            train_idx = indices[:train_angles]
            val_idx = indices[train_angles:train_angles + val_angles]
            pool = train_idx if split == "train" else val_idx
            if len(pool) < self.views_per_item:
                continue  # not enough views in this split to sample k of them
            self.asset_view_pools.append((asset_dir, pool))

        if not self.asset_view_pools:
            raise ValueError(
                f"No asset has >= {self.views_per_item} views in split '{split}'. "
                f"Lower --views_per_item or check train_angles/val_angles.")

        n_pools = len(self.asset_view_pools)
        if virtual_epoch_size is not None:
            self._length = max(virtual_epoch_size, n_pools)
        elif n_pools < 8:
            # Auto-pad small (e.g. single-asset PoC) datasets so a normal
            # batch_size doesn't silently produce zero batches/epoch.
            self._length = max(n_pools * 8, 16)
        else:
            self._length = n_pools

    def __len__(self):
        return self._length

    def _load_rgb(self, path: Path) -> torch.Tensor:
        from PIL import Image
        import numpy as np
        img = Image.open(path).convert("RGB").resize((self.image_size, self.image_size))
        arr = np.asarray(img, dtype="float32") / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1)

    def _load_mask(self, path: Path) -> torch.Tensor:
        """Binary foreground mask, (1, H, W), float32 in {0., 1.}. Resized
        with NEAREST (never bilinear/bicubic) so the fg/bg edge stays a hard
        boundary instead of picking up blurred, partially-background values
        that would leak background signal back into the "valid" region.
        Falls back to an all-foreground mask (no masking effect) if a given
        view has no mask file, e.g. renders produced before this pass was
        added -- so this dataset stays backward compatible with old data,
        it just won't get the background-collapse fix on those views."""
        from PIL import Image
        import numpy as np
        if not path.exists():
            return torch.ones((1, self.image_size, self.image_size), dtype=torch.float32)
        img = Image.open(path).convert("L").resize(
            (self.image_size, self.image_size), Image.NEAREST)
        arr = (np.asarray(img, dtype="float32") > 127.0).astype("float32")
        return torch.from_numpy(arr).unsqueeze(0)

    # One-time (per-process) warning flags for _load_depth -- see FIX #5 in
    # the module docstring. Class-level so every instance/worker shares
    # them and we don't spam the log once per view.
    _warned_depth_load_failure = False
    _warned_depth_missing = False

    def _load_depth(self, path: Path) -> torch.Tensor:
        """Loads a single-channel depth map for one view.

        FIX #5 (depth-loader mismatch, see module docstring FIX LOG 2):
        the previous version checked `path.exists()` on a suffix-less
        path (e.g. ".../view_00_depth") which is never a real file on
        disk, so it silently fell into the all-zero branch on every
        dataset regardless of whether real depth data existed. This
        version checks the actual candidate files directly, in priority
        order:
          1. `<view>_depth.exr`  -- the format documented as shipping
             with this dataset (see class docstring) -- read via
             `imageio` if that package is available.
          2. `<view>_depth.npy`  -- pre-cached numpy array, no imageio
             dependency needed.
          3. all-zero fallback -- now prints a ONE-TIME warning (not
             silent) so a missing-depth dataset shows up in the logs
             instead of quietly training the depth term against nothing.
        """
        import numpy as np
        exr_path = path.with_suffix(".exr")
        npy_path = path.with_suffix(".npy")
        arr = None
        if exr_path.exists():
            try:
                import imageio.v3 as iio
                raw = iio.imread(exr_path)
                arr = np.asarray(raw, dtype="float32")
                if arr.ndim == 3:
                    # Most EXR depth exports duplicate depth across R/G/B;
                    # take the first channel.
                    arr = arr[..., 0]
            except Exception as e:
                if not MultiViewAssetDataset._warned_depth_load_failure:
                    print(f"WARNING: found {exr_path} but failed to read it "
                          f"via imageio ({e!r}); falling back to .npy/zero "
                          f"depth for any view this happens on. Install EXR "
                          f"support with `pip install imageio[freeimage]` "
                          f"to fix this properly. (This warning prints once "
                          f"per process.)")
                    MultiViewAssetDataset._warned_depth_load_failure = True
        if arr is None and npy_path.exists():
            arr = np.load(npy_path).astype("float32")
        if arr is None:
            if not MultiViewAssetDataset._warned_depth_missing:
                print(f"WARNING: no depth file found for {path.name} "
                      f"(looked for {exr_path.name} and {npy_path.name}); "
                      f"using an all-zero depth map for any view this "
                      f"happens on. This weakens the depth half of the "
                      f"pixel loss without erroring, so double-check your "
                      f"data_root actually contains depth renders if this "
                      f"is unexpected. (This warning prints once per "
                      f"process.)")
                MultiViewAssetDataset._warned_depth_missing = True
            arr = np.zeros((self.image_size, self.image_size), dtype="float32")
        t = torch.from_numpy(arr.astype("float32"))
        if t.dim() == 2:
            t = t.unsqueeze(0)
        return F.interpolate(t.unsqueeze(0), size=(self.image_size, self.image_size),
                              mode="bilinear", align_corners=False).squeeze(0)

    def _load_json(self, path: Path) -> dict:
        import json
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
        return {}

    def _load_one_view(self, asset_dir: Path, view_idx: int) -> dict:
        stem = f"view_{view_idx:02d}"
        rgb = self._load_rgb(asset_dir / f"{stem}_rgb.png")
        normal = self._load_rgb(asset_dir / f"{stem}_normal.png") * 2.0 - 1.0
        depth = self._load_depth(asset_dir / f"{stem}_depth")
        mask = self._load_mask(asset_dir / f"{stem}_mask.png")
        pose = self._load_json(asset_dir / f"{stem}_pose.json")
        light = self._load_json(asset_dir / f"{stem}_light.json")

        viewpoint_vec = torch.tensor(
            pose.get("vec", [0.0] * 16), dtype=torch.float32
        )[:16]
        if viewpoint_vec.numel() < 16:
            viewpoint_vec = F.pad(viewpoint_vec, (0, 16 - viewpoint_vec.numel()))

        lighting_vec = torch.tensor(
            light.get("vec", [0.0] * 32), dtype=torch.float32
        )[:32]
        if lighting_vec.numel() < 32:
            lighting_vec = F.pad(lighting_vec, (0, 32 - lighting_vec.numel()))

        # Seven-point projection ground truth pixel coords (14 floats),
        # used for the hard-constraint geometry loss (Section 4 / 13.1).
        seven_points = torch.tensor(
            pose.get("seven_points_px", [0.5] * 14), dtype=torch.float32
        )[:14]
        if seven_points.numel() < 14:
            seven_points = F.pad(seven_points, (0, 14 - seven_points.numel()))

        return {
            "rgb": rgb,
            "normal": normal,
            "depth": depth,
            "mask": mask,
            "viewpoint": viewpoint_vec,
            "lighting": lighting_vec,
            "seven_points_gt": seven_points,
        }

    def __getitem__(self, idx):
        """
        Returns k views of ONE asset, stacked on a leading "views" dimension:
            rgb:            (k, 3, H, W)
            normal:         (k, 3, H, W)
            depth:          (k, 1, H, W)
            viewpoint:      (k, 16)
            lighting:       (k, 32)
            seven_points_gt:(k, 14)
            asset_id:       str (asset folder name, same for all k views)
            asset_idx:      int (stable id for contrastive loss / embedding)

        This lets the encoder be run on multiple views of the same asset in
        one step, so a real identity-consistency loss (same asset, different
        view -> same signature) can be computed instead of comparing a
        signature against a detached copy of itself.
        """
        asset_dir, pool = self.asset_view_pools[idx % len(self.asset_view_pools)]
        chosen = random.sample(pool, self.views_per_item)
        views = [self._load_one_view(asset_dir, v) for v in chosen]

        stacked = {
            key: torch.stack([v[key] for v in views], dim=0)
            for key in views[0].keys()
        }
        stacked["asset_id"] = asset_dir.name
        stacked["asset_idx"] = self.asset_id_to_idx[asset_dir.name]
        return stacked


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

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
    """
    Predicts a per-channel (scale, shift) pair from a conditioning vector
    (e.g. viewpoint or lighting) for FiLM-style feature modulation:
        out = x * (1 + scale) + shift

    Used to inject viewpoint/lighting conditioning at EVERY upsampling
    stage of the texture decoder and geometry engine, not just once at the
    bottleneck. See FIX #1 in the module docstring: without per-stage
    conditioning, the decoder had very little incentive to produce a
    sharp, angle-specific silhouette instead of one blurry "average"
    output shared across all viewing angles.
    """

    def __init__(self, cond_dim: int, channels: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(hidden, channels * 2),
        )
        # Zero-init the final layer so FiLM starts as an identity op
        # (scale=0 -> multiplier 1, shift=0) and the network doesn't get
        # destabilised by a randomly-initialised modulation at the start
        # of training.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.channels = channels

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        params = self.net(cond)  # (B, 2*C)
        scale, shift = params.chunk(2, dim=1)
        scale = scale.view(-1, self.channels, 1, 1)
        shift = shift.view(-1, self.channels, 1, 1)
        return x * (1.0 + scale) + shift


class FiLMUpBlock(nn.Module):
    """
    Upsample-then-conv block (replaces the old stride-2 ConvTranspose2d)
    with FiLM conditioning applied after normalization, every stage.

    Using nn.Upsample(nearest) + Conv2d instead of ConvTranspose2d removes
    the uneven-kernel-overlap checkerboard/dot-grid source outright (see
    FIX #2) -- there's no periodic pattern for the anti-swatch losses
    (masked_gradient_loss / local_variance_matching_loss) to exploit as a
    cheap substitute for real texture.
    """

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True)
        self.film = FiLMGenerator(cond_dim, out_ch)
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.res = ResidualBlock(out_ch)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.up(x)
        h = self.conv(h)
        h = self.norm(h)
        h = self.film(h, cond)
        h = self.act(h)
        h = self.res(h)
        return h


class AssetEncoder(nn.Module):
    """
    Co-trained encoder: maps an artist mesh render (or its precomputed
    geometry/material inputs) to the fixed-dimension latent asset signature.
    Fixed dimension output is what makes memorisation mathematically
    impossible per the doc's "Memorization risk" solved-problem note.
    """

    def __init__(self, in_channels: int = 3, signature_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3),
            nn.InstanceNorm2d(64, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.down = nn.Sequential(
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(128),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(256),
            nn.Conv2d(256, 512, 4, stride=2, padding=1),
            nn.InstanceNorm2d(512, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(512),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.to_signature = nn.Linear(512, signature_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) -> (B, signature_dim). Encodes ONE view per item."""
        h = self.stem(x)
        h = self.down(h)
        h = self.pool(h).flatten(1)
        signature = self.to_signature(h)
        return signature  # (B, signature_dim), fixed dimension -> anti-memorisation

    def forward_multiview(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, k, 3, H, W) -- k different views of the SAME asset per batch
        item. Encodes every view independently (still one signature per
        view), used during training so a consistency loss can pull the k
        per-view signatures of one asset together. Returns (B, k, signature_dim).
        """
        b, k, c, h_, w_ = x.shape
        flat = x.view(b * k, c, h_, w_)
        sig_flat = self.forward(flat)
        return sig_flat.view(b, k, -1)

    @torch.no_grad()
    def bake_signature(self, x: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
        """
        x: (N, 3, H, W) -- ALL available views of ONE asset (e.g. all 60).
        Encodes every view and pools them into a single permanent signature,
        per Section 6: "Deterministic ... Permanent ... fixed after the
        second training, never recomputed at runtime." This is the function
        that actually produces the one signature-per-asset that ships.

        reduction: "mean" (default) or "median" across views.
        Returns: (signature_dim,) single vector.
        """
        self.eval()
        per_view = self.forward(x)  # (N, signature_dim)
        if reduction == "median":
            signature = per_view.median(dim=0).values
        else:
            signature = per_view.mean(dim=0)
        return signature


class TextureDecoder(nn.Module):
    """
    Module A: Neural Texture Decoder (RGB generator).

    FIX #1: viewpoint is now injected via FiLM at every upsampling stage
    (self.up_blocks), not just concatenated once at the bottleneck fc. This
    is the main fix for the "multiple ghosted fish imprints" symptom: the
    decoder now has a persistent, strong reason to produce a sharp,
    angle-specific silhouette instead of a blurry cross-angle average.

    FIX #2: ConvTranspose2d upsampling replaced with FiLMUpBlock
    (nearest-upsample + conv), removing the periodic checkerboard/dot-grid
    pattern that the anti-swatch losses were incentivized to amplify.
    """

    def __init__(self, signature_dim: int, viewpoint_dim: int, base_res: int = 8,
                 out_res: int = 256, base_channels: int = 512):
        super().__init__()
        self.base_res = base_res
        self.base_channels = base_channels
        # Bottleneck seed is now a function of signature ALONE -- viewpoint
        # conditioning happens per-stage via FiLM instead, so the seed
        # itself represents "the asset", and viewpoint only shapes how it
        # unfolds spatially at each resolution.
        self.fc = nn.Linear(signature_dim, base_channels * base_res * base_res)

        n_upsamples = int(math.log2(out_res // base_res))
        blocks = []
        ch = base_channels
        for _ in range(n_upsamples):
            out_ch = max(ch // 2, 32)
            blocks.append(FiLMUpBlock(ch, out_ch, cond_dim=viewpoint_dim))
            ch = out_ch
        self.up_blocks = nn.ModuleList(blocks)
        # 4th channel is an explicit foreground-alpha logit (Section: fixing
        # background collapse). Kept as one conv so RGB and alpha share the
        # same feature stem; sigmoid is applied per-channel-group below so
        # alpha can be trained with BCE while RGB keeps its normal [0,1] range.
        self.to_rgba = nn.Conv2d(ch, 4, 3, padding=1)

    def forward(self, signature: torch.Tensor, viewpoint: torch.Tensor):
        """Returns (rgb, alpha_logits). alpha_logits are raw logits (no
        sigmoid) so the caller can use F.binary_cross_entropy_with_logits,
        which is more numerically stable than sigmoid + BCE."""
        h = self.fc(signature).view(-1, self.base_channels, self.base_res, self.base_res)
        for block in self.up_blocks:
            h = block(h, viewpoint)
        out = self.to_rgba(h)
        rgb = torch.sigmoid(out[:, :3])
        alpha_logits = out[:, 3:4]
        return rgb, alpha_logits


class UNetGeometryEngine(nn.Module):
    """
    Module B: Algorithmic Geometry Engine (Depth + Surface Normal), U-Net style.

    Same FiLM fix as TextureDecoder, conditioned on lighting instead of
    viewpoint here (matching the original design, where depth/normal are
    a function of signature + lighting).
    """

    def __init__(self, signature_dim: int, lighting_dim: int, out_res: int = 256,
                 base_res: int = 8, base_channels: int = 512):
        super().__init__()
        self.base_res = base_res
        self.base_channels = base_channels
        self.fc = nn.Linear(signature_dim, base_channels * base_res * base_res)

        n_ups = int(math.log2(out_res // base_res))
        self.up_blocks = nn.ModuleList()
        ch = base_channels
        for _ in range(n_ups):
            out_ch = max(ch // 2, 32)
            self.up_blocks.append(FiLMUpBlock(ch, out_ch, cond_dim=lighting_dim))
            ch = out_ch

        # Skip-connected refinement pass (U-Net style) at final resolution
        self.refine = nn.Sequential(
            ResidualBlock(ch),
            ResidualBlock(ch),
        )
        self.to_depth = nn.Conv2d(ch, 1, 3, padding=1)
        self.to_normal = nn.Sequential(
            nn.Conv2d(ch, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, signature: torch.Tensor, lighting: torch.Tensor):
        h = self.fc(signature).view(-1, self.base_channels, self.base_res, self.base_res)
        for block in self.up_blocks:
            h = block(h, lighting)
        h = self.refine(h)
        depth = self.to_depth(h)
        normal = F.normalize(self.to_normal(h), dim=1, eps=1e-6)
        return depth, normal


class SobelEdgeGuide(nn.Module):
    """Fixed Sobel filters used to weight the upscaler toward geometric edges."""

    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = kx.t().contiguous()
        self.register_buffer("kx", kx.view(1, 1, 3, 3))
        self.register_buffer("ky", ky.view(1, 1, 3, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W) -> luminance-style single channel edge map
        gray = x.mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.kx, padding=1)
        gy = F.conv2d(gray, self.ky, padding=1)
        edge = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
        return edge / (edge.amax(dim=(2, 3), keepdim=True) + 1e-6)


class EdgeAwarePixelShuffleUpscaler(nn.Module):
    """
    Module C: 4-Channel Concatenation + Edge-Aware Upscaler.

    Concatenates RGB (3ch) + Depth (1ch) into a 4-channel tensor, then applies
    sub-pixel convolution (PixelShuffle) guided by Sobel edge activations to
    avoid blurring across geometric boundaries.

    FIX #2 (cont'd): added a small fixed 3x3 box-blur conv after each
    PixelShuffle stage. PixelShuffle is also a known checkerboard source,
    and with masked_gradient_loss/local_variance_matching_loss actively
    rewarding local variance, an un-blurred PixelShuffle grid pattern is a
    cheap way to inflate those losses without real texture. The blur
    removes that periodic pattern while leaving genuine (non-periodic)
    detail from the surrounding residual blocks intact.
    """

    def __init__(self, in_channels: int = 4, scale: int = 4, mid_channels: int = 64):
        super().__init__()
        self.scale = scale
        self.edge_guide = SobelEdgeGuide()

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 1, mid_channels, 3, padding=1),  # +1 for edge map
            nn.LeakyReLU(0.2, inplace=True),
            ResidualBlock(mid_channels),
            ResidualBlock(mid_channels),
        )

        n_stages = int(math.log2(scale))
        stages = []
        blurs = []
        ch = mid_channels
        for _ in range(n_stages):
            stages.append(nn.Sequential(
                nn.Conv2d(ch, ch * 4, 3, padding=1),
                nn.PixelShuffle(2),
                nn.LeakyReLU(0.2, inplace=True),
            ))
            # Fixed (non-learned) 3x3 averaging blur, depthwise, to kill
            # the PixelShuffle periodic grid without smoothing over real
            # (non-periodic) edges/texture from the residual stem.
            blur = nn.Conv2d(ch, ch, 3, padding=1, groups=ch, bias=False)
            with torch.no_grad():
                blur.weight.fill_(1.0 / 9.0)
            blur.weight.requires_grad_(False)
            blurs.append(blur)
        self.upsample_stages = nn.ModuleList(stages)
        self.antialias_blurs = nn.ModuleList(blurs)

        self.to_rgbd = nn.Conv2d(ch, in_channels, 3, padding=1)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([rgb, depth], dim=1)               # (B, 4, H, W)
        edge = self.edge_guide(fused)                        # (B, 1, H, W)
        h = self.stem(torch.cat([fused, edge], dim=1))
        for stage, blur in zip(self.upsample_stages, self.antialias_blurs):
            h = stage(h)
            h = blur(h)
        out = self.to_rgbd(h)
        rgb_hi = torch.sigmoid(out[:, :3])
        depth_hi = out[:, 3:4]
        return rgb_hi, depth_hi


class Compositor(nn.Module):
    """
    Full learned compositor combining Modules A, B, C. Small (~50-100M params)
    since it applies known material appearance rather than generating it
    (Section 11). All visible assets share this architecture; per-asset
    weights are deltas from a shared foundation (Section 11.1) — the delta
    mechanism itself is applied outside this module at inference time.
    """

    def __init__(self, cfg: TrainConfig):
        super().__init__()
        self.encoder = AssetEncoder(in_channels=3, signature_dim=cfg.signature_dim)
        self.texture_decoder = TextureDecoder(
            cfg.signature_dim, cfg.viewpoint_dim, out_res=cfg.low_res)
        self.geometry_engine = UNetGeometryEngine(
            cfg.signature_dim, cfg.lighting_dim, out_res=cfg.low_res)
        scale = max(cfg.high_res // cfg.low_res, 1)
        self.upscaler = EdgeAwarePixelShuffleUpscaler(in_channels=4, scale=scale)

        # Seven-point regression head (hard geometry constraint, Section 4/13.1)
        self.seven_point_head = nn.Sequential(
            nn.Linear(cfg.signature_dim + cfg.viewpoint_dim, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(128, 14),
            nn.Sigmoid(),  # normalised [0,1] pixel-plane coords
        )

    def forward(self, ref_image: torch.Tensor, viewpoint: torch.Tensor,
                lighting: torch.Tensor):
        """Single-view convenience path: encodes ref_image, then decodes."""
        signature = self.encoder(ref_image)
        return self.forward_from_signature(signature, ref_image, viewpoint, lighting)

    def forward_from_signature(self, signature: torch.Tensor, ref_image: torch.Tensor,
                                viewpoint: torch.Tensor, lighting: torch.Tensor):
        """
        Decodes from an ALREADY-COMPUTED signature. Used during training when
        the signature comes from AssetEncoder.forward_multiview (so it isn't
        re-encoded here), and used at inference time when a signature has
        been cached/baked and the encoder never needs to run again (Section
        12: cache at first visibility, near-zero cost after).
        `ref_image` is only used for shape bookkeeping and is not re-encoded.

        FIX #3: rgb_hi/rgb_lo are now hard-composited against a fixed
        NEUTRAL_BG color using the predicted alpha, instead of leaving
        background as an unconstrained degree of freedom the raw generator
        can paint arbitrarily. This removes the "same green blob position
        every time" failure mode -- background is no longer something the
        network can encode positionally in the 8x8 seed grid, it's a fixed
        constant applied post-hoc everywhere the predicted mask says
        "background".
        """
        rgb_lo, alpha_logits_lo = self.texture_decoder(signature, viewpoint)
        depth_lo, normal_lo = self.geometry_engine(signature, lighting)
        rgb_hi, depth_hi = self.upscaler(rgb_lo, depth_lo)
        seven_points_pred = self.seven_point_head(
            torch.cat([signature, viewpoint], dim=1))

        alpha_lo = torch.sigmoid(alpha_logits_lo)
        rgb_lo_composited = rgb_lo * alpha_lo + NEUTRAL_BG * (1.0 - alpha_lo)
        alpha_hi = F.interpolate(alpha_lo, size=rgb_hi.shape[-2:],
                                  mode="bilinear", align_corners=False)
        rgb_hi_composited = rgb_hi * alpha_hi + NEUTRAL_BG * (1.0 - alpha_hi)

        return {
            "signature": signature,
            "rgb_lo": rgb_lo_composited,
            "rgb_lo_raw": rgb_lo,
            "depth_lo": depth_lo,
            "normal_lo": normal_lo,
            "alpha_logits_lo": alpha_logits_lo,
            "rgb_hi": rgb_hi_composited,
            "rgb_hi_raw": rgb_hi,
            "depth_hi": depth_hi,
            "seven_points_pred": seven_points_pred,
        }


# ---------------------------------------------------------------------------
# Losses (Section 13.1)
# ---------------------------------------------------------------------------

class VGGPerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        if tv_models is None:
            self.vgg = None
            return
        vgg = tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT).features[:16]
        for p in vgg.parameters():
            p.requires_grad = False
        self.vgg = vgg.eval()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor,
                max_res: int = 256) -> torch.Tensor:
        if self.vgg is None:
            return F.l1_loss(pred, target)
        if pred.shape[-1] > max_res:
            pred = F.interpolate(pred, size=(max_res, max_res),
                                  mode="bilinear", align_corners=False)
            target = F.interpolate(target, size=(max_res, max_res),
                                    mode="bilinear", align_corners=False)
        p = (pred - self.mean) / self.std
        with torch.no_grad():
            t = (target - self.mean) / self.std
            t = self.vgg(t)
        return F.l1_loss(self.vgg(p), t)


def geometry_loss(pred_points: torch.Tensor, gt_points: torch.Tensor) -> torch.Tensor:
    """Hard constraint: seven points must land at correct pixel positions."""
    return F.mse_loss(pred_points, gt_points)


def pixel_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(pred, target)


def _sobel_gradients(x: torch.Tensor) -> tuple:
    """Per-channel Sobel gradients. x: (B, C, H, W) -> (gx, gy), each (B, C, H, W)."""
    kx = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
                       dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = kx.transpose(2, 3)
    c = x.shape[1]
    gx = F.conv2d(x, kx.expand(c, 1, 3, 3), padding=1, groups=c)
    gy = F.conv2d(x, ky.expand(c, 1, 3, 3), padding=1, groups=c)
    return gx, gy


def masked_gradient_loss(pred: torch.Tensor, target: torch.Tensor,
                          mask: torch.Tensor) -> torch.Tensor:
    """
    Anti-"swatch" term #1. Foreground-only L1 between Sobel gradients of
    pred and target.

    masked_pixel_loss (plain L1) is fully satisfied by a prediction that
    gets the right AVERAGE color per region without reproducing any real
    local structure -- a flat "swatch" scores just as well as correct
    texture as long as its mean matches. A flat swatch has ~zero internal
    gradient everywhere, so comparing gradients directly rewards recovering
    the real edges/texture the swatch is missing, independent of the
    (already-covered) mean-color matching that masked_pixel_loss handles.

    pred/target: (B, C, H, W). mask: (B, 1, h, w), resized with NEAREST.
    """
    if mask.shape[-2:] != pred.shape[-2:]:
        mask = F.interpolate(mask, size=pred.shape[-2:], mode="nearest")
    mask = mask.expand(-1, pred.shape[1], -1, -1)
    pgx, pgy = _sobel_gradients(pred)
    tgx, tgy = _sobel_gradients(target)
    diff = ((pgx - tgx).abs() + (pgy - tgy).abs()) * mask
    denom = mask.sum().clamp(min=1.0)
    return diff.sum() / denom


def local_variance_matching_loss(pred: torch.Tensor, target: torch.Tensor,
                                  mask: torch.Tensor, kernel: int = 7) -> torch.Tensor:
    """
    Anti-"swatch" term #2. Matches local (patch) variance between pred and
    target inside the foreground mask.

    A "swatch" is, by definition, a patch where local variance has
    collapsed to ~0 despite the target having real local variance there
    (texture, shading detail, etc). This term measures variance in a
    sliding kernel x kernel window (via the mean/mean-of-squares identity,
    so it's a single pair of avg_pool2d calls rather than an unfold) for
    both pred and target and penalises the gap -- directly targeting
    "flat where the target isn't" independent of hue/brightness, which
    masked_gradient_loss also helps with but from an edge-strength rather
    than a variance angle; the two catch slightly different flat-patch
    failure modes (e.g. gradient loss is more sensitive to hard boundaries,
    this one to washed-out low-contrast interior texture).

    pred/target: (B, C, H, W). mask: (B, 1, h, w), resized with NEAREST.
    """
    if mask.shape[-2:] != pred.shape[-2:]:
        mask = F.interpolate(mask, size=pred.shape[-2:], mode="nearest")
    pad = kernel // 2

    def local_var(x: torch.Tensor) -> torch.Tensor:
        mean = F.avg_pool2d(x, kernel, stride=1, padding=pad, count_include_pad=False)
        mean_sq = F.avg_pool2d(x * x, kernel, stride=1, padding=pad, count_include_pad=False)
        return (mean_sq - mean * mean).clamp(min=0.0)

    pred_var = local_var(pred)
    target_var = local_var(target)
    mask_c = mask.expand(-1, pred.shape[1], -1, -1)
    diff = (pred_var - target_var).abs() * mask_c
    denom = mask_c.sum().clamp(min=1.0)
    return diff.sum() / denom


def masked_pixel_loss(pred: torch.Tensor, target: torch.Tensor,
                       mask: torch.Tensor) -> torch.Tensor:
    """
    L1 restricted to foreground pixels (mask==1). This is the direct fix for
    background collapse: background pixels get zero weight, so a network
    that predicts a large flat background can no longer buy a big chunk of
    loss reduction for free -- every unit of gradient has to come from
    getting the object right.

    pred/target: (B, C, H, W). mask: (B, 1, H, W) or (B, 1, h, w) at a
    different resolution -- resized with NEAREST to match pred's H, W so the
    fg/bg boundary stays crisp.
    """
    if mask.shape[-2:] != pred.shape[-2:]:
        mask = F.interpolate(mask, size=pred.shape[-2:], mode="nearest")
    mask = mask.expand(-1, pred.shape[1], -1, -1)
    diff = (pred - target).abs() * mask
    denom = mask.sum().clamp(min=1.0)
    return diff.sum() / denom


def background_consistency_loss(rgb_raw: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """
    FIX #3 (training-side complement to the hard alpha-composite in
    Compositor.forward_from_signature). Directly supervises the RAW
    (pre-composite) generator output in background regions toward the same
    fixed NEUTRAL_BG constant used at composite time.

    This isn't strictly required for the final image (the hard composite
    already zeroes out whatever the raw generator paints there), but
    without it the raw background branch has no gradient signal at all and
    can drift arbitrarily, which (a) wastes capacity and (b) can leak into
    the alpha boundary softly if alpha isn't perfectly binary. Pinning the
    raw background to a fixed constant keeps the boundary clean and removes
    any incentive for position-correlated background patterns.

    rgb_raw: (B, 3, H, W) pre-composite generator output.
    mask: (B, 1, h, w), any resolution -- resized with NEAREST.
    """
    if mask.shape[-2:] != rgb_raw.shape[-2:]:
        mask = F.interpolate(mask, size=rgb_raw.shape[-2:], mode="nearest")
    bg_mask = (1.0 - mask).expand(-1, rgb_raw.shape[1], -1, -1)
    target = torch.full_like(rgb_raw, NEUTRAL_BG)
    diff = (rgb_raw - target).abs() * bg_mask
    denom = bg_mask.sum().clamp(min=1.0)
    return diff.sum() / denom


def material_consistency_loss(multiview_signatures: torch.Tensor) -> torch.Tensor:
    """
    Same asset, different views -> consistent signature (Section 6:
    "Deterministic -- same asset always produces same signature").

    multiview_signatures: (B, k, signature_dim) -- k signatures per asset,
    each computed from a DIFFERENT view of that asset in this batch (see
    AssetEncoder.forward_multiview). Penalises variance across the k views'
    signatures for each asset. This replaces the old no-op version that
    compared a signature against a detached copy of itself.

    NOTE: this loss pulls signatures (the asset IDENTITY code) together
    across views -- it should NOT be confused with viewpoint conditioning,
    which now happens entirely downstream via FiLM in TextureDecoder /
    UNetGeometryEngine (see FIX #1). Signature says "which asset"; FiLM(
    viewpoint) says "from which angle". Keeping these separate is what
    makes it safe to keep pulling signatures together without also
    flattening per-angle appearance.
    """
    if multiview_signatures.size(1) < 2:
        return torch.zeros((), device=multiview_signatures.device)
    mean_sig = multiview_signatures.mean(dim=1, keepdim=True)  # (B, 1, D)
    return F.mse_loss(multiview_signatures, mean_sig.expand_as(multiview_signatures))


def lighting_invariance_loss(signature: torch.Tensor, lighting: torch.Tensor) -> torch.Tensor:
    """
    Penalise linear predictability of lighting from signature: the signature
    must not encode scene lighting (Section 13.1). Implemented as a
    correlation penalty between signature and lighting vector.
    """
    sig_c = signature - signature.mean(dim=0, keepdim=True)
    lit_c = lighting - lighting.mean(dim=0, keepdim=True)
    sig_n = F.normalize(sig_c, dim=0)
    lit_n = F.normalize(lit_c, dim=0)
    corr = (sig_n.t() @ lit_n).abs().mean()
    return corr


def contrastive_loss(signatures: torch.Tensor, asset_indices: torch.Tensor,
                      temperature: float = 0.2) -> torch.Tensor:
    """
    Different assets must produce different signatures (InfoNCE-style).

    signatures: (M, signature_dim) -- flattened across batch and views.
    asset_indices: (M,) integer tensor -- stable per-asset ids (from
    MultiViewAssetDataset.asset_id_to_idx), NOT Python's hash() which is
    randomised per-process and would silently break this loss whenever
    num_workers > 0 (each worker process gets a different hash seed).
    """
    sig = F.normalize(signatures, dim=1)
    sim = sig @ sig.t() / temperature
    labels = asset_indices.to(signatures.device)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    # positives = same asset (excluding self), negatives = different asset
    logits = sim - torch.eye(sim.size(0), device=sim.device) * 1e9
    log_prob = F.log_softmax(logits, dim=1)
    pos_mask = same - torch.eye(same.size(0), device=same.device)
    pos_mask = pos_mask.clamp(min=0)
    denom = pos_mask.sum(dim=1).clamp(min=1.0)
    loss = -(log_prob * pos_mask).sum(dim=1) / denom
    return loss.mean()


def novel_angle_loss(pred_novel: torch.Tensor, target_novel: torch.Tensor) -> torch.Tensor:
    """Reconstruction quality at held-out angles must approach training quality."""
    return F.l1_loss(pred_novel, target_novel)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataloaders(cfg: TrainConfig):
    train_ds = MultiViewAssetDataset(
        cfg.data_root, split="train",
        train_angles=cfg.train_angles, val_angles=cfg.val_angles_holdout,
        image_size=cfg.low_res, views_per_item=cfg.views_per_item,
        virtual_epoch_size=getattr(cfg, "virtual_epoch_size", None))
    val_ds = MultiViewAssetDataset(
        cfg.data_root, split="val",
        train_angles=cfg.train_angles, val_angles=cfg.val_angles_holdout,
        image_size=cfg.low_res, views_per_item=cfg.views_per_item)

    # Under xmp.spawn (multi-core TPU) each process is a separate replica
    # that must see a disjoint shard of the data -- a DistributedSampler
    # keyed on the XLA ordinal/world-size does that. On single-core
    # XLA/CUDA/CPU this block is skipped and behaviour is unchanged.
    train_sampler = None
    val_sampler = None
    shuffle_train = True
    if cfg.device == "xla" and _XLA_AVAILABLE and _xla_world_size() > 1:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(
            train_ds, num_replicas=_xla_world_size(), rank=_xla_ordinal(),
            shuffle=True, drop_last=True)
        val_sampler = DistributedSampler(
            val_ds, num_replicas=_xla_world_size(), rank=_xla_ordinal(),
            shuffle=False, drop_last=False)
        shuffle_train = False  # sampler handles shuffling instead

    # TPU workers can't fork CUDA-style pinned-memory workers the same way,
    # and Kaggle TPU VMs are typically host-CPU constrained, so keep the
    # loader single-process (num_workers=0) by default on XLA unless the
    # user explicitly asked for workers.
    num_workers = cfg.num_workers
    pin_memory = cfg.device != "xla"

    # Under DistributedSampler each core sees len(sampler) items, NOT len(train_ds).
    # Sizing batch/drop_last off the full dataset made every core yield ZERO
    # batches when per-core items < batch_size (e.g. 30 assets / 8 cores = 3),
    # crashing with an undefined `i`.
    n_train_eff = len(train_sampler) if train_sampler is not None else len(train_ds)
    train_loader = DataLoader(
        train_ds, batch_size=min(cfg.batch_size, n_train_eff),
        shuffle=shuffle_train if train_sampler is None else False,
        sampler=train_sampler,
        num_workers=num_workers, pin_memory=pin_memory,
        drop_last=n_train_eff >= cfg.batch_size,
        persistent_workers=num_workers > 0)
    val_loader = DataLoader(
        val_ds, batch_size=min(cfg.batch_size, len(val_ds)), shuffle=False,
        sampler=val_sampler,
        num_workers=max(num_workers // 2, 1) if num_workers > 0 else 0,
        pin_memory=pin_memory,
        drop_last=False,
        persistent_workers=num_workers > 1)
    return train_loader, val_loader


def compute_losses(cfg: TrainConfig, model: Compositor, perceptual: VGGPerceptualLoss,
                    batch: dict, device: torch.device) -> dict:
    # Each batch item now carries k views of the SAME asset:
    #   rgb/normal/depth:       (B, k, C, H, W)
    #   viewpoint/lighting/etc: (B, k, D)
    #   asset_idx:              (B,)
    rgb_mv = batch["rgb"].to(device, non_blocking=True)
    depth_mv = batch["depth"].to(device, non_blocking=True)
    mask_mv = batch["mask"].to(device, non_blocking=True)
    viewpoint_mv = batch["viewpoint"].to(device, non_blocking=True)
    lighting_mv = batch["lighting"].to(device, non_blocking=True)
    seven_gt_mv = batch["seven_points_gt"].to(device, non_blocking=True)
    asset_idx = batch["asset_idx"].to(device, non_blocking=True)  # (B,)

    b, k = rgb_mv.shape[:2]

    # --- Identity-consistency pass: encode all k views of each asset ---
    multiview_signatures = model.encoder.forward_multiview(rgb_mv)  # (B, k, D)
    l_material = material_consistency_loss(multiview_signatures)

    # Flatten (B, k, ...) -> (B*k, ...) so every view still gets full
    # texture/geometry/upscaler supervision, same as before, just batched
    # across k views instead of just 1.
    rgb = rgb_mv.reshape(b * k, *rgb_mv.shape[2:])
    depth = depth_mv.reshape(b * k, *depth_mv.shape[2:])
    mask = mask_mv.reshape(b * k, *mask_mv.shape[2:])
    viewpoint = viewpoint_mv.reshape(b * k, *viewpoint_mv.shape[2:])
    lighting = lighting_mv.reshape(b * k, *lighting_mv.shape[2:])
    seven_gt = seven_gt_mv.reshape(b * k, *seven_gt_mv.shape[2:])
    signature = multiview_signatures.reshape(b * k, -1)
    asset_idx_flat = asset_idx.unsqueeze(1).expand(b, k).reshape(b * k)

    out = model.forward_from_signature(signature, rgb, viewpoint, lighting)

    rgb_target_hi = F.interpolate(rgb, size=out["rgb_hi"].shape[-2:],
                                   mode="bilinear", align_corners=False)
    depth_target = F.interpolate(depth, size=out["depth_lo"].shape[-2:],
                                  mode="bilinear", align_corners=False)
    # Ground-truth mask is used (not the predicted alpha) to weight/composite
    # these losses -- it's exact from the render, whereas the predicted
    # alpha is itself still learning and would make the loss circular this
    # early in training. NEAREST keeps the fg/bg edge crisp at every
    # resolution these losses run at.
    mask_lo = F.interpolate(mask, size=out["rgb_lo"].shape[-2:], mode="nearest")
    mask_hi = F.interpolate(mask, size=out["rgb_hi"].shape[-2:], mode="nearest")

    l_geom = geometry_loss(out["seven_points_pred"], seven_gt)
    # Foreground-only L1 (see masked_pixel_loss) -- background pixels get
    # zero weight, so the model can no longer minimise loss for free by
    # painting a flat background instead of learning the object. Compared
    # against the already-composited rgb_hi/rgb_lo (identical to raw inside
    # the foreground mask, so this is unaffected by FIX #3's compositing).
    l_pixel = masked_pixel_loss(out["rgb_hi"], rgb_target_hi, mask_hi) + \
        0.5 * masked_pixel_loss(out["depth_lo"], depth_target, mask_lo)
    # Background is now a fixed constant (see FIX #3 / background_consistency_loss)
    # rather than a random-composited free variable -- pins the RAW generator
    # output in background regions so it can't drift into position-correlated
    # patterns, and keeps the alpha boundary from picking up soft leakage.
    l_background = background_consistency_loss(out["rgb_hi_raw"], mask_hi) + \
        0.5 * background_consistency_loss(out["rgb_lo_raw"], mask_lo)
    # VGG perceptual loss now runs on the fixed-neutral-background-composited
    # images directly (out["rgb_hi"] already has NEUTRAL_BG background from
    # forward_from_signature) compared against the ground truth similarly
    # composited, so background can't contribute a perceptual mismatch and
    # there's no per-step random target to chase.
    rgb_target_hi_composited = rgb_target_hi * mask_hi + NEUTRAL_BG * (1.0 - mask_hi)
    l_perceptual = perceptual(out["rgb_hi"], rgb_target_hi_composited)
    # Anti-"swatch" terms, computed at high-res on the same masked
    # foreground region as l_pixel -- see docstrings on
    # masked_gradient_loss / local_variance_matching_loss for why L1 +
    # perceptual alone allow flat color-blob solutions.
    l_edge = masked_gradient_loss(out["rgb_hi"], rgb_target_hi, mask_hi)
    l_local_var = local_variance_matching_loss(out["rgb_hi"], rgb_target_hi, mask_hi)
    # Explicit alpha head, supervised directly against the ground-truth
    # mask so the network has a dedicated, cheap way to say "background"
    # instead of relying only on the RGB branch to imply it.
    #
    # FIX (see module docstring FIX LOG 3): plain BCE here has no notion
    # of class balance, and a typical render's foreground silhouette is a
    # small minority of the frame's pixels. The global optimum of
    # unweighted BCE under that imbalance is "predict background
    # everywhere, high confidence" -- which drives alpha_lo -> ~0 almost
    # everywhere, and since forward_from_signature hard-composites RGB
    # against NEUTRAL_BG using exactly this alpha
    # (`rgb = rgb_lo * alpha_lo + NEUTRAL_BG * (1 - alpha_lo)`), that
    # collapse forces the VISIBLE output to ~NEUTRAL_BG regardless of
    # what the RGB decoder itself learns -- no amount of w_pixel/w_edge
    # tuning can fix a reconstruction loss whose output is being
    # overwritten by a collapsed alpha mask upstream. This is consistent
    # with train_alpha dropping smoothly and confidently (0.79 -> 0.08 by
    # epoch 44 in exp5's log) while val_novel_angle_l1 sits still: a
    # confidently-wrong "always background" alpha lowers BCE too.
    # Dynamic pos_weight (per-batch fg/bg pixel ratio, clamped to a sane
    # range) rebalances the two classes so predicting "all background" is
    # no longer a free lunch.
    with torch.no_grad():
        n_fg = mask_lo.sum().clamp(min=1.0)
        n_bg = (mask_lo.numel() - n_fg).clamp(min=1.0)
        alpha_pos_weight = (n_bg / n_fg).clamp(min=1.0, max=50.0)
    l_alpha = F.binary_cross_entropy_with_logits(
        out["alpha_logits_lo"], mask_lo, pos_weight=alpha_pos_weight)
    l_lighting_inv = lighting_invariance_loss(signature, lighting)
    l_contrastive = contrastive_loss(signature, asset_idx_flat)
    # novel-angle loss is computed on the held-out validation split (see validate())
    l_novel_angle = torch.zeros((), device=device)

    total = (
        cfg.w_geometry * l_geom
        + cfg.w_pixel * l_pixel
        + cfg.w_perceptual * l_perceptual
        + cfg.w_edge * l_edge
        + cfg.w_local_variance * l_local_var
        + cfg.w_alpha * l_alpha
        + cfg.w_material_consistency * l_material
        + cfg.w_lighting_invariance * l_lighting_inv
        + cfg.w_contrastive * l_contrastive
        + cfg.w_novel_angle * l_novel_angle
        + 1.0 * l_background
    )

    return {
        "total": total,
        "geometry": l_geom.detach(),
        "pixel": l_pixel.detach(),
        "perceptual": l_perceptual.detach(),
        "edge": l_edge.detach(),
        "local_var": l_local_var.detach(),
        "alpha": l_alpha.detach(),
        "material": l_material.detach(),
        "lighting_inv": l_lighting_inv.detach(),
        "contrastive": l_contrastive.detach(),
        "background": l_background.detach(),
    }


@torch.no_grad()
def validate(cfg: TrainConfig, model: Compositor, val_loader: DataLoader,
             device: torch.device) -> float:
    model.eval()
    total_l1 = 0.0
    n = 0
    for batch in val_loader:
        rgb_mv = batch["rgb"].to(device)
        mask_mv = batch["mask"].to(device)
        viewpoint_mv = batch["viewpoint"].to(device)
        lighting_mv = batch["lighting"].to(device)
        b, k = rgb_mv.shape[:2]
        rgb = rgb_mv.reshape(b * k, *rgb_mv.shape[2:])
        mask = mask_mv.reshape(b * k, *mask_mv.shape[2:])
        viewpoint = viewpoint_mv.reshape(b * k, *viewpoint_mv.shape[2:])
        lighting = lighting_mv.reshape(b * k, *lighting_mv.shape[2:])
        out = model(rgb, viewpoint, lighting)
        target = F.interpolate(rgb, size=out["rgb_hi"].shape[-2:],
                                mode="bilinear", align_corners=False)
        mask_hi = F.interpolate(mask, size=out["rgb_hi"].shape[-2:], mode="nearest")
        # Foreground-only, same reasoning as the masked training loss --
        # otherwise this metric mostly measures background reconstruction
        # and hides exactly the failure mode being fixed here.
        total_l1 += masked_pixel_loss(out["rgb_hi"], target, mask_hi).item() * rgb.size(0)
        n += rgb.size(0)
    model.train()
    return total_l1 / max(n, 1)


def save_checkpoint(out_dir: Path, epoch: int, model: Compositor,
                     optimizer: torch.optim.Optimizer, val_loss: float,
                     device: Optional[torch.device] = None,
                     filename: Optional[str] = None,
                     epochs_no_improve: int = 0,
                     cfg: Optional["TrainConfig"] = None):
    path = out_dir / (filename or f"checkpoint_epoch{epoch:04d}.pt")
    payload = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "val_loss": val_loss,
        "epochs_no_improve": epochs_no_improve,
        # Architecture-determining fields (e.g. low_res/high_res, which set
        # how many upsample stages the model's upscaler has) MUST travel
        # with the checkpoint. Loading this checkpoint into a freshly
        # constructed Compositor(TrainConfig()) -- i.e. all defaults -- is
        # only safe if training used all-default settings too; any run
        # launched with --high_res, --low_res, --signature_dim, etc.
        # produces a structurally different model, and load_state_dict
        # will fail with "Missing/unexpected key(s)" rather than something
        # that hints at the real cause (a config mismatch, not a corrupt
        # checkpoint). Storing the full config here lets bake/inference/
        # resume rebuild the exact same architecture automatically.
        "config": dataclasses.asdict(cfg) if cfg is not None else None,
    }
    if device is not None and device.type == "xla":
        # xm.save() transparently moves XLA tensors to CPU before pickling
        # and coordinates a rendezvous across cores so only the master
        # ordinal actually writes to disk -- MUST be called from every
        # core, not just the master, or the others deadlock on the barrier.
        out_dir.mkdir(parents=True, exist_ok=True)
        xm.save(payload, path)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(payload, path)
    return path


def _config_from_checkpoint(ckpt: dict) -> "TrainConfig":
    """
    Reconstruct a TrainConfig from a checkpoint's saved "config" dict,
    falling back to all-defaults (with a warning) for checkpoints saved
    before this field existed. Unknown/renamed keys are dropped defensively
    rather than raising, so old checkpoints degrade gracefully rather than
    hard-failing on a dataclass field mismatch.
    """
    saved = ckpt.get("config")
    if not saved:
        print("WARNING: checkpoint has no saved 'config' (from an older "
              "version of this script) -- reconstructing the model with "
              "TrainConfig() defaults. If the checkpoint was trained with "
              "any non-default architecture flags (--high_res, --low_res, "
              "--signature_dim, etc.), this WILL fail to load with a "
              "'Missing/unexpected key(s)' error. Re-save the checkpoint "
              "under the current script (e.g. resume for one epoch) to "
              "embed its config for future loads.")
        return TrainConfig()
    valid_fields = {f.name for f in dataclasses.fields(TrainConfig)}
    filtered = {k: v for k, v in saved.items() if k in valid_fields}
    dropped = set(saved.keys()) - valid_fields
    if dropped:
        print(f"NOTE: ignoring saved config fields no longer present in "
              f"TrainConfig: {sorted(dropped)}")
    return TrainConfig(**filtered)


def dry_run(cfg: TrainConfig):
    """
    Runs a handful of real training steps (no checkpointing, no validation,
    no multi-epoch loop) and prints per-step and projected full-run timing.
    Use this before committing to a long training job -- it surfaces shape
    mismatches / OOM errors in seconds instead of after a long wait, and
    replaces guesswork about step time with a measured number from your
    actual hardware and dataset.
    """
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    train_loader, _ = build_dataloaders(cfg)
    n_assets = len(train_loader.dataset)  # capture before MpDeviceLoader wrapping
    if device.type == "xla":
        train_loader = pl_xla.MpDeviceLoader(train_loader, device)

    model = Compositor(cfg).to(device)
    perceptual = VGGPerceptualLoss().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    amp_dtype, autocast_device_type, autocast_enabled, use_scaler = _resolve_amp(cfg, device)
    scaler = GradScaler("cuda", enabled=use_scaler)
    steps_per_epoch = max(math.ceil(n_assets / cfg.batch_size), 1)
    if _is_master(device):
        print(f"[dry_run] device={device} assets={n_assets} "
              f"batch_size={cfg.batch_size} views_per_item={cfg.views_per_item} "
              f"steps_per_epoch={steps_per_epoch}")

    step_times = []
    optimizer.zero_grad(set_to_none=True)
    loader_iter = iter(train_loader)

    n_steps = max(cfg.dry_run_steps, 1)
    for i in range(n_steps):
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            batch = next(loader_iter)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "xla":
            xm.wait_device_ops()
        t0 = time.time()

        # torch_xla registers an "xla" autocast backend, so bf16 works the
        # same way here as CUDA autocast -- see _resolve_amp() for why this
        # matters (skipping it silently runs the model in fp32 on TPU).
        with autocast(device_type=autocast_device_type,
                       dtype=amp_dtype, enabled=autocast_enabled):
            losses = compute_losses(cfg, model, perceptual, batch, device)
            loss = losses["total"] / cfg.grad_accum_steps

        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        elif device.type == "xla":
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            # xm.optimizer_step all-reduces gradients across TPU cores (a
            # no-op with 1 core) and then calls optimizer.step() + mark_step.
            xm.optimizer_step(optimizer)
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if device.type == "cuda":
            torch.cuda.synchronize()
        elif device.type == "xla":
            xm.wait_device_ops()
        dt = time.time() - t0
        step_times.append(dt)

        if _is_master(device):
            loss_str = " ".join(f"{k}={float(v.detach()):.4f}" for k, v in losses.items())
            print(f"[dry_run] step {i+1}/{n_steps}  {dt*1000:.0f}ms  {loss_str}")

        if device.type == "cuda":
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"[dry_run]   peak_gpu_mem={peak_mb:.0f}MB")

    if not _is_master(device):
        return

    # First step usually includes cudnn autotune / lazy init overhead (or,
    # on TPU, XLA graph compilation -- the first step compiles the whole
    # training graph and is typically much slower than steady state).
    avg_all = sum(step_times) / len(step_times)
    avg_steady = (sum(step_times[1:]) / len(step_times[1:])
                  if len(step_times) > 1 else avg_all)

    print(f"\n[dry_run] first_step={step_times[0]*1000:.0f}ms "
          f"steady_state_avg={avg_steady*1000:.0f}ms (over {len(step_times)-1} steps)"
          if len(step_times) > 1 else
          f"\n[dry_run] only 1 step measured, includes warmup overhead: "
          f"{step_times[0]*1000:.0f}ms")
    if device.type == "xla" and len(step_times) <= 2:
        print("[dry_run] note: on TPU the first 1-2 steps include XLA graph "
              "compilation; run more --dry_run_steps for a reliable steady-state "
              "estimate, and keep batch shapes constant across steps (padding "
              "ragged batches) to avoid recompilation.")

    projected_epoch_s = avg_steady * steps_per_epoch
    projected_total_s = projected_epoch_s * cfg.epochs
    print(f"[dry_run] projected time/epoch: {projected_epoch_s:.1f}s "
          f"({steps_per_epoch} steps)")
    print(f"[dry_run] projected total for {cfg.epochs} epochs: "
          f"{projected_total_s/60:.1f} min ({projected_total_s/3600:.2f} hr)")
    print("[dry_run] note: excludes validation, checkpoint I/O, and first-epoch "
          "VGG weight download -- real wall-clock will be somewhat higher.")


def train(cfg: TrainConfig):
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_dataloaders(cfg)
    n_train = len(train_loader.dataset)   # capture before MpDeviceLoader wrapping
    n_val = len(val_loader.dataset)
    train_sampler_ref = getattr(train_loader, "sampler", None)  # for set_epoch
    if device.type == "xla":
        train_loader = pl_xla.MpDeviceLoader(train_loader, device)
        val_loader = pl_xla.MpDeviceLoader(val_loader, device)

    model = Compositor(cfg).to(device)
    perceptual = VGGPerceptualLoss().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs)

    amp_dtype, autocast_device_type, autocast_enabled, use_scaler = _resolve_amp(cfg, device)
    scaler = GradScaler("cuda", enabled=use_scaler)

    step = 0
    start_epoch = 0
    best_val = float("inf")
    epochs_no_improve = 0

    if cfg.resume:
        # map_location="cpu" first (works identically for cuda/xla/cpu
        # checkpoints), then .to(device) below via model/optimizer state
        # load -- avoids trying to unpickle CUDA tensors directly onto an
        # XLA device, which torch.load doesn't support.
        ckpt = torch.load(cfg.resume, map_location="cpu")
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_epoch = ckpt["epoch"] + 1
        best_val = ckpt.get("val_loss", float("inf"))
        epochs_no_improve = ckpt.get("epochs_no_improve", 0)
        # Fast-forward the scheduler so LR continues from where it left off
        for _ in range(start_epoch):
            scheduler.step()
        if _is_master(device):
            print(f"Resumed from {cfg.resume}: continuing at epoch {start_epoch}, "
                  f"best_val={best_val:.4f}, epochs_no_improve={epochs_no_improve}")

    n_replicas = _xla_world_size() if (device.type == "xla" and _XLA_AVAILABLE) else 1
    if _is_master(device):
        print(f"Training on {device} "
              f"({n_replicas} core{'s' if n_replicas != 1 else ''}), "
              f"{n_train} train / {n_val} val samples "
              f"(views_per_item={cfg.views_per_item})")
        steps_per_epoch_hint = max(math.ceil(n_train / cfg.batch_size), 1)
        if cfg.grad_accum_steps > steps_per_epoch_hint:
            print(f"  NOTE: --grad_accum_steps={cfg.grad_accum_steps} is larger than "
                  f"this dataset's ~{steps_per_epoch_hint} micro-batches/epoch. The "
                  f"optimizer will only step roughly every "
                  f"{cfg.grad_accum_steps / steps_per_epoch_hint:.1f} epochs -- "
                  f"gradient accumulation now correctly spans epoch boundaries (see "
                  f"the global `step` counter below) rather than silently never "
                  f"firing, but you may still get faster/more frequent updates with "
                  f"a smaller --grad_accum_steps on a dataset this size.")

    csv_path = Path(cfg.csv_log)
    csv_write_header = False
    if _is_master(device):
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        csv_write_header = not csv_path.exists()

    # Zeroed ONCE, here, rather than at the top of every epoch. Resetting
    # per-epoch was the source of a serious bug: with a small dataset,
    # --grad_accum_steps can easily exceed the number of micro-batches in
    # a single epoch, and the accumulation trigger below is keyed off the
    # GLOBAL `step` counter (which persists across epochs) specifically so
    # accumulation windows can span epoch boundaries. Zeroing every epoch
    # would wipe out gradients accumulated near an epoch's end before that
    # window ever completed -- silently preventing the optimizer from ever
    # stepping if grad_accum_steps > micro-batches/epoch (exactly what
    # happened with the old per-epoch `i`-based, per-epoch-reset version).
    optimizer.zero_grad(set_to_none=True)
    pending_grad = False

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        running = {}
        if hasattr(train_sampler_ref, "set_epoch"):
            train_sampler_ref.set_epoch(epoch)  # new shuffle each epoch

        for i, batch in enumerate(train_loader):
            # torch_xla registers an "xla" autocast backend, so bf16 works
            # the same way here as CUDA autocast -- see _resolve_amp() for
            # why this matters (skipping it silently runs fp32 on TPU and
            # roughly doubles activation memory -> HBM OOMs).
            with autocast(device_type=autocast_device_type,
                           dtype=amp_dtype, enabled=autocast_enabled):
                losses = compute_losses(cfg, model, perceptual, batch, device)
                loss = losses["total"] / cfg.grad_accum_steps

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            pending_grad = True

            # Keyed off the GLOBAL step counter (persists across epochs),
            # not the per-epoch batch index `i` -- see the comment above
            # the epoch loop for why that distinction matters.
            if (step + 1) % cfg.grad_accum_steps == 0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                elif device.type == "xla":
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    # xm.optimizer_step all-reduces gradients across TPU
                    # cores (no-op on 1 core), steps the optimizer, and
                    # issues the mark_step that actually executes the
                    # accumulated lazy-tensor graph for this iteration.
                    xm.optimizer_step(optimizer)
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending_grad = False
            elif device.type == "xla":
                # Still inside a grad-accum window: no optimizer step yet,
                # but mark_step periodically so XLA doesn't build one giant
                # lazy graph across the whole accumulation window.
                xm.mark_step()

            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.detach())

            if step % cfg.log_every == 0 and _is_master(device):
                avg = {k: v / (i + 1) for k, v in running.items()}
                print(f"epoch {epoch:04d} step {step:06d} " +
                      " ".join(f"{k}={val:.4f}" for k, val in avg.items()))
            step += 1

        n_batches = i + 1
        train_avg = {k: v / n_batches for k, v in running.items()}

        scheduler.step()
        val_loss = validate(cfg, model, val_loader, device)
        if device.type == "xla" and n_replicas > 1:
            # Average the val metric across cores so every replica's log/
            # early-stopping decision agrees, since each core only saw its
            # own shard of val_loader.
            val_loss = xm.mesh_reduce("val_loss", val_loss, lambda xs: sum(xs) / len(xs))
        dt = time.time() - t0

        # Early-stopping bookkeeping. val_loss is identical on every core at
        # this point (see mesh_reduce above), so every core computes the
        # same `improved`/`epochs_no_improve`/stop decision independently --
        # no extra cross-core sync is needed to keep them consistent.
        improved = val_loss < best_val - cfg.early_stop_min_delta
        if improved:
            best_val = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        should_stop = (cfg.early_stop_patience > 0
                        and epochs_no_improve >= cfg.early_stop_patience)

        if _is_master(device):
            print(f"[epoch {epoch:04d}] val_novel_angle_l1={val_loss:.4f} "
                  f"lr={scheduler.get_last_lr()[0]:.2e} time={dt:.1f}s "
                  f"{'(best)' if improved else f'(no improvement {epochs_no_improve}/{cfg.early_stop_patience})'}")

            # Every epoch gets a CSV row, independent of --ckpt_every -- this
            # is the full per-epoch history even for epochs whose checkpoint
            # never gets written to disk. Only the master writes, so 8 TPU
            # cores don't produce 8x duplicate/interleaved rows.
            row = {
                "epoch": epoch,
                "val_novel_angle_l1": val_loss,
                "lr": scheduler.get_last_lr()[0],
                "time_seconds": dt,
                "checkpoint_saved": bool((epoch + 1) % cfg.ckpt_every == 0),
                "is_best": improved,
                "epochs_no_improve": epochs_no_improve,
            }
            row.update({f"train_{k}": v for k, v in train_avg.items()})
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if csv_write_header:
                    writer.writeheader()
                    csv_write_header = False
                writer.writerow(row)

        # xm.save() performs a cross-core rendezvous internally (it must be
        # called by every TPU core even though only the master actually
        # writes the file), so these calls sit OUTSIDE the _is_master block
        # -- gating them there would deadlock the other 7 cores waiting at
        # the rendezvous barrier.
        if (epoch + 1) % cfg.ckpt_every == 0:
            try:
                ckpt_path = save_checkpoint(out_dir, epoch, model, optimizer,
                                             val_loss, device,
                                             epochs_no_improve=epochs_no_improve,
                                             cfg=cfg)
                if _is_master(device):
                    print(f"  saved checkpoint -> {ckpt_path}")
                    keep = getattr(cfg, "keep_last_ckpts", 0)
                    if keep > 0:
                        olds = sorted(out_dir.glob("checkpoint_epoch*.pt"))
                        for old in olds[:-keep]:
                            old.unlink(missing_ok=True)
            except Exception as e:  # e.g. disk full -- don't kill a long run
                print(f"  WARNING: checkpoint save failed ({e!r}); continuing.")

        if improved and getattr(cfg, "save_best", True):
            # checkpoint_best.pt is always kept up to date and is what you
            # want to hand to render_rotation.py / bake -- it's the epoch
            # right before overfitting/"mugging" the training set started
            # showing up in val_novel_angle_l1, which the periodic
            # --ckpt_every checkpoints won't reliably land on.
            try:
                best_path = save_checkpoint(out_dir, epoch, model, optimizer,
                                             val_loss, device,
                                             filename="checkpoint_best.pt",
                                             epochs_no_improve=epochs_no_improve,
                                             cfg=cfg)
                if _is_master(device):
                    print(f"  new best -> {best_path}")
            except Exception as e:
                print(f"  WARNING: best-checkpoint save failed ({e!r}); continuing.")

        if should_stop:
            if _is_master(device):
                print(f"[early stopping] val_novel_angle_l1 hasn't improved by "
                      f">= {cfg.early_stop_min_delta} for {cfg.early_stop_patience} "
                      f"consecutive epochs (best={best_val:.4f} at an earlier "
                      f"epoch). Stopping at epoch {epoch} to avoid overfitting "
                      f"-- use {out_dir / 'checkpoint_best.pt'}.")
            break

    if pending_grad:
        # A final, partial accumulation window (backward() called at least
        # once since the last real optimizer step) that never got flushed
        # because training ended mid-window -- step on it now rather than
        # silently discarding those gradients.
        if use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        elif device.type == "xla":
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            xm.optimizer_step(optimizer)
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    if _is_master(device):
        print(f"Training complete. Best val novel-angle L1: {best_val:.4f}")
    return model


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train the asset-signature encoder/compositor pair.")
    parser.add_argument("--data_root", type=str, default="./renders")
    parser.add_argument("--out_dir", type=str, default="./runs/exp0")
    parser.add_argument("--signature_dim", type=int, default=512)
    parser.add_argument("--low_res", type=int, default=256)
    parser.add_argument("--high_res", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--amp_dtype", type=str, default="bfloat16",
                         choices=["bfloat16", "float16"])
    parser.add_argument("--device", type=str, default=_default_device(),
                         choices=["xla", "cuda", "cpu"],
                         help="Compute backend. Defaults to 'xla' when torch_xla "
                              "is importable (e.g. Kaggle TPU runtime), else "
                              "'cuda' if a GPU is visible, else 'cpu'.")
    parser.add_argument("--num_cores", type=int, default=8,
                         help="Number of TPU cores to train on via xmp.spawn "
                              "(Kaggle's TPU VM v3-8 has 8). Only used when "
                              "--device xla. Set to 1 for single-core XLA "
                              "(e.g. easier debugging/dry runs).")
    parser.add_argument("--views_per_item", type=int, default=4,
                         help="k views of the same asset per batch item, "
                              "used for the identity-consistency loss (k>=2 required).")
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to a checkpoint .pt file to resume training from.")
    parser.add_argument("--dry_run_steps", type=int, default=0,
                         help="If > 0, run this many real training steps, print "
                              "per-step timing and a projected total-run estimate, "
                              "then exit without training or checkpointing.")
    parser.add_argument("--ckpt_every", type=int, default=10,
                         help="Save a checkpoint every N epochs (a checkpoint is "
                              "also always saved whenever val loss improves).")
    parser.add_argument("--csv_log", type=str, required=True,
                         help="Path to a CSV file that gets one row per epoch "
                              "(every epoch, regardless of --ckpt_every) with "
                              "the epoch's averaged train losses, val loss, lr "
                              "and duration. Created with a header if it "
                              "doesn't exist; appended to otherwise (e.g. on "
                              "--resume).")
    # FIX (see module docstring FIX LOG 2, item 4): --w_pixel wasn't
    # exposed as a CLI flag at all before, and --w_edge/--w_local_variance
    # hardcoded their OWN defaults here (2.0/1.5) that duplicated -- and
    # would have silently kept overriding -- the TrainConfig defaults
    # above even after those were rebalanced. All three now default to
    # the same rebalanced TrainConfig values and are explicitly
    # overridable.
    parser.add_argument("--w_pixel", type=float, default=TrainConfig.w_pixel,
                         help="Weight for masked foreground pixel L1 -- this "
                              "is the SAME quantity val_novel_angle_l1 "
                              "measures, so keep this competitive with "
                              "--w_edge/--w_local_variance/--w_alpha rather "
                              "than letting it be the smallest weight in "
                              "the objective.")
    parser.add_argument("--w_edge", type=float, default=TrainConfig.w_edge,
                         help="Weight for the Sobel-gradient anti-swatch loss.")
    parser.add_argument("--w_local_variance", type=float, default=TrainConfig.w_local_variance,
                         help="Weight for the local-patch-variance anti-swatch loss.")
    parser.add_argument("--early_stop_patience", type=int, default=15,
                         help="Stop training if val_novel_angle_l1 hasn't "
                              "improved by --early_stop_min_delta for this "
                              "many consecutive epochs. 0 disables early "
                              "stopping (always run the full --epochs).")
    parser.add_argument("--virtual_epoch_size", type=int, default=None,
                         help="Samples per training epoch; dataset wraps around assets with fresh random views. 800 with batch_size 8 = 100 steps/epoch.")
    parser.add_argument("--save_best", action=argparse.BooleanOptionalAction, default=True,
                         help="Save checkpoint_best.pt whenever val improves (default on). Use --no-save_best to skip it and rely on --ckpt_every only.")
    parser.add_argument("--keep_last_ckpts", type=int, default=0,
                         help="If >0, keep only the newest N periodic checkpoint_epoch*.pt files (saves disk). 0 = keep all.")
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4,
                         help="Minimum decrease in val_novel_angle_l1 that "
                              "counts as an improvement for early stopping.")
    args = parser.parse_args()

    cfg = TrainConfig()
    for k, v in vars(args).items():
        setattr(cfg, k, v)
    return cfg


# ---------------------------------------------------------------------------
# Post-training: bake the one permanent signature per asset (Section 6)
# ---------------------------------------------------------------------------

@torch.no_grad()
def bake_all_signatures(checkpoint_path: str, data_root: str, out_path: str,
                         image_size: int = 256, device: Optional[str] = None,
                         reduction: str = "mean",
                         config_overrides: Optional[dict] = None):
    """
    Loads a trained checkpoint and, for every asset under data_root, encodes
    ALL of its available views and pools them into a single permanent
    signature (Section 6: "same asset always produces same signature",
    "fixed after the second training, never recomputed at runtime").

    This is the step that turns the trained network into the small,
    per-asset artifact that actually ships -- a dict of
    {asset_id: (signature_dim,) tensor}, saved to out_path.

    config_overrides: optional dict of TrainConfig field overrides (e.g.
    {"high_res": 256}), applied on top of whatever config is reconstructed
    from the checkpoint (or defaults, for older checkpoints with no saved
    config). Mainly useful for checkpoints saved before this script
    started embedding config -- pass the same non-default flags (e.g.
    --high_res) you originally trained with so the model is rebuilt with
    the matching architecture.
    """
    device = torch.device(device or _default_device())
    # map_location="cpu" first, then move the model to the target device --
    # torch.load can't unpickle straight onto an XLA device.
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    cfg = _config_from_checkpoint(ckpt)
    if config_overrides:
        cfg = dataclasses.replace(cfg, **config_overrides)
    model = Compositor(cfg)
    model.load_state_dict(ckpt["model_state"])
    model = model.to(device)
    model.eval()

    root = Path(data_root)
    asset_dirs = sorted([p for p in root.iterdir() if p.is_dir()])
    if not asset_dirs:
        raise FileNotFoundError(f"No asset directories found under {data_root}")

    ds_helper = MultiViewAssetDataset.__new__(MultiViewAssetDataset)
    ds_helper.image_size = image_size

    signatures = {}
    for asset_dir in asset_dirs:
        view_paths = sorted(asset_dir.glob("view_*_rgb.png"))
        if not view_paths:
            print(f"  skipping {asset_dir.name}: no views found")
            continue
        imgs = torch.stack(
            [ds_helper._load_rgb(p) for p in view_paths], dim=0
        ).to(device)
        signature = model.encoder.bake_signature(imgs, reduction=reduction)
        signatures[asset_dir.name] = signature.cpu()
        print(f"  baked {asset_dir.name}: {len(view_paths)} views -> "
              f"signature dim {signature.shape[0]}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(signatures, out_path)
    print(f"Saved {len(signatures)} asset signatures -> {out_path}")
    return signatures


def _bake_cli():
    parser = argparse.ArgumentParser(
        description="Bake one permanent signature per asset from a trained checkpoint.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--out_path", type=str, default="./asset_signatures.pt")
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--reduction", type=str, default="mean", choices=["mean", "median"])
    parser.add_argument("--high_res", type=int, default=None,
                         help="Override the checkpoint's high_res. Only needed "
                              "for checkpoints saved before this script started "
                              "embedding its config -- pass the same value you "
                              "trained with (e.g. if you used --high_res 256), "
                              "or load_state_dict will fail with a "
                              "Missing/unexpected key(s) error.")
    parser.add_argument("--low_res", type=int, default=None,
                         help="Same as --high_res but for low_res.")
    args = parser.parse_args()
    overrides = {}
    if args.high_res is not None:
        overrides["high_res"] = args.high_res
    if args.low_res is not None:
        overrides["low_res"] = args.low_res
    bake_all_signatures(args.checkpoint, args.data_root, args.out_path,
                         image_size=args.image_size, reduction=args.reduction,
                         config_overrides=overrides or None)


def _xla_worker(index: int, cfg: TrainConfig):
    """Entry point run on each TPU core by xmp.spawn. `index` (the per-core
    ordinal) is required by xmp.spawn's calling convention but unused here
    -- xm.get_ordinal()/xm.xrt_world_size() (or their torch_xla.runtime
    equivalents, used throughout train()) read
    the same info from the runtime once inside the spawned process."""
    if cfg.dry_run_steps > 0:
        dry_run(cfg)
    else:
        train(cfg)


def _run(config: TrainConfig):
    """Dispatches to single-process training (cuda/cpu, or a single XLA
    core) or to xmp.spawn across TPU cores.

    Newer torch_xla (PJRT-based, what Kaggle's TPU v5e image ships) changed
    xmp.spawn's API: nprocs must be exactly 1 or None ("use every visible
    device") -- passing an explicit count like 8 now raises ValueError,
    even though that used to be the documented way to pick a core count.
    To still honor --num_cores < (all visible chips), we cap visibility
    with the TPU_NUM_DEVICES env var *before* spawning, since that's read
    by each forked child when it initializes its own XLA runtime.
    """
    if config.device == "xla" and _XLA_AVAILABLE and config.num_cores != 1:
        # NOTE: do NOT set TPU_NUM_DEVICES here. On Kaggle's single-host
        # v3-8/v5e-8 VMs, PJRT reads that var as a worker-ADDRESS count for
        # multi-host slices, not a per-chip count -- setting it to 8 makes
        # the runtime wait for 8 separate host addresses instead of 8 chips
        # on this one host, which fails with "Expected 8 worker addresses, got 1".
        # nprocs=None already means "use every visible chip", so a partial
        # --num_cores (e.g. 4 of 8) isn't supported here without a real
        # multi-host launcher; only num_cores in {1, all-visible} works.
        if 0 < config.num_cores < 8:
            print(f"WARNING: --num_cores {config.num_cores} is not directly "
                  "supported on this single-host TPU VM; PJRT will use all "
                  "visible chips instead. Pass --num_cores 1 or omit it "
                  "(defaults to all chips) to avoid this warning.")
        # Kaggle TPU VMs (v3-8, v5e-8) expose 8 chips as separate processes;
        # each runs a full copy of _xla_worker with its own shard of the
        # data (see the DistributedSampler branch in build_dataloaders) and
        # gradients are all-reduced every step via xm.optimizer_step.
        # Warm the VGG weight cache ONCE in the parent (CPU only, no TPU) so the
        # spawned cores don't all race to download/write the same 528MB file.
        try:
            tv_models.vgg16(weights=tv_models.VGG16_Weights.DEFAULT)
        except Exception as e:
            print(f"WARNING: VGG pre-download failed ({e!r}); cores will retry.")
        # start_method="fork" (torch_xla's usual recommendation for single-host
        # TPU multiprocessing). NOTE: "spawn" was tried and made things worse --
        # it re-imports the module in 8 separate OS processes, which race to
        # initialize the same physical TPU and fatal-crash with "Computation
        # Client can only be called once" instead of the cleaner address error
        # below. Both start methods hit the same underlying "Expected 8 worker
        # addresses, got 1" failure, which means it isn't a start_method issue.
        xmp.spawn(_xla_worker, args=(config,), nprocs=None,
                   start_method="fork")
    elif config.device == "xla" and _XLA_AVAILABLE:
        # num_cores == 1: run directly in this process, no forking needed.
        _xla_worker(0, config)
    else:
        if config.dry_run_steps > 0:
            dry_run(config)
        else:
            train(config)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "bake":
        sys.argv.pop(1)
        _bake_cli()
    else:
        config = parse_args()
        _run(config)