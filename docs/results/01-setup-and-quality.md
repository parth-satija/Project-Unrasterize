---
title: Setup and quality
description: Experiment settings and held-out quality of the current checkpoints.
---

# Setup and quality

> [!NOTE]
> These results cover the two current checkpoints, `co1impostor_s50k_a60_r2` (Model 1) and `co2texgeo_s50k_a60_r1` (Model 2), plus benchmark timings of all three architectures. The signature model (Model 3) is work in progress: it has checkpoints and a runtime engine, but only one stored quality figure and no diagnostics. **WIP** marks what is not measured yet. Engine-level quality and speed for every model is in the [per-model benchmark](02-training-cost-and-runtime.md#per-model-benchmark); it uses a different protocol from the validation figures on this page.

## Experiment setup

The settings stored in both checkpoints are identical except where noted.

| Item | Value |
|---|---|
| Data | `--data_root assets2`, `--data_mode gpuzstd`, `--cache_dir gpu_cache`, 256 px, default FOV (54.8 deg), white `bg` |
| Assets | 62 folders (`asset1` to `asset61` + `eevee_test`), 2 flagged (`asset44`, `eevee_test`). **60 usable: 57 train, 3 held-out** (`asset17`, `asset21`, `asset28`) |
| Views per asset | About 120 (`asset17`: 118 kept, `R` = 1.005, world-space normals). Others WIP |
| Sampling | K = 3 (`k_max 3`, `p_extra 0.5` unused), `view_dropout 0`, `vis_tol 0.04` |
| Multires | `res_set 64,96,128,192,256`, `p_loose 0.3` |
| Optimisation | 50,000 steps, batch 8, accum 1, AdamW `lr 2e-4`, warm-up 500, `wd 1e-4`, EMA 0.999, clip 1.0, bf16, `--compile` on, no CUDA graph |
| Loss weights | `w_comp 0.5`, `w_fg 1.0`, `w_alpha 1.0`, `w_depth 0.2`, `w_normal 0.2`, `w_grad 0.1`, `w_lpips 0.05`, `edge_w 4.0` |
| Validation | `val_assets 3`, `val_stride 5`, `val_batches 40`, every 1000 steps, EMA weights, K = 3 |
| Seed | 0 |
| Model 1 size | `base_ch 32` |
| Model 2 size | `base_ch 32`, `signature_dim 512`, `cond_dim 128`, `view_freqs 4`. `calib_dir` was null, i.e. `runs/t1_s50k_a60/calib_cache` |
| Output folder | `runs/t1_s50k_a60` (both runs) |
| Training system | RTX 5070 Laptop GPU (8 GiB), WSL2, Python 3.14, PyTorch 2.15.0+cu132, Triton 3.9 |
| Runtime system | Same GPU on Windows, driver 610.74, Python 3.14.3, PyTorch 2.12.0+cu132, `rustc` 1.99.1, CUDA 12.8, TensorRT 10.16.1 |
| Git commit | `09b94e977693207a0009dae8bb32d629551ed362` (recorded at the runtime benchmark; training may predate it) |

## Quality on held-out assets

EMA weights, K = 3, full-frame validation.

### Model 1 at step 50,000

| Metric | Value |
|---|---|
| `val_psnr_fg` (foreground PSNR, the selection metric) | **26.03 dB** |
| `val_psnr` (full composited image) | 33.02 dB |
| `val_iou` (alpha vs mask) | 0.976 |
| `val_depth_l1` | 0.0087 R |
| `val_normal_deg` | 3.87 deg |
| `val_blend_psnr_fg` (non-learned warp-blend baseline) | 21.95 dB |
| Gain over the warp blend | +4.09 dB |

### All checkpoints

| Model | Checkpoint | Steps | Params | Best `val_psnr_fg` | At step 50,000 |
|---|---|---|---|---|---|
| Warp blend (baseline) | n/a | n/a | n/a | n/a | 21.95 dB |
| Nearest source (baseline) | n/a | n/a | n/a | n/a | WIP |
| `co1impostor` | `co1impostor_s50k_a60_r2.pt` | 50,000 | 0.42 M | 26.49 dB | 26.03 dB |
| `co2texgeo` | `co2texgeo_s50k_a60_r1.pt` | 50,000 | 0.92 M | 25.56 dB | WIP |
| `co3signature` (WIP) | `co3signature_s70k_a60_r1.pt` | 70,000 | 49.77 M | 14.19 dB | WIP |

> [!WARNING]
> **Model 3 does not yet beat the baselines.** Its best 14.19 dB (from engine metadata) is about 12 dB below Model 1 and below the 21.95 dB warp blend. The cause (too little training, too little data for 49.77 M parameters, or a design limit) is not diagnosed. The working runtime path does not change these numbers.

> [!IMPORTANT]
> **Compare step-50,000 values.** `best` is the best value seen at any validation. The stored weights appear to be final-step weights, so 26.49 / 25.56 dB overstate their quality. The baseline comes from Model 1's run; Model 2 used the same split and seed, which its own log still has to confirm.

### Final training-loss terms, Model 1

| `loss` | `comp` | `fg` | `alpha` | `depth` | `normal` | `grad` | `lpips` | `lr` |
|---|---|---|---|---|---|---|---|---|
| 0.0917 | 0.00615 | 0.0204 | 0.0569 | 0.0117 | 0.0345 | 0.0109 | 0.0203 | 4.0e-6 |

The final `lr` is the cosine schedule's floor (2% of 2e-4). These are multires losses on tight crops, so do not compare them directly with full-frame validation.

## Generalisation gap

| Model | Train metric | Held-out metric | Gap |
|---|---|---|---|
| Model 1 | WIP | 26.03 dB | WIP |
| Model 2 | WIP | WIP | WIP |
| Model 3 | WIP | WIP | WIP |

## Signature diagnostics (WIP)

Signature checkpoints exist (up to 70,000 steps), but no diagnostics have been run. Planned: `sig_div` and `material` over training, baked decode versus encode-then-decode, signature swap and interpolation, and the held-out gap. See [the asset signature](../asset-signature/01-the-idea.md).
