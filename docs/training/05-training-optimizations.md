---
title: Training optimizations
description: Speed, memory, thermal and stability optimizations used to train the impostor and the other models.
---

# Training optimizations

This page covers how training is made to fit and run well on an 8 GB laptop GPU. For the loop itself see [The training loop](02-training-loop.md); for the loss terms see [Losses and metrics](01-losses-and-metrics.md).

## Which model uses what

| Optimization | Impostor | Texture + Geometry | Signature | Fu7 curves | Fu8 curves |
|---|---|---|---|---|---|
| bf16 autocast, fused AdamW, fused EMA | yes | yes | yes | yes | yes |
| Blocking-event finite check | yes | yes | yes | yes | yes |
| `--compile` | yes | yes | yes | yes | yes |
| `--cuda_graph` | yes | yes | yes, not with `--auto_decoder` | yes (own class) | no |
| `gpuzstd` data | yes | yes | yes | depth planes only | depth planes only |
| `--multires` | yes | yes | no | no | no |
| `--fast` student | yes | no | no | no | no |

The first three models share their data pipeline and helpers by importing them from `train_neural_impostor.py`. The curve models (`train_fu7functest.py`, `train_fu8curves.py`) reuse the calibration cache, optimizer, EMA and finite check.

## Data pipeline

The goal is to keep PNG decoding and host-to-GPU copies out of the training step.

### `--data_mode gpu` (default for the image models)

- Background processes decode whole assets into a RAM cache (LRU, `--ram_budget_gb 8`).
- Images are stored in VRAM as `uint8` and depth as `fp16`. Batches are gathered by index on the GPU.
- If the set exceeds `--gpu_budget_gb` (3.0), training uses two VRAM slots of half the budget. One is trained on while the next is uploaded on a separate CUDA stream.

### `--data_mode gpuzstd`

- `convert_gpu_cache.py` builds one `.gzc` file per asset, with an independent zstd frame for each view and channel plane.
- The whole compressed set stays in VRAM. Each step, nvCOMP decodes only the planes it needs: 8 of the 11 stored planes per view.
- Batches are sampled uniformly from all assets, not only from the chunk currently loaded.
- At start-up a self-test compares the nvCOMP output with the CPU zstd decoder, bit for bit.
- The curve models upload only the two depth planes. Their curve points are a few KB per view and are held in VRAM uncompressed.

### Caching and preprocessing

- Per-asset calibration and the view-selection table are computed once. Models can share the calibration with `--calib_dir`.
- Curve resampling is cached as `<asset>.fu7pts.npz` and rebuilt when the source curves or point counts change.
- Foreground colour is padded into the background of source images, so sampling at silhouettes does not pick up white. This is a quality measure, not a speed one.

## GPU execution

| Technique | What it does |
|---|---|
| bf16 autocast | Runs the network in bf16. The impostor's blend softmax and outputs are fp32. Disable with `--no_amp` |
| TF32 and cuDNN autotune | `allow_tf32` for matmul and cuDNN, and `cudnn.benchmark = True` |
| Fused AdamW | `fused=True` on CUDA |
| Fused EMA | One `torch._foreach_lerp_` call. BatchNorm buffers are copied with `_foreach_copy_` |
| On-GPU loss logging | Running losses stay on the GPU and sync once per `--log_every` window |
| `--compile` | `torch.compile` on the network (needs Triton) |

### CUDA graphs (`--cuda_graph`)

The step is captured once and replayed as two graphs:

1. Forward, losses, backward, gradient clip and finite flag (plus the warp for the impostor and Texture + Geometry).
2. AdamW and EMA, replayed only if the gradient norm is finite.

Before capture, three warm-up steps run on a side stream. Weights and optimizer state are then restored, so the warm-up does not affect training. If capture fails, training continues in the eager loop.

For the image models it needs `--accum 1`, `--k_max 3`, `--view_dropout 0`, no `--compile`, no `--multires`, and `gpu` or `gpuzstd` data.

## CPU load and thermals

- **Blocking CUDA event.** Reading the finite flag with `bool(tensor)` makes a CPU core spin. A blocking event lets the thread sleep.
- **Low-priority decode workers.** Single-threaded processes at below-normal priority.
- **`--cpu_threads 2`** limits torch CPU threads in the trainer.
- **`--step_sleep_ms`** adds an optional pause after each step, capped at `--max_sleep_frac` (30%) of the median step time.

## Training stability and quality

- Linear warm-up, then cosine decay to 2% of the base learning rate.
- Gradient clipping at 1.0. A non-finite gradient norm skips the optimizer step.
- EMA weights (0.999) are used for validation and export.
- Silhouette-weighted alpha BCE plus Dice.
- `--multires` (impostor, Texture + Geometry): random target resolutions with tight crops.
- `--fg_perceptual` (impostor, optional): foreground-only perceptual, multi-scale gradient, rim and halo losses.
- Signature model: a material-consistency loss across the source views, with `sig_div` logged to detect collapse.
- Fu8: neighbouring views are trained in pairs for temporal consistency.

## Fast impostor student (`--fast`)

An impostor-only architecture aimed at faster **inference**:

- BatchNorm in place of GroupNorm, so it can fold into the convolution at export.
- A pixel-unshuffle stride-2 stem.
- U-Net and heads at half resolution. Blending and compositing stay at full resolution.

A `--fast` checkpoint can only resume with `--fast`. `train_fast.sh` runs a self-test, then a 50,000-step run with `gpuzstd`, `--compile` and `--multires`.

The script trains against ground truth. It does not implement the distillation or quantization steps proposed in the optimisation plan.

### Benchmark: with and without `--fast`

Source: `impostor_trt/bench_results`. Baseline is `s50k_a60_r2`; fast is `co1impostor_s50k_a60_r3`. Both are step 50,000, EMA weights, fp16, K = 3. Quality is the mean over 24 views (8 each of `asset17`, `asset21`, `asset28`).

**Speed**

| Resolution | GPU ms, baseline | GPU ms, fast | Speed-up | FPS, baseline | FPS, fast |
|---|---|---|---|---|---|
| 64 | 0.496 | 0.185 | 2.7x | 1804 | 3735 |
| 96 | 0.630 | 0.163 | 3.9x | 1448 | 4568 |
| 128 | 0.848 | 0.170 | 5.0x | 1100 | 4234 |
| 192 | 1.459 | 0.280 | 5.2x | 643 | 2856 |
| 256 | 2.328 | 0.447 | 5.2x | 416 | 1899 |

**Foreground PSNR (dB, higher is better)**

| Resolution | Baseline | Fast | Change |
|---|---|---|---|
| 64 | 26.43 | 24.25 | -2.18 |
| 96 | 27.28 | 25.62 | -1.66 |
| 128 | 27.89 | 26.88 | -1.01 |
| 192 | 28.00 | 27.44 | -0.56 |
| 256 | 27.28 | 25.03 | -2.25 |

**Other metrics at 256 px**

| Metric | Baseline | Fast |
|---|---|---|
| PSNR, composited (dB) | 33.46 | 31.07 |
| SSIM | 0.9795 | 0.9679 |
| LPIPS (lower is better) | 0.0221 | 0.0334 |
| Alpha IoU | 0.9532 | 0.9277 |
| Normal error, mean (deg) | 7.02 | 7.08 |
| Contrast gain (1 is best) | 1.034 | 0.823 |
| Frame time, wall (ms) | 2.406 | 0.527 |

The fast model is under 1 ms per frame at every tested resolution, at a cost in quality. The loss is smallest at 192 px.

> [!NOTE]
> Depth L1 and RMSE are identical for the two models because the Model 1 engine takes depth from the warp. These figures do not compare the networks' depth output.

Results for every model are in the [per-model benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark).

## Measured training cost

These figures are copied from the project README (RTX 5070 Laptop GPU).

**Real impostor run** (`co1impostor_s50k_a60_r2`, `gpuzstd`, `--compile`, `--multires`, no CUDA graph): 161 img/s, 2.80 GB peak VRAM, about 42.5 minutes for 50,000 steps.

**Bench** (synthetic data, fixed 256 px, batch 8, `--compile`):

| Model | Train step | Peak VRAM |
|---|---|---|
| Impostor | 54 ms | 2.16 GiB |
| Texture + Geometry | 73 to 74 ms | 2.41 GiB |
| Signature (work in progress) | 63 to 64 ms | 1.73 GiB |

These are totals with the optimizations in place. They do not show how much each technique contributes.

## Recommended combinations

| Goal | Flags |
|---|---|
| Multires training | `--data_mode gpuzstd --cache_dir gpu_cache --compile --multires` |
| Low CPU load, fixed resolution | `--data_mode gpuzstd --cache_dir <dir> --cuda_graph --step_sleep_ms 25` |

`--cuda_graph` cannot be combined with `--compile` or `--multires`.
