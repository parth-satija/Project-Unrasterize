---
title: Metric reference
description: Definition, direction and unit of the image and outline quality metrics, the timing figures and the scene stress test columns.
---

# Metric reference

Every quality metric is computed per view, then summarised per resolution as mean and standard deviation over all measured views (see [methodology](02-methodology.md#aggregation)). "Composited" means the prediction blended over the background with the predicted alpha; "foreground" means pixels where the ground-truth mask is set. Ground truth is described in [methodology](02-methodology.md#ground-truth).

## Quality metrics

### Colour

| Metric | Better | Definition |
|---|---|---|
| PSNR, composited (dB) | higher | `-10 log10(max(MSE, 1e-10))` between the composited prediction and the ground-truth RGB, over every pixel and channel, data range 1 |
| PSNR, foreground (dB) | higher | The same on the raw predicted RGB (before compositing), restricted to ground-truth foreground pixels. Undefined when a view has no foreground |
| SSIM | higher | Composited against ground truth, 11 by 11 Gaussian window (sigma 1.5), constants 0.01² and 0.03², computed only where the window fits, averaged over the three channels. Undefined below 11 px |
| LPIPS (AlexNet) | lower | Learned perceptual distance on the composited prediction against ground truth, 8-bit input scaled to -1..1, upscaled to 64 px when smaller. Empty when the `lpips` package is missing |
| RGB MAE | lower | Mean absolute difference between the composited prediction and the ground truth over all pixels and channels, on a 0..1 scale |

### Alpha

| Metric | Better | Definition |
|---|---|---|
| Alpha IoU | higher | Intersection over union of the predicted mask (alpha above 0.5) and the ground-truth mask |
| Alpha MAE | lower | Mean absolute difference between predicted alpha and the ground-truth mask over all pixels |

### Depth

| Metric | Better | Definition |
|---|---|---|
| Depth L1 (R) | lower | Mean absolute depth error over foreground pixels with a valid ground-truth depth. Unit `R`, the depth unit of the engine's depth maps |
| Depth RMSE (R) | lower | Root mean square of the same error |

The depth comes from the network when the engine has a depth output, otherwise from the warp.

### Normals

All four use the angle between the predicted normal and the ground-truth normal over foreground pixels.

| Metric | Better | Definition |
|---|---|---|
| Normal error, mean (°) | lower | Mean angle |
| Normal error, median (°) | lower | Median angle |
| Normals within 11.25° (%) | higher | Share of foreground pixels with an angle of at most 11.25° |
| Normals within 30° (%) | higher | Share of foreground pixels with an angle of at most 30° |

### Glow and contrast

These look for the soft light a model tends to smear around an object's edge. They use the luminance (mean of the RGB channels) of the **raw** predicted RGB and of the ground truth. Signed metrics are `prediction - ground truth`, so a positive value means the model is too bright.

| Metric | Best | Definition |
|---|---|---|
| Glow, core | 0 | Mean signed luminance error on foreground pixels that have no background pixel within a 3 pixel radius (square window) |
| Glow, rim | 0 | The same on foreground pixels that do have a background pixel within that window |
| Glow, halo | 0 | Over background pixels with a foreground pixel within 5 pixels: predicted luminance at the background pixel minus ground-truth luminance at the nearest foreground pixel |
| Contrast gain | 1 | Standard deviation of predicted luminance over the foreground divided by that of the ground truth: below 1 is flatter than the truth, above 1 is more contrasty |

## Outline models

For Fu7, Fu8 and Fu9. Distances are in pixels of a 256 px canvas. "Predicted" means the pixels of the model's drawn lines and "original" those of the original outline (see [methodology](02-methodology.md#outline-models)). A view with no original line is left empty; a view where the model draws nothing scores 0 on F1 and recall, and has no precision or distance.

| Metric | Better | Definition |
|---|---|---|
| Line precision, 2 px | higher | Share of predicted pixels within 2 px of an original pixel |
| Line recall, 2 px | higher | Share of original pixels within 2 px of a predicted pixel |
| Line F1, 1 px and 2 px | higher | Harmonic mean of precision and recall at that tolerance |
| Chamfer distance (px) | lower | Average of the two mean nearest-pixel distances (predicted to original, original to predicted) |
| Hausdorff 95% (px) | lower | The larger of the two 95th percentile nearest-pixel distances |

## Performance figures

| Figure | Meaning |
|---|---|
| Throughput (FPS) | Frames completed per second in the pipelined speed test |
| Frame time, wall (ms) | Time between successive frame completions in the pipelined loop |
| Frame time, GPU (ms) | GPU time of a frame from CUDA events |
| Latency, one frame (ms) | Wall time of one frame submitted alone and waited for |
| mean, p50, p95, p99 | Mean, median, 95th and 99th percentile of the per-frame values |
| GPU memory, whole device | `nvidia-smi` used and total memory for the whole GPU |

### Stages

Per-stage GPU time in milliseconds, from a separate 100-frame profiling pass. For image models the stages follow the frame described in [one frame](../rust-engine/02-one-frame.md):

| Stage | What it is |
|---|---|
| clear | Resets the K depth buffers |
| splat | Projects every source pixel into the target grid |
| close | Fills holes from the neighbourhood |
| warp | Backward-samples the K sources into the network's input features |
| network | The TensorRT engine |
| compose | Panel layout and upscale into the output image |

Outline models report `features` and `draw` where image models report `warp` and `compose`.

## Scene stress test columns

| Column | Meaning |
|---|---|
| band | `near` (2 to 10 m), `mid` (10 to 40 m), `far` (40 to 150 m), or `all` (the three together) |
| requested | Objects asked for |
| placed | Objects that fit into the band |
| drawn | Objects visible and rendered |
| moving mean / p95 (ms) | Frame time when every sprite needs a new network pass each frame |
| static mean (ms) | Frame time when nothing moves and sprites are cached |
| limit (ms) | The 16.7 ms budget |

The per-band capacity is the largest `drawn` whose moving p95 is within the limit.
