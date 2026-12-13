---
title: Training cost and runtime
description: Training speed for all three architectures and Rust + TensorRT runtime measurements.
---

# Training cost and runtime

## Real training run

`co1impostor_s50k_a60_r2` (Model 1): **161.0 img/s**, 2.80 GB peak VRAM, **2,551.6 s (about 42.5 min)** for 50,000 steps. Random target resolutions make it faster than the fixed-256 bench below. Model 2's real-run speed is WIP.

## Training benchmark

`--mode bench` with batch 8, K = 3, 256 px, bf16, `--compile`, WSL2, RTX 5070 Laptop GPU. It uses synthetic data, so `--data_mode` has no effect and runs A and B show run-to-run noise.

| Model | Run | Train step | Samples/s | Peak VRAM | Phases (ms) |
|---|---|---|---|---|---|
| 1 Impostor | A | 54 ms | 147.7 | 2.16 GiB | warp 5.4, forward 15.6, loss 2.5, backward 33.5, optim 0.3 |
| 1 Impostor | B | 54 ms | 147.0 | 2.16 GiB | warp 6.1, forward 15.4, loss 1.7, backward 33.6, optim 0.3 |
| 2 Texture + Geometry | A | 74 ms | 108.2 | 2.41 GiB | warp 5.4, forward 26.1, loss 1.8, backward 43.4, optim 0.5 |
| 2 Texture + Geometry | B | 73 ms | 109.8 | 2.41 GiB | warp 6.2, forward 25.8, loss 2.6, backward 44.2, optim 0.4 |
| 3 Signature (WIP) | A | 63 ms | 126.2 | 1.73 GiB | inputs 0.5, forward 22.1, loss 2.4, backward 39.3, optim 4.6 |
| 3 Signature (WIP) | B | 64 ms | 124.1 | 1.73 GiB | inputs 0.5, forward 22.2, loss 2.4, backward 41.5, optim 4.7 |

| Model | Parameters |
|---|---|
| 1 Impostor | 0.42 M |
| 2 Texture + Geometry | 0.92 M (encoder 0.35, view + cond 0.15, texture 0.21, geometry 0.21) |
| 3 Signature | 49.77 M (encoder 9.23, texture 19.97, geometry 20.12, upscaler 0.45) |

> [!NOTE]
> Model 3 has about 50 times the parameters of Model 2 but a cheaper step and the lowest VRAM, because it has no warp and decodes at 64 px. Its optimiser step is about 10x longer.

## PyTorch eager inference

Batch 1, bf16. These are **not** the deployed numbers.

| Model | Run A | Run B |
|---|---|---|
| 1 Impostor | warp 2.9 + net 6.5 = 9.4 ms | warp 3.7 + net 4.5 = 8.2 ms |
| 2 Texture + Geometry | warp 2.6 + net 7.0 = 9.6 ms | warp 2.8 + net 8.1 = 10.8 ms |
| 3 Signature (WIP) | encode 3 views 2.5 ms (once per asset), decode 10.3 ms | encode 3.1 ms, decode 11.2 ms |

The benches use a 20 ms frame budget. Timings vary by about 1 ms between runs, so treat smaller differences as noise.

## Runtime (Rust + TensorRT)

Measured with `impostor_trt bench`. Build times come from engine metadata (TensorRT 10.16.1, optimisation level 5). All engines are fp16.

| Engine | Resolution | Wall fps | GPU ms | Build time | `check` PSNR |
|---|---|---|---|---|---|
| Model 1, dynamic | 32 to 256 (256 shown) | 404 (rgb) | 2.25 | 17 s | WIP |
| Model 2, static | 256 | WIP | WIP | 33 s | WIP |
| Scene (N objects) | LOD | WIP | WIP | WIP | WIP |
| Model 3, static, decode only | 256 | WIP | WIP | 29 s | WIP |

### Model 1 by layout

Engine `ema_k3_fp16_rdyn.engine` (EMA, K = 3, FOV 54.8 deg, depth from the warp), held-out `asset17` (118 views, loaded in 446 ms), CUDA graph on, 256 px source and target. Exported with target sizes 256 and 32 to 248 in steps of 8.

| Layout | Window | Wall ms | Wall fps | GPU ms |
|---|---|---|---|---|
| rgb | 768 x 768 | 2.477 | 404 | 2.249 |
| rgb + normals | 1536 x 768 | 2.685 | 372 | 2.290 |
| rgb + normals + depth | 2304 x 768 | 2.938 | 340 | 2.378 |
| rgb + normals, error view | 2304 x 1536 | 3.602 | 278 | 2.546 |

### Per-stage GPU time

Eager launches, rgb, 200-frame mean. Graph replay removes launch gaps, so the times above are lower.

| Stage | ms | Share |
|---|---|---|
| clear | 0.009 | 0.4% |
| splat | 0.016 | 0.7% |
| close | 0.019 | 0.8% |
| warp | 0.040 | 1.6% |
| network (TensorRT) | 2.301 | 94.7% |
| compose | 0.046 | 1.9% |
| **total** | **2.431** | |

> [!TIP]
> The network is 95% of the frame; the whole CUDA warp costs 0.084 ms.

Against PyTorch eager (8.2 to 9.4 ms), the full frame is about 3.3 to 3.8 times faster, the warp roughly 35 to 45 times and the network about 2 to 3 times. Treat these ratios as indicative: the software stacks differ and PyTorch had no compose stage.
