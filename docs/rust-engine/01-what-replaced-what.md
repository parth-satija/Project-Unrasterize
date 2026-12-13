---
title: What replaced what
description: How the Rust + TensorRT + CUDA runtime replaces the Python viewer's per-frame work.
---

# The Rust + TensorRT + CUDA + ONNX inference engine

The runtime replaces the Python viewer's per-frame work with a few hundred microseconds of GPU time and almost no CPU work.

It supports all three models:

- **Model 1 (`impostor`) and Model 2 (`texgeo`)** feed the engine the same warp tensors, so the CUDA warp, the compose kernel, the CUDA graph and the viewers are shared.
- **Model 3 (`signature`)** has no warp and runs only the decode half, without scene mode. See the [signature runtime path](../asset-signature/03-runtime-path.md) and `impostor_trt/SIGNATURE_MODEL.md`.

## What replaced what

| Python viewer (per frame) | `impostor_trt` |
|---|---|
| scipy / numpy view selection and about 15 small host-to-device copies | `Selector` on the CPU (microseconds) and **one 160-byte parameter upload** |
| PyTorch warp (`scatter_reduce` splat, max-pool hole closing, two `grid_sample`, dozens of elementwise ops, each a kernel launch) | **Hand-written CUDA kernels** (`src/kernels.cu`, compiled at start-up with NVRTC) |
| U-Net in PyTorch eager, bf16 autocast | **TensorRT engine**, strongly-typed fp16, builder optimisation level 5 |
| 100+ kernel launches, CPU-bound | The whole frame captured as **one CUDA graph** (1 launch) |
| Panels, heat-map, `.cpu()`, PIL JPEG, HTTP, browser decode | Compose, upscale and heat-map **on the GPU**, double-buffered pinned read-back, native window |
| CPU waits for each frame | CPU presents frame N-1 while the GPU renders frame N |

## Next

- [One frame](02-one-frame.md)
- [CUDA kernels and the TensorRT shim](03-kernels-and-tensorrt-shim.md)
- [ONNX export](04-onnx-export.md)
