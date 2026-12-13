---
title: CUDA kernels and the TensorRT shim
description: The hand-written NVRTC kernels and the small C ABI over TensorRT 10.x.
---

# CUDA kernels and the TensorRT shim

## The CUDA kernels (`src/kernels.cu`)

NVRTC compiles the file at start-up for the GPU's own `compute_<major><minor>`, falling back to `compute_90`, then `compute_80`. No `nvcc` is needed.

It is a line-by-line port of `warp_sources_cam` and `view_impostor_3d.panels`, with `grid_sample` semantics (bilinear, zero padding, `align_corners=False`) reproduced explicitly.

| Kernel | Grid | Role |
|---|---|---|
| `k_prep_views` | `HW x n_views` | `raw` to `depth16`, `nrm16` (world, normalised, masked) |
| `k_fill_u32`, `k_d0_to_half` | 1-D | z-buffer clear; copy warp depth into the depth output slot |
| `k_splat` | `Ws*Ws x K` | Forward splat (z-buffer via `atomicMin` on positive floats, which order like unsigned ints) |
| `k_close`, `k_close_min` | `Wt*Wt x K`, `Wt*Wt` | Hole closing; fused last pass and min over views |
| `k_warp` | `Wt*Wt` | Backward sampling, visibility, all 13 + 5 feature channels |
| `k_compose` | 16x16 tiles over the output | Panels, heat-maps, upscaling |
| `k_scene_base`, `k_sprite`, `k_scene_present` | per screen pixel / per object rectangle | Scene mode: analytic sky, checker floor and light cubes; z-buffered, alpha-weighted compositing of each neural sprite with Lambert lighting from the network normals; float to packed RGB |
| `k_copy_u16` | 1-D | Scene mode: copies an object's fp16 network output (rgb, normal, alpha, depth) into its sprite slot, so later frames can re-composite it without running the network |

The signature model also uses `k_view_vec`, described in its [runtime path](../asset-signature/03-runtime-path.md).

## The TensorRT shim (`csrc/trt_shim.cpp`, `src/trt.rs`)

A tiny C ABI over TensorRT 10.x so the Rust side does not bind the C++ API.

| Function | Purpose |
|---|---|
| `trt_build3` (+ `trt_build2`, `trt_build`) | ONNX to serialized plan. **Strongly typed network**: precision comes from the ONNX types, and TensorRT 11 is always strongly typed. Workspace limit, builder optimisation level, optional **progress callback and cancel** (`IProgressMonitor`), and an optional optimisation profile `min / opt / max` for dynamic resolution |
| `trt_load`, `trt_free` | Deserialize a plan and create an execution context. Fails with a clear message if built with another TensorRT version or GPU |
| `trt_num_io`, `trt_io_desc` | Tensor names, dtype, dims (`-1` = dynamic) |
| `trt_set_addr`, `trt_enqueue` | Bind device pointers by name; `enqueueV3` (capturable in a CUDA graph once it has run) |
| `trt_is_dynamic`, `trt_res_range`, `trt_set_res` | Dynamic resolution: detect, read the profile range, and `setInputShape` for a square resolution (cached and host-side only, so it is safe during graph capture) |
| `trt_version` | Runtime version, used to stamp and invalidate cached engines |

> [!TIP]
> `IMPOSTOR_TRT_VERBOSE=1` prints every builder message, including the real NVRTC error text.

`pipeline.rs::ensure_engine` verifies every tensor's name, **fp16 dtype** and dims against what the runner needs, and binds the shared buffers.

## Next

- [ONNX export](04-onnx-export.md)
