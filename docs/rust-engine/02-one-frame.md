---
title: One frame
description: The per-frame pipeline from view selection to presented image, the parameter block, memory and the CUDA graph lifecycle.
---

# One frame

```text
CPU:  Selector picks the K bracketing source views + barycentric weights  ──►  FrameParams (float[40])  ──pinned──► device (160 bytes)
GPU (all inside ONE CUDA graph):
   k_fill_u32     clear the K z-buffers to +inf
   k_splat        one thread per SOURCE pixel (grid Ws*Ws x K): unproject, transform, atomicMin of the bit-cast float depth into the target grid
   k_close        (hole_iters - 1) ping-pong passes: an empty pixel takes the min of its 3x3 neighbourhood
   k_close_min    the last pass fused with the min over K  ->  fused target depth d0
   k_warp         one thread per TARGET pixel: backward-sample all K sources, visibility test  ->  feats, glob, wrgb, wnrm, vv (fp16, same layout as PyTorch)
   TensorRT       enqueueV3 on the same stream  ->  rgb, nrm, alpha_logit, [depth]
   k_d0_to_half   only if the engine has no depth output (Model 1): the warp depth feeds the depth view
   k_compose      panel layout (rgb / normals / depth x neural / original / compare / error), heat-maps, smooth or pixelated upscale ->  u32 image
D2H copy into the pinned slot (2 slots, double-buffered)  ──►  the window presents the PREVIOUS frame
```

The warp stage is the same non-learned warp described in [warp and output](../core-concepts/03-warp-and-output.md), ported to CUDA.

## Asset upload

`load_asset` sends the host `u8 [n][11][H][W]` to VRAM in one copy. `k_prep_views` then derives world-space masked normals (fp16, converting camera-space ones with the view rotation) and fp16 depth.

## Cameras

Source views are the full frame at `src_res`, with:

```text
focal_s = (src_res / 2) / tan(fov / 2)
```

The target camera is `(res, ht)`. Pixel `(px, py)` has ray `(xn * ht, yn * ht, -1)` with:

```text
xn = (px + .5) / res * 2 - 1
yn = 1 - (py + .5) / res * 2
```

`ht = h_full` and `res = src_res` is the classic same-camera case.

## Parameter block

`FrameParams` is a `float[40]` (160 bytes).

| Index | Content |
|---|---|
| `[0:3]` | Target position |
| `[3:12]` | Rotation (row-major) |
| `[12:18]` | Source indices |
| `[18:24]` | Barycentric weights |
| `[24:30]` | Valid flags |
| `[30]` | Dataset view shown as "original" |
| `[31]` | Channel mode |
| `[32]` | Source mode |
| `[33]` | `ht` |
| `[34]` | `ht / h_full` |

## Memory

All device buffers are allocated **once**, sized for the largest asset (`max_views`, the maximum over the cache) and the largest target resolution, so an asset or resolution switch never invalidates the graph. The output buffer holds up to `3 * 2 * 1024 * 1024` pixels.

## Graph lifecycle

1. The first frame runs eagerly, because TensorRT initialises lazily on its first enqueue.
2. Then the stream is captured (`THREAD_LOCAL` capture mode).
3. The graph is re-captured when the target resolution, the hole-closing iterations (2 to 16) or the display layout change (a few ms), and after scene mode re-binds a dynamic engine's shapes.

> [!NOTE]
> **Timing.** Each slot records start, end and done events. The GPU time shown in the window title is `elapsed(start, end)`.

> [!NOTE]
> **Scene mode does not use this graph.** Its frames are issued eagerly (one warp and network pass per stale object, then one composite per object), and only when something changed. See [scene workload optimisations](../rust-gui/04-scene-workload-optimisations.md).

## Next

- [CUDA kernels and the TensorRT shim](03-kernels-and-tensorrt-shim.md)
