---
title: "Deferred: swarm of tiny models and tests"
description: One tiny overfitted model per surface section, with size and timing estimates, and the cheap tests to run first.
---

# Deferred ideas: a swarm of tiny models, and cheap tests

> [!CAUTION]
> **Ideas only: not started, not measured, no commitment.** See the [other deferred ideas](06-deferred-colour-ideas.md).

## A swarm of tiny overfitted models

One tiny model per section, overfitted to give that section's RGB; at render time the models of the visible sections are used. The precedent is KiloNeRF, which replaces one large network with thousands of tiny ones; per-texture tiny networks are also known from neural texture compression.

- **Input must be a surface coordinate plus view direction.** If the input is a camera angle and the output a section image, the model must reproduce parallax and foreshortening, which is novel-view synthesis again. With a surface coordinate the swarm is a neural texture: it replaces the atlas and the filling, but not the registration problem of the [UV route](06-deferred-colour-ideas.md#uv-lookup-sections-of-the-unwrapped-texture).
- **Fit to albedo sampled from the atlas at bake time**, not to the 256 px renders.
- **Variant with three low-resolution source views as extra input.** Registered views can add roughly the square root of the number of frames in linear resolution through classical multi-frame super-resolution (from memory), about 1.7x for three views, against a 4x target (256 to 1024 px); the rest comes from the weights.
  - If the weights memorise the section, the views add little beyond alignment and highlights.
  - If the weights are shared, the views carry the information but the tiny model must generalise and can hallucinate.
  - Fit it to 1024 px targets and keep the held-out views out of the fit.
- **Seams and shimmer.** Sections need overlap blending where colour is continuous and a hard cut at curves where it is not, and coordinate inputs must be stable between frames.

## Size, training and inference estimates

One model per 128x128 tile (16,384 px).

> [!NOTE]
> **Assumptions:** an effective 10 TFLOP/s for fused tiny MLPs (about 5 to 10% of tensor-core peak; the exact GPU is not known here, so scale linearly), fp16 compute, int8 weights in storage, one grouped persistent kernel, CUDA graphs, and many sections trained in one batched kernel. Reference sizes: raw RGB8 is 48 KiB per tile; BC7 is 16 KiB.

| Config | Params | Storage fp16 / int8 | FLOP per pixel |
|---|---|---|---|
| S: 32x32x4 feature grid + MLP 7-16-16-3 | 4.5k | 8.9 / 4.4 KiB | about 0.9k |
| M: 64x64x4 feature grid + MLP 7-32-32-3 | 17.8k | 34.8 / 17.4 KiB | about 2.9k |
| L: Fourier-feature MLP, 4 layers of 64 | 15.1k | 29.5 / 14.8 KiB | about 30k |

| Config | Inference floor per tile | Per 1 MP object | 4 near objects |
|---|---|---|---|
| S | 1.5 us | 0.10 ms | 0.4 ms |
| M | 4.7 us | 0.30 ms | 1.2 ms |
| L | 49.5 us | 3.2 ms | 12.7 ms |

| Config | Steps (assumed) | Training compute floor | Fused, overhead-bound (50 to 300 us/step) | Unfused PyTorch (about 1.5 ms/step) |
|---|---|---|---|---|
| S | 3k | 14 ms | 0.15 to 0.9 s | 4.5 s |
| M | 5k | 70 ms | 0.25 to 1.5 s | 7.5 s |
| L | 20k | 3.0 s | 1 to 6 s | 30 s |

- **Per asset with 100 sections:** about 0.9 MiB (S), 3.4 MiB (M), 2.9 MiB (L) in fp16 (BC7 of the same area is 1.6 MiB); training about 1.4 s (S) to 5 min (L) at the compute floor, and about 7.5 min (S) to 50 min (L) unfused.
- **Practical inference** for S and M is likely 2 to 5 times the floor, because weight fetch and launch overhead dominate; L is compute-bound. Per-section weights do not fit a static TensorRT engine well, so a grouped custom kernel that batches pixels by section is needed. Results can sit in the sprite cache and be re-evaluated only when the view changes.
- **Only S beats BC7 on storage** (about 2 to 3.6 times, for smooth content only); M and L are about equal to BC7 at int8, so they would be justified by view dependence or resolution-free sampling, not by size.
- **Capacity.** Memorising a tile's appearance from all 118 views is 118 x 16,384 x 3, about 5.8M values, against 4.5k to 18k parameters (a ratio of 300 to 1,300), which cannot fit. The estimates above assume the surface-coordinate form with mild view dependence.

## Cheap tests before any training

1. **UV oracle.** Ground-truth UV at 256 px, upsampled with the exact curves, sampled from the atlas, against the 1024 px render. This bounds the UV route.
2. **Albedo coverage.** How much of the render the atlas albedo explains; shows whether lighting and view-dependent effects break the premise.
3. **Warp coverage.** Warp the K sources' UV maps and chart IDs with ground-truth depth and measure the holes and errors; then repeat with noise matching Model 1's depth error.
4. **UV versus position lookup**, both with and without that noise, to see which coordinate degrades more gracefully.
5. **Colour-curve rate-distortion.** Ground-truth albedo edges as curves with sampled side colours, reconstructed by diffusion; reconstruction error against curve count per asset.
6. **Hybrid fill.** Reconstruct ground-truth albedo three ways (curves only, curves plus synthesised tiles, M5-style detail transfer); LPIPS and texture statistics against storage per asset, plus orbit videos for flicker.
7. **Swarm.** Fit configs S, M and L to real tiles; LPIPS against bytes and ms per megapixel, with mipmapped BC7 as the baseline.
8. **Views as input.** On the same held-out views: bilinear magnification of the warped sources; classical shift-and-add from three views; an overfitted per-section model without views; the same with the three views. If the last matches the third, the views add nothing.
