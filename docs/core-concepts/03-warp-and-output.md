---
title: The warp and the output contract
description: The non-learned warp shared by models 1 and 2, the network inputs and the common output dict.
---

# The warp and the output contract

## The non-learned warp

Shared by models 1 and 2. Before any network runs, `warp_sources_cam` (PyTorch, under `no_grad`; re-implemented as CUDA kernels in the runtime) turns the K source views into per-pixel inputs in the **target camera**:

1. **Forward splat**: unproject each source depth map, transform to the target camera, z-buffered scatter (`scatter_reduce amin`) into the target grid.
2. **Close small holes**: `max_pool` on `-depth` (3x3), `hole_iters` passes (default 2; more for tight crops of small objects).
3. **Fuse**: `min` over the K views gives a target depth map `d0` (`valid_t` = not a hole).
4. **Backward sample**: unproject `d0` to world points, project them into every source, bilinearly sample `rgb` (the *padded* colour, see [loading modes](../data-pipeline/02-loading-modes.md#the-padded-colour)), normals and mask; nearest-sample the source depth.
5. **Visibility** `vis = |z_source - depth_source| < vis_tol (0.04 R)`.

> [!NOTE]
> The **signature model does not use the warp** at all, except to compute the non-learned validation baselines.

### Network inputs

The network input is exactly these tensors:

| Tensor | Shape | Channels |
|---|---|---|
| `feats` | `[B, K, 13, H, W]` | see the channel table below |
| `glob` | `[B, 5, H, W]` | 0 `d0 / 3`, 1 `valid_t`, 2-4 world-space unit ray of the target pixel |
| `vv` | `[B, K]` | source valid flags |
| `wrgb`, `wnrm` | `[B, K, 3, H, W]` | un-masked warped colours / normals (used for blending) |
| `vis`, `d0`, `valid_t` | derived | slices of the above |

The 13 channels of `feats`:

| Channel | Name | Meaning |
|---|---|---|
| 0-2 | `rgb` | warped source colour |
| 3-5 | `nrm` | world-space normal |
| 6 | `vis` | visibility |
| 7 | `mask` | warped mask |
| 8 | `dz` | clamped depth difference / `vis_tol` |
| 9 | `bary` | barycentric weight |
| 10 | `ang` | angle between source and target directions / 0.5 |
| 11 | `cos_t` | normal vs. target view direction |
| 12 | `cos_s` | normal vs. source view direction |

`N_VIEW_CH = 13` and `N_GLOB_CH = 5` are constants in `train_neural_impostor.py`.

### Target camera `(res, h)`

Defined by `Cam`, `retarget` and `crop_resize`: a `res x res` grid whose frame spans `+-h` in tangent space.

- `h = tan(fov/2)` is the full frame; smaller `h` is a tight crop.
- Source views are always the full frame at `--resolution`.
- `--multires` trains the target at random `res` from `--res_set` with the per-asset tight crop, so the model can later render small objects cheaply (the runtime's LOD, [section 10.7](../../README.md#107-dynamic-resolution-and-per-object-lod)).

## The output contract

All three models return the same dict:

```text
forward(inputs) -> dict(
    rgb          [B,3,H,W],
    nrm          [B,3,H,W]   (unit, world space),
    alpha_logit  [B,1,H,W],
    depth        [B,1,H,W]   (R units),
    ...extras
)
```

The composited image is:

```text
comp = sigmoid(alpha_logit) * rgb + (1 - sigmoid(alpha_logit)) * bg      # white background
```

Because all three models return this dict, `compute_losses`, `evaluate`, `baselines`, the CUDA-graph step, the checkpoints and the dashboard code are shared.

## Next

How the data reaches the networks: [Data pipeline](../data-pipeline/01-generating-and-validating.md).
