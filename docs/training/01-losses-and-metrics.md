---
title: Losses and metrics
description: The shared loss terms, validation metrics and the non-learned baselines.
---

# Losses and metrics

Shared by all three models in `compute_losses`.

## Loss terms

```text
comp   = alpha * rgb + (1 - alpha) * bg
```

| Term | Definition | Weight |
|---|---|---|
| `L_comp` | `mean abs(comp - gt)` | `w_comp` 0.5 |
| `L_fg` | masked mean `abs(rgb - gt)` over the foreground | `w_fg` 1.0 |
| `L_alpha` | `BCE(alpha_logit, mask; weight 1 + edge_w * edge) + Dice`; edge = 5x5 band around the silhouette, `edge_w` 4.0 | `w_alpha` 1.0 |
| `L_depth` | masked L1 on depth (R units) | `w_depth` 0.2 |
| `L_normal` | masked `(1 - cos) + 0.5 * masked L1` | `w_normal` 0.2 |
| `L_grad` | L1 of the image gradients of `comp` vs `gt` | `w_grad` 0.1 |
| `L_lpips` | `LPIPS(alex)(comp, gt)`; optional, silently disabled if `lpips` is missing | `w_lpips` 0.05 |
| `L_material` | **Model 3 only**: variance of the K per-view signatures across the valid views, mean over batch and dims | `w_material` 1.0 |

## Validation metrics

Validation runs on the **EMA weights** every `--val_every` steps over `--val_batches` batches.

| Metric | Meaning |
|---|---|
| `psnr` | full composited image |
| `psnr_fg` | foreground only; the **selection metric** for `ckpt_best` |
| `iou` | alpha > 0.5 vs mask |
| `depth_l1` | depth error in R units |
| `normal_deg` | mean angular error of normals |

## Non-learned baselines

Two baselines are computed from the [warp](../core-concepts/03-warp-and-output.md) and reported next to every validation:

| Baseline | What it is |
|---|---|
| `base_nearest_*` | the nearest source image, un-warped |
| `base_blend_*` | barycentric visibility-weighted warp blend, plus its coverage `base_blend_iou` |

> [!IMPORTANT]
> A learned model that does not beat these baselines is not learning anything useful.

## Samples

A montage (`samples/stepNNNNNN.png`) is written at each validation, showing:

1. ground truth
2. prediction
3. nearest source
4. blend
5. predicted normals
6. ground-truth normals

`--multires` runs also report a tight-crop validation at the resolution closest to 128 px.

## Next

[The training loop](02-training-loop.md).
