---
title: Views and calibration
description: The leave-one-out task, view selection and the per-asset calibration and validation step.
---

# Views and calibration

## Views and the leave-one-out task

For every training sample the dataset picks a **target view** `t` (a real render, which is the ground truth) and removes it from the pool. From the remaining views it selects the **K source views that bracket the target direction**:

1. `ConvexHull` of the unit camera directions = a **spherical Delaunay triangulation** (`select_views`).
2. Solve `q = w @ A` for each triangle (rows of `A` = vertex directions), take the triangle that maximises `min(w)` (the one that contains `q`), clip and normalise the barycentric weights.
3. `K = 3`: the triangle's vertices. `K = 6` (`--k_max 6`): plus the three vertices opposite across each edge, with barycentric weight 0 (and `valid = False` if no distinct vertex exists). `--p_extra` is the probability that a batch uses all 6.

So the task is *"render the held-out direction `t` from the nearby views"*. At validation the same task is applied to **held-out assets** the network never trained on.

> [!TIP]
> The Rust viewer reproduces both modes: free orbit, and "hold-out", which removes the snapped view from the pool.

## Calibration and validation

`Asset.calibrate` runs once per asset and is cached in `<out_dir>/calib_cache/<asset>.json` (`R`, `normal_space`, `half_ext`, `report`):

1. **Look-at point**: least-squares intersection of all camera rays; the residual flags assets whose cameras do not converge (`--pose_resid_max 0.05`).
2. **Scale `R`**: start from the median foreground depth over the distance to the look-at point, then grid-search `R` (49 log-spaced values, then a +-8% refinement with 17 values) minimising the **cross-view reprojection depth error** (mean over view pairs of the 40th percentile error). Flag if above `--reproj_err_max 0.05`.
3. **Normal space**: compare the median angle between matched surface points' normals under the "world space" and "camera space" hypotheses. The better one wins; both above 25 deg flags the asset.
4. **Sanity**: foreground fraction in (0.005, 0.8), depth/mask disagreement below 2% of pixels, at least `--min_views 20` views.
5. **Tight crop** `half_ext`: the largest foreground distance from the image centre over all kept views (+0.5 px, 3% margin), in tangent units. Used by `--multires`.

```powershell
python train_neural_impostor.py --mode validate --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
```

This runs the calibration for every asset and writes `validation_report.json`.

> [!WARNING]
> **Flagged assets are skipped in training** unless `--no_filter` is given. In the current engine metadata `asset44` and `eevee_test` are flagged.

## Next

[The warp and the output contract](03-warp-and-output.md) describes what the networks actually receive and return. For the data side, see [Validation and calibration in the pipeline](../data-pipeline/01-generating-and-validating.md#validation-and-calibration).
