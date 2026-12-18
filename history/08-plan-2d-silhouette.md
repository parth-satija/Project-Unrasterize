---
title: "Plan: a 2D silhouette from the warped mask"
description: Why the silhouette slots of Fu8Curves fall short, and the plan to draw the silhouette from the warped mask in image space.
---

# Plan: a 2D silhouette from the warped mask

Status: **planned; step 1 is measured on 48 held-out views (best F1@2 = 0.449, see [Step 1 measured](#step-1-measured)). The training targets are decided (exact coverage from `hr.gzc`) and their loader exists (`hr_mask_store.py`, tested on synthetic data only). The training script is specified below but not written.**
Nothing else in this page is implemented. It records the problem, the decision and the order of work, so that
each step can be checked against a number before the next one starts.

## What was observed

Two frames from the viewer, drawn by the first Fu8Curves checkpoint trained with the rewritten curve loss (see
[the pilot page](04-pilot-fu8curves.md#losses)):

* The silhouette (white) is jagged: on a ring-shaped asset the hole outline has a regular saw-tooth whose period matches the control-point
  spacing. This is noise on the control points.
* On a leaf-shaped asset the silhouette stops well short of the thin tips; the crease points (orange) reach out beyond it.
* No interior contour (purple) is drawn in either frame: every interior slot is absent.
* The orange strokes come from the **point head**, not from the curve slots, so the curve-loss changes did not touch them. The doubled
  parallel arcs are the same crease arriving from two or three source views with different offsets, and the dashes are per-point keep or drop
  decisions.

## Why the slot decoder is the wrong tool for the outline

A silhouette slot has to write the whole outline, thin spikes included, as 48 control points regressed from **one 64-number slot vector**.
Nothing in the network lets a control point look at the image near its own position, so precision is limited by what one vector can encode.
Larger `--k_sil`, more samples and a better loss help (the matched, uncapped loss is already in), but they do not change that limit.

A silhouette also differs from a crease. A crease is a fixed 3D curve, so points projected from any source view land on it. A silhouette is
where the surface turns away from the camera, so it sits at different places on the object in each view and the source silhouettes projected
into the target can be far from its true outline. A bounded per-point offset cannot repair that.

## Decision

Draw the silhouette **in 2D from the target view's own warped data**, and give the network no 3D coordinates for it.

The runtime already builds what is needed: the source depth maps are splatted into the target view and the holes are closed
(`Geom.splat` + `close_holes`, as in Co1Impostor). The mask of that warped depth (`depth > 0`) is a 2D picture of the object in the
target view, spikes included. Its boundary is the silhouette.

Creases, material boundaries and interior contours keep their current 3D inputs. They are not visible in a mask, and occlusion of a crease
needs depth and visibility.

## The design

### Step 1: the outline as an iso-contour (no learning)

1. Take the warped mask at the working resolution and blur it slightly (a small Gaussian), so it is a smooth field in [0, 1].
2. Run **marching squares** at level 0.5 on that field in a CUDA kernel: one thread per cell, each cell emits zero, one or two short
   segments with end points interpolated linearly along the cell edges.
3. Draw the segments with the existing `fu8_seg` / `fu7_dot` path.

Why this form:

* **Connected by construction.** Neighbouring cells compute the shared end point from the same two field values, so the segments meet
  exactly. No tracing or ordering is needed, which is what makes it cheap on the GPU (no read-back, no sort).
* **Sub-pixel and smooth.** The position comes from interpolating the blurred field, not from pixel centres, so there is no staircase and
  no control-point noise.
* **Every loop appears**, outer boundaries and holes, with no slot limit and no minimum loop length.
* **Deterministic and cheap.** It is one extra kernel on data that already exists.

### Step 2: a small 2D correction network (only if step 1 falls short)

Step 1 inherits the errors of the warp: holes from disocclusion, depth errors at grazing angles and the splat's quantisation. If they matter,
add a small convolutional network that reads the warped mask (and the splatted depth; the pipeline has no normal channel for the target view) and outputs a
**corrected mask logit**. Marching squares then runs on the sigmoid of that logit. The full specification is in
[the training script section](#training-script-specification).

* Targets: the 1024 px mask from `hr.gzc` (`depth > 0`), resampled to the working resolution. No curve matching is involved.
* Loss: binary cross-entropy plus a boundary term (distance of the 0.5 contour to the target contour). Both are plain image losses with
  gradients everywhere, unlike the curve loss.
* It stays small (a few convolutions at the working resolution) so it does not change the frame time much.

### What stays as it is

* The point head for creases and material lines, and the interior curve slots, are unchanged by this plan. Their problems (dashes, doubled
  strokes, absent interior slots) are separate; see [the open questions](#open-questions).
* The silhouette slots are kept in the code behind `--n_sil` until the new path beats them, and then removed from the export.

## Interfaces

| Part | Change |
|---|---|
| `train_fu8curves.py` | silhouette family becomes optional (`--n_sil 0` must be supported by the model and the loss); step 2 adds the mask head and its loss |
| `tools/export_fu8.py` | the exported engine no longer returns silhouette slots when `n_sil` is 0; step 2 adds the mask output |
| `impostor_trt` kernels | a marching-squares kernel over the warped (or corrected) mask; a line buffer or direct drawing |
| `pipeline/fu7.rs` | uses the new silhouette path when the engine has no silhouette slots |

## Step 1 measured

`ref_silhouette_msq.py`, 48 validation views of the `assets3` held-out assets, working resolution 256 px (1 px = 4 px of the 1024 render),
distances in px of the 1024 render, scored against `curves2.npz` type 0. The warped depth fills 0.239 of the frame on average.

| Setting | P@2 | R@2 | F1@2 | median miss | p90 miss |
|---|---|---|---|---|---|
| raw mask contour (sigma 0, erode 0) | 0.000 | 0.001 | 0.001 | 10.9 px | 14.4 px |
| erode 1 | 0.004 | 0.010 | 0.005 | 6.2 px | 9.5 px |
| erode 2 | 0.258 | 0.564 | 0.354 | 1.75 px | 5.2 px |
| erode 3 | 0.085 | 0.201 | 0.120 | 3.6 px | 7.6 px |
| sigma 1, erode 2, level 0.5 | 0.274 | 0.559 | 0.368 | 1.78 px | 5.7 px |
| **sigma 1, erode 2, level 0.6 (best so far)** | 0.337 | 0.671 | **0.449** | 1.38 px | 5.5 px |
| sigma 1, erode 2, level 0.7 | 0.305 | 0.621 | 0.409 | 1.54 px | 5.9 px |
| sigma 1, erode 2, level 0.8 | 0.165 | 0.358 | 0.226 | 2.6 px | 6.7 px |

What this shows:

* **No coordinate error.** The mean vector from the contour to the targets is about (0, 0) in every row.
* **The warped mask is inflated by about 2.4 working pixels** (roughly 10 px at 1024): the splat footprint and the hole closing grow it. Each
  whole pixel of erosion moves the contour about 4.4 px at 1024, and 2 px of erosion plus a level of 0.6 gets closest.
* **Specks are not the problem:** `--min_area` 8 and 20 changed nothing.
* **The remaining error is not uniform.** About two thirds of the contour points are still more than 2 px from the target and p90 is 5.5 px.
  Part of that is the resolution (a 2 px tolerance at 1024 is half a working pixel) and the targets are smoothed (sigma 4, tolerance 3 px at
  1024); the rest has not been separated.
* The silhouette slots' `val_f1_2_contour` on the same views was **not** measured here, so this is not yet a comparison with them.

## How each step is judged

All against the same held-out assets as before, F1 at 2 px for the silhouette class, with the same targets (`curves2.npz`, type 0):

1. **Step 1 against the slots.** If the marching-squares outline of the warped mask already reaches the slot model's F1, or exceeds it,
   step 2 is not needed for the silhouette.
2. **Thin features.** Recall of the outline on spikes and thin parts, reported separately, because that is where the slots fail first.
3. **Flicker.** `val_temp_sil`, the silhouette discrepancy to the neighbouring view, against the ground truth's own discrepancy.
4. **Cost.** GPU and wall time per frame at 256 px, against the current 0.372 ms and 0.446 ms of the checkpoint documented on the pilot page.

## Risks

* **Holes in the warp** show up as fake outline pieces. Closing holes helps; step 2 exists for the rest.
* **A blurred mask rounds sharp corners.** Keep the blur small, and compare corner error on boxy assets.
* **Grazing silhouettes**: the splatted depth is least reliable there, so the mask edge can sit a pixel or two off.
* **Working resolution.** A silhouette extracted at 256 px is only as fine as 256 px unless the field is interpolated; check against the
  1024 px targets before deciding whether the mask needs a higher-resolution path.
* **Drawing order and priority.** The silhouette is drawn at the highest priority (white); check that overlapping crease strokes do not hide it.

## Training script specification

Only needed if the step 1 outline is not enough (it reaches F1@2 = 0.449 so far). A new script, `train_silmask.py`, that trains the mask
correction network. The script is not written; the target loader is (see **Target** below).

**Reuse.** The data stores, the splat and the validation split come from `train_fu8curves.py` / `train_fu7functest.py` (`CurveStoreN`,
`build_assets`, `Geom`, `Geom.splat`, `close_holes`), and the contour extraction and scoring from `ref_silhouette_msq.py`
(`marching_squares`, `gaussian_blur`, `warped_mask`, `score`), and the ground-truth coverage from `hr_mask_store.py` (`HrMaskStore`). Use the
same held-out assets as the other models.

**Input** (per target view, working resolution 256, built without gradients):

| Channel | Source |
|---|---|
| warped mask | `isfinite(D) & D > 0` of the `amin` over the K = 3 splatted source depths, as in `build_inputs` |
| warped depth | the same `D`, scaled, 0 in holes |
| per-source masks (3) and their count | the three splats before the `amin` |
| baseline field | the step 1 setting (mask eroded by 2 px, Gaussian sigma 1), shown to the network |

**Output.** One logit map. The final logit is `logit(baseline) + net(x)` with the last layer zero-initialised, so training starts from the
step 1 result (F1@2 = 0.449) and can only improve on it. Marching squares runs on `sigmoid(logit)` at level 0.5.

**Network (suggested, not tuned).** A small U-Net with three resolution levels (about 32 / 64 / 96 channels), full-resolution skip
connections so thin features survive, GroupNorm and SiLU as in the other models. Budget: no more than about 0.1 ms extra per frame at
256 px. Export as one ONNX graph, input `[1, C, 256, 256]`, output `[1, 1, 256, 256]` logits, with the contour step staying in the engine.

**Target (decided: exact coverage from `hr.gzc`).** Each training view's ground truth is the 1024 px render mask (`depth > 0`, read from
`hr.gzc`) area-downsampled to the working resolution: the share of each working pixel that the object covers, a soft map in [0, 1]. Its 0.5
contour follows the true outline to a fraction of a working pixel; a binary mask at 256 px could only place it to whole pixels (about 4 px at
1024), which is the same size as the error being corrected. The two alternatives (the target depth `> 0` at 256 px; filling the `curves2.npz`
loops) were not chosen.

`hr_mask_store.py` provides it:

| Item | Detail |
|---|---|
| Class | `HrMaskStore(plans, cfg, device, cache_dir=None, workers=4)`; `store.get(ids)` returns float32 `[B, H, H]` in [0, 1] |
| Indexing | the same as `CurveStore`: with stride 1 (required by `CurveStoreN`) the sample index is the global view index of `plans`, so the ids passed to `gather` index it directly |
| Reading | per kept view `asset.ids[plan.kept[j]]`, through `regate_curves._hr_depth_reader` (zstd planes decoded to `depth / R`, 0 = background), on CPU with a thread pool |
| Down-sampling | `coverage(dep, H)`: mean of the `r x r` block of hi-res pixels (`r = 1024 / H`) belonging to the object, stored as uint8; working pixel `i` covers hi-res pixels `[r*i, r*i + r)`, the same pixel-centre convention as the camera (`cx = res / 2`) |
| Cache | `<curve_cache>/<asset>.hrmask<H>.npz` with a tag of the `hr.gzc` size and mtime, the resolution and the view ids; a stale tag is rebuilt |
| Memory | `views x H x H` bytes: about 64 KiB per view at 256 px, so a few hundred MiB for a few thousand views, resident on the GPU |
| Errors | a missing `hr.gzc` or a missing view id raises; `curves2.npz` needs `hr.gzc` already, so assets that pass the curves gate have it |

Tested on synthetic data only: a disc of radius 300.3 px at 1024 comes back with a 0.5 contour at radius 300.0 px, the cache is reused, and
only the kept views are decoded. The real check against your data is:

```
python hr_mask_store.py --data_root assets3 --data_mode png --calib_dir <calib_cache> --check 8 --save_png plots/hrmask
```

It prints how well `coverage > 0.5` agrees with the target depth `> 0` at 256 px. A clean result is agreement above 99% and IoU above 0.98;
a mirrored, shifted or wrongly indexed picture shows up as a much lower IoU. It also saves three-panel pictures (coverage, low-resolution mask,
difference). Run it before writing the script.

**Loss.** Binary cross-entropy with the soft coverage as the target (it is minimised when the predicted probability equals the coverage, so
the 0.5 contour lands where the coverage crosses 0.5), plus a boundary term: sample the predicted field at the target silhouette
points (`gt_xy`, type 0) by bilinear interpolation and penalise `|f(p) - 0.5| / max(|grad f(p)|, eps)`, a first-order estimate of the distance
from the 0.5 contour to the target, in working pixels, with a Huber cap. Starting weights are guesses: 1.0 and 0.5.

**Validation and selection.** Every N steps, run marching squares on the predicted field of the held-out views and score exactly as
`ref_silhouette_msq.py` does: P / R / F1 at 1 and 2 px, median and p90 of the recall distance, plus the thin-feature recall reported
separately. Always print the step 1 row next to it. Select the checkpoint on F1@2.

**What this does not settle.** Whether the slot model's `val_f1_2_contour` is higher than 0.449 (not measured), the exact network size, and
the runtime contract for the contour kernel.

## Order of work

1. **Python reference (written and run on 48 held-out views, see [Step 1 measured](#step-1-measured)).** `ref_silhouette_msq.py` warps the source depths exactly like `build_inputs`,
   blurs the mask, extracts the 0.5 contour with marching squares and scores it against `curves2.npz` type 0 in the same pixel units as
   `val_f1_2_contour`. It prints precision, recall and F1 at 1 and 2 px for each blur sigma, so the sigma can be chosen from numbers:

   ```
   python ref_silhouette_msq.py --data_root assets3 --cache_dir ./assets3_zstd --data_mode png --calib_dir <calib_cache> \
          --blur_sigma 0 0.7 1.0 1.5 --max_views 200 --save_png plots/msq
   ```

   On a synthetic disc with a hole and a 3 px spike the contour is closed (every end point is shared by exactly two segments), the spike is
   kept and the hole radius is within half a pixel. This answers step 1 without touching the runtime.
2. Make the silhouette family optional in the model, loss and export.
3. Add the marching-squares kernel and the runtime path, and compare frame time.
4. Only if step 1 is not enough: the mask correction head, trained on the image losses above.
5. Re-run the held-out comparison and update [the pilot page](04-pilot-fu8curves.md) with the numbers.

## Open questions

* The interior slots are all absent in the frames above. The log values `val_n_int` and `val_n_sil` decide whether that is a training
  problem (undertrained) or a loss problem.
* The point head's offset limit (`--max_off`, default 0.05, about 25 px at 1024) is larger than needed for static curves, which project
  exactly. Training with `--max_off 0.004` should remove the doubled strokes; it is untested.
* Linking the kept crease points into chains (a pointer to the next point on the same curve, drawn as a smooth spline) would remove the
  dashes. It is a separate piece of work and is not part of this plan.
