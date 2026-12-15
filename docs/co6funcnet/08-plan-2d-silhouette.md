---
title: "Plan: a 2D silhouette from the warped mask"
description: Why the silhouette slots of Fu8Curves fall short, and the plan to draw the silhouette from the warped mask in image space.
---

# Plan: a 2D silhouette from the warped mask

Status: **planned; step 1 has a reference script (`ref_silhouette_msq.py`) that has been run only on a synthetic mask, not on your data.**
Nothing else in this page is implemented or measured yet. It records the problem, the decision and the order of work, so that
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
add a small convolutional network that reads the warped mask (and the splatted depth and normal channels already available) and outputs a
**corrected mask logit**. Marching squares then runs on the sigmoid of that logit.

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

## Order of work

1. **Python reference (written, not yet run on real data).** `ref_silhouette_msq.py` warps the source depths exactly like `build_inputs`,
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
