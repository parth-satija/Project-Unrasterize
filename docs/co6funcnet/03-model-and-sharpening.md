---
title: The model and sharpening
description: How Co6Funcnet predicts target curves and how the curves sharpen Model 1's output.
---

# The model and sharpening

## The model

Co6Funcnet takes [Model 1's inputs](../core-concepts/03-warp-and-output.md#network-inputs) plus the source curve sets **warped into the target camera**: the explicit 3D points projected through the target camera, optionally also rasterised into a few low-resolution auxiliary channels for the convolutional trunk. Model 1's heads are unchanged. The curve heads act on the warped curve points:

- a keep-or-drop **gate** and a small **offset** per point, which is the same warp-and-gate pattern as Model 1's blend weights and M5's gates;
- heads zero-initialised, so at step 0 the output is plain non-learned curve transfer and the network can only improve on it;
- losses: a point-to-curve distance (Chamfer-style) per edge type against the exact ground-truth curves, plus Model 1's losses unchanged.

Creases and material boundaries should need little learning. The occluding contours are where learning is expected to help (hypothesis). Curves that appear in none of the K sources cannot be gated in; whether the model should also create curves is open.

> [!NOTE]
> **Joint model or separate pass (open).**
> - A shared trunk (Model 1 plus curve heads, trained jointly as multi-task) would run on every Model 1 pass and could not be deferred, which breaks the [priority rule](../refinement-stages/01-why-and-how.md#the-pipeline-and-its-priority-order).
> - A separate network on the warp inputs can be deferred like M4 and M5 but repeats the encoder cost.
> - The leaning is towards the separate network; the pilot's pipeline test decides.

## Using the curves

The sharpening is non-learned and deferrable:

1. **Alpha** is computed from the distance to the outline curves, with analytic anti-aliasing at the output resolution, instead of bilinear magnification of Model 1's alpha.
2. **Region-constrained upsampling** of rgb, normals and depth: interpolation is blocked across curves, pixels near a curve take their colour from the same side, and interior colour is pushed outward to the curve so that Model 1's soft 256 px silhouette leaves no halo or background fringe. This is expected to be the make-or-break part.
3. **Guide for M5**: detail bands are not applied across a curve.

### Cost

> [!NOTE]
> Estimate, to be benchmarked.

A raster pass costs per pixel, so doubling the resolution quadruples it; Model 1 run natively at 1024 px would cost about 16 times its 256 px cost ([risks](../refinement-stages/05-integration-and-evaluation.md#scene-mode-integration-and-risks)). Sharpening only touches a thin band around the edges, so its cost should grow roughly with the resolution rather than its square.

The network can stay at 128 to 256 px while the curves are evaluated at output size. The curves are flattened to short line segments, binned into screen tiles and evaluated only inside the band, with a per-object segment cap.

### What curves cannot do

- They sharpen only at their own location; they do not restore texture detail inside a region, and a painted detail with no geometric or material boundary has no curve at all.
- A material boundary does not always coincide with a visible colour change.
- At 4x magnification a razor-sharp edge over soft interior colour can look mismatched, so the result needs a perceptual check as well as numbers.

Ideas for the interior colour are collected in the [deferred ideas](06-deferred-colour-ideas.md).
