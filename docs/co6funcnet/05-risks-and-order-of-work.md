---
title: Risks and order of work
description: The open risks of the curve approach and the planned order of work.
---

# Risks and order of work

## Risks and open questions

- **Prediction accuracy is bounded by geometry.** The network sees the same K warped sources as Model 1, plus the exact source curves. Model 1's held-out depth error of 0.0087 R is roughly 3 to 4 px at 1024 (one pixel at 1024 px spans about 0.0025 R, see [M5](../refinement-stages/03-re5detail.md#depth-precision-is-the-limiting-factor)), so the visibility test in the target and the contour position are the weak points.
- **A sharp edge in the wrong place is worse than a soft one in the right place.** Colour must follow the curve ([using the curves](03-model-and-sharpening.md#using-the-curves)), or fringes and halos appear.
- **Contours transfer only approximately**, because they move with the view; they are the least certain part and the closest to the silhouette goal.
- **Component labels** depend on artist-made mesh splits and are inconsistent across assets.
- **Mesh versus render mismatches** must be caught by the [alignment gate](02-curve-sets-and-data.md#ground-truth-and-data).
- **Thin features and corners** are where an approximate curve representation fails first; report them separately.
- **Threshold crossing** at 256 px can pop ([scope](01-the-idea.md#scope-only-above-the-native-resolution)).
- **Evidence is thin today:** nothing here is measured, and Model 1's own validation rests on one seed and three held-out assets ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)).

## Order of work

1. Extend the render and curator pipeline: 1024 px passes, per-view curves with types and visibility, static 3D creases and material boundaries with persistent IDs, and the alignment gate. Also export a per-pixel UV pass, a chart-ID pass and an albedo pass: they cost almost nothing at this point and keep the options of the [deferred ideas](06-deferred-colour-ideas.md) open. Try it on a few new assets first.
2. Baselines 1 to 3, in particular the headroom measurement against Model 1's own contour.
3. Train `fu7functest`, variant A and then B ([pilot](04-pilot-fu7functest.md)).
4. The pipeline test with the frozen Model 1 at 512 and 1024 px, against bilinear magnification and M4's baseline, including GPU ms.
5. Decide: train the Co6Funcnet sibling, or ship the curves as a deferrable pass.

The silhouette of Fu8Curves has its own plan: [a 2D silhouette from the warped mask](08-plan-2d-silhouette.md).

> [!NOTE]
> The deferred ideas are not part of this order of work.
