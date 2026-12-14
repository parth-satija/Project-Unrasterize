---
title: "Pilot: fu7functest"
description: The curve-only viability test, its baseline ladder, metrics and go / no-go gates.
---

# Pilot first: `fu7functest`, a curve-only model

Before training a Co6Funcnet sibling, train **one small model that does only the curve pipeline**: `fu7functest` (Fu7Functest), the function-only model whose job is to test whether Co6Funcnet is viable.

- It takes the K source curve sets and the target camera and returns the target curve set, with no rgb and no normals, so it isolates the curve question from everything Model 1 already does.
- It is not a view-synthesis model and cannot render an object by itself; its curves only become an image through the [sharpening algorithm](03-model-and-sharpening.md#using-the-curves) together with a Model 1 render.
- Checkpoints follow the usual convention, `fu7functest_s<steps>k_a<assets>_r<revision>`.
- The parameter budget is to be decided; it should be small enough to train quickly on the new curator dataset.

## What its result decides

- **If the gates below pass,** Co6Funcnet inherits the curve design (inputs, gates and offsets, losses) and the sharpening algorithm, and the open question of a joint model versus a separate pass is settled by the pipeline test.
- **If they fail,** Co6Funcnet is not built in this form, and the baseline ladder shows which part failed (transfer, contour learning, or sharpening).

## Two variants

| Variant | Inputs | Note |
|---|---|---|
| **A** | only the K sources' per-view curves | |
| **B** | A plus the static per-asset 3D creases and material boundaries | A sparse mesh skeleton, which would change the "no mesh" positioning of this project, so the A versus B result decides whether that cost is worth paying |

## Baseline ladder

Edge error in pixels at 1024 px, on the same held-out split as Model 1, plus more held-out assets.

| # | Baseline | Role |
|---|---|---|
| 1 | Model 1's own sub-pixel contour taken from its soft alpha | the headroom: how far Model 1's contour is from the exact outline |
| 2 | the nearest source's curves, reprojected, no learning | simplest transfer |
| 3 | barycentric transfer of all K sources with a visibility test against the warped target depth, no learning | the non-learned curve baseline |
| 4 | the learned pilot | must beat 3 |

**Metrics, per edge type:** median and 90th-percentile edge error, boundary F-score at 1 px and 2 px, and corner and thin-feature error reported separately, since a median hides exactly the cases the curves are meant to preserve.

## Pipeline test without a sibling

Run the pilot's curves together with the frozen `co1impostor_s50k_a60_r2` through the sharpening algorithm at 512 and 1024 px, and compare with:

- (a) plain bilinear magnification;
- (b) M4's non-learned sharp baseline;

using alpha edge error, IoU, LPIPS, stability when orbiting, and GPU ms with a fixed curve-segment cap. The existing `re4sharpedge.py` LOD configurations (`256:2`, `256:4`) are the natural way to set this up.

## Measured speed

The `fu7_s50k_a60_r3` checkpoint (stored step 18,000) runs at 0.228 ms GPU and 0.322 ms wall per frame at 256 px (3104 FPS). These results do not include edge metrics, so the gates below cannot be judged from them.

## Go / no-go gates

> [!WARNING]
> Thresholds are fixed **before** running.

1. The non-learned transfer (baseline 3) must beat Model 1's own contour on creases and material boundaries.
2. The learned pilot must clearly beat baseline 3 on contours, judged on the 90th percentile and the F-score at 1 px, not only the median.
3. The end-to-end sharpening must beat M4's non-learned baseline.

> [!NOTE]
> If the pipeline test already reaches most of the gain, the right architecture is a deferrable pass like M4 and M5, and a joint Co6Funcnet may not be needed. A sibling is justified only if feeding curve information into Model 1 improves hole filling and blend weights beyond that.
