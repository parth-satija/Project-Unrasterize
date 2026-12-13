---
title: Integration, risks and evaluation
description: Where M4/M5 plug into scene mode, the open risks, baselines and the order of work.
---

# Scene-mode integration, risks and evaluation

> [!NOTE]
> Design only. The code has not been changed.

## Scene-mode integration and risks

**Where it plugs in:** the pass ranking and budget in `scene.rs::build_frame`, the pass cost (`pass_weight`) and the sprite slots in `pipeline/scene_gpu.rs`, and the planning logic in `sr_plan.rs` (replacing its DLSS runner).

| Topic | Detail |
|---|---|
| **Memory** | A 1024 px sprite slot is 16 MiB. Only the few nearest objects need one (the DLSS planner already caps this at 4), so a handful of refined slots is on the order of 100 MiB. |
| **Compute** (estimate, to be benchmarked) | Model 1 takes 2.25 ms at 256 px ([12.6](../../README.md#126-runtime-rust--tensorrt)). A network of similar size run directly at 1024 px would cost roughly 16 times that. Running the network at the stage's working resolution, skipping flat tiles and spreading stages over frames are the mitigations. |
| **Shimmer and popping** | When Model 1 re-renders a sprite (the camera moved beyond the 0.5 degree reuse tolerance), the refined detail is thrown away and recomputed, and a completed stage can pop in. Detail transferred from real sources is much more view-consistent than invented texture, so this is milder than for a generative upscaler, but it needs a looser reuse tolerance for refined sprites or a re-projection of the previous result, and probably a cross-fade. |
| **What M4 and M5 cannot fix** | Model 1's holes, ghosting and depth errors. An artifact that is sharpened is still an artifact, and Model 1's quality is still evidenced by one seed and three held-out assets ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)). |
| **Lighting** | Normals stay at Model 1's resolution, so fine surface detail does not reach the lighting. A normal band could be added later in the same way. |
| **Colour assumptions** | Detail transfer assumes colour is mostly view-independent, which fits the shadow-free renders ([generating assets](../data-pipeline/01-generating-and-validating.md#generating-assets)) but not strong speculars. |
| **Storage** | High-resolution bands add per-asset storage, which cuts against the compact-asset goal of [the signature direction](../asset-signature/01-the-idea.md#the-idea). |

## Evaluation

Baselines every stage has to beat, measured on the held-out assets at the target resolution:

| | Baseline |
|---|---|
| **(a)** | plain bilinear magnification (what scene mode does today) |
| **(b)** | Model 1 plus the non-learned edge filter |
| **(c)** | non-learned detail transfer (average the sampled bands, no network) |
| **(d)** | for the "not just a high-resolution Model 1" claim, a Model 1 run natively at 1024 px from 1024 px sources, compared on quality and cost |

**Metrics:** `psnr_fg` and LPIPS at 1024, alpha IoU and boundary accuracy, stability when orbiting, GPU ms per pass, VRAM.

**Selftest** (in the style of [the existing modes](../training/04-modes.md#selftest)): with the target view's own bands and perfect depth the stages must reproduce the ground truth, and the downsampled output must equal Model 1's rgb.

## Order of work

1. Benchmark Model 1 scene mode as it is (12.6 is WIP), so the new passes are not tuned on unknown numbers.
2. Re-render a few assets at 1024 px and prototype the non-learned detail transfer: this measures how much of the gain misalignment costs before any training.
3. Add the non-learned M4 baseline and the three-class pass scheduler with stub passes.
4. Train and export M5 stage 1, then stage 2; then the learned M4 if the baseline is not enough. Add the new architectures to `tools/archs.py` and `tools/export_onnx.py` (dynamic shapes) and a runner in the Rust engine.
5. Benchmark each addition against baseline (a).
