---
title: Why and how
description: Why the M4/M5 refinement stages exist, the pass priority order and what stays untouched.
---

# Engineering direction: refinement stages (M4 and M5)

> [!IMPORTANT]
> **Design only.** Nothing in this category is implemented, trained or measured. Every cost figure is an estimate from numbers elsewhere in the documentation and is marked as such.
> The names M4 and M5 continue the numbering of the models but these are **not** view-synthesis models: they refine the output of Model 1 and cannot render an object by themselves.

## Why this exists

Model 1 renders a sprite at up to 256 px, the resolution of its source views. When an object needs more screen pixels than that, scene mode magnifies the sprite with plain bilinear filtering ([9.3.1](../../README.md#931-scene-workload-optimisations)), and nearby objects look soft.

The DLSS path (`sr_plan.rs`) was started to cover this case but only upscales what Model 1 drew and is not wired in. M4 and M5 are the project-native answer: **keep Model 1 as the renderer and add cheap, deferrable passes that sharpen it.**

| | Research direction: Model 3 (signature) | Engineering direction: M4 + M5 (refinement) |
|---|---|---|
| Question | can one 512-number code replace the source views? | how does the working warp model reach crisp, detailed objects at screen sizes above 256 px? |
| Builds on | the shared data pipeline, no warp | Model 1 and the scene renderer (sprite cache, pass budget, LOD) |
| Status | training in progress, validates below the baselines ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)) | design only |
| Risk | the idea may not generalise ([caveats](../asset-signature/02-caveats-and-experiments.md)) | cost and temporal stability ([risks](05-integration-and-evaluation.md#scene-mode-integration-and-risks)), not whether the idea works |
| Model 1 changes | none | none (Model 1 stays the first pass, unchanged) |

The two directions are independent. M4 only needs an output G-buffer, so it could also follow Model 3 later; M5 needs source views and therefore only applies to warp-based models (1 and 2).

> [!NOTE]
> [Co6Funcnet](../co6funcnet/01-the-idea.md) tests whether exact curves are a better route than M4 for edges above 256 px. M4 below 256 px is unaffected.

## The pipeline and its priority order

```text
Model 1  (always first)   render the sprite at the LOD resolution, up to the 256 px cap           [exists]
M4       (after all M1)   crisp edges: refine alpha and depth at the sprite's resolution           [planned]
M5       (after M4)       add real RGB detail in stages: 256 -> 512, then 512 -> 1024              [planned]
```

- Priority is strict by class: every Model 1 pass the frame needs is issued before any M4 pass, and every M4 pass before any M5 pass. **Within a class, objects are ordered by distance and screen size**, using the ranking and the pass budget that scene mode already has ([9.3.1](../../README.md#931-scene-workload-optimisations)).
- An object only goes as far down the chain as it needs:
  - fits in 256 px or less: Model 1 (plus M4);
  - needs 400 px: M5 stage 1 (to 512) and stops;
  - needs more than 512 px: stage 2.
- Under load, Model 1 keeps drawing every object and detail arrives late, which is how scene mode already degrades.
- M5 takes **Model 1's output** as its input, not M4's, so the two can be trained independently. M4's result is the fallback for objects that receive no M5 budget.

## What stays untouched

The warp, the network, the export path and the orbit viewer's CUDA graph are unchanged. M4 and M5 are new passes in scene mode only. The sprite slot already stores rgb 3 + normal 3 + alpha 1 + depth 1 (fp16, [9.3.1](../../README.md#931-scene-workload-optimisations)), which is the layout the refiners need.

## Pages

- [`re4edge` (M4): the edge refiner](02-re4edge.md)
- [`re5detail` (M5): the RGB detail refiner](03-re5detail.md)
- [Data](04-data.md)
- [Scene-mode integration, risks and evaluation](05-integration-and-evaluation.md)
