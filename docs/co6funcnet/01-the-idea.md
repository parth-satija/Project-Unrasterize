---
title: The idea
description: Co6Funcnet, the function-set model, and the scope where its curves would be used.
---

# Primary research direction: Co6Funcnet, the function-set model

> [!IMPORTANT]
> **Design only.** Nothing in this category is implemented, trained or measured. Every cost and quality statement is an estimate or a hypothesis, and is marked as such.
> The numeric thresholds of the pass/fail gates on the [pilot page](04-pilot-fu7functest.md) are to be fixed before the pilot is run, so the results cannot be argued after the fact.

## The idea

`co6funcnet` (Co6Funcnet) is a sibling of [Model 1](../models/02-impostor.md). It keeps everything Model 1 does (the same warp, the same source views, the same training data and the same [G-buffer output contract](../core-concepts/03-warp-and-output.md#the-output-contract)) and adds a second kind of input and output: **a set of exact mathematical curves**, one function per curve.

| | |
|---|---|
| **Input** | For each of the K source views, the outline of the object and the outlines of its major interior components, as parametric curves (piecewise cubic Bezier or B-spline segments), each with an edge type, a persistent identity and a visibility flag ([curve sets](02-curve-sets-and-data.md#what-a-curve-set-contains)) |
| **Output** | The same kind of curve set for the **target** view, including novel camera directions the network has never seen, next to Model 1's G-buffer |
| **Use** | The predicted curves are not drawn as an overlay. They are used algorithmically to make Model 1's edges and region boundaries sharp at any output resolution ([using the curves](03-model-and-sharpening.md#using-the-curves)) |

The curves are derived from the **meshes at render time** ([ground truth](02-curve-sets-and-data.md#ground-truth-and-data)), so they are exact, and they do not depend on any output of Model 1. Viability is tested first by a function-only model, [`fu7functest`](04-pilot-fu7functest.md), before any Co6Funcnet sibling is trained.

## How this relates to the other directions

- **Model 3** ([signature](../asset-signature/01-the-idea.md)) asks whether a compact code can replace the source views.
- **Co6Funcnet** keeps the source views and the warp, which is the proven path, and asks whether exact curves in addition give sharper results.
- **M4 and M5** ([refinement stages](../refinement-stages/01-why-and-how.md)) refine Model 1's pixels; Co6Funcnet adds geometric information that a 256 px raster cannot carry.
- The curves do not create texture detail, so [M5](../refinement-stages/03-re5detail.md) remains the tool for that.

## Scope: only above the native resolution

Curves are used only for sprites larger than the RGB model's native maximum resolution (256 px, the resolution of the source views). At or below it, Model 1 is used as today, with M4's non-learned baseline if wanted.

- Far objects never load curves. Only the nearest objects use this path (the DLSS planner caps near objects at 4, see [risks](../refinement-stages/05-integration-and-evaluation.md#scene-mode-integration-and-risks)), so a generous curve-segment budget per object is affordable (estimate).
- If curves beat the current magnification path, [`re4edge`](../refinement-stages/02-re4edge.md) needs only the 256 px and lower data, and the 1024 px mask and depth pack for M4 becomes unnecessary. If curves lose, M4's above-256 px path stays.
- An object growing past 256 px switches paths and can pop. Plan hysteresis or a cross-fade, and a check that both paths agree at 256 px.

## Pages

1. [Curve sets and data](02-curve-sets-and-data.md)
2. [The model and sharpening](03-model-and-sharpening.md)
3. [Pilot: `fu7functest`](04-pilot-fu7functest.md)
4. [Pilot: Fu8Curves](04-pilot-fu8curves.md) and [Fu9 Silmask](04-pilot-fu9-silmask.md)
5. [Risks and order of work](05-risks-and-order-of-work.md)
6. Deferred ideas: [colour without a colour-predicting network](06-deferred-colour-ideas.md) and [a swarm of tiny models](07-deferred-swarm-and-tests.md)
