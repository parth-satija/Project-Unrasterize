---
title: "re5detail (M5): the RGB detail refiner"
description: Planned detail-transfer refiner that adds real high-resolution detail on top of Model 1.
---

# `re5detail` (M5): the RGB detail refiner

> [!IMPORTANT]
> **Design only.** Nothing is implemented. Needs 1024 px re-renders of the assets and a detail-band cache.

> *"Add the detail Model 1 cannot see, using real high-resolution sources, without redrawing the object."*

M5 is deliberately **not a high-resolution Model 1**. It never re-renders geometry or colour from scratch; it adds a detail layer on top of what Model 1 already drew.

## Design

- **RGB only.** Alpha, normals and depth stay with Model 1 and [M4](02-re4edge.md). The result is `up(M1 rgb) + detail`.
- **Detail comes from real sources.** The 1024 px source views are stored as a Laplacian pyramid. Stage 1 adds the 256-to-512 band and stage 2 the 512-to-1024 band. An output pixel is found by backward sampling the bands of the 3 bracketing source views through Model 1's depth, i.e. only the backward-sample half of the existing [warp](../core-concepts/03-warp-and-output.md) (no forward splat, no hole closing).
- **The network predicts gates, not pixels:** which source's band to trust (visibility, the angle between normal and view, depth discontinuities), how much detail to apply, and optionally a small sub-pixel offset that corrects depth misalignment. The sampling and blending run in a CUDA kernel, so the network can run at the stage's working resolution while the output is larger.
- **Hard consistency.** The detail is projected to have no low frequencies, `d' = d - up(down(d))`, so downsampling the output reproduces Model 1's rgb exactly. M5 cannot recolour the object, and a finished stage cannot visibly change what Model 1 drew.
- **Zero-initialised heads**, like [Model 1](../models/02-impostor.md): at step 0 the output is the plain detail transfer. M5 can only improve on it.
- **Skip flat regions.** Per-tile band energy is precomputed per source; tiles with no detail get no work.

## Depth precision is the limiting factor

> [!WARNING]
> This is a back-of-envelope estimate, not a measurement.

One pixel at 1024 px spans about 0.0025 R (the full frame covers about 2.6 R at the 2.5 R camera distance). Model 1's held-out depth error is 0.0087 R ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)).

Detail will therefore mostly land in the right place, but not always, and it is most at risk at silhouettes and depth discontinuities, where M4's crisp alpha and depth are needed and where M5 should mask itself out.

## Next

[Data requirements](04-data.md).
