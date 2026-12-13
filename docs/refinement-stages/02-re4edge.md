---
title: "re4edge (M4): the edge refiner"
description: Planned refiner for crisp silhouettes and depth discontinuities.
---

# `re4edge` (M4): the edge refiner

> [!IMPORTANT]
> **Design only.** Nothing is implemented. Edges up to 256 px need no new data; edges above 256 px need 1024 px mask and depth renders.

> *"Make silhouettes and depth discontinuities crisp, cheaply, at the resolution Model 1 drew."*

## Inputs and outputs

| | |
|---|---|
| **Input** | Model 1's alpha, depth and normals at the object's LOD resolution |
| **Output** | refined alpha and depth (rgb and normals are left alone) |

## Design

- **Resolution-agnostic.** Fully convolutional, trained on crops from 64 to 256 px so it works at any LOD step. Far objects are the main users, which is why its priority follows distance.
- **Targets.** Alpha and depth ground truth only.
  - For edges **at or below 256 px** the existing 256 px data is enough: Blender's alpha is already anti-aliased at 256 and box-downsampling it covers the lower LODs.
  - For **edges above 256 px** (a sprite magnified beyond the cap) the 1024 px renders are needed, box-downsampled to the working resolution (mask as 8-bit coverage, depth as fp16 without averaging across the `1e10` background, about 3 MiB raw per view). The views must share poses and calibrated `R` with the 256 px sources Model 1 runs on.
  - M4 is local and patch-based, so a few tens of views per asset should be enough (estimate).
- **Start without learning.** A non-learned baseline (a steeper alpha sigmoid plus a depth- and normal-guided filter at composite time) may already be enough and costs almost nothing. The learned M4 has to beat it.
- **Kept separate from Model 1 on purpose.** Fusing M4 into Model 1's ONNX graph is possible without retraining Model 1, but then it runs on every Model 1 pass and cannot be deferred, which breaks the [priority rule](01-why-and-how.md#the-pipeline-and-its-priority-order).

## See also

- [`re5detail` (M5)](03-re5detail.md), the RGB counterpart.
- [Co6Funcnet](../co6funcnet/01-the-idea.md), which tests exact curves as an alternative for edges above 256 px.
