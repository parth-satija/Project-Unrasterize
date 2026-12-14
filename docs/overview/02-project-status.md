---
title: Project status
description: What is functional, what is work in progress and what is design only.
---

# Project status

This is an active research project: **no component is considered final**, and work to improve the data pipeline, all three models, the inference engine and the GUI is ongoing. Everything not yet measured is marked **WIP**.

> [!NOTE]
> The results available today are in [section 12](../../README.md#12-results): the two current checkpoints and the benchmark timings of all three architectures. The full list of limitations is in [section 13](../../README.md#13-status-limitations-and-repository-hygiene).

## Legend

| Label | Meaning |
|---|---|
| **Functional** | Implemented and used; still being refined |
| **Work in progress (WIP)** | Partly implemented or not yet measured |
| **Planned, design only** | Written down, but nothing is implemented, trained or measured |

## Pipeline and runtime

| Area | Status (every component is still being improved) |
|---|---|
| Data generation, calibration, `.gzc` cache, the three loading modes | Functional; under continued refinement |
| Scene mode: render-on-demand, sprite cache, pass budget, per-object LOD ([9.3.1](../../README.md#931-scene-workload-optimisations)) | Implemented; not yet benchmarked ([12.6](../../README.md#126-runtime-rust--tensorrt)) |
| Scene mode: DLSS Super Resolution (`sr_plan.rs`, `dlss/`) | **Work in progress**: planning logic and Streamline backend exist, not wired into scene mode, disabled by default ([9.3.1](../../README.md#931-scene-workload-optimisations)) |
| Dedicated benchmark section (multi-seed, three-model comparison, generalisation gap) | **Work in progress** ([12.8](../../README.md#128-dedicated-benchmark-section-work-in-progress)) |
| Figures | **Work in progress** |

## Models

| Model | Status |
|---|---|
| `co1impostor` (Model 1): training, validation, ONNX/TensorRT export, Rust runtime | Functional (checkpoint `co1impostor_s50k_a60_r2`); evaluation and tuning ongoing |
| `co2texgeo` (Model 2): training, export, Rust runtime | Trained and exported (checkpoint `co2texgeo_s50k_a60_r1`); runtime benchmarked ([per-model results](../results/02-training-cost-and-runtime.md#per-model-benchmark)); further evaluation and parity check **work in progress** |
| `co3signature` (Model 3, secondary research direction) | **Work in progress**: architecture and scripts implemented; training, evaluation and diagnostics are in development; decode-only Rust/TensorRT runtime implemented (orbit viewer; no scene mode; timed, parity WIP) |

## Research and engineering directions

| Component | Status |
|---|---|
| **`co6funcnet` (Co6Funcnet, primary research direction)** | **Planned, design only** ([Co6Funcnet docs](../co6funcnet/01-the-idea.md)): nothing implemented. Needs a mesh-derived curve export in the render pass; the first step is the curve-only test model `fu7functest` with pass/fail gates ([pilot](../co6funcnet/04-pilot-fu7functest.md)) |
| **`fu7functest` (Fu7Functest, viability test of Co6Funcnet)** | **Functional** ([pilot](../co6funcnet/04-pilot-fu7functest.md)): Implemented; runtime timed ([per-model results](../results/02-training-cost-and-runtime.md#per-model-benchmark)), edge quality not reported. Curves in, curves out, no rgb; needs the same mesh-derived curve export as Co6Funcnet |
| **`re4edge` (M4): edge refiner (engineering direction)** | **Planned, design only** ([`re4edge`](../refinement-stages/02-re4edge.md)): nothing implemented. Edges up to 256 px need no new data; edges above 256 px need 1024 px mask and depth renders |
| **`re5detail` (M5): RGB detail refiner (engineering direction)** | **Planned, design only** ([`re5detail`](../refinement-stages/03-re5detail.md)): nothing implemented. Needs 1024 px re-renders of the assets and a detail-band cache |

## Where to go next

- [Introduction](01-introduction.md) for the research directions and model IDs.
- [Positioning](03-positioning.md) for what is and is not claimed.
