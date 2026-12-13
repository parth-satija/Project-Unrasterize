---
title: Introduction
description: What Project Unrasterize is, its research directions and the model IDs.
---

# Project Unrasterize

Train small neural networks that render a 3D object **from any camera direction without a mesh, a texture or a rasterizer**, and run them live on a GPU with a Rust + TensorRT + CUDA engine.

Everything the networks learn from is a set of multi-view renders of an asset (RGB, world normals, z-depth, mask, camera pose). Everything they produce is a **G-buffer** for a new camera: `rgb`, world-space `normal`, `alpha` and `depth`.

## Research directions

> [!IMPORTANT]
> **Primary research direction: Co6Funcnet, the function-set model** ([Co6Funcnet docs](../co6funcnet/01-the-idea.md)). **Design only: nothing in 6c is implemented, trained or measured yet.**
> It extends the warp-based Model 1 with exact, resolution-independent curves (the outline and the major interior components of the object) that are given as inputs for the source views and predicted for novel views, and that are used algorithmically to sharpen edges above the 256 px native resolution. The first step is a small curve-only test model, `fu7functest` ([pilot](../co6funcnet/04-pilot-fu7functest.md)).

> [!NOTE]
> **Secondary research direction: the asset-signature model** (`train_neural_texture_geometry_signature.py`, [asset signature docs](../asset-signature/01-the-idea.md)), formerly the primary direction. It stays in the repository and is documented, but it is no longer the focus.
> The other two architectures are warp-based models that sit on the same data pipeline. They are the baselines and stepping stones that tell us how much the signature model has to learn on its own.

> [!WARNING]
> **Work in progress.** The signature model's **training is still in development** and its inference side is only partly done: a decode-only Rust/TensorRT path now exists ([runtime path](../asset-signature/03-runtime-path.md)), without scene mode.
> Checkpoints exist but validate poorly so far (best `psnr_fg` 14.19 dB for `co3signature_s70k_a60_r1`, against 26.49 dB for Model 1; [12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)).
> Its architecture, losses and PyTorch scripts are documented as they exist today ([architecture](../models/04-signature.md), [asset signature](../asset-signature/01-the-idea.md)). Only its parameter count, benchmark timings and that one stored validation figure are reported ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation), [12.5](../../README.md#125-training-cost)).

> [!IMPORTANT]
> **Engineering direction: refinement stages M4 and M5** ([refinement stages](../refinement-stages/01-why-and-how.md)), planned alongside the research directions above. **Design only: nothing in 6b is implemented, trained or measured yet.**
> Where Model 3 asks *whether a 512-number code can replace the source views*, M4 and M5 ask *how to make the proven warp-based Model 1 look sharp and detailed at screen sizes above its 256 px cap*, as cheaply as the scene renderer allows.

## Demo videos

Past scene representation:

<iframe src="https://www.youtube.com/embed/mvlTu_DMaM8" title="Past scene representation" allowfullscreen></iframe>

A single object rendered by Model 1:

<iframe src="https://www.youtube.com/embed/E0vxXI5CKW4" title="Single object rendered by Model 1" allowfullscreen></iframe>

Direct links: [past scene representation](https://www.youtube.com/watch?v=mvlTu_DMaM8), [Model 1 single object](https://www.youtube.com/watch?v=E0vxXI5CKW4).

## Where to start

| You want to... | Read |
|---|---|
| Understand the idea and the three models | [What is in the box](04-whats-in-the-box.md), [Core concepts](../core-concepts/01-dataset-and-cameras.md), [The three architectures](../models/01-the-three-architectures.md), [asset signature](../asset-signature/01-the-idea.md) |
| See how this differs from NeRF / 3D Gaussian Splatting, with pros and cons of each model | [Positioning](03-positioning.md) |
| See how Model 1 is meant to reach sharp, high-resolution objects in scene mode (planned) | [Refinement stages](../refinement-stages/01-why-and-how.md) |
| See the primary research direction (exact curve sets for sharper edges above 256 px, planned) | [Co6Funcnet](../co6funcnet/01-the-idea.md) |
| Add new assets / understand the data | [Core concepts](../core-concepts/01-dataset-and-cameras.md), [Data pipeline](../data-pipeline/01-generating-and-validating.md) |
| Train a model | [Setup (7)](../../README.md#7-setup), [Training workflows (8)](../../README.md#8-training-workflows-end-to-end), [Loading modes](../data-pipeline/02-loading-modes.md), [Training loop](../training/02-training-loop.md) |
| Run a trained model live (GUI) | [Rust prerequisites (7.4)](../../README.md#74-rust-runtime-prerequisites-windows), [The Rust GUI (9)](../../README.md#9-the-rust-gui) |
| Work on the inference engine (CUDA / TensorRT / ONNX) | [Section 10](../../README.md#10-the-rust--tensorrt--cuda--onnx-inference-engine), then [11](../../README.md#11-verification-benchmarking-and-troubleshooting) |
| Fill in the results | [Section 12](../../README.md#12-results) |

## Model IDs

Every model has an ID of the form `<category><number><word>`: a two-letter category code, the model's global number, and a unique word. Checkpoints are named `<model ID>_s<steps>k_a<assets>_r<revision>`, for example `co1impostor_s50k_a60_r2`.

| ID | Category | Formerly | Architecture string in the exporter | Status |
|---|---|---|---|---|
| `co1impostor` | `co`: core view synthesis | Model 1 | `impostor` | trained, exported |
| `co2texgeo` | `co`: core view synthesis | Model 2 | `texgeo` | trained, exported |
| `co3signature` | `co`: core view synthesis | Model 3 | `signature` | training in development (secondary research direction) |
| `co6funcnet` | `co`: core view synthesis | none | none yet | design only, primary research direction (6c) |
| `fu7functest` | `fu`: function-only model | none | none yet | design only, the viability test of `co6funcnet` (6c.7) |
| `re4edge` | `re`: resolution enhancement | M4 | none yet | design only, no training script |
| `re5detail` | `re`: resolution enhancement | M5 | none yet | design only, no training script |

The IDs are used for checkpoints, tables and headings. Running text and section titles still say "Model 1/2/3" and "M4/M5" as shorthand for the IDs above. The category `fu` marks a function-only model: it works on curves, not pixels, and cannot render an object by itself.

### Legacy checkpoint names

Five older checkpoints in `models/` are kept under their old names so that other tools that load them by filename keep working. For these five only, the old name may still appear on disk (and in tool output, engine cache folders and `.meta.json` files). Treat both names as the same checkpoint.

| Old name on disk | Current name (use this in docs and new work) |
|---|---|
| `s10k_a60_r1` | `co1impostor_s10k_a60_r1` |
| `s19k_a60_r1` | `co1impostor_s19k_a60_r1` |
| `s50k_a60_r1` | `co1impostor_s50k_a60_r1` |
| `s50k_a60_r2` | `co1impostor_s50k_a60_r2` |
| `u_s50k_a60_r1` | `co2texgeo_s50k_a60_r1` |

Every new checkpoint uses the new convention only.
