---
title: The three architectures
description: How the three models relate, how to read them and a side-by-side comparison.
---

# The three model architectures

The repository is organised as an **ablation ladder**:

1. **Non-learned warp blend**: reported as a baseline in every validation.
2. **Model 1** (`co1impostor`): learned blending.
3. **Model 2** (`co2texgeo`): adds an asset code and separate texture / geometry decoders.
4. **Model 3** (`co3signature`): removes the warp; the asset code is all there is.

## How to read them

| | `co1impostor` (Model 1) | `co2texgeo` (Model 2) | `co3signature` (Model 3) |
|---|---|---|---|
| Script | `train_neural_impostor.py` | `train_neural_texture_geometry.py` | `train_neural_texture_geometry_signature.py` |
| Class | `ImpostorNet` | `TextureGeometryNet` | `Compositor` |
| Input | warp tensors ([warp](../core-concepts/03-warp-and-output.md#network-inputs)) | the same warp tensors | **only** the K source images (+ mask) and a 16-d target viewpoint |
| Geometry knowledge | explicit (depth reprojection) | explicit | **learned** (through the signature) |
| Information path from sources to output | per-pixel warped colours, normals, depth | warped features + skip connections + a conditioning signature | **only** the 512-d signature |
| Output depth | warp depth + small residual | warp depth + small residual | decoded |
| Parameters (default flags; printed by `--mode bench`) | 0.42 M | 0.92 M | 49.77 M |
| Multires / tight crop | yes | yes | no (fixed output resolution) |
| Exportable to the Rust/TensorRT runtime | yes (`impostor`) | yes (`texgeo`) | yes (`signature`, decode half only; no scene mode) |
| Role | strong geometry-guided baseline | warp baseline plus a signature-conditioned decoder split | **the research direction (work in progress)** |

### Parameter breakdown

The counts are the ones the scripts print (`--mode bench`). They match the hand-derived figures on the per-model pages.

| Model | Total | Breakdown |
|---|---|---|
| Model 1 | 0.42 M | single network |
| Model 2 | 0.92 M | encoder 0.35 M, view + conditioning 0.15 M, texture 0.21 M, geometry 0.21 M |
| Model 3 | 49.77 M | encoder 9.23 M, texture 19.97 M, geometry 20.12 M, upscaler 0.45 M |

### Shared ingredients

All three share:

- `Block = Conv3x3 -> GroupNorm -> SiLU` (models 1 and 2, `_gn(c) = max(1, min(8, c // 4))` groups) or InstanceNorm blocks (model 3);
- AdamW, bf16 autocast, EMA weights;
- the same [loss](../training/01-losses-and-metrics.md).

## Side by side

| Aspect | Impostor | Texture + Geometry | Signature |
|---|---|---|---|
| Encoder | shared per-view conv encoder, mean/max pooled over views, U-Net trunk | same trunk plus pooled signature | ResNet-style down-stack, **per-view** signatures pooled by masked mean |
| Decoder | one U-Net decoder, bilinear upsampling | two U-Net decoders, nearest upsampling, FiLM at every stage | two **seed-and-upsample** decoders (8x8 -> low_res), FiLM at every stage |
| Normalisation | GroupNorm | GroupNorm (+ LayerNorm on the signature) | InstanceNorm |
| Conditioning | none beyond warp features (`ang`, `cos_t`, ray channels) | signature + Fourier view embedding | 16-d viewpoint vector |
| Alpha | `h_alpha + 3 * (mask_cue - 0.5)` | same (texture decoder) | decoded at low-res, bilinearly upsampled |
| Normals | blend of warped normals + residual | same (geometry decoder) | decoded at low-res, bilinearly upsampled, normalised |
| Depth | warp `d0` + residual | same (geometry decoder) | decoded and refined by the upscaler |
| Extra loss terms | none | none | `w_material` x cross-view signature consistency; monitor `sig_div` |
| Multires | yes | yes | no |
| `--cuda_graph` | yes | yes | yes (the graph is just encoder + decoders + loss, no warp) |

## Pages

- [`co1impostor`: ImpostorNet](02-impostor.md)
- [`co2texgeo`: TextureGeometryNet](03-texture-geometry.md)
- [`co3signature`: the signature Compositor](04-signature.md)
- [The legacy script](05-legacy-script.md)

For how these compare with NeRF and 3DGS, see [Positioning](../overview/03-positioning.md).
