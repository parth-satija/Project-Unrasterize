---
title: "co2texgeo: TextureGeometryNet"
description: Model 2, the warp model with a signature-conditioned texture / geometry decoder split.
---

# `co2texgeo`: `TextureGeometryNet`

> *"Same warp inputs, but split the decoder in two (texture, geometry) and condition both on a learned asset code and the target view direction."*

Script: `train_neural_texture_geometry.py`. 0.92 M parameters.

At 256 px in the [per-model benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark): 27.13 dB `psnr_fg`, 33.15 dB composited PSNR, depth L1 0.0140 R, 2.62 ms GPU.

## Architecture

```text
encoder (AssetEncoder, same trunk as Model 1)  ──►  per-view features f, skips (x0,x1,x2,x3), and the SIGNATURE:
      signature = LayerNorm(Linear(2*96 -> 512)(cat(avgpool(x3), maxpool(x3))))
view embedding = MLP(27 -> 64 -> 64) of Fourier features of the target view direction  [d, sin(d*f), cos(d*f)], f = 2^i * pi, i < --view_freqs (4)
      direction = normalised MEAN of the world-ray channels of `glob` (= the camera forward vector, so no extra input is needed)
z = cat(signature 512, view embedding 64)
cond_tex = SiLU(Linear(576 -> 128)(z))          cond_geo = SiLU(Linear(576 -> 128)(z))        (one conditioning vector per decoder)

Module A  TextureDecoder   : UpDecoder(skips, cond_tex) -> g -> blend heads -> rgb, alpha_logit
Module B  GeometryEngine   : UpDecoder(skips, cond_geo) -> g -> blend heads -> nrm,  depth
UpDecoder: three FiLMBlocks (nearest upsample -> Conv3x3 -> GroupNorm -> FiLM -> SiLU) with skip connections, FiLM at EVERY stage
FiLM(cond): MLP(cond_dim -> 64 -> 2*C) giving (scale, shift): out = x * (1 + scale) + shift, zero-initialised, so it starts as the identity
```

## What each decoder owns

| Module | Owns | Heads |
|---|---|---|
| A: `TextureDecoder` | rgb + alpha | blend heads for colour and alpha |
| B: `GeometryEngine` | normal + depth | blend heads for normal and depth |

The blend formulation, zero-initialised residual heads, mask cue and depth base are exactly [Model 1's](02-impostor.md#heads), split across the two decoders.

## Defaults and size

`--signature_dim 512 --cond_dim 128 --view_freqs 4 --base_ch 32`

| Part | Parameters |
|---|---|
| encoder | 0.35 M |
| view embedding + conditioning | 0.15 M |
| texture decoder | 0.21 M |
| geometry decoder | 0.21 M |
| **total** | **0.92 M** |

> [!IMPORTANT]
> **The "signature" of this model is a *conditioning vector*, not a bottleneck.** The decoders still see the full-resolution warp features and the skip pyramid. It adds a global, asset-level and view-level modulation on top of the warp. That is why it is a warp model, and why the **signature-only** model ([`co3signature`](04-signature.md)) is a different experiment even though both use the word "signature".

## See also

- [The three architectures](01-the-three-architectures.md)
- [Positioning: pros and cons of Model 2](../overview/03-positioning.md#co2texgeo-model-2)
