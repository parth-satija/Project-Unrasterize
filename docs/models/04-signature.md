---
title: "co3signature: the signature Compositor"
description: Model 3, the signature-only encoder and decoders (secondary research direction, work in progress).
---

# `co3signature`: the signature `Compositor`

> [!WARNING]
> **Work in progress.** The architecture and scripts below are implemented and pass their selftest design, but the model is still being trained and evaluated. Its decode-only runtime path (baked signatures, ONNX/TensorRT export) exists ([runtime path](../asset-signature/03-runtime-path.md)); scene mode and the parity and timing checks are not done.

> *"Compress the asset into a fixed-size code with an encoder, then decode any view from the code and the target camera alone."*

Script: `train_neural_texture_geometry_signature.py`. 49.77 M parameters.

At 256 px in the [per-model benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark): 5.74 dB `psnr_fg`, alpha IoU 0.370, 0.94 ms GPU. The quality figures are far below the stored validation result and no `check` parity run has been done.

This is the architecture of the original "Project Unrasterize" script (`..._legacy.py`, see [the legacy script](05-legacy-script.md)) running on the shared data pipeline. Module and layer shapes and the **state-dict key names are identical to the legacy `Compositor`**.

## Architecture

```text
 K source views, each composited on the background (rgb * mask + bg * (1 - mask))   [B,K,3,H,W]
        │  AssetEncoder, applied to every view independently
        │    stem  Conv7x7 s2 (3->64) + InstanceNorm + LeakyReLU(0.2)
        │    down  [Conv4x4 s2 (64->128)  + IN + LReLU + ResidualBlock(128)]
        │          [Conv4x4 s2 (128->256) + IN + LReLU + ResidualBlock(256)]
        │          [Conv4x4 s2 (256->512) + IN + LReLU + ResidualBlock(512)]     (16x total downsampling, so --resolution >= 32)
        │    global average pool -> Linear(512 -> signature_dim)                  per-view signature  [B,K,512]
        ▼
   masked MEAN over the valid views  ───►  ONE per-asset SIGNATURE [B,512]       (this is what bake_signature stores)
        │
        │       target viewpoint [B,16]  =  view_vector(tgt_pos, tgt_rot)
        │           [direction(3), camera x(3), camera y(3), camera z(3), sin/cos elevation(2), sin/cos azimuth(2)]
        ▼
   ┌─ Module A  TextureDecoder      : Linear(512 -> 512*8*8) -> 8x8 seed -> 3 x FiLMUpBlock -> Conv3x3 -> rgb (sigmoid) + alpha logit
   ├─ Module B  UNetGeometryEngine  : same seed + up-path -> 2 x ResidualBlock -> depth (Conv3x3) + normal (Conv3x3 -> tanh -> normalise)
   └─ Module C  EdgeAwarePixelShuffleUpscaler : cat(rgb_lo, depth_lo) + Sobel edge map -> residual stem -> PixelShuffle stages (x2 each, each followed by a fixed 3x3 box blur)
                                                -> rgb (sigmoid) + depth        (alpha and normals are bilinearly upsampled instead)
FiLMUpBlock = nearest upsample x2 -> Conv3x3 -> InstanceNorm -> FiLM(viewpoint) -> LeakyReLU -> ResidualBlock
```

## Key design facts

- **No warp feature and no skip connection from the source images reaches the decoders.** The only carrier of asset information is the signature (`[B,512]`); the only other input is the 16-d target viewpoint (FiLM at every up-block).
- **Resolution plan.** The decoders generate at `--low_res` (default `resolution // 4` = 64 px at 256 px) and Module C upscales by `resolution / low_res` (a power of two). `--low_res 256` makes Module C a refinement stage with no upsampling (sharper silhouettes, more compute). `low_res` must be `8 * 2^n`.
- **Initialisation.** `to_depth.bias = 2.5` (the camera distance in R units) and the upscaler's depth bias starts at 2.5, so depth begins at the camera distance.
- **Geometry conditioning.** The legacy geometry engine was FiLM-conditioned on a 32-d lighting vector. The shared data carries no lighting (and depth / normals depend on the camera, not the light), so the geometry engine uses the same 16-d viewpoint (`lighting_dim = 16`).
- **Anti-memorisation by design.** A fixed-size asset code. Whether this is *enough* to generalise is the open question of the [asset signature docs](../asset-signature/01-the-idea.md).
- **Cheap runtime path by design.** `Compositor.encode(img, vv)` returns the pooled signature and the per-view ones; `Compositor.decode(signature, view)` produces the G-buffer from a signature alone. Encode once per asset, decode per view. `--mode bake` stores one signature per asset ([modes](../training/04-modes.md#bake)).

## Approximate size

| Part | Parameters |
|---|---|
| encoder | 9.2 M |
| texture decoder | 20.0 M |
| geometry engine | 20.1 M |
| upscaler | 0.45 M |

> [!NOTE]
> The two `Linear(512 -> 32768)` seed layers dominate the decoders.

## See also

- [The three architectures](01-the-three-architectures.md)
- [Positioning: pros and cons of Model 3](../overview/03-positioning.md#co3signature-model-3)
