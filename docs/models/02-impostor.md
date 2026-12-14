---
title: "co1impostor: ImpostorNet"
description: Model 1, the warp-and-blend U-Net, its heads and what it paints where the warp has holes.
---

# `co1impostor`: `ImpostorNet`

> *"Warp the neighbours into the target camera, then let a small network decide how to blend them and what to paint where the warp has holes."*

Script: `train_neural_impostor.py`. 0.42 M parameters; the strongest measured result today ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)).

At 256 px in the [per-model benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark), the standard model reaches 27.28 dB `psnr_fg` at 2.33 ms GPU, and the `--fast` variant 25.03 dB at 0.45 ms.

## Architecture

```text
feats [B,K,13,H,W] ──shared per-view encoder (Block 13->16, Block 16->16)──► f [B,K,16,H,W]
                                                     masked mean + masked max over K  (32 ch)  ──┐
glob  [B,5,H,W] ─────────────────────────────────────────────────────────────────────  concat ───┴─► in0 Block(37->32)   x0 (H)
x0 ► d1 [Block(32->48, stride 2), Block(48->48)]  x1 (H/2)
   ► d2 [Block(48->64, stride 2), Block(64->64)]  x2 (H/4)
   ► d3 [Block(64->96, stride 2), Block(96->96)]  x3 (H/8)
u2 = Block(cat(up(x3), x2) 160->64)   u1 = Block(cat(up(y2), x1) 112->48)   u0 = Block(cat(up(y1), x0) 80->32)  = g (H)
   (up = bilinear interpolation to the size of the skip tensor, so any H, W works)
```

The inputs `feats` and `glob` are the [warp tensors](../core-concepts/03-warp-and-output.md#network-inputs). `base_ch = 32` is the only size knob (`--base_ch`).

## Heads

All heads are 1x1 convolutions on `g`. The first four are zero-initialised, so **step 0 equals the warp blend**.

| Head | Output | Used as |
|---|---|---|
| `h_view` on `cat(f_k, g)` | per-view blend logit | `lk + 4.0 * (vis - 1)`, invalid views set to `-1e4`, **softmax over K views + 1 hole slot (fp32)** |
| `h_hole`, `h_hole_rgb`, `h_hole_nrm` | hole-slot weight, hole colour, hole normal | the learned fill where no source sees the surface |
| `h_rgb`, `h_nrm` | residuals | `0.2 * tanh(...)` on colour, `0.3 * tanh(...)` on normal |
| `h_alpha` | alpha logit residual | `alpha_logit = h_alpha(g) + 3 * (mask_cue - 0.5)`; `mask_cue` = masked mean of the warped masks |
| `h_depth` | depth residual | `depth = d_base + 0.3 * tanh(...)`; `d_base = d0` where valid, else 2.5 |

## Output

```text
rgb = sum_k w_k * wrgb_k + w_hole * hole_rgb + 0.2 tanh(h_rgb)
```

Normals use the same formulation, then are L2-normalised.

> [!NOTE]
> The ONNX exporter fixes the TensorRT-hostile last decoder conv ([10.5](../../README.md#105-onnx-export-toolsexport_onnxpy-toolsarchspy)).

## See also

- [The three architectures](01-the-three-architectures.md) for the comparison.
- [`co2texgeo`](03-texture-geometry.md), which splits this decoder in two.
