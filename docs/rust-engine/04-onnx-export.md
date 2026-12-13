---
title: ONNX export
description: What is exported, how the architecture is detected from weights, the export flags, and the graph rewrites that keep TensorRT happy.
---

# ONNX export (`tools/export_onnx.py`, `tools/archs.py`)

Only the **learned** part is exported. The warp runs in the CUDA kernels.

For `impostor` and `texgeo` the graph takes five fp16 tensors and returns three or four outputs. The `signature` export takes `signature [1,D]` and `view [1,16]` instead (see its [runtime path](../asset-signature/03-runtime-path.md)).

| Inputs | Shape | | Outputs | Shape |
|---|---|---|---|---|
| `feats` | `[1, K, 13, H, W]` | | `rgb` | `[1, 3, H, W]` |
| `glob` | `[1, 5, H, W]` | | `nrm` (unit) | `[1, 3, H, W]` |
| `vv` | `[1, K]` | | `alpha_logit` | `[1, 1, H, W]` |
| `wrgb`, `wnrm` | `[1, K, 3, H, W]` | | `depth` (texgeo; R units) | `[1, 1, H, W]` |

`H, W` is the **target** resolution.

## Architecture detection

`archs.detect_arch` recognises the family **from the weights alone**:

| Family | Marker weights |
|---|---|
| `texgeo` | `encoder.in0.c.weight`, `texture.h_view.weight`, `geometry.h_view.weight`, `view.mlp.0.weight` |
| `impostor` | `in0.c.weight`, `h_view.weight` |
| `signature` | `texture_decoder.fc.weight`, `geometry_engine.fc.weight`, `upscaler.to_rgbd.weight` |

`shapes_of` recovers the constructor arguments from tensor shapes rather than trusting stored args.

## Commands

```powershell
cd D:\project\impostor_trt
python tools\export_onnx.py --ckpt ..\models\co2texgeo_s50k_a60_r1.pt --out engines\texgeo_k3_fp16.onnx
python tools\export_onnx.py --ckpt X.pt --res 64,128,256 --out engines\m\r{res}.onnx         # one static graph per resolution (multires models)
python tools\export_onnx.py --ckpt X.pt --dynamic --res_min 32 --out engines\m\dyn.onnx      # ONE graph with symbolic H, W
cargo run --release -- build --onnx engines\texgeo_k3_fp16.onnx --engine engines\texgeo_k3_fp16.engine
```

## Flags

| Flag | Values |
|---|---|
| `--weights` | `ema` / `raw` |
| `--k` | `3` / `6` (6 needs a `k_max = 6` checkpoint) |
| `--precision` | `fp16` / `fp32`. fp32 keeps fp32 maths inside while I/O stays fp16 |
| `--opset` | `17` |
| `--depth` | `auto` / `yes` / `no` |
| `--fuse` | `on` / `off` |
| `--u0` | `split` / `orig` |
| `--no_verify` | Skip the onnxruntime check |

> [!TIP]
> `--precision fp32` is the first thing to try when debugging precision.

## Mathematically identical rewrites

Same weights, but a smaller TensorRT graph, and they avoid Myelin/NVRTC compile failures seen on Blackwell.

- `repeat_interleave` is replaced by `unsqueeze -> expand -> reshape`, because the tracer builds its index on the CPU.
- `select(...)` is used instead of `Slice` on graph inputs, because a graph starting with `Slice` failed to compile on Blackwell.
- **`u0` split** (`--u0 split`, default): `conv(cat(a, b)) = conv_a(a) + conv_b(b)`. This removes the full-resolution Resize + Concat that broke TensorRT's NVRTC step, in both models.
- **`h_view` fusion** (Model 2, `--fuse on`): the blend-logit 1x1 conv is split along its input channels, so the decoder half is evaluated **once** and broadcast over the K views.
- A dtype-safe view embedding for a pure-fp16 network: the Fourier phase is computed in fp32 on the tiny `[B,3]` vector.

## Verification and metadata

Export **verifies against onnxruntime** if it is installed, and writes `<n>.meta.json` next to the ONNX (and the engine; the stem must match):

```text
res, src_res, fov_rad, vis_tol, k, dynamic, res_min, res_max, bg, arch, has_depth, signature_dim,
multires, model_type, res_set, p_loose, ckpt, ckpt_path, weights, precision, step, best_val_psnr, split
```

The GUI adds `built` and `stamp`.

> [!NOTE]
> Impostor engines are exported with **three** outputs by default so previously built engines stay valid. The runner then derives a depth view from the warp.

## Next

- [Commands](05-commands.md)
