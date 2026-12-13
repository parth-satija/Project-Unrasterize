---
title: Verify the Rust port
description: A two-minute check that the Rust runtime reproduces the original PyTorch pipeline.
---

# Verify the Rust port

> [!IMPORTANT]
> Run this check before trusting the Rust runtime. It takes about 2 minutes.

## Run the check

### 1. Freeze a reference frame

This records one frame of the **original** PyTorch pipeline, with no export patches.

```powershell
python tools\dump_reference.py --ckpt ..\models\co2texgeo_s50k_a60_r1.pt --out refs\tg0 --az 35 --el 20
```

### 2. Compare the Rust engine against it

```powershell
cargo run --release -- check --engine engines\...\ema_k3_fp16_r256.engine --reference refs\tg0
```

## What is compared

| Stage | Comparison |
|---|---|
| View selection | Rust hull against scipy |
| Feature channels (`rgb.r` ... `cos_s`) | Mean and max difference, and the fraction above 0.05, between the CUDA and PyTorch warps |
| Global channels | Compared after the feature channels |
| Composited RGB | PSNR |
| Normals | Mean angular error |
| Depth (Model 2 only) | Error in `R` units |

## Reading the result

> [!NOTE]
> `check` prints **PASS** above **35 dB**, comparing fp16 TensorRT with bf16 PyTorch.

- Mean feature differences should be about `1e-4` or less.
- A handful of boundary pixels may differ by one texel because of different `floor` rounding.

> [!TIP]
> If the features agree but the PSNR is low, export with `--precision fp32` to rule out fp16. See [ONNX export](../rust-engine/04-onnx-export.md).

## Next

- [Benchmarking](02-benchmarking.md)
- [Troubleshooting](03-troubleshooting.md)
