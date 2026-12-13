---
title: Commands
description: The impostor_trt CLI, shared data flags, and what run and bench do.
---

# Commands

```powershell
cargo run --release -- gui                                              # same as no arguments
cargo run --release -- build --onnx X.onnx --engine X.engine [--opt-level 5] [--workspace-mb 4096] [--dynamic --res-min 32 --res-opt 128 --res-max 256]
cargo run --release -- run   --engine X.engine [--asset asset7] [--scale 3] [--tile N] [--continuous] [--sync] [--max-fps N] [--no-graph]
cargo run --release -- bench --engine X.engine [--frames 2000]          # wall fps, GPU ms, per-stage breakdown
cargo run --release -- check --engine X.engine --reference refs\frame0  # parity against PyTorch
```

| Command | Purpose |
|---|---|
| `gui` | The full egui workflow (default) |
| `build` | ONNX to TensorRT engine |
| `run` | The lightweight viewer |
| `bench` | Wall fps, GPU ms and a per-stage breakdown |
| `check` | Parity against PyTorch, see [verification](../verification/01-verify-the-port.md) |

## Shared data flags

`--cache-dir ../gpu_cache`, `--data-root ../assets2`, `--calib-dir ../runs/impostor/calib_cache`.

Repeat `--engine` to load several target resolutions of one multires model. They must agree on architecture, K, source resolution and camera.

## Notes on `run` and `bench`

- `run` only renders when something changes, so it does not heat the laptop at idle.
- `--continuous` renders flat out, for FPS measurements.
- `--sync` presents the frame just submitted: lower latency, lower throughput.
- `bench` measures four layouts (rgb, rgb + normals, all, and a compare/error layout) pipelined the way the viewer runs, then prints a per-stage GPU time table from 200 eager frames.

## Next

- [Dynamic resolution and per-object LOD](06-dynamic-resolution-and-lod.md)
