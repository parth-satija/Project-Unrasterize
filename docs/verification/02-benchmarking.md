---
title: Benchmarking
description: Where to measure runtime, training and data-loading performance, and what the Rust unit tests cover.
---

# Benchmarking

| Area | Tool | What to look at |
|---|---|---|
| Runtime | `impostor_trt bench` | See [engine commands](../rust-engine/05-commands.md) |
| Training | `--mode bench` on each training script | Peak VRAM, step breakdown and batch-1 inference |
| Data | `bench_gpu_decode.py`, `bench_cache.py` | See [the `.gzc` cache](../data-pipeline/03-gzc-cache.md) |

## Training speed

The two big levers are `--cuda_graph` and `--data_mode gpuzstd`. See [loading modes](../data-pipeline/02-loading-modes.md).

> [!TIP]
> Watch `trainer-thread CPU xx%` in the `[train]` line. It shows whether the CPU is idle.

## Rust unit tests

```powershell
cargo test
```

The tests cover:

- **View selector:** the hull is a closed triangulation with `2n - 4` faces, barycentric reconstruction works, and there are no duplicate sources.
- **Camera axes.**

## Next

- [Troubleshooting](03-troubleshooting.md)
