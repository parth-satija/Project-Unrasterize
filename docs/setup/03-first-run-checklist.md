---
title: First-run checklist
description: Validate the data, build the cache, run the self-tests and benchmark your GPU.
---

# First-run checklist

Run these in order from `D:\project`. Steps 2 and 3 need no data.

- [ ] **1. Data.** Validate the renders, then build the GPU cache.
- [ ] **2. Code sanity.** Run the self-tests of all three training scripts.
- [ ] **3. Speed and memory.** Benchmark your GPU.

```powershell
# 1. data
python train_neural_impostor.py --mode validate --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
python convert_gpu_cache.py --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache

# 2. code sanity (no data needed)
python train_neural_impostor.py --mode selftest
python train_neural_texture_geometry.py --mode selftest
python train_neural_texture_geometry_signature.py --mode selftest

# 3. speed / memory on your GPU
python train_neural_texture_geometry_signature.py --mode bench
```

> [!NOTE]
> Step 1 writes the calibration into `runs\impostor\calib_cache`. Later runs reuse it through `--calib_dir`, so the baked `R` in the cache always matches. See [views and calibration](../core-concepts/02-views-and-calibration.md) and the [`.gzc` cache](../data-pipeline/03-gzc-cache.md).

What each mode does is described in [modes](../training/04-modes.md).

## Next

- [Training workflows](04-training-workflows.md)
