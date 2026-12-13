---
title: Generating and validating assets
description: Rendering assets with Blender, repairing old renders, calibration and the train/validation split.
---

# Generating and validating assets

## Generating assets

```powershell
python objaverse_curator.py                      # GUI; defaults: --dataset xl, output assets2\assetN
python objaverse_curator.py --blender D:\3D\blender.exe --n-views 120 --resolution 256
```

- A prefetcher streams GLBs from Objaverse-XL (GitHub and Smithsonian hosted ones) or Objaverse++ (`--dataset pp`, quality filtered) **into RAM**. Nothing is stored except the Blender outputs.
- You approve (`A` / Right) or reject (`R` / Left) one model at a time in an orbitable viewport; `U` undoes the last approval before it was rendered. Approved GLBs are handed to `blender_render_asset.py` one decision late (so undo works) via a temporary file that is deleted right after rendering.
- Duplicates are rejected by URL and SHA-256 (`assets2/_manifest.json`, hashes only). Models whose surface is mostly white / grey / black are skipped (`--min-color 0.30`).
- Extra packages: `pip install objaverse trimesh pyqtgraph PyQt6 PyOpenGL numpy pandas pyarrow requests pillow`.

### Calling the renderer directly

`blender_render_asset.py` can also be called with Blender's Python:

```powershell
blender --background --python blender_render_asset.py -- --mesh asset.glb --out_dir .\assets2\my_asset --n_views 60 --resolution 256
blender --background --python blender_render_asset.py -- --input_dir .\glbs --out_dir .\assets2        # asset1, asset2, ... in sorted order
```

> [!NOTE]
> Details that matter downstream:
> - the foreground **mask** comes from Cycles' object-index pass (with EEVEE it is derived from depth);
> - every background depth pixel is written as exactly `1e10`;
> - the row order of the EXR passes is verified against the real camera on the first view of each asset (`detect_row_flip`);
> - lighting is shadow-free (all-direction sun rig plus a bright emissive world).

## Repairing old renders

Renders from an earlier version of the renderer had every pass **flipped vertically** and an EEVEE background depth of about 1000 (so the mask was all-foreground). `repair_renders.py` fixes them in place without Blender and writes `_render_format.json` so an asset is never flipped twice:

```powershell
python repair_renders.py --dry_run
python repair_renders.py                       # then re-run convert_gpu_cache.py
```

## Validation and calibration

The checks themselves are described in [Views and calibration](../core-concepts/02-views-and-calibration.md#calibration-and-validation). Run them once and look at the report before training:

```powershell
python train_neural_impostor.py --mode validate --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
```

The two other scripts accept `--calib_dir` so that **all three models and the GPU cache share one calibration** (they otherwise write their own `<out_dir>/calib_cache`):

```powershell
--calib_dir D:\project\runs\impostor\calib_cache
```

> [!WARNING]
> This matters: the `.gzc` cache bakes `depth / R`. If a script recalibrates and gets a different `R`, the cache is reported stale (see [building and refreshing the cache](03-gzc-cache.md#building-and-refreshing-the-cache)).

## Train / validation split

Deterministic from `--seed`:

1. Usable assets (not flagged, unless `--no_filter`) are permuted with `np.random.default_rng(seed)`.
2. The first `nval = min(--val_assets (3), max(1, n_usable // 5))` are the held-out validation assets; the rest train.

The Rust tools recompute the same split (`export_onnx.split_labels`) so the GUI can tag assets `VAL` / `train` / `flagged`. In the current metadata the held-out assets are `asset17`, `asset21` and `asset28`.

Validation uses every `--val_stride`-th (default 5th) view of the validation assets, always with K = 3.

## Next

[Data-loading modes](02-loading-modes.md).
