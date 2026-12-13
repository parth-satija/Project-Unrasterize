---
title: The .gzc cache
description: The .gzc container format, building and refreshing the cache, memory arithmetic and how the Rust runtime reads it.
---

# The .gzc cache

## The .gzc container

Defined in `gzc_format.py`:

```text
bytes 0-3    b"GZC1"
bytes 4-7    header length H (uint32 little endian)
bytes 8..    UTF-8 JSON header, zero-padded to a multiple of 64
data region  independent zstd frames, one per (view, plane), each starting at a multiple of 64 bytes
header       version, asset, res, R, n, ch (=11), align (=64), level, view_ids, offsets[view][plane], sizes[view][plane], data_len, fingerprint
```

Planes (uint8, `H x W` each):

| Plane | Content |
|---|---|
| `0-2` | rgb |
| `3-5` | normals |
| `6-8` | padded rgb |
| `9` | depth low byte |
| `10` | depth high byte |

Depth is fp16 of `depth / R`, little endian; the high byte is smooth and compresses well. Every frame stores its content size so nvCOMP can decode it as a raw zstd stream.

`fingerprint` = `[file count, total bytes, newest mtime_ns]` of the asset folder (a cheap staleness check).

> [!NOTE]
> The `.gzc` holds **no poses**: the loaders read `view_XX_pose.json` from `--data_root` and the calibration JSON from `calib_cache`.

## Building and refreshing the cache

```powershell
python convert_gpu_cache.py --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache
python convert_gpu_cache.py ... --only_missing          # redo only new / changed assets
```

- Runs on **Windows or WSL**, needs no GPU and no nvCOMP (only `zstandard`). Workers are spawned at low priority (`--workers 4`, `--nice 10`).
- Reuses `Asset` and `decode_view`, so the cache is exactly what the PNG path produces. Each asset is **self-checked**: pack / unpack round trip against `decode_view` for every plane, then the written file is re-opened and two random views are decompressed from their file offsets and compared.
- `R` comes from `<out_dir>/calib_cache`, so pass the same `--out_dir` as training (or copy that folder).
- WSL can read the cache straight from the Windows drive: `--cache_dir /mnt/d/project/gpu_cache`.

> [!WARNING]
> **Re-run the converter after any recalibration or re-render.** The cache bakes `depth / R`, so a stale cache is rejected at start-up.

## Memory arithmetic

| Quantity | Formula | At 256 px |
|---|---|---|
| Uncompressed per view in a `gpu` chunk | `12 * res^2` bytes | 0.75 MiB |
| Per ~118-view asset (`asset17` has 118 kept views) | `118 * 0.75 MiB` | about 88 MiB |
| 57 training assets at ~118 views each (an estimate; per-asset counts vary) | | about 4.9 GiB, above `--gpu_budget_gb 3.0`: `--data_mode gpu` would stream chunks, `gpuzstd` keeps the compressed set resident |
| `gpuzstd` | compressed size of the `.gzc` files (printed by the converter: size, ratio, per-asset average, extrapolation to 500 assets) | |

The actual number of kept views per asset is whatever the calibration keeps (pole views are dropped), so use the `[data] ... GiB` line printed at start-up.

## How the Rust runtime reads the same data

`impostor_trt/src/asset.rs`:

1. reads the `.gzc` and decodes **all zstd frames in parallel on the CPU** (one thread per slice of views, `zstd` crate) into a host buffer `u8 [n][11][H][W]`;
2. uploads it once;
3. a GPU kernel (`k_prep_views`) derives world-space normals and fp16 depth.

Poses come from `--data-root`, normal space and `half_ext` from `--calib-dir`. It also measures the object's extent (`Bounds`: z range, horizontal radius, bounding-sphere radius, robust quantiles) for scene mode.

Loading `asset17` (118 views) took 446 ms in the benchmark in [the runtime results](../results/02-training-cost-and-runtime.md#runtime-rust--tensorrt) (synchronous decode).

## History: the Blosc2 cache and the benchmarks

`impostor_cache.py` still holds the byte-plane packing (`pack_views`, `unpack_numpy`, `unpack_torch`) that the `.gzc` converter uses.

Its Blosc2 `.b2nd` writer/reader and `bench_cache.py` come from the earlier design round; `bench_gpu_decode.py` is the feasibility test of "keep the compressed set on the GPU and decode with nvCOMP" that led to `gpuzstd`. They are not needed for training. `blosc2==4.14.1` (Python >= 3.11) is still listed in `requirements.txt`.
