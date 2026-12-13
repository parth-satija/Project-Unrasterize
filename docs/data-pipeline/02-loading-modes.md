---
title: Data-loading modes
description: The three --data_mode options (gpu, gpuzstd, loader) and the batch they all produce.
---

# Data-loading modes

`--data_mode` selects how training data reaches the GPU. All three modes produce the **same batch dict**, so models and loops do not care which one is active.

| Mode | Idea | Use it for |
|---|---|---|
| `gpu` (default) | Chunk streaming: decode to RAM, stream chunks of assets into VRAM | Default; data larger than the GPU budget is streamed |
| `gpuzstd` | The whole set stays compressed in VRAM; nvCOMP decodes only what each step needs | Fastest; batches are drawn from all assets |
| `loader` | The old per-step `DataLoader` path | Reference and debugging only |

## The batch

```text
src_rgb [B,K,3,H,W] uint8 (padded colour)   src_nrm [B,K,3,H,W] uint8   src_depth [B,K,H,W] fp16 (R units)   src_mask [B,K,H,W] uint8
src_pos [B,K,3]  src_rot [B,K,3,3]  src_bary [B,K]  src_valid [B,K]
tgt_rgb  tgt_nrm  tgt_depth  tgt_mask  tgt_pos [B,3]  tgt_rot [B,3,3]
nrm_cam [B] (normals are camera space)   tgt_h [B] (tight-crop half-extent)
```

`prepare_batch` then moves everything to float32 on the GPU, normalises normals and converts camera-space normals to world space with `n_w = R n_c`.

### The padded colour

The source colour that is bilinearly sampled during the [warp](../core-concepts/03-warp-and-output.md#the-non-learned-warp) is not the raw render: the white background is replaced by the nearest foreground colour (exact Euclidean distance transform), so sampling at silhouettes does not bleed white into the object.

The signature model re-composites this padded colour onto the background with the mask to recover the plain render it needs.

## `gpu` (default): chunk streaming

```text
disk (PNG/npy) --decode procs--> RAM cache (LRU) --copy stream--> VRAM chunk --index gather--> batch
```

- `AssetPlan` precomputes, once per asset, the leave-one-out source table for every target view (`src`, `bary`, `valid` as `[n, K]` arrays), so no ConvexHull is computed during training.
- `RamTier`: a `ProcessPoolExecutor` (spawn context, `--decode_workers 2`, **below-normal priority and single-threaded**) decodes whole assets ahead of time into uint8 / fp16 arrays; LRU bounded by `--ram_budget_gb 8`.
- `ChunkStreamer`: whole assets are the unit, so a target and its sources are always in the same chunk.
  - If the training set fits `--gpu_budget_gb` (3.0) it is uploaded once and stays **resident**.
  - Otherwise there are **two VRAM slots of budget / 2**: the trainer uses one while a background thread decodes (RAM) and uploads (separate CUDA stream) the next group of assets, with a fresh random grouping each pass.
  - The trainer swaps after `--chunk_steps` steps (0 = one pass over the chunk) and prints `[data] chunk swap ... waited Xs` (flagging stalls over 1 s).
- `Chunk` keeps `rgb`, `pad`, `nrm` (uint8), `depth` (fp16), `mask` (uint8) per view: **12 bytes per pixel per view**, i.e. 0.75 MiB at 256 px. `gather` is pure index arithmetic on the GPU.

> [!NOTE]
> Cost: batches only mix the assets of the active chunk when the data does not fit.

## `gpuzstd`: compressed in VRAM, decoded per step

The whole set is compressed in VRAM and decoded per step with nvCOMP:

```text
.gzc (zstd frames) --one sequential read--> VRAM buffer --per step: CPU picks ids, nvCOMP batch-decodes only the needed planes--> batch
```

- Every `(view, channel plane)` is an **independent zstd frame**. A step decodes only what it needs:
  - sources get the padded rgb, normals and the two depth bytes (planes `6,7,8,3,4,5,9,10`);
  - targets get rgb, normals and depth (`0,1,2,3,4,5,9,10`);
  - the mask is derived as `depth > 0`.
  - With B = 8 and K = 3 that is 256 frames per step in one nvCOMP batch call.
- Batches are drawn **uniformly from all assets**, not just from one chunk.
- Start-up checks:
  - header vs. current calibration (resolution, `R`, kept view ids; otherwise *"GPU cache is missing or stale, run convert_gpu_cache.py"*);
  - compressed size vs. `--gpu_budget_gb`;
  - a **bit-exactness self-test** of the first view against the CPU `zstandard` decoder.
- `gpu_zstd_data.py` probes four ways of building nvCOMP batches because the Python API differs between nvCOMP 5.x and 6.x. Requirements: `zstandard`, `nvidia-nvcomp-cu12==6.0.0.12`.
- Validation assets still come from the PNGs.

The file format is described in [The .gzc container](03-gzc-cache.md#the-gzc-container).

## `loader`: the old per-step DataLoader path

`ImpostorDataset` + `torch.utils.data.DataLoader` (`--num_workers 2`, each worker caching decoded views in RAM, about 1.4 GB per 30 assets at 256 px).

> [!NOTE]
> Kept as a reference and for debugging. It recomputes the `ConvexHull` view selection inside `__getitem__`, so it is the slowest path.
