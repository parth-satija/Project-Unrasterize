---
title: Command-line reference
description: The flags shared by the three training scripts, grouped by purpose.
---

# Command-line reference

The flags below are common to all three scripts unless the row says otherwise.

| Group | Flags (defaults) |
|---|---|
| Mode | `--mode train / validate / bench / selftest` (Model 3 also `bake`); see [modes](04-modes.md) |
| Paths | `--data_root` (`D:\project\renders`, **override with `D:\project\assets2`**), `--out_dir`, `--calib_dir` (models 2, 3), `--cache_dir` (for `gpuzstd`) |
| Camera | `--resolution 256`, `--fov_deg` (54.8 deg) |
| Sampling | `--k_max 3 / 6`, `--p_extra 0.5`, `--view_dropout 0.0`, `--vis_tol 0.04` |
| Optimisation | `--batch_size 8 --accum 1 --steps 40000 --lr 2e-4 --warmup 500 --wd 1e-4 --ema 0.999 --clip 1.0 --seed 0` |
| Data | `--data_mode gpu / loader / gpuzstd`, `--gpu_budget_gb 3.0`, `--ram_budget_gb 8.0`, `--decode_workers 2`, `--chunk_steps 0`, `--num_workers 2` |
| Speed / thermal | `--cuda_graph`, `--compile`, `--no_amp`, `--step_sleep_ms 0`, `--max_sleep_frac 0.30`, `--cpu_threads 2` |
| Multires (1, 2) | `--multires --res_set 64,96,128,192,256 --p_loose 0.3` |
| Loss weights | `--w_comp 0.5 --w_fg 1.0 --w_alpha 1.0 --w_depth 0.2 --w_normal 0.2 --w_grad 0.1 --w_lpips 0.05 --edge_w 4.0 --bg 1 1 1`; Model 3: `--w_material 1.0` |
| Validation | `--val_assets 3 --val_stride 5 --val_every 1000 --val_batches 40 --save_every 1000 --log_every 50` |
| Asset filtering | `--no_filter --recalibrate --pose_resid_max 0.05 --reproj_err_max 0.05 --min_views 20` |
| Model 1 | `--base_ch 32` |
| Model 2 | `--base_ch 32 --signature_dim 512 --cond_dim 128 --view_freqs 4` |
| Model 3 | `--signature_dim 512 --low_res 0 (= resolution // 4) --decoder_ch 512`; bake: `--checkpoint X.pt --bake_batch 16` |

> [!WARNING]
> The default `--data_root` is the **older render folder** (`D:\project\renders`). Always pass `--data_root D:\project\assets2` for the current dataset.

## Related

- [Data-loading modes](../data-pipeline/02-loading-modes.md) for `--data_mode`.
- [The training loop](02-training-loop.md) for what the optimisation flags do.
- [Losses and metrics](01-losses-and-metrics.md) for the `--w_*` weights.
