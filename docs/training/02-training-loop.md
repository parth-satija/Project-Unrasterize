---
title: The training loop
description: Optimiser, schedule, EMA, checkpoints, pause/resume, thermal controls, CUDA graphs and the controller.
---

# The training loop

Identical in all three scripts.

## Behaviour

| Item | Behaviour |
|---|---|
| Optimiser | AdamW, betas (0.9, 0.99), `--wd 1e-4`, `--lr 2e-4`, fused on CUDA |
| Schedule | linear warm-up over `--warmup 500` steps, then cosine to 2% of the base rate over `--steps` (default 40,000) |
| Precision | bf16 autocast; the network returns fp32 outputs (blend weights are softmaxed in fp32) |
| Batch | `--batch_size 8`, `--accum 1` |
| EMA | `--ema 0.999`, one fused `torch._foreach_lerp_` per step. **Validation, export and the viewers use the EMA weights** |
| Gradient safety | clip to `--clip 1.0`; a non-finite norm **skips the optimiser step** and prints `[error]` (read through a blocking CUDA event, so the trainer thread sleeps instead of spinning at 100%) |
| Checkpoint | `dict(model, ema, opt, step, best, args)`; stored every `--save_every`, at every new best validation `psnr_fg`, and on exit/pause |
| Pause / resume | `/pause` (controller) or `kill -USR1 <pid>` (standalone) finishes the step, stores a checkpoint and exits 0; `--resume` continues from the newest checkpoint, `--resume_from X.pt` from a file |
| Thermal control (laptop) | `--step_sleep_ms` (clamped to `--max_sleep_frac` = 30% of the median step), low-priority decode workers, `--cpu_threads 2`, `--cuda_graph` |
| `--compile` | `torch.compile` the network (needs Triton) |

## CUDA graphs

`--cuda_graph` captures the step as **two graphs**: forward + backward + clip + finite flag, then AdamW + EMA, with one host sync between them.

Requirements:

- `--accum 1 --k_max 3 --view_dropout 0`
- no `--compile`, no `--multires`
- `--data_mode gpu` or `gpuzstd`

If capture fails it falls back to the eager loop.

> [!TIP]
> Compare the first 200 steps' loss with and without `--cuda_graph` before trusting a long run.

## Controller integration

Training reports to the companion `training_controller` (a REPL with dashboards, SQLite log and checkpoint management) when it can be imported. Otherwise `StandaloneTC` writes `metrics.jsonl` and `ckpt_last.pt` / `ckpt_best.pt` to `--out_dir` (normal under WSL2).

**Log columns:**
`train_step, loss, comp, fg, alpha, depth, normal, grad, lpips, lr, img_per_s, vram_gb, val_psnr_fg, val_psnr, val_iou, val_depth_l1, val_normal_deg, val_blend_psnr_fg`

Model 3 appends `material, sig_div`.

**Dashboard widgets:** loss, val_psnr_fg, val_normal_deg (curves), val_iou (graph), lr, img_per_s, vram_gb (boxes).

### Example session

```text
/add_scripts sig D:\project\train_neural_texture_geometry_signature.py
/open_script sig
/add_config quick --steps 2000 --val_every 500 --save_every 500
/run_script quick          /dashboard training      /panel train      /panel val      /pause      /resume
/export_checkpoint best D:\project\runs\texture_geometry_signature
```

## Next

[Command-line reference](03-command-line-reference.md).
