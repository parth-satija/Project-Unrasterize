---
title: Training workflows
description: End-to-end commands for each model, the WSL fast path, inspecting checkpoints and taking a model to the runtime.
---

# Training workflows (end to end)

All commands run from `D:\project`. Replace paths as needed.

> [!TIP]
> On a laptop, add `--cuda_graph --step_sleep_ms 25`.

## Model 1: impostor

```powershell
python train_neural_impostor.py --mode train --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
python train_neural_impostor.py --mode train --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --multires      # tight crops at random resolutions
```

## Model 2: texture and geometry

Share the calibration with the impostor.

```powershell
python train_neural_texture_geometry.py --mode train --data_root D:\project\assets2 `
    --out_dir D:\project\runs\texture_geometry --calib_dir D:\project\runs\impostor\calib_cache
```

## Model 3: signature

> [!WARNING]
> Secondary research direction, work in progress. See [the asset signature](../asset-signature/01-the-idea.md).

```powershell
python train_neural_texture_geometry_signature.py --mode train --data_root D:\project\assets2 `
    --out_dir D:\project\runs\texture_geometry_signature --calib_dir D:\project\runs\impostor\calib_cache
python train_neural_texture_geometry_signature.py --mode bake --checkpoint <ckpt_best.pt> --data_root D:\project\assets2 `
    --out_dir D:\project\runs\texture_geometry_signature --calib_dir D:\project\runs\impostor\calib_cache
```

## How the two current checkpoints were trained

Reconstructed from their stored `args`, with defaults omitted. Run from the project folder so the relative paths resolve.

```bash
python3 train_neural_impostor.py --data_root assets2 --out_dir runs/t1_s50k_a60 --steps 50000 \
    --data_mode gpuzstd --cache_dir gpu_cache --compile --multires                      # -> models/co1impostor_s50k_a60_r2.pt
python3 train_neural_texture_geometry.py --data_root assets2 --out_dir runs/t1_s50k_a60 --steps 50000 \
    --data_mode gpuzstd --cache_dir gpu_cache --compile --multires                      # -> models/co2texgeo_s50k_a60_r1.pt
```

> [!NOTE]
> The stored `args` record the resulting values, not the exact command line. Use a different `--out_dir` per run to avoid overwriting earlier checkpoints (see the [repository map](../overview/04-whats-in-the-box.md)).

## WSL fast path

The whole set is compressed in VRAM, with CUDA graphs and a cool CPU.

```bash
python train_neural_impostor.py --data_root /mnt/d/project/assets2 --out_dir ~/runs/impostor --data_mode gpuzstd \
    --cache_dir /mnt/d/project/gpu_cache --step_sleep_ms 25 --cuda_graph
```

> [!IMPORTANT]
> Copy `runs/impostor/calib_cache` into the WSL `--out_dir`, or pass `--calib_dir`, so the cache's baked `R` matches.

## Inspect a checkpoint (Python)

```powershell
python test_neural_impostor.py --ckpt runs\impostor\ckpt_best.pt                  # tk viewer: every output next to ground truth, baselines, error maps, view-sphere minimap
python test_neural_impostor.py --mode export --assets val                         # headless: metrics.csv, summary.json/txt, PSNR maps, worst-view montages
python view_impostor_3d.py --ckpt runs\impostor\ckpt_best.pt                      # live browser viewer on http://localhost:8765
```

| Tool | Gives you |
|---|---|
| `test_neural_impostor.py` | A Tk viewer with every output beside ground truth, baselines, error maps and a view-sphere minimap |
| `test_neural_impostor.py --mode export` | Headless: `metrics.csv`, `summary.json` / `summary.txt`, PSNR maps and worst-view montages |
| `view_impostor_3d.py` | A live browser viewer on <http://localhost:8765> |

> [!NOTE]
> These Python tools target `ImpostorNet`. Use the Rust viewer for Model 2 and the PyTorch scripts for Model 3.

## Take a model to the runtime

Copy the checkpoint into `models\` and follow [the Rust GUI workflow](../rust-gui/01-the-workflow.md), or run `tools\export_onnx.py` yourself (see [ONNX export](../rust-engine/04-onnx-export.md)).

## Related

- [Training loop](../training/02-training-loop.md)
- [Command-line reference](../training/03-command-line-reference.md)
- [Modes](../training/04-modes.md)
