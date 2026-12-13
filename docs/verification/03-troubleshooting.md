---
title: Troubleshooting
description: Common errors in training, data preparation, the TensorRT engine and the Rust build, with fixes.
---

# Troubleshooting

Find your symptom under the matching area. Press `Ctrl K` to search the docs for an error message.

## Data and cache

| Symptom | Likely cause and fix |
|---|---|
| `GPU cache is missing or stale, run convert_gpu_cache.py` | Re-run the converter (`--only_missing`). Make sure training sees the same `calib_cache` (`--calib_dir`) as the converter |
| `the compressed training set is X GiB, above --gpu_budget_gb` | Raise `--gpu_budget_gb` or use `--data_mode gpu` |
| `Need at least 2 usable assets` | Run `--mode validate` and read `validation_report.json`. A wrong `--data_root` is the usual cause (see [data location](../setup/02-data-location-and-rust-prerequisites.md)) |
| `high reprojection error` / `foreground fraction 1.000` | Renders come from the old renderer: run `repair_renders.py` |
| Warnings about the Windows drive under WSL | Copy the renders to ext4 or use `gpuzstd` |

## Training and Python environment

| Symptom | Likely cause and fix |
|---|---|
| `the nvCOMP Python bindings are not usable` | Wrong interpreter or a broken install. Follow the reinstall steps below |
| Loss is `nan` / `non-finite gradient norm` | Optimiser steps are skipped automatically. If it persists, lower `--lr`, try `--no_amp`, and check the data with `--mode validate` |
| `sig_div` near 0 (Model 3) | The signature collapsed: lower `--w_material` and check the data |
| `--cuda_graph disabled: ...` | One of its requirements is not met (the message names it) |
| `UserWarning: TRITON_DEFAULT_FP_FUSION is unset` with `--compile` | Harmless Triton 3.9 notice. Set `TRITON_DEFAULT_FP_FUSION=1` to keep the current behaviour, or `=0` to adopt the future default and silence it |

### Reinstall nvCOMP

1. Uninstall the packages:

   ```powershell
   pip uninstall -y nvidia-nvcomp-cu12 nvidia-libnvcomp-cu12
   ```

2. Delete the `site-packages/nvidia/nvcomp` folder.
3. Install the pinned version:

   ```powershell
   pip install --no-cache-dir nvidia-nvcomp-cu12==6.0.0.12
   ```

## TensorRT engine and export

| Symptom | Likely cause and fix |
|---|---|
| TensorRT build fails inside Myelin / NVRTC | Try `--fuse off`, `--u0 orig` or `--precision fp32`, and set `IMPOSTOR_TRT_VERBOSE=1`. Then bisect the ONNX graph (see below) |
| `deserializeCudaEngine failed` | The engine was built with another TensorRT version or GPU: rebuild it (the GUI does this) |
| `export_onnx: a size is baked into the graph` | Dynamic export only: try `--u0 orig` and/or `--fuse off` |
| `Engine tensor ... is [...] dtype ... but the runner needs ... fp16; re-export it` | The engine is stale or from an older exporter: re-export |
| GUI shows a Python error | Use *Test Python*. Export requires torch with CUDA. Check the WSL vs Windows interpreter |

### Bisect a failing build

This binary-searches for the ONNX node that breaks the build. It needs `onnx` and `trtexec`.

```powershell
python tools\bisect_trt.py engines\X.onnx
```

## Rust build and start-up (Windows)

| Symptom | Likely cause and fix |
|---|---|
| `cargo build` cannot find `NvInfer.h` / `cuda_runtime_api.h` | Set `TENSORRT_DIR` / `CUDA_PATH`. See [Rust prerequisites](../setup/02-data-location-and-rust-prerequisites.md) |
| Missing DLLs at start-up | The CUDA `bin\` folder (for `nvrtc64_*.dll`) and the TensorRT `lib\` / `bin\` folders must be on `PATH` |
| `cargo` compile error about `IProgressMonitor` | Run the command below before `cargo build` |

```powershell
$env:IMPOSTOR_NO_PROGRESS = "1"
```
