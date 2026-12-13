---
title: Data location and Rust prerequisites
description: The data-root trap, WSL path conversion, and what to install before building the Rust runtime.
---

# Data location and Rust prerequisites

## Where the data lives (a trap)

> [!CAUTION]
> The scripts' default `--data_root` is `D:\project\renders`, but the curator writes to **`D:\project\assets2`**. Every document, the converter and the Rust runtime use `assets2`. **Always pass `--data_root D:\project\assets2`.**

Paths such as `D:\x\y` are converted to `/mnt/d/x/y` automatically when a script runs under Linux or WSL.

> [!TIP]
> Reading the renders through `/mnt/d` is slow (9p). With `--data_mode gpuzstd` only poses, calibration and validation assets are read from it, which is why that mode is the recommended WSL path. See [loading modes](../data-pipeline/02-loading-modes.md).

## Rust runtime prerequisites (Windows)

| Prerequisite | Notes |
|---|---|
| Rust (stable, MSVC target) and Visual Studio Build Tools (C++) | The `cc` crate compiles the C++ TensorRT shim |
| NVIDIA driver | Provides `nvcuda.dll`; `cudarc` loads it dynamically |
| CUDA Toolkit **12.8 or newer** (12.9 recommended) | Needed for `cuda_runtime_api.h` at build time and `nvrtc64_*.dll` at run time, because kernels are compiled at start-up with NVRTC. `CUDA_PATH` is set by the installer |
| TensorRT 10.x zip matching the CUDA major version | Developed and tested with TensorRT 10.16.1 and the "CUDA 12.0 to 12.9" package. For CUDA 13.x take the 13.x zip and change the `cudarc` feature `cuda-12080` to `cuda-13000` in `Cargo.toml` |
| Python with torch and CUDA | **Only** for the ONNX export, that is, for the GUI's "prepare" job |

### Build and run

```powershell
cd D:\project\impostor_trt
$env:TENSORRT_DIR = "C:\TensorRT-10.16.1.x"                  # folder with include\ and lib\
$env:PATH += ";$env:TENSORRT_DIR\lib;$env:TENSORRT_DIR\bin"  # DLLs: in bin\ for TensorRT >= 10.16, in lib\ before
cargo run --release                                          # no arguments = the GUI
```

### Build-time environment variables

These are read by `build.rs`.

| Variable | Effect |
|---|---|
| `TENSORRT_DIR` (or `TRT_DIR`) | Location of TensorRT |
| `CUDA_PATH` (or `CUDA_HOME`) | Location of the CUDA Toolkit |
| `TRT_LIB_SUFFIX` | Library suffix. Autodetected from `nvinfer_<N>.lib`; `_10` on Windows |
| `IMPOSTOR_NO_TRT=1` | Skip the shim. Good for `cargo check` only; the binary will not link |
| `IMPOSTOR_NO_PROGRESS=1` | Compile without TensorRT's `IProgressMonitor`: no build progress bar and no cancel |

## Next

- [First-run checklist](03-first-run-checklist.md)
- [The Rust GUI](../rust-gui/01-the-workflow.md)
