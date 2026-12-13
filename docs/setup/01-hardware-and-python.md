---
title: Hardware and Python environment
description: The GPU and OS the project was developed on, and how to set up the Python environment.
---

# Hardware and Python environment

## Hardware and OS

The project was developed on **Windows 11 with an RTX 5070 Laptop GPU** (Blackwell, `sm_120`, 8 GB). Training is usually run inside **WSL2** (nvCOMP, CUDA graphs, a cooler CPU) and everything else on Windows.

Any NVIDIA GPU with enough VRAM works. Defaults are sized for 8 GB: `batch 8` and `--gpu_budget_gb 3`.

> [!IMPORTANT]
> **Blackwell (RTX 50-series) needs a PyTorch build with CUDA 12.8 or newer** and, for the Rust runtime, a CUDA Toolkit 12.8 or newer.

## Python environment

```powershell
python -m venv .venv                      # use a NEW venv on Windows
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

> [!WARNING]
> Create a **new** venv on Windows. The existing `venv` and `.venv` folders in the repository are WSL (Linux) venvs and will not activate on Windows.

`requirements.txt` pins: `Pillow`, `imageio`, `lpips`, `numpy`, `scipy`, `torch`, `torchvision`, `blosc2==4.14.1` (Python 3.11 or newer), `zstandard==0.25.0` and `nvidia-nvcomp-cu12==6.0.0.12`.

### What each feature needs

| Needed for | Packages |
|---|---|
| Any training, validation or viewer | `torch numpy scipy pillow`. The three training scripts import only these; `lpips` is optional and `zstandard` is for the cache |
| `--data_mode gpuzstd` | `zstandard` and `nvidia-nvcomp-cu12`. The version has **four** numbers. The converter does not need nvCOMP |
| ONNX export for the runtime | torch with CUDA (fp16 export), and optionally `onnxruntime`, which verifies the ONNX. The **dynamic** export self-check only runs if it is installed |
| `tools/bisect_trt.py` | `onnx`, plus `trtexec` from the TensorRT package |
| `objaverse_curator.py` | See [generating assets](../data-pipeline/01-generating-and-validating.md) |
| Blender | A Blender install. The curator takes `--blender <path>`, for example `D:\3D\blender.exe` |

### Environment used for the benchmarks

The numbers on the [results pages](../results/01-experiment-setup.md) were measured in:

| Component | Version |
|---|---|
| OS | WSL2, Linux venv |
| Python | 3.14 |
| PyTorch | 2.15.0 with CUDA 13.2 (`torch 2.15.0+cu132`) |
| Triton | 3.9 |
| GPU | RTX 5070 Laptop (`sm_120`, 8 GiB) |

## Next

- [Data location and Rust prerequisites](02-data-location-and-rust-prerequisites.md)
- [First-run checklist](03-first-run-checklist.md)
