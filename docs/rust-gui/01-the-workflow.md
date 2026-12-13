---
title: The workflow
description: From picking a checkpoint to a live render, including engine caching, Python setup and multires options.
---

# The Rust GUI

`cargo run --release` with no arguments opens an egui window (`eframe 0.31`, OpenGL backend, 1360x860) for the whole workflow.

```text
pick a checkpoint ─► it is inspected (architecture, standard/multires, resolutions, step) ─► big button
   ─► missing ONNX files / TensorRT engines are exported and built in the background (log, progress bar, Cancel)
   ─► the model renders live in the same window
```

## The workflow

### 1. Model panel

Everything under `..\runs` and `..\models` is listed; **Browse** picks others. `tools\inspect_ckpt.py` reads the checkpoint without importing the training code and reports:

- architecture, and signature or conditioning dimensions
- multires, `res_set` and resolution
- `k_max`, base channels
- step, best validation PSNR
- parameter count and file size

### 2. Build

Missing ONNX files are exported (`tools\export_onnx.py`) and compiled to engines, with progress and **Cancel**.

Engines are **cached** at:

```text
engines\<run>__<checkpoint>\<weights>_k<K>_<precision>_r<res or dyn>.{onnx,engine,meta.json}
```

Each is stamped with the checkpoint size and mtime, the GPU name and the TensorRT version, and **rebuilt automatically** when any of them changes. See [engine cache layout](../rust-engine/07-engine-cache-layout.md).

### 3. View

Orbit with drag, dolly with the wheel, double-click to reset. Settings are saved to `impostor_gui.json` ([settings](02-controls-and-settings.md#settings-impostor_guijson)).

### 4. Python

Point **Python** at a Windows interpreter with torch and CUDA, **or** tick **Advanced > Run Python inside WSL** and give the interpreter as seen from WSL, for example `/mnt/d/project/.venv/bin/python`.

The WSL option shells out through `wsl.exe -d <distro> -e <python>` and converts `D:\x` to `/mnt/d/x`. **Test Python** (header bar) shows what was found.

### 5. Multires models

Multires models add extra controls:

- A **Target resolutions** list. Each ticked resolution is its own cached engine. **Add resolution** accepts any multiple of 8 up to the source resolution.
- Or **one dynamic-resolution engine**: tick *One dynamic-resolution engine* and set the smallest size (default 32). It renders any multiple of 8 chosen at run time.
- A **Multires target camera** panel with resolution (`T`), crop **Tight / Fit to zoom / Full frame** (`X`) and *loosen crop* (`,` `.`).

> [!NOTE]
> Ground truth, compare and error views are cropped identically to the network output.

## Next

- [Controls and settings](02-controls-and-settings.md)
- [Scene mode](03-scene-mode.md)
