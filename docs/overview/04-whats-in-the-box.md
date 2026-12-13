---
title: What is in the box
description: The end-to-end pipeline, the components, the repository map and the current checkpoints.
---

# What is in the box

## The pipeline

```text
 Blender renders ──► validate / calibrate ──► .gzc GPU cache ──► train (PyTorch) ──► checkpoint (.pt)
 (assets2/assetN)    (calib_cache/*.json)     (gpu_cache/*.gzc)    3 architectures       model + EMA + opt
                                                                                              │
                              ┌───────────────────────────────────────────────────────────────┘
                              ▼
              export_onnx.py ──► ONNX ──► TensorRT engine ──► Rust viewer / GUI / scene mode
              (warp-based models only)     (strongly typed fp16)   (CUDA warp kernels + CUDA graph)
```

## Components

| Component | Files | Purpose |
|---|---|---|
| Data generation | `objaverse_curator.py`, `blender_render_asset.py`, `repair_renders.py` | Pick GLBs, render 60-ish views per asset (rgb / normal / depth / mask / pose) |
| Calibration + loading | `train_neural_impostor.py` (`Asset`, `ChunkStreamer`), `convert_gpu_cache.py`, `gzc_format.py`, `gpu_zstd_data.py` | Per-asset scale `R`, normal space, tight crop; three data-loading modes |
| Model 1 | `train_neural_impostor.py` | `ImpostorNet`: one U-Net that blends warped source views |
| Model 2 | `train_neural_texture_geometry.py` | `TextureGeometryNet`: encoder, asset signature, texture decoder + geometry decoder (still warp-fed) |
| **Model 3 (secondary research direction)** | `train_neural_texture_geometry_signature.py` | `Compositor`: **signature-only** encoder / decoders / upscaler, no warp |
| Training speed-ups | `cuda_graph_step.py` | The whole training step captured as two CUDA graphs |
| Inspection | `test_neural_impostor.py`, `view_impostor_3d.py`, `view_montage.py`, `view_normal_montage.py` | Python viewers and metric reports |
| Runtime | `impostor_trt/` | Rust GUI + viewer + scene mode, CUDA kernels, TensorRT shim, ONNX export tools |

## Repository map

```text
D:\project
├── README.md                                   the full project README
├── requirements.txt                            Python dependencies (see 7.2)
├── train_neural_impostor.py                    MODEL 1 + shared library (data, warp, losses, metrics, training helpers)
├── train_neural_texture_geometry.py            MODEL 2 (imports everything shared from the impostor script)
├── train_neural_texture_geometry_signature.py  MODEL 3, secondary research direction (imports the shared pieces too)
├── train_neural_texture_geometry_legacy.py     the original "Project Unrasterize" script (history; see 5.9)
├── cuda_graph_step.py                          optional CUDA-graph training step (--cuda_graph)
├── gpu_zstd_data.py  gzc_format.py             --data_mode gpuzstd: GPU-resident zstd store + .gzc container format
├── convert_gpu_cache.py                        renders -> .gzc cache converter (self-checking, low priority workers)
├── impostor_cache.py                           byte-plane packing shared by the cache code (+ an older Blosc2 layout)
├── bench_cache.py  bench_gpu_decode.py         the benchmarks that led to the .gzc design (4.10)
├── objaverse_curator.py                        GUI: review Objaverse GLBs, send approved ones to Blender
├── blender_render_asset.py                     headless Blender renderer (run with Blender's Python)
├── repair_renders.py                           fix renders made by the old renderer (flipped rows, bad background depth)
├── test_neural_impostor.py                     tk viewer + headless metric reports for checkpoints
├── view_impostor_3d.py                         original browser-based live viewer (reference for the Rust viewer)
├── view_montage.py  view_normal_montage.py     tiny tk viewers for rgb / normal renders
├── render_rotation.py  diagnose_render.py      LEGACY inference demo / debug script for the old pipeline (stale, see 5.9)
├── trig_calculator.py                          unrelated utility
├── assets2/                                    the training renders: assetN/view_XX_{rgb,normal,mask}.png, _depth.npy, _pose.json
├── renders/  renders.zip  renders (2).zip      an older render folder + archives (the scripts' default --data_root, see 7.3)
├── gpu_cache/                                  <asset>.gzc files written by convert_gpu_cache.py
├── runs/impostor/                              output of train_neural_impostor.py (calib_cache/, checkpoints, samples/)
├── runs/poc/                                   legacy checkpoints of the old script
├── models/                                     exported checkpoints (see "Current checkpoints" below)
├── poc_signature.pt                            a baked per-asset signature file from the legacy script
├── rotation_frames/ rotation_frames2/          output of render_rotation.py
├── glbs/                                       source meshes (git-ignored)
└── impostor_trt/                               Rust + TensorRT + CUDA runtime (section 10)
    ├── Cargo.toml  build.rs  csrc/trt_shim.cpp
    ├── src/{main,gui,prep,settings,session,viewer,scene,sr_plan,pipeline,asset,geom,trt,tools}.rs  src/kernels.cu
    ├── src/gui/scene_ui.rs  src/pipeline/scene_gpu.rs      scene mode: world + planning (scene.rs) and its GPU side (9.3.1)
    ├── src/dlss/                               optional DLSS Super Resolution backend (`--features dlss`, Windows + RTX; WIP, 9.3.1)
    ├── tools/{export_onnx,archs,inspect_ckpt,dump_reference,bisect_trt}.py
    ├── engines/                                ONNX files, TensorRT engines, <name>.meta.json (cache, regenerable)
    ├── refs/frame0/                            a frozen PyTorch frame for `check`
    ├── impostor_gui.json                       GUI settings
    ├── README.md  DYNAMIC_RESOLUTION.md        the runtime's own notes (this documentation summarises and extends them)
```

> [!NOTE]
> The `(x.y)` references in the tree are section numbers of the [full README](../../README.md). `history/`, `.VSCodeCounter/` and the `venv` / `.venv` folders are tooling or working data. The two venvs are **Linux (WSL)** virtual environments, not Windows ones.

## Current checkpoints

Read from the checkpoints' stored `step`, `best` and `args`. Other `.pt` files in `models/` are older experiments and are not covered by this documentation.

| File | Architecture | Multires | Steps | Best validation `psnr_fg` seen in training |
|---|---|---|---|---|
| `models/co1impostor_s50k_a60_r2.pt` | `co1impostor` (Model 1), `ImpostorNet` | yes (`64,96,128,192,256`, `p_loose 0.3`) | 50,000 | 26.49 dB |
| `models/co2texgeo_s50k_a60_r1.pt` | `co2texgeo` (Model 2), `TextureGeometryNet` (`signature_dim 512`, `cond_dim 128`, `view_freqs 4`) | yes (same set) | 50,000 | 25.56 dB |
| `models/co3signature_s70k_a60_r1.pt` | `co3signature` (Model 3), `Compositor` (`signature_dim 512`, `low_res 64`, 256 px output) | no | 70,000 | 14.19 dB (from the engine metadata) |

The first two were trained with the same data and settings (seed 0, K = 3, 256 px, batch 8, `--data_mode gpuzstd`, `--compile`, no CUDA graph; full list in [12.1](../../README.md#121-experiment-setup)) and **both wrote to the same `--out_dir`, `runs/t1_s50k_a60`**. That folder therefore holds the shared calibration cache, and the second run's `samples/` montages overwrote the first run's (see [12.7](../../README.md#127-figures-and-qualitative-results)).

> [!NOTE]
> **The signature model (Model 3) now has checkpoints.** The one with a built engine is `models/co3signature_s70k_a60_r1.pt` (70,000 steps, best validation `psnr_fg` 14.19 dB, the weakest of the three). Its runtime path is decode-only ([runtime path](../asset-signature/03-runtime-path.md)).

### Checkpoint naming convention

`<model ID>_s<steps>k_a<assets>_r<revision>`, for example `co1impostor_s50k_a60_r2`. Model IDs are defined in the [Introduction](01-introduction.md#model-ids); five older checkpoints may still exist under their old names, listed there.

| Part | Meaning |
|---|---|
| model ID | `co1impostor`, `co2texgeo` or `co3signature` (these replace the old prefixes: none, `u_` and `s_`) |
| `s50k` | step count: 50 thousand steps |
| `a60` | total asset count, train + validation (62 folders minus the 2 flagged ones = 60 usable) |
| `r1`, `r2` | revision: the first, second, ... iteration of that configuration |
