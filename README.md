# Project Unrasterize — neural view synthesis of 3D assets

Train small neural networks that render a 3D object **from any camera direction without a mesh, a texture or a rasterizer**,
and run them live on a GPU with a Rust + TensorRT + CUDA engine.

Everything the networks learn from is a set of multi-view renders of an asset (RGB, world normals, z-depth, mask, camera
pose). Everything they produce is a **G-buffer** for a new camera: `rgb`, world-space `normal`, `alpha` and `depth`.

> **Primary research direction: Co6Funcnet, the function-set model** (section 6c). **Design only: nothing in 6c is implemented, trained or measured yet.** It extends the warp-based Model 1 with exact, resolution-independent curves (the outline and the major interior components of the object) that are given as inputs for the source views and predicted for novel views, and that are used algorithmically to sharpen edges above the 256 px native resolution. The first step is a small curve-only test model, `fu7functest` (6c.7).
>
> **Secondary research direction: the asset-signature model** (`train_neural_texture_geometry_signature.py`, section 6), formerly the primary direction. It stays in the repository and is documented below, but it is no longer the focus.
> The other two architectures are warp-based models that sit on the same data pipeline. They are the baselines and stepping
> stones that tell us how much the signature model has to learn on its own.
>
> **Work in progress:** the signature model's **training is still in development** and its inference side is only partly done: a decode-only Rust/TensorRT path now exists (6.6), without scene mode. Checkpoints exist but validate poorly so far (best `psnr_fg` 14.19 dB for `co3signature_s70k_a60_r1`, against 26.49 dB for Model 1; 12.2).
> Its architecture, losses and PyTorch scripts are documented as they exist today (sections 5.3, 6). Only its parameter count, benchmark timings
> and that one stored validation figure are reported (12.2, 12.5).
>
> **Engineering direction: refinement stages M4 and M5** (section 6b), planned alongside the research directions above. Where Model 3 asks *whether a 512-number code can replace the source views*, M4 and M5 ask *how to make the proven warp-based Model 1 look sharp and detailed at screen sizes above its 256 px cap*, as cheaply as the scene renderer allows. **Design only: nothing in 6b is implemented, trained or measured yet.**

## Demo Videos (current)
Video showing past scene representation: https://www.youtube.com/watch?v=mvlTu_DMaM8

Video showing single object rendered by Model 1: https://www.youtube.com/watch?v=E0vxXI5CKW4

## Model IDs

Every model has an ID of the form `<category><number><word>`: a two-letter category code, the model's global number, and a unique word. Checkpoints are named `<model ID>_s<steps>k_a<assets>_r<revision>`, for example `co1impostor_s50k_a60_r2`.

| ID | Category | Formerly | Architecture string in the exporter | Status |
|---|---|---|---|---|
| `co1impostor` | `co`: core view synthesis | Model 1 | `impostor` | trained, exported |
| `co2texgeo` | `co`: core view synthesis | Model 2 | `texgeo` | trained, exported |
| `co3signature` | `co`: core view synthesis | Model 3 | `signature` | training in development (secondary research direction) |
| `co6funcnet` | `co`: core view synthesis | none | none yet | design only, primary research direction (6c) |
| `fu7functest` | `fu`: function-only model | none | none yet | design only, the viability test of `co6funcnet` (6c.7) |
| `re4edge` | `re`: resolution enhancement | M4 | none yet | design only, no training script |
| `re5detail` | `re`: resolution enhancement | M5 | none yet | design only, no training script |

The IDs are used for checkpoints, tables and headings. Running text and section titles still say "Model 1/2/3" and "M4/M5" as shorthand for the IDs above. The category `fu` marks a function-only model: it works on curves, not pixels, and cannot render an object by itself.

**Legacy checkpoint names.** Five older checkpoints in `models/` are kept under their old names so that other tools that load them by filename keep working. For these five only, the old name may still appear on disk (and in tool output, engine cache folders and `.meta.json` files). Treat both names as the same checkpoint:

| Old name on disk | Current name (use this in docs and new work) |
|---|---|
| `s10k_a60_r1` | `co1impostor_s10k_a60_r1` |
| `s19k_a60_r1` | `co1impostor_s19k_a60_r1` |
| `s50k_a60_r1` | `co1impostor_s50k_a60_r1` |
| `s50k_a60_r2` | `co1impostor_s50k_a60_r2` |
| `u_s50k_a60_r1` | `co2texgeo_s50k_a60_r1` |

Every new checkpoint uses the new convention only.

## Project status

| Area | Status (every component is still being improved) |
|---|---|
| Data generation, calibration, `.gzc` cache, the three loading modes | Functional; under continued refinement |
| `co1impostor` (Model 1): training, validation, ONNX/TensorRT export, Rust runtime | Functional (checkpoint `co1impostor_s50k_a60_r2`); evaluation and tuning ongoing |
| `co2texgeo` (Model 2): training, export, Rust runtime | Trained and exported (checkpoint `co2texgeo_s50k_a60_r1`); runtime benchmarked (12.6); further evaluation and parity check **work in progress** |
| **`co6funcnet` (Co6Funcnet, primary research direction)** | **Planned, design only** (6c): nothing implemented. Needs a mesh-derived curve export in the render pass; the first step is the curve-only test model `fu7functest` with pass/fail gates (6c.7) |
| **`fu7functest` (Fu7Functest, viability test of Co6Funcnet)** | **Implemented** (6c.7): runtime timed (12.6); edge quality not reported. Curves in, curves out, no rgb; needs the same mesh-derived curve export as Co6Funcnet |
| **`co3signature` (Model 3, secondary research direction)** | **Work in progress**: architecture and scripts implemented; training, evaluation and diagnostics are in development; decode-only Rust/TensorRT runtime implemented (orbit viewer; no scene mode, timings in 12.6, parity WIP) |
| Dedicated benchmark section (multi-seed, three-model comparison, generalisation gap) | **Work in progress** (12.8) |
| Scene mode: render-on-demand, sprite cache, pass budget, per-object LOD (9.3.1) | Implemented; not yet benchmarked (12.6) |
| Scene mode: DLSS Super Resolution (`sr_plan.rs`, `dlss/`) | **Work in progress**: planning logic and Streamline backend exist, not wired into scene mode, disabled by default (9.3.1) |
| **`re4edge` (M4): edge refiner (engineering direction)** | **Planned, design only** (6b.4): nothing implemented. Edges up to 256 px need no new data; edges above 256 px need 1024 px mask and depth renders |
| **`re5detail` (M5): RGB detail refiner (engineering direction)** | **Planned, design only** (6b.5): nothing implemented. Needs 1024 px re-renders of the assets and a detail-band cache |
| Figures | **Work in progress** |

Section 12 holds the results available today: the two current checkpoints and the benchmark timings of all three architectures. This is an active research project: **no component is considered final**, and work to improve the data pipeline, all three models, the inference engine and the GUI is ongoing. Everything not yet measured is marked **WIP**. The full list is in 13.

---

## Positioning: how this differs from NeRF and 3D Gaussian Splatting

This section states what the three models here are, what they are not, and where they stand against NeRF and 3D Gaussian Splatting (3DGS). It is deliberately conservative: **nothing in this repository has been benchmarked against NeRF or 3DGS**, so every statement about those methods below comes from the public literature and general knowledge, not from our own runs. Statements about our models come from sections 5, 6 and 12 and are marked WIP where not measured.

### The one-paragraph version

NeRF and 3DGS **fit one scene at a time**: given posed photos, they optimise a representation (an MLP / feature grid, or millions of Gaussians) that reproduces that scene, and the result is a scene-specific model. This project trains **one network that is shared by all assets**, then renders a *new* asset without any per-asset optimisation. Models 1 and 2 do this by warping nearby source views using their depth and having a small network blend them (view interpolation with explicit geometry). Model 3 tries to go further and replace the sources with a 512-number code. That makes our problem **different, and in one respect easier, than what NeRF/3DGS solve**: Models 1 and 2 are given ground-truth depth and normals for their source views, which NeRF/3DGS must recover from RGB alone.

### What each approach takes in, stores and produces

| | NeRF (vanilla and fast variants) | 3D Gaussian Splatting | `co1impostor` / `co2texgeo` (warp-based) | `co3signature` (WIP) |
|---|---|---|---|---|
| What is learned | one scene per optimisation run | one scene per optimisation run | one network for all assets | one network for all assets |
| Training input | posed RGB images of the scene (geometry is recovered) | posed RGB images, usually plus an SfM point cloud | multi-view renders **with** depth, normals, mask and pose (from Blender) | the same data |
| Input at render time | the trained scene model | the trained Gaussians | K source views (rgb, normals, depth) of the asset + target camera | a 512-d asset code + a 16-d viewpoint |
| Per-asset storage | network / grid weights (from about a megabyte to tens of MB) | typically tens to hundreds of MB per scene | the source views: about 88 MiB uncompressed for a 118-view asset at 256 px (4.8); compressed size in the `.gzc` cache is WIP | 512 numbers (2 KiB in fp32), **if it works** |
| Cost to add a new asset | minutes to hours of optimisation | minutes of optimisation | **no training**; needs a Blender render pass + calibration (3.4) | **no training**; needs one encoder pass (`--mode bake`) |
| Output | RGB (and depth), appearance baked with the capture lighting | RGB (and depth), appearance baked with the capture lighting | **G-buffer**: rgb, world normal, alpha, depth | the same G-buffer |
| Scene scope | whole scenes, including unbounded real captures | whole scenes, including unbounded real captures | **single objects**, camera at about 2.5 R (runtime range 1.6 to 4 R) | single objects, fixed 2.5 R |
| Rendering primitive | volume rendering (ray marching) | depth-sorted rasterisation of Gaussians | CUDA warp + a small U-Net (TensorRT) producing a 2D sprite | a decoder producing a 2D sprite |

### Where our approach differs in kind

1. **Amortised versus per-scene.** The defining difference. NeRF/3DGS pay an optimisation cost for every scene and get very high fidelity on that scene. We pay one training cost (about 42.5 minutes for the Model 1 run, 12.5) and then pay nothing per asset. The price is that quality on an unseen asset is bounded by what a small shared network can do.
2. **We are given geometry.** The data pipeline produces exact depth, normals and masks (4.1). Models 1 and 2 use them at runtime. This is a real advantage in difficulty and the reason they can be so small (0.42 M and 0.92 M parameters). NeRF/3DGS need only RGB and poses. A fair statement is *"image-based rendering with learned blending on synthetic data with perfect geometry"*, not *"a mesh-free NeRF replacement"*. The opening description ("without a mesh, a texture or a rasterizer") is accurate in that no mesh or texture is stored or rasterised, but Models 1 and 2 still depend on depth maps, which are geometry.
3. **G-buffer output instead of baked radiance.** We output normals, alpha and depth, so the engine can light the object itself (scene mode shades with the predicted normals, 9.3). Our renders use bright, shadow-free lighting (4.1), so there is no baked-in shadow to fight. Vanilla NeRF/3DGS bake the capture lighting into view-dependent colour; relightable variants exist but are separate research lines and are not what is being compared here.
4. **Object sprites, not scene reconstruction.** Our output is a 2D sprite per object, composited by depth. This is cheap and fits a conventional scene (and LOD, 10.7), but it is a billboard approximation for far objects, has no shadows, and cannot reproduce parallax inside a sprite that the cached view does not contain (9.3). NeRF/3DGS render a true 3D representation from any camera inside their capture region.
5. **Both families are static.** None of the three models, nor vanilla NeRF/3DGS, handles animation or deformation.

### Speed and quality: what can and cannot be said

* **Speed (measured, Model 1 only).** The TensorRT engine runs the Impostor model at **2.25 ms GPU / 404 fps wall at 256 px** on an RTX 5070 Laptop GPU (12.6), with the network being 95% of the frame. 3DGS is known for real-time rendering of full scenes at high resolution on desktop GPUs, so the two are in the same general territory, but **the workloads differ** (a 256 px object sprite versus a full-frame scene), so we do not claim to be faster or slower. Vanilla NeRF is far slower to render; fast variants (hash grids and similar) close much of that gap.
* **Quality (not comparable).** Our headline number is **26.03 dB foreground PSNR on three held-out assets at 256 px** for Model 1 (12.2), against a 21.95 dB non-learned warp-blend baseline. NeRF/3DGS papers report PSNR on their own benchmark scenes (on the order of 30+ dB for synthetic object scenes and the high 20s for real unbounded scenes, per the original papers, not re-measured here). Those numbers are **per-scene fits evaluated on held-out views of the same scene**, at different resolutions and with different masking. Ours measure **generalisation to assets never seen in training**, foreground only. The two kinds of number must not be compared directly, and we make no claim of matching NeRF/3DGS fidelity.
* **Closest relatives.** Models 1 and 2 are in the spirit of learned image-based rendering (IBRNet-style blending of warped neighbours) rather than NeRF/3DGS. Model 3 is in the spirit of feed-forward / amortised 3D approaches that map a few images to a representation in one pass, at a much smaller scale than the published ones. A proper literature comparison against those methods is not done.

### The three models side by side

Parameter counts, speeds and PSNR values are the ones reported in sections 5 and 12. "WIP" means not measured yet. Co6Funcnet (6c) is design only and is not in this table.

| | `co1impostor` (Model 1) | `co2texgeo` (Model 2) | `co3signature` (Model 3, WIP) |
|---|---|---|---|
| Idea | warp neighbouring views with their depth, learn the blend and the hole fill | same warp, plus an asset code and separate texture / geometry decoders | encode the asset into one 512-d code, decode any view from code + camera |
| Parameters | 0.42 M | 0.92 M | 49.77 M |
| Needs source views at runtime | yes | yes | no (code only) |
| Needs ground-truth depth at runtime | yes (warp) | yes (warp) | no |
| Held-out `psnr_fg` | 26.03 dB at step 50,000 (best seen 26.49) | 25.56 dB best seen; step-50,000 value WIP | 14.19 dB best seen (`co3signature_s70k_a60_r1`, step 70,000) |
| GPU time at 256 px (TensorRT, per-model benchmark, 12.6) | 2.33 ms (0.45 ms `--fast`) | 2.62 ms | 0.94 ms |
| Training step (bench) | 54 ms | 74 ms | 63 ms |
| Runtime / multires / LOD | yes / yes / yes | exportable (`texgeo`) / yes / yes | decode-only engine, no scene mode / no / no |

### Advantages and disadvantages of each approach

**`co1impostor` (Model 1; the strongest measured result today)**

| Advantages | Disadvantages |
|---|---|
| Smallest and fastest: 0.42 M parameters, 2.25 ms GPU per 256 px frame in TensorRT, which makes many-object scenes plausible | Quality is capped by the warp: depth errors, occlusions and holes in the source views flow straight into the output (the hole slot only paints what no source sees) |
| Beats the non-learned warp blend by +4.09 dB `psnr_fg` on held-out assets, so the learning adds measurable value over plain reprojection | Needs the source views, depth and normals of every asset in VRAM at run time (about 88 MiB uncompressed per 118-view asset at 256 px, 4.8), so per-asset storage is large |
| No per-asset training; new assets only need renders and calibration | Needs dense, calibrated multi-view data with ground-truth depth (Blender), which real photographs do not provide |
| Multires and dynamic-resolution engine give per-object LOD (10.7) | Fixed camera distance in training (2.5 R); no learned asset prior to fall back on when sources are poor |
| Cheapest to train (about 42.5 minutes for 50,000 steps in the real run) | Evidence is one seed and three held-out assets, so the 26 dB figure is noisy (6.4) |

**`co2texgeo` (Model 2)**

| Advantages | Disadvantages |
|---|---|
| Splits appearance (texture decoder: rgb, alpha) from shape (geometry decoder: normal, depth), which is cleaner for relighting and for diagnosing which part fails | Not shown to beat Model 1 so far: its best validation `psnr_fg` (25.56 dB) is below Model 1's best (26.49 dB), with a single seed and three assets, so this is weak evidence either way |
| Asset-level and view-level conditioning (signature + Fourier view embedding, FiLM at every stage) is a stepping stone towards Model 3 | About 2.2x the parameters and a slower training step (74 ms vs 54 ms) for no demonstrated quality gain yet |
| Same runtime path as Model 1 (exportable as `texgeo`) | Its "signature" is only a conditioning vector on top of the full warp, so it carries none of Model 3's storage or generalisation benefits |
| | Final-step training validation and parity check are WIP; runtime benchmark in 12.6 |

**`co3signature` (Model 3; secondary research direction, work in progress)**

| Advantages (by design, **not yet demonstrated**) | Disadvantages and open risks |
|---|---|
| Asset storage would be about 2 KiB (512 numbers) instead of tens of MB of source views | Checkpoints exist but validate far below Model 1 and below the warp-blend baseline (best `psnr_fg` 14.19 dB vs 26.49 dB and 21.95 dB), with no diagnostics yet (12.2, 12.4); the runtime is decode-only with no scene mode (6.6) |
| Decode cost would not depend on geometric complexity, and no depth or source images are needed at run time | 49.77 M parameters trained on only 57 assets: whether a 512-d code generalises to unseen assets rather than memorising training ones is **the open question** (6.4); the first stored validation figure (12.2) is poor, which fits a generalisation problem but has not been diagnosed |
| Encode once, decode per view (`encode` / `decode` split, `--mode bake`) | A fixed-size code will probably lose fine texture and thin geometry compared with the warp models, which copy detail directly from the source pixels (a hypothesis, not a measurement) |
| Closest in spirit to amortised / feed-forward 3D methods, so it is the route to a compact neural asset format | Fixed output resolution (64 px decoders + upscaler, no multires), low-resolution normals and alpha, no distance in the viewpoint vector (6.4) |
| | Train / bake mismatch: the signature averages 3 bracketing views in training but all views when baked |

### What we do not claim

* We do not claim to match or beat NeRF or 3DGS in visual quality, in speed, or in generality. Those methods reconstruct real, unbounded scenes from photographs; ours render single synthetic objects from a calibrated Blender dataset.
* We do not claim Model 2 improves on Model 1, or that Model 3 works. The first is unmeasured beyond one seed, the second validates far below Model 1 so far (12.2).
* We do not claim the Model 1 PSNR is comparable with published NeRF/3DGS numbers (different task, resolution, masking and evaluation).
* A direct comparison would need a shared protocol: the same objects and held-out views, NeRF and 3DGS fitted per asset on the same RGB renders, and PSNR / SSIM / LPIPS plus render time and per-asset storage reported for all of them. That is part of the planned benchmark section (12.8) and is not done.

---

## Table of contents

1. [What is in the box](#1-what-is-in-the-box)
2. [Repository map](#2-repository-map)
3. [Core concepts and conventions](#3-core-concepts-and-conventions)
4. [The data pipeline](#4-the-data-pipeline)
5. [The three model architectures](#5-the-three-model-architectures)
6. [Secondary research direction: the asset signature](#6-secondary-research-direction-the-asset-signature)
6b. [Engineering direction: refinement stages M4 and M5](#6b-engineering-direction-refinement-stages-m4-and-m5)
6c. [Primary research direction: Co6Funcnet, the function-set model](#6c-primary-research-direction-co6funcnet-the-function-set-model)
7. [Setup](#7-setup)
8. [Training workflows (end to end)](#8-training-workflows-end-to-end)
9. [The Rust GUI](#9-the-rust-gui)
10. [The Rust + TensorRT + CUDA + ONNX inference engine](#10-the-rust--tensorrt--cuda--onnx-inference-engine)
11. [Verification, benchmarking and troubleshooting](#11-verification-benchmarking-and-troubleshooting)
12. [Results](#12-results)
13. [Status, limitations and repository hygiene](#13-status-limitations-and-repository-hygiene)
14. [Glossary](#14-glossary)
15. [Authorship and AI assistance](#15-authorship-and-ai-assistance)

**Where to start, by role**

| You want to... | Read |
|---|---|
| Understand the idea and the three models | sections 1, 3, 5, 6 |
| See how Model 1 is meant to reach sharp, high-resolution objects in scene mode (planned) | section 6b |
| See the primary research direction (exact curve sets for sharper edges above 256 px, planned) | section 6c |
| See how this differs from NeRF / 3D Gaussian Splatting, with pros and cons of each model | [Positioning](#positioning-how-this-differs-from-nerf-and-3d-gaussian-splatting) |
| Train a model | sections 7, 8, 4.5, 5.6 |
| Add new assets / understand the data | sections 3, 4 |
| Run a trained model live (GUI) | sections 7.4, 9 |
| Work on the inference engine (CUDA / TensorRT / ONNX) | section 10, then 11 |
| Fill in the results | section 12 |

---

## 1. What is in the box

```
 Blender renders ──► validate / calibrate ──► .gzc GPU cache ──► train (PyTorch) ──► checkpoint (.pt)
 (assets2/assetN)    (calib_cache/*.json)     (gpu_cache/*.gzc)    3 architectures       model + EMA + opt
                                                                                              │
                              ┌───────────────────────────────────────────────────────────────┘
                              ▼
              export_onnx.py ──► ONNX ──► TensorRT engine ──► Rust viewer / GUI / scene mode
              (warp-based models only)     (strongly typed fp16)   (CUDA warp kernels + CUDA graph)
```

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

---

## 2. Repository map

```
D:\project
├── README.md                                   this file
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
├── models/                                     exported checkpoints: co1impostor_s10k_a60_r1, co1impostor_s19k_a60_r1, co1impostor_s50k_a60_r1, co1impostor_s50k_a60_r2, co2texgeo_s50k_a60_r1, co3signature_s70k_a60_r1   (the five older ones may still exist under their old names, see Model IDs)
├── poc_signature.pt                            a baked per-asset signature file from the legacy script
├── rotation_frames/ rotation_frames2/          output of render_rotation.py
├── glbs/                                       source meshes (git-ignored)
└── impostor_trt/                               Rust + TensorRT + CUDA runtime (section 10)
    ├── Cargo.toml  build.rs  csrc/trt_shim.cpp
    ├── src/{main,gui,prep,settings,session,viewer,scene,sr_plan,pipeline,asset,geom,trt,tools}.rs  src/kernels.cu
    ├── src/gui/scene_ui.rs  src/pipeline/scene_gpu.rs      scene mode: world + planning (scene.rs) and its GPU side (9.3.1)
    ├── src/dlss/                               optional DLSS Super Resolution backend (`--features dlss`, Windows + RTX; **WIP**, 9.3.1)
    ├── tools/{export_onnx,archs,inspect_ckpt,dump_reference,bisect_trt}.py
    ├── engines/                                ONNX files, TensorRT engines, <name>.meta.json (cache, regenerable)
    ├── refs/frame0/                            a frozen PyTorch frame for `check`
    ├── impostor_gui.json                       GUI settings
    ├── README.md  DYNAMIC_RESOLUTION.md        the runtime's own notes (this README summarises and extends them)
```

`history/`, `.VSCodeCounter/` and the `venv` / `.venv` folders are tooling or working data. The two venvs are **Linux (WSL)** virtual
environments, not Windows ones.

**Current checkpoints** (read from the checkpoints' stored `step`, `best` and `args`). Other `.pt` files in `models/` are older experiments and are not covered by this document.

| File | Architecture | Multires | Steps | Best validation `psnr_fg` seen in training |
|---|---|---|---|---|
| `models/co1impostor_s50k_a60_r2.pt` | `co1impostor` (Model 1), `ImpostorNet` | yes (`64,96,128,192,256`, `p_loose 0.3`) | 50,000 | 26.49 dB |
| `models/co2texgeo_s50k_a60_r1.pt` | `co2texgeo` (Model 2), `TextureGeometryNet` (`signature_dim 512`, `cond_dim 128`, `view_freqs 4`) | yes (same set) | 50,000 | 25.56 dB |
| `models/co3signature_s70k_a60_r1.pt` | `co3signature` (Model 3), `Compositor` (`signature_dim 512`, `low_res 64`, 256 px output) | no | 70,000 | 14.19 dB (from the engine metadata) |

Both were trained with the same data and settings (seed 0, K = 3, 256 px, batch 8, `--data_mode gpuzstd`, `--compile`, no CUDA graph; full list in 12.1) and **both wrote to the same `--out_dir`, `runs/t1_s50k_a60`**.
That folder therefore holds the shared calibration cache, and the second run's `samples/` montages overwrote the first run's (see 12.7).
**Checkpoint naming convention:** `<model ID>_s<steps>k_a<assets>_r<revision>` (model IDs are defined in the Model IDs section at the top; five older checkpoints may still exist under their old names, listed there).

| Part | Meaning |
|---|---|
| model ID | `co1impostor`, `co2texgeo` or `co3signature` (these replace the old prefixes: none, `u_` and `s_`) |
| `s50k` | step count: 50 thousand steps |
| `a60` | total asset count, train + validation (62 folders minus the 2 flagged ones = 60 usable) |
| `r1`, `r2` | revision: the first, second, ... iteration of that configuration |

**The signature model (Model 3) now has checkpoints**; the one with a built engine is `models/co3signature_s70k_a60_r1.pt` (70,000 steps, best validation `psnr_fg` 14.19 dB, the weakest of the three). Its runtime path is decode-only (6.6).

---

## 3. Core concepts and conventions

These conventions are shared by all three models, the data tools and the Rust runtime. Most "mysterious" bugs in this
project have been convention mismatches, so this section is worth reading once.

### 3.1 The dataset on disk

One folder per asset (`assets2/asset1`, `asset2`, ...). Per view `XX` (two digits, zero padded):

| File | Content |
|---|---|
| `view_XX_rgb.png` | beauty render, bright shadow-free lighting on a white background |
| `view_XX_normal.png` | normals encoded `(n + 1) / 2`. World space, **or camera space**: the validator detects which (3.4) |
| `view_XX_depth.npy` | float32 `[H, W]` **z-depth** in world units. Background is exactly `1e10`. Origin top-left |
| `view_XX_mask.png` | 8-bit foreground mask (0 / 255) |
| `view_XX_pose.json` | `{"vec": [16 floats], "seven_points_px": [...]}` |

`pose["vec"]` (written by `blender_render_asset.py`): `[0:4]` sin/cos of azimuth and elevation, **`[4:7]` camera forward direction
(world)**, **`[7:10]` camera position divided by the scene radius**, `[10:16]` zero padding. Only `[4:10]` is used by training.
The renderer also writes `seven_points_px` (an older keypoint feature from the legacy script) which the current code ignores.

The Blender script normalises every asset to a fixed unit bounding radius and centres it at the origin before placing the camera,
so tiny props and building-scale assets share the same framing. The view directions follow a **Fibonacci sphere** distribution
(the script docstring describes 60 views per mesh, but the count is the `--n_views` flag; the current assets have on the order of 120 views, e.g. `asset17` has 118 kept views after pole views are dropped).

### 3.2 Camera model and units

| Convention | Value |
|---|---|
| Camera frame | Blender: looks down **-Z**, **+Y up**, **+X right**. Roll comes from world +Z as up |
| World up | +Z. Cameras exactly on a pole have an undefined roll and are dropped (`keep = False`) |
| Camera distance | always **2.5 R** from the origin for every training render |
| Field of view | `2 * asin(1.15 / 2.5)` = **54.8 deg** (0.95599 rad), square frame. Override with `--fov_deg` |
| `R` | per-asset scale, **not stored by the renderer**. Recovered by cross-view reprojection (3.4). All depths are divided by `R`, so everything downstream is in "R units" |
| Depth | z-depth (not ray length), stored as fp16 `depth / R`; **mask = (depth > 0)** |
| Rotation matrix | columns = camera x, y, z axes in world, so `world = rot * cam + pos` |
| Default resolution | 256 px (`--resolution`, must be divisible by 8). The renders are produced at the resolution you choose in the curator/renderer; the loader resizes if they differ |

The Python camera maths is `camera_axes`, `focal_px`, `Geom`/`Cam` in `train_neural_impostor.py`. The Rust runtime re-implements it in
`geom.rs` and `kernels.cu`; a parity test (`impostor_trt check`, section 11.1) keeps them honest.

### 3.3 Views and the leave-one-out task

For every training sample the dataset picks a **target view** `t` (a real render, which is the ground truth) and removes it from the pool.
From the remaining views it selects the **K source views that bracket the target direction**:

1. `ConvexHull` of the unit camera directions = a **spherical Delaunay triangulation** (`select_views`).
2. Solve `q = w @ A` for each triangle (rows of `A` = vertex directions), take the triangle that maximises `min(w)` (the one that contains `q`),
   clip and normalise the barycentric weights.
3. `K = 3`: the triangle's vertices. `K = 6` (`--k_max 6`): plus the three vertices opposite across each edge, with barycentric weight 0 (and `valid = False` if no
   distinct vertex exists). `--p_extra` is the probability that a batch uses all 6.

So the task is *"render the held-out direction `t` from the nearby views"*. At validation the same task is applied to **held-out assets** the
network never trained on. The Rust viewer reproduces both modes (free orbit, and "hold-out" which removes the snapped view from the pool).

### 3.4 Calibration and validation (`Asset`)

`Asset.calibrate` runs once per asset and is cached in `<out_dir>/calib_cache/<asset>.json` (`R`, `normal_space`, `half_ext`, `report`):

1. **Look-at point**: least-squares intersection of all camera rays; the residual flags assets whose cameras do not converge (`--pose_resid_max 0.05`).
2. **Scale `R`**: start from the median foreground depth over the distance to the look-at point, then grid-search `R` (49 log-spaced values, then a +-8% refinement
   with 17 values) minimising the **cross-view reprojection depth error** (mean over view pairs of the 40th percentile error).
   Flag if above `--reproj_err_max 0.05`.
3. **Normal space**: compare the median angle between matched surface points' normals under the "world space" and "camera space" hypotheses. The better one wins; both above 25 deg flags the asset.
4. **Sanity**: foreground fraction in (0.005, 0.8), depth/mask disagreement below 2% of pixels, at least `--min_views 20` views.
5. **Tight crop** `half_ext`: the largest foreground distance from the image centre over all kept views (+0.5 px, 3% margin), in tangent units. Used by `--multires`.

`python train_neural_impostor.py --mode validate` runs this for every asset and writes `validation_report.json`. **Flagged assets are skipped in
training** unless `--no_filter` is given. In the current engine metadata `asset44` and `eevee_test` are flagged.

### 3.5 The non-learned warp (shared by models 1 and 2)

Before any network runs, `warp_sources_cam` (PyTorch, under `no_grad`; re-implemented as CUDA kernels in the runtime) turns the K source views into
per-pixel inputs in the **target camera**:

1. **Forward splat**: unproject each source depth map, transform to the target camera, z-buffered scatter (`scatter_reduce amin`) into the target grid.
2. **Close small holes**: `max_pool` on `-depth` (3x3), `hole_iters` passes (default 2; more for tight crops of small objects).
3. **Fuse**: `min` over the K views gives a target depth map `d0` (`valid_t` = not a hole).
4. **Backward sample**: unproject `d0` to world points, project them into every source, bilinearly sample `rgb` (the *padded* colour, see 4.5), normals and mask; nearest-sample the source depth.
5. **Visibility** `vis = |z_source - depth_source| < vis_tol (0.04 R)`.

The network input is exactly these tensors:

| Tensor | Shape | Channels |
|---|---|---|
| `feats` | `[B, K, 13, H, W]` | 0-2 `rgb`, 3-5 world `nrm`, 6 `vis`, 7 `mask`, 8 `dz` (clamped depth difference / vis_tol), 9 `bary`, 10 `ang` (angle between source and target directions / 0.5), 11 `cos_t`, 12 `cos_s` (normal vs. target / source view direction) |
| `glob` | `[B, 5, H, W]` | 0 `d0 / 3`, 1 `valid_t`, 2-4 world-space unit ray of the target pixel |
| `vv` | `[B, K]` | source valid flags |
| `wrgb`, `wnrm` | `[B, K, 3, H, W]` | un-masked warped colours / normals (used for blending) |
| `vis`, `d0`, `valid_t` | derived | slices of the above |

`N_VIEW_CH = 13` and `N_GLOB_CH = 5` are constants in `train_neural_impostor.py`. The **signature model does not use the warp** at all (except to compute
the non-learned validation baselines).

**Target camera `(res, h)`** (`Cam`, `retarget`, `crop_resize`): a `res x res` grid whose frame spans `+-h` in tangent space. `h = tan(fov/2)` is the full frame,
smaller `h` is a tight crop. Source views are always the full frame at `--resolution`. `--multires` trains the target at random `res` from `--res_set`
with the per-asset tight crop, so the model can later render small objects cheaply (the runtime's LOD, section 10.7).

### 3.6 The output contract (all three models)

```
forward(inputs) -> dict(rgb [B,3,H,W],  nrm [B,3,H,W] (unit, world space),  alpha_logit [B,1,H,W],  depth [B,1,H,W] (R units),  ...extras)
```

The composited image is `comp = sigmoid(alpha_logit) * rgb + (1 - sigmoid(alpha_logit)) * bg` (white background). Because all three models return
this dict, `compute_losses`, `evaluate`, `baselines`, the CUDA-graph step, the checkpoints and the dashboard code are shared.

---

## 4. The data pipeline

### 4.1 Generating assets

```powershell
python objaverse_curator.py                      # GUI; defaults: --dataset xl, output assets2\assetN
python objaverse_curator.py --blender D:\3D\blender.exe --n-views 120 --resolution 256
```

* A prefetcher streams GLBs from Objaverse-XL (GitHub and Smithsonian hosted ones) or Objaverse++ (`--dataset pp`, quality filtered) **into RAM**. Nothing is stored except the Blender outputs.
* You approve (`A` / Right) or reject (`R` / Left) one model at a time in an orbitable viewport; `U` undoes the last approval before it was rendered. Approved GLBs are handed to `blender_render_asset.py`
  one decision late (so undo works) via a temporary file that is deleted right after rendering.
* Duplicates are rejected by URL and SHA-256 (`assets2/_manifest.json`, hashes only). Models whose surface is mostly white / grey / black are skipped (`--min-color 0.30`).
* Extra packages: `pip install objaverse trimesh pyqtgraph PyQt6 PyOpenGL numpy pandas pyarrow requests pillow`.

`blender_render_asset.py` can also be called directly with Blender's Python:

```powershell
blender --background --python blender_render_asset.py -- --mesh asset.glb --out_dir .\assets2\my_asset --n_views 60 --resolution 256
blender --background --python blender_render_asset.py -- --input_dir .\glbs --out_dir .\assets2        # asset1, asset2, ... in sorted order
```

Details that matter downstream: the foreground **mask** comes from Cycles' object-index pass (with EEVEE it is derived from depth); every background depth pixel is written as exactly `1e10`;
the row order of the EXR passes is verified against the real camera on the first view of each asset (`detect_row_flip`); lighting is shadow-free (all-direction sun rig plus a bright emissive world).

### 4.2 Repairing old renders

Renders from an earlier version of the renderer had every pass **flipped vertically** and an EEVEE background depth of about 1000 (so the mask was all-foreground). `repair_renders.py` fixes them in place
without Blender and writes `_render_format.json` so an asset is never flipped twice:

```powershell
python repair_renders.py --dry_run
python repair_renders.py                       # then re-run convert_gpu_cache.py
```

### 4.3 Validation and calibration

See 3.4. Run it once and look at the report before training:

```powershell
python train_neural_impostor.py --mode validate --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
```

The two other scripts accept `--calib_dir` so that **all three models and the GPU cache share one calibration** (they otherwise write their own `<out_dir>/calib_cache`):

```powershell
--calib_dir D:\project\runs\impostor\calib_cache
```

This matters: the `.gzc` cache bakes `depth / R`. If a script recalibrates and gets a different `R`, the cache is reported stale (4.7).

### 4.4 Train / validation split

Deterministic from `--seed`: usable assets (not flagged, unless `--no_filter`) are permuted with `np.random.default_rng(seed)`; the first
`nval = min(--val_assets (3), max(1, n_usable // 5))` are the held-out validation assets, the rest train. The Rust tools recompute the same split
(`export_onnx.split_labels`) so the GUI can tag assets `VAL` / `train` / `flagged`. In the current metadata the held-out assets are `asset17`, `asset21` and `asset28`.
Validation uses every `--val_stride`-th (default 5th) view of the validation assets, always with K = 3.

### 4.5 The three data-loading modes (`--data_mode`)

All three produce the **same batch dict** (so models and loops do not care which one is active):

```
src_rgb [B,K,3,H,W] uint8 (padded colour)   src_nrm [B,K,3,H,W] uint8   src_depth [B,K,H,W] fp16 (R units)   src_mask [B,K,H,W] uint8
src_pos [B,K,3]  src_rot [B,K,3,3]  src_bary [B,K]  src_valid [B,K]
tgt_rgb  tgt_nrm  tgt_depth  tgt_mask  tgt_pos [B,3]  tgt_rot [B,3,3]
nrm_cam [B] (normals are camera space)   tgt_h [B] (tight-crop half-extent)
```

`prepare_batch` then moves everything to float32 on the GPU, normalises normals and converts camera-space normals to world space with `n_w = R n_c`.

**The padded colour.** The source colour that is bilinearly sampled during the warp is not the raw render: the white background is replaced by the nearest
foreground colour (exact Euclidean distance transform), so sampling at silhouettes does not bleed white into the object. The signature model re-composites this
padded colour onto the background with the mask to recover the plain render it needs.

#### `gpu` (default): chunk streaming

```
disk (PNG/npy) --decode procs--> RAM cache (LRU) --copy stream--> VRAM chunk --index gather--> batch
```

* `AssetPlan` precomputes, once per asset, the leave-one-out source table for every target view (`src`, `bary`, `valid` as `[n, K]` arrays), so no ConvexHull is computed during training.
* `RamTier`: a `ProcessPoolExecutor` (spawn context, `--decode_workers 2`, **below-normal priority and single-threaded**) decodes whole assets ahead of time into uint8 / fp16 arrays; LRU bounded by `--ram_budget_gb 8`.
* `ChunkStreamer`: whole assets are the unit, so a target and its sources are always in the same chunk. If the training set fits `--gpu_budget_gb` (3.0) it is uploaded once and stays **resident**.
  Otherwise there are **two VRAM slots of budget / 2**: the trainer uses one while a background thread decodes (RAM) and uploads (separate CUDA stream) the next group of assets, with a fresh random grouping each pass.
  The trainer swaps after `--chunk_steps` steps (0 = one pass over the chunk) and prints `[data] chunk swap ... waited Xs` (flagging stalls over 1 s).
* `Chunk` keeps `rgb`, `pad`, `nrm` (uint8), `depth` (fp16), `mask` (uint8) per view: **12 bytes per pixel per view**, i.e. 0.75 MiB at 256 px. `gather` is pure index arithmetic on the GPU.
* Cost: batches only mix the assets of the active chunk when the data does not fit.

#### `gpuzstd`: the whole set compressed in VRAM, decoded per step with nvCOMP

```
.gzc (zstd frames) --one sequential read--> VRAM buffer --per step: CPU picks ids, nvCOMP batch-decodes only the needed planes--> batch
```

* Every `(view, channel plane)` is an **independent zstd frame**. A step decodes only what it needs: sources get the padded rgb, normals and the two depth bytes (planes `6,7,8,3,4,5,9,10`),
  targets get rgb, normals and depth (`0,1,2,3,4,5,9,10`); the mask is derived as `depth > 0`. With B = 8 and K = 3 that is 256 frames per step in one nvCOMP batch call.
* Batches are drawn **uniformly from all assets**, not just from one chunk.
* Start-up checks: header vs. current calibration (resolution, `R`, kept view ids; otherwise *"GPU cache is missing or stale, run convert_gpu_cache.py"*), compressed size vs. `--gpu_budget_gb`,
  and a **bit-exactness self-test** of the first view against the CPU `zstandard` decoder.
* `gpu_zstd_data.py` probes four ways of building nvCOMP batches because the Python API differs between nvCOMP 5.x and 6.x. Requirements: `zstandard`, `nvidia-nvcomp-cu12==6.0.0.12`.
* Validation assets still come from the PNGs.

#### `loader`: the old per-step DataLoader path

`ImpostorDataset` + `torch.utils.data.DataLoader` (`--num_workers 2`, each worker caching decoded views in RAM, about 1.4 GB per 30 assets at 256 px). Kept as a reference and for debugging; it recomputes the
`ConvexHull` view selection inside `__getitem__`, so it is the slowest path.

### 4.6 The `.gzc` container (`gzc_format.py`)

```
bytes 0-3    b"GZC1"
bytes 4-7    header length H (uint32 little endian)
bytes 8..    UTF-8 JSON header, zero-padded to a multiple of 64
data region  independent zstd frames, one per (view, plane), each starting at a multiple of 64 bytes
header       version, asset, res, R, n, ch (=11), align (=64), level, view_ids, offsets[view][plane], sizes[view][plane], data_len, fingerprint
```

Planes (uint8, `H x W` each): `0-2` rgb, `3-5` normals, `6-8` padded rgb, `9` depth low byte, `10` depth high byte (fp16 of `depth / R`, little endian; the high byte is smooth and compresses well).
Every frame stores its content size so nvCOMP can decode it as a raw zstd stream. `fingerprint` = `[file count, total bytes, newest mtime_ns]` of the asset folder (cheap staleness check).
The `.gzc` holds **no poses**: the loaders read `view_XX_pose.json` from `--data_root` and the calibration JSON from `calib_cache`.

### 4.7 Building and refreshing the cache

```powershell
python convert_gpu_cache.py --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache
python convert_gpu_cache.py ... --only_missing          # redo only new / changed assets
```

* Runs on **Windows or WSL**, needs no GPU and no nvCOMP (only `zstandard`). Workers are spawned at low priority (`--workers 4`, `--nice 10`).
* Reuses `Asset` and `decode_view`, so the cache is exactly what the PNG path produces. Each asset is **self-checked**: pack / unpack round trip against `decode_view` for every plane, then the written file is re-opened and two random views are decompressed from their file offsets and compared.
* `R` comes from `<out_dir>/calib_cache`, so pass the same `--out_dir` as training (or copy that folder). **Re-run after any recalibration or re-render.**
* WSL can read the cache straight from the Windows drive: `--cache_dir /mnt/d/project/gpu_cache`.

### 4.8 Memory arithmetic

| Quantity | Formula | At 256 px |
|---|---|---|
| Uncompressed per view in a `gpu` chunk | `12 * res^2` bytes | 0.75 MiB |
| Per ~118-view asset (`asset17` has 118 kept views) | `118 * 0.75 MiB` | about 88 MiB |
| 57 training assets at ~118 views each (an estimate; per-asset counts vary) | | about 4.9 GiB, above `--gpu_budget_gb 3.0`: `--data_mode gpu` would stream chunks, `gpuzstd` keeps the compressed set resident |
| `gpuzstd` | compressed size of the `.gzc` files (printed by the converter: size, ratio, per-asset average, extrapolation to 500 assets) | |

The actual number of kept views per asset is whatever the calibration keeps (pole views are dropped), so use the `[data] ... GiB` line printed at start-up.

### 4.9 How the Rust runtime reads the same data

`impostor_trt/src/asset.rs` reads the `.gzc`, decodes **all zstd frames in parallel on the CPU** (one thread per slice of views, `zstd` crate) into a host buffer `u8 [n][11][H][W]`, uploads it once, and a GPU kernel
(`k_prep_views`) derives world-space normals and fp16 depth. Poses come from `--data-root`, normal space and `half_ext` from `--calib-dir`. It also measures the object's extent (`Bounds`: z range, horizontal radius, bounding-sphere radius,
robust quantiles) for scene mode. Loading `asset17` (118 views) took 446 ms in the benchmark in 12.6 (synchronous decode).

### 4.10 History: the Blosc2 cache and the benchmarks

`impostor_cache.py` still holds the byte-plane packing (`pack_views`, `unpack_numpy`, `unpack_torch`) that the `.gzc` converter uses. Its Blosc2 `.b2nd` writer/reader and `bench_cache.py` come from the earlier
design round; `bench_gpu_decode.py` is the feasibility test of "keep the compressed set on the GPU and decode with nvCOMP" that led to `gpuzstd`. They are not needed for training. `blosc2==4.14.1` (Python >= 3.11) is still listed in `requirements.txt`.

---

## 5. The three model architectures

### 5.0 How to read them

| | `co1impostor` (Model 1) | `co2texgeo` (Model 2) | `co3signature` (Model 3) |
|---|---|---|---|
| Script | `train_neural_impostor.py` | `train_neural_texture_geometry.py` | `train_neural_texture_geometry_signature.py` |
| Class | `ImpostorNet` | `TextureGeometryNet` | `Compositor` |
| Input | warp tensors (3.5) | the same warp tensors | **only** the K source images (+ mask) and a 16-d target viewpoint |
| Geometry knowledge | explicit (depth reprojection) | explicit | **learned** (through the signature) |
| Information path from sources to output | per-pixel warped colours, normals, depth | warped features + skip connections + a conditioning signature | **only** the 512-d signature |
| Output depth | warp depth + small residual | warp depth + small residual | decoded |
| Parameters (default flags; printed by `--mode bench`) | 0.42 M | 0.92 M | 49.77 M |
| Multires / tight crop | yes | yes | no (fixed output resolution) |
| Exportable to the Rust/TensorRT runtime | yes (`impostor`) | yes (`texgeo`) | yes (`signature`, decode half only; no scene mode) |
| Role | strong geometry-guided baseline | warp baseline plus a signature-conditioned decoder split | **the research direction (work in progress)** |

The repository is organised as an ablation ladder: *non-learned warp blend* (reported as a baseline in every validation) -> **Model 1** (learned blending) -> **Model 2** (adds an asset code and separate
texture / geometry decoders) -> **Model 3** (removes the warp: the asset code is all there is). The parameter counts above are the ones the scripts print (`--mode bench`): Model 1 0.42 M; Model 2 0.92 M (encoder 0.35 M, view + conditioning 0.15 M, texture 0.21 M, geometry 0.21 M);
Model 3 49.77 M (encoder 9.23 M, texture 19.97 M, geometry 20.12 M, upscaler 0.45 M). They match the hand-derived figures in 5.1 to 5.3.

All three share `Block = Conv3x3 -> GroupNorm -> SiLU` (models 1 and 2, `_gn(c) = max(1, min(8, c // 4))` groups) or InstanceNorm blocks (model 3), AdamW, bf16 autocast, EMA weights and the same loss.

### 5.1 `co1impostor`: `ImpostorNet`

*"Warp the neighbours into the target camera, then let a small network decide how to blend them and what to paint where the warp has holes."*

```
feats [B,K,13,H,W] ──shared per-view encoder (Block 13->16, Block 16->16)──► f [B,K,16,H,W]
                                                     masked mean + masked max over K  (32 ch)  ──┐
glob  [B,5,H,W] ─────────────────────────────────────────────────────────────────────  concat ───┴─► in0 Block(37->32)   x0 (H)
x0 ► d1 [Block(32->48, stride 2), Block(48->48)]  x1 (H/2)
   ► d2 [Block(48->64, stride 2), Block(64->64)]  x2 (H/4)
   ► d3 [Block(64->96, stride 2), Block(96->96)]  x3 (H/8)
u2 = Block(cat(up(x3), x2) 160->64)   u1 = Block(cat(up(y2), x1) 112->48)   u0 = Block(cat(up(y1), x0) 80->32)  = g (H)
   (up = bilinear interpolation to the size of the skip tensor, so any H, W works)
```

Heads (all 1x1 convolutions on `g`, the first four zero-initialised so **step 0 equals the warp blend**):

| Head | Output | Used as |
|---|---|---|
| `h_view` on `cat(f_k, g)` | per-view blend logit | `lk + 4.0 * (vis - 1)`, invalid views set to `-1e4`, **softmax over K views + 1 hole slot (fp32)** |
| `h_hole`, `h_hole_rgb`, `h_hole_nrm` | hole-slot weight, hole colour, hole normal | the learned fill where no source sees the surface |
| `h_rgb`, `h_nrm` | residuals | `0.2 * tanh(...)` on colour, `0.3 * tanh(...)` on normal |
| `h_alpha` | alpha logit residual | `alpha_logit = h_alpha(g) + 3 * (mask_cue - 0.5)`; `mask_cue` = masked mean of the warped masks |
| `h_depth` | depth residual | `depth = d_base + 0.3 * tanh(...)`; `d_base = d0` where valid, else 2.5 |

`rgb = sum_k w_k * wrgb_k + w_hole * hole_rgb + 0.2 tanh(h_rgb)`, same for normals (then L2-normalised). `base_ch = 32` is the only size knob (`--base_ch`).
The exporter fixes the TensorRT-hostile last decoder conv (10.5).

### 5.2 `co2texgeo`: `TextureGeometryNet`

*"Same warp inputs, but split the decoder in two (texture, geometry) and condition both on a learned asset code and the target view direction."*

```
encoder (AssetEncoder, same trunk as Model 1)  ──►  per-view features f, skips (x0,x1,x2,x3), and the SIGNATURE:
      signature = LayerNorm(Linear(2*96 -> 512)(cat(avgpool(x3), maxpool(x3))))
view embedding = MLP(27 -> 64 -> 64) of Fourier features of the target view direction  [d, sin(d*f), cos(d*f)], f = 2^i * pi, i < --view_freqs (4)
      direction = normalised MEAN of the world-ray channels of `glob` (= the camera forward vector, so no extra input is needed)
z = cat(signature 512, view embedding 64)
cond_tex = SiLU(Linear(576 -> 128)(z))          cond_geo = SiLU(Linear(576 -> 128)(z))        (one conditioning vector per decoder)

Module A  TextureDecoder   : UpDecoder(skips, cond_tex) -> g -> blend heads -> rgb, alpha_logit
Module B  GeometryEngine   : UpDecoder(skips, cond_geo) -> g -> blend heads -> nrm,  depth
UpDecoder: three FiLMBlocks (nearest upsample -> Conv3x3 -> GroupNorm -> FiLM -> SiLU) with skip connections, FiLM at EVERY stage
FiLM(cond): MLP(cond_dim -> 64 -> 2*C) giving (scale, shift): out = x * (1 + scale) + shift, zero-initialised, so it starts as the identity
```

Blend formulation, zero-initialised residual heads, mask cue and depth base are exactly Model 1's, split across the two decoders (the texture decoder owns rgb + alpha, the geometry decoder owns normal + depth).
Defaults: `--signature_dim 512 --cond_dim 128 --view_freqs 4 --base_ch 32`. Approximate size: encoder 0.35 M, view embedding + conditioning 0.15 M, texture 0.21 M, geometry 0.21 M.

**Important distinction.** The "signature" of this model is a *conditioning vector*, not a bottleneck: the decoders still see the full-resolution warp features and the skip pyramid. It adds a global, asset-level and view-level
modulation on top of the warp. That is why it is a warp model, and why the **signature-only** model (5.3) is a different experiment even though both use the word "signature".

### 5.3 `co3signature`: the signature `Compositor`

> **Work in progress.** The architecture and scripts below are implemented and pass their selftest design, but the model is still being trained and evaluated. Its decode-only runtime path (baked signatures, ONNX/TensorRT export) exists (6.6); scene mode and the parity and timing checks are not done.

*"Compress the asset into a fixed-size code with an encoder, then decode any view from the code and the target camera alone."*

This is the architecture of the original "Project Unrasterize" script (`..._legacy.py`) running on the shared data pipeline. Module and layer shapes and the **state-dict key names are identical to the legacy `Compositor`**.

```
 K source views, each composited on the background (rgb * mask + bg * (1 - mask))   [B,K,3,H,W]
        │  AssetEncoder, applied to every view independently
        │    stem  Conv7x7 s2 (3->64) + InstanceNorm + LeakyReLU(0.2)
        │    down  [Conv4x4 s2 (64->128)  + IN + LReLU + ResidualBlock(128)]
        │          [Conv4x4 s2 (128->256) + IN + LReLU + ResidualBlock(256)]
        │          [Conv4x4 s2 (256->512) + IN + LReLU + ResidualBlock(512)]     (16x total downsampling, so --resolution >= 32)
        │    global average pool -> Linear(512 -> signature_dim)                  per-view signature  [B,K,512]
        ▼
   masked MEAN over the valid views  ───►  ONE per-asset SIGNATURE [B,512]       (this is what bake_signature stores)
        │
        │       target viewpoint [B,16]  =  view_vector(tgt_pos, tgt_rot)
        │           [direction(3), camera x(3), camera y(3), camera z(3), sin/cos elevation(2), sin/cos azimuth(2)]
        ▼
   ┌─ Module A  TextureDecoder      : Linear(512 -> 512*8*8) -> 8x8 seed -> 3 x FiLMUpBlock -> Conv3x3 -> rgb (sigmoid) + alpha logit
   ├─ Module B  UNetGeometryEngine  : same seed + up-path -> 2 x ResidualBlock -> depth (Conv3x3) + normal (Conv3x3 -> tanh -> normalise)
   └─ Module C  EdgeAwarePixelShuffleUpscaler : cat(rgb_lo, depth_lo) + Sobel edge map -> residual stem -> PixelShuffle stages (x2 each, each followed by a fixed 3x3 box blur)
                                                -> rgb (sigmoid) + depth        (alpha and normals are bilinearly upsampled instead)
FiLMUpBlock = nearest upsample x2 -> Conv3x3 -> InstanceNorm -> FiLM(viewpoint) -> LeakyReLU -> ResidualBlock
```

Key design facts:

* **No warp feature and no skip connection from the source images reaches the decoders.** The only carrier of asset information is the signature (`[B,512]`); the only other input is the 16-d target viewpoint (FiLM at every up-block).
* **Resolution plan**: the decoders generate at `--low_res` (default `resolution // 4` = 64 px at 256 px) and Module C upscales by `resolution / low_res` (a power of two). `--low_res 256` makes Module C a refinement stage with no upsampling (sharper silhouettes, more compute).
  `low_res` must be `8 * 2^n`.
* **Initialisation**: `to_depth.bias = 2.5` (the camera distance in R units) and the upscaler's depth bias starts at 2.5, so depth begins at the camera distance.
* **Geometry conditioning**: the legacy geometry engine was FiLM-conditioned on a 32-d lighting vector. The shared data carries no lighting (and depth / normals depend on the camera, not the light), so the geometry engine uses the same 16-d viewpoint (`lighting_dim = 16`).
* **Anti-memorisation by design**: a fixed-size asset code. Whether this is *enough* to generalise is the open question of section 6.
* **Cheap runtime path by design**: `Compositor.encode(img, vv)` returns the pooled signature and the per-view ones; `Compositor.decode(signature, view)` produces the G-buffer from a signature alone. Encode once per asset, decode per view. `--mode bake` stores one signature per asset.
* **Approximate size**: encoder 9.2 M, texture decoder 20.0 M, geometry engine 20.1 M, upscaler 0.45 M. The two `Linear(512 -> 32768)` seed layers dominate the decoders.

### 5.4 Side by side

| Aspect | Impostor | Texture + Geometry | Signature |
|---|---|---|---|
| Encoder | shared per-view conv encoder, mean/max pooled over views, U-Net trunk | same trunk plus pooled signature | ResNet-style down-stack, **per-view** signatures pooled by masked mean |
| Decoder | one U-Net decoder, bilinear upsampling | two U-Net decoders, nearest upsampling, FiLM at every stage | two **seed-and-upsample** decoders (8x8 -> low_res), FiLM at every stage |
| Normalisation | GroupNorm | GroupNorm (+ LayerNorm on the signature) | InstanceNorm |
| Conditioning | none beyond warp features (`ang`, `cos_t`, ray channels) | signature + Fourier view embedding | 16-d viewpoint vector |
| Alpha | `h_alpha + 3 * (mask_cue - 0.5)` | same (texture decoder) | decoded at low-res, bilinearly upsampled |
| Normals | blend of warped normals + residual | same (geometry decoder) | decoded at low-res, bilinearly upsampled, normalised |
| Depth | warp `d0` + residual | same (geometry decoder) | decoded and refined by the upscaler |
| Extra loss terms | none | none | `w_material` x cross-view signature consistency; monitor `sig_div` |
| Multires | yes | yes | no |
| `--cuda_graph` | yes | yes | yes (the graph is just encoder + decoders + loss, no warp) |

### 5.5 Losses and metrics (shared, `compute_losses`)

```
comp   = alpha * rgb + (1 - alpha) * bg
L_comp   = mean |comp - gt|                                 (w_comp   0.5)
L_fg     = masked mean |rgb - gt| over the foreground       (w_fg     1.0)
L_alpha  = BCE(alpha_logit, mask; weight 1 + edge_w * edge) + Dice     (w_alpha  1.0; edge = 5x5 band around the silhouette, edge_w 4.0)
L_depth  = masked L1 on depth (R units)                     (w_depth  0.2)
L_normal = masked (1 - cos) + 0.5 * masked L1               (w_normal 0.2)
L_grad   = L1 of the image gradients of comp vs gt          (w_grad   0.1)
L_lpips  = LPIPS(alex)(comp, gt)  (optional; silently disabled if `lpips` is missing)   (w_lpips 0.05)
Model 3 only:  L_material = variance of the K per-view signatures across the valid views, mean over batch and dims   (w_material 1.0)
```

**Validation** (EMA weights, every `--val_every` steps, `--val_batches` batches) reports: `psnr` (full composited image), `psnr_fg` (foreground only, the **selection metric** for `ckpt_best`), `iou` (alpha > 0.5 vs mask),
`depth_l1` (R units), `normal_deg` (mean angular error), and two **non-learned baselines** computed from the warp: `base_nearest_*` (the nearest source image, un-warped) and `base_blend_*` (barycentric
visibility-weighted warp blend, plus its coverage `base_blend_iou`). A learned model that does not beat these is not learning anything useful. A montage (`samples/stepNNNNNN.png`: ground truth, prediction, nearest, blend,
predicted normals, ground-truth normals) is written at each validation. `--multires` runs also report a tight-crop validation at the resolution closest to 128 px.

### 5.6 The training loop (identical in all three scripts)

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
| `--cuda_graph` | captures the step as **two graphs** (forward + backward + clip + finite flag; then AdamW + EMA) with one host sync between them. Needs `--accum 1 --k_max 3 --view_dropout 0`, no `--compile`, no `--multires`, `--data_mode gpu/gpuzstd`. Falls back to the eager loop if capture fails. Compare the first 200 steps' loss with and without it before trusting a long run |
| `--compile` | `torch.compile` the network (needs Triton) |

**Controller integration.** Training reports to the companion `training_controller` (a REPL with dashboards, SQLite log and checkpoint management) when it can be imported; otherwise `StandaloneTC` writes `metrics.jsonl` and
`ckpt_last.pt` / `ckpt_best.pt` to `--out_dir` (normal under WSL2). Log columns: `train_step, loss, comp, fg, alpha, depth, normal, grad, lpips, lr, img_per_s, vram_gb, val_psnr_fg, val_psnr, val_iou, val_depth_l1, val_normal_deg, val_blend_psnr_fg`
(Model 3 appends `material, sig_div`). Dashboard widgets: loss, val_psnr_fg, val_normal_deg (curves), val_iou (graph), lr, img_per_s, vram_gb (boxes).

```
/add_scripts sig D:\project\train_neural_texture_geometry_signature.py
/open_script sig
/add_config quick --steps 2000 --val_every 500 --save_every 500
/run_script quick          /dashboard training      /panel train      /panel val      /pause      /resume
/export_checkpoint best D:\project\runs\texture_geometry_signature
```

### 5.7 Command-line reference

The flags below are common to all three scripts unless a column says otherwise.

| Group | Flags (defaults) |
|---|---|
| Mode | `--mode train / validate / bench / selftest` (Model 3 also `bake`) |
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

### 5.8 Modes: selftest, validate, bench, bake

* **`--mode selftest`** needs no data. All three check that the synthetic-sphere warp is geometrically correct (PSNR of the covered foreground above 25 dB, splat depth L1 below 0.05 R, coverage above 0.8) and that the model overfits a fixed batch in 60 steps.
  Model 1 also verifies that the multires camera reproduces the legacy warp. Model 2 checks the output contract, that the view embedding reads the camera forward vector (cosine above 0.99) and a tight crop at half resolution.
  Model 3 checks that the **signature is a per-asset code** (invariant to view order, blind to invalid views, `decode(baked signature)` equals `forward`) and that the output actually **depends on the target viewpoint** (the FiLM layers are live).
  Run it after every change to a model or to the shared code.
* **`--mode validate`**: calibration audit (3.4).
* **`--mode bench`**: peak VRAM, train step time with a per-phase breakdown (warp / forward / loss / backward / optim), batch-1 inference latency. Model 3 reports encode-once and decode-per-view latency separately.
* **`--mode bake --checkpoint X.pt`** (Model 3): loads the EMA weights, rebuilds the architecture from the checkpoint's stored `signature_dim, low_res, decoder_ch, resolution`, encodes **all kept views** of every usable asset and writes
  `<out_dir>/asset_signatures.pt` with `signatures[name] -> [512]`, `n_views`, `step`, `args`.

### 5.9 The legacy script and its leftovers

`train_neural_texture_geometry_legacy.py` is the original single-file "Experiment-Zero" implementation (TPU/XLA code, epochs, CSV logs, seven-point and lighting losses, contrastive loss, a 1024 px upscaler). Its FIX LOG documents why
FiLM at every stage, nearest-upsample + conv (no `ConvTranspose2d`) and a fixed anti-alias blur after PixelShuffle exist: the earlier version produced ghosted, averaged objects, a dotted texture and position-correlated background blobs.
Model 3 keeps those fixes. `runs/poc/` and `poc_signature.pt` come from it.

`render_rotation.py` (rotating-object demo from a baked signature) and `diagnose_render.py` (stage-by-stage value statistics) were written for that script and expect its `Compositor`, `TrainConfig`, `forward_from_signature`, `load_base_views`.
`diagnose_render.py` imports `TrainConfig` from `train_neural_texture_geometry`, which now holds the Model 2 code, so **both tools no longer run as-is**. Pointing their imports at the legacy file, or porting them to `Compositor.decode`, would revive them.

---

## 6. Secondary research direction: the asset signature

> **Work in progress.** Training is under development and the runtime path is decode-only (6.6). This section describes the design and the plan, not results.
>
> This was the primary research direction until Co6Funcnet (6c) took over that role. The work and the checkpoints are kept as they were.

### 6.1 The idea

Instead of keeping a mesh, textures and a renderer, keep **one fixed-size vector per asset** (the signature, 512 numbers) and a shared decoder that turns *(signature, camera)* into a G-buffer.
The runtime path described in the code docstrings is *"encode once at first visibility, cache the signature, then decode per view at near-zero cost"*: the encoder is never called again after baking.
If it works, the asset-specific storage is a few KB instead of a mesh plus textures, and decode cost is independent of the asset's geometric complexity.

The warp-based models (1, 2) solve a different, easier problem: **view interpolation with explicit geometry**. They need the source images and depth at run time. They are the yardstick: how much of the quality is "free" from the warp,
and how much must the signature model learn on its own?

### 6.2 What is implemented

* The architecture (5.3), trained on the same data, losses, split and metrics as models 1 and 2, so numbers are directly comparable.
* A **material-consistency loss**: the K per-view signatures of one asset must agree, so the signature describes the asset and not the view it was computed from.
* A **collapse monitor**, `sig_div`: the standard deviation of the pooled signature across the batch. It logging near zero (the script prints an `[error]` below `1e-3`) means the signature carries no asset information.
* `encode` / `decode` split and `--mode bake`, mirroring the intended runtime path.
* Validation against the non-learned baselines on **held-out assets** (the encoder never saw them).
* `selftest` properties that guard the design (permutation invariance, invalid-view blindness, signature-only decoding, viewpoint dependence).

### 6.3 Evaluation protocol (what to compare)

For the same split and seed, report for each model: `val_psnr_fg`, `val_psnr`, `val_iou`, `val_depth_l1`, `val_normal_deg`, and the two baselines. The most informative questions, from cheapest to most expensive:

1. Does Model 3 beat `base_nearest` and `base_blend` on the **held-out** assets, or only on training assets? (The train / val gap is the generalisation test.)
2. How far is Model 3 from Model 1 / 2, per metric? Normals and depth are likely harder for a signature-only model than colour.
3. Does `sig_div` stay healthy while `material` decreases?
4. Qualitative: orbit a held-out asset (`test_neural_impostor.py`-style montage), look for ghosting, texture averaging, silhouette softness.

### 6.4 Things to know before drawing conclusions (observations from the code, not results)

* **Few validation assets.** The current split holds out three assets (`asset17`, `asset21`, `asset28`); generalisation estimates will be noisy. Consider cross-validation over several seeds / splits.
* **Capacity versus data.** The two decoders hold about 40 M parameters; training uses 57 assets. A bottleneck of 512 numbers does not by itself rule out memorisation: the decoder weights can learn asset identity from the signature's few
  informative directions. The held-out gap, not the bottleneck width, is the evidence.
* **Train / inference signature mismatch.** In training the pooled signature averages the **3 (or 6) views that bracket the target**. `--mode bake` averages **all** kept views of the asset. These are different distributions of the same quantity; bake-then-decode results should be checked against encode-then-decode on neighbouring views.
* **Distance is not in the viewpoint vector.** `view_vector` normalises the camera position, so the dolly distance is invisible to the model (training always uses 2.5 R). A runtime would need to zoom the sprite instead of moving the camera.
* **Normals are low-resolution.** Alpha and normals come out of the low-res decoders (64 px by default) and are only bilinearly upsampled; only colour and depth pass through Module C.
* **No multires and no tight crop.** The decoder generates one fixed resolution, so the runtime's per-object level of detail (10.7) does not apply to this model.
* **Material loss can over-smooth.** In the legacy FIX LOG, a consistency loss combined with weak view conditioning produced one "average object" instead of angle-specific detail. FiLM at every stage was the fix; `--w_material` is the knob if `sig_div` falls.

### 6.5 Experiments worth running (suggestions, not done yet)

* Ablate `--w_material` (0, 0.1, 1, 10) and `--signature_dim` (64 ... 1024); watch `sig_div`, the val gap and baked-versus-encoded consistency.
* `--low_res 256` (no upsampling) versus the default 64 px decoders + Module C.
* K = 6 sources at training time (`--k_max 6`) or `--view_dropout` to make the signature robust to fewer views.
* Signature swap and interpolation test: decode asset A's signature with asset B's cameras, and blend two signatures. A meaningful code should degrade gracefully.
* Per-asset overfit as an upper bound: train Model 3 on one asset (or a few) and see what the architecture can reach when memorisation is allowed.
* Multi-seed runs of all three models on the same splits so differences are larger than seed noise.

### 6.6 Runtime path for the signature model (implemented, decode only; no scene mode)

The Rust runtime has a third architecture, `signature`, that runs only the **decode** half of `Compositor`. The encoder stays in PyTorch and runs once per asset (`--mode bake`). The engine's I/O contract is much simpler than the warp models': `signature [1,D]` + `view [1,16]` -> `rgb, nrm, alpha_logit, depth`, with no warp stage. Details: `impostor_trt/SIGNATURE_MODEL.md`. What exists:
* `tools/archs.py` recognises the checkpoint from its weights alone (`detect_arch` returns `signature`) and `tools/export_onnx.py` exports the decoder to ONNX. The export also writes `<n>.meta.json` and `<n>.signatures.json` (one baked signature per asset). Signatures are looked up in `--signatures`, then `<ckpt>.signatures.json`, then `asset_signatures.pt`; a file baked at a different training step than the checkpoint is rejected, and if none fits the export bakes them itself (needs the renders; slow once). Raw weights are refused because signatures are baked from the EMA weights.
* `kernels.cu` has `k_view_vec`, which computes the 16-d viewpoint vector on the GPU. Per frame the pipeline runs only that kernel and the network; compose, the CUDA graph and the viewer are shared with the warp models.
* The GUI detects the checkpoint as "Asset Signature" and builds and runs it like the others. A fp16 TensorRT engine (256 px, 78.5 MB, 29 s build) has been built from `models/co3signature_s70k_a60_r1.pt`.

**Limits** (from `SIGNATURE_MODEL.md`): scene mode is not available (refused in the UI; it would need a per-object signature binding and a sprite camera pinned to the model's fixed 2.5 R, which was not validated). The view vector uses the camera direction only, so dolly distance has no effect. Fixed resolution, no multires or dynamic shapes, and K is meaningless. Only baked assets are reachable, and "hold out" cannot apply because the baked signature averages all views of the asset, including the one shown. **Not yet done:** a `check` parity run against PyTorch for this model. Runtime timings are in 12.6.

---

## 6b. Engineering direction: refinement stages (M4 and M5)

> **Design only.** Nothing in this section is implemented, trained or measured. Every cost figure is an estimate from numbers elsewhere in this README and is marked as such. The names M4 and M5 continue the numbering of the models but these are **not** view-synthesis models: they refine the output of Model 1 and cannot render an object by themselves.

### 6b.1 Why this exists

Model 1 renders a sprite at up to 256 px, the resolution of its source views. When an object needs more screen pixels than that, scene mode magnifies the sprite with plain bilinear filtering (9.3.1), and nearby objects look soft. The DLSS path (`sr_plan.rs`) was started to cover this case but only upscales what Model 1 drew and is not wired in. M4 and M5 are the project-native answer: **keep Model 1 as the renderer and add cheap, deferrable passes that sharpen it.**

| | Research direction: Model 3 (signature) | Engineering direction: M4 + M5 (refinement) |
|---|---|---|
| Question | can one 512-number code replace the source views? | how does the working warp model reach crisp, detailed objects at screen sizes above 256 px? |
| Builds on | the shared data pipeline, no warp | Model 1 and the scene renderer (sprite cache, pass budget, LOD) |
| Status | training in progress, validates below the baselines (12.2) | design only |
| Risk | the idea may not generalise (6.4) | cost and temporal stability (6b.7), not whether the idea works |
| Model 1 changes | none | none (Model 1 stays the first pass, unchanged) |

The two directions are independent. M4 only needs an output G-buffer, so it could also follow Model 3 later; M5 needs source views and therefore only applies to warp-based models (1 and 2). Section 6c tests whether exact curves are a better route than M4 for edges above 256 px (6c.2); M4 below 256 px is unaffected.

### 6b.2 The pipeline and its priority order

```
Model 1  (always first)   render the sprite at the LOD resolution, up to the 256 px cap           [exists]
M4       (after all M1)   crisp edges: refine alpha and depth at the sprite's resolution           [planned]
M5       (after M4)       add real RGB detail in stages: 256 -> 512, then 512 -> 1024              [planned]
```

* Priority is strict by class: every Model 1 pass the frame needs is issued before any M4 pass, and every M4 pass before any M5 pass. **Within a class, objects are ordered by distance and screen size**, using the ranking and the pass budget that scene mode already has (9.3.1).
* An object only goes as far down the chain as it needs. An object that fits in 256 px or less gets Model 1 (plus M4). An object that needs 400 px gets M5 stage 1 (to 512) and stops. Only objects that need more than 512 px get stage 2.
* Under load, Model 1 keeps drawing every object and detail arrives late, which is how scene mode already degrades.
* M5 takes **Model 1's output** as its input, not M4's, so the two can be trained independently. M4's result is the fallback for objects that receive no M5 budget.

### 6b.3 What stays untouched

The warp, the network, the export path and the orbit viewer's CUDA graph are unchanged. M4 and M5 are new passes in scene mode only. The sprite slot already stores rgb 3 + normal 3 + alpha 1 + depth 1 (fp16, 9.3.1), which is the layout the refiners need.

### 6b.4 `re4edge` (M4): the edge refiner

*"Make silhouettes and depth discontinuities crisp, cheaply, at the resolution Model 1 drew."*

* **Input:** Model 1's alpha, depth and normals at the object's LOD resolution. **Output:** refined alpha and depth (rgb and normals are left alone).
* **Resolution-agnostic:** fully convolutional, trained on crops from 64 to 256 px so it works at any LOD step. Far objects are the main users, which is why its priority follows distance.
* **Targets:** alpha and depth ground truth only. For edges at or below 256 px the existing 256 px data is enough: Blender's alpha is already anti-aliased at 256 and box-downsampling it covers the lower LODs. For **edges above 256 px** (a sprite magnified beyond the cap) the 1024 px renders are needed, box-downsampled to the working resolution (mask as 8-bit coverage, depth as fp16 without averaging across the `1e10` background, about 3 MiB raw per view). The views must share poses and calibrated `R` with the 256 px sources Model 1 runs on. M4 is local and patch-based, so a few tens of views per asset should be enough (estimate).
* **Start without learning.** A non-learned baseline (a steeper alpha sigmoid plus a depth- and normal-guided filter at composite time) may already be enough and costs almost nothing. The learned M4 has to beat it.
* **Kept separate from Model 1 on purpose.** Fusing M4 into Model 1's ONNX graph is possible without retraining Model 1, but then it runs on every Model 1 pass and cannot be deferred, which breaks the priority rule above.

### 6b.5 `re5detail` (M5): the RGB detail refiner

*"Add the detail Model 1 cannot see, using real high-resolution sources, without redrawing the object."*

M5 is deliberately **not a high-resolution Model 1**. It never re-renders geometry or colour from scratch; it adds a detail layer on top of what Model 1 already drew.

* **RGB only.** Alpha, normals and depth stay with Model 1 and M4. The result is `up(M1 rgb) + detail`.
* **Detail comes from real sources.** The 1024 px source views are stored as a Laplacian pyramid. Stage 1 adds the 256-to-512 band and stage 2 the 512-to-1024 band. An output pixel is found by backward sampling the bands of the 3 bracketing source views through Model 1's depth, i.e. only the backward-sample half of the existing warp (no forward splat, no hole closing).
* **The network predicts gates, not pixels:** which source's band to trust (visibility, the angle between normal and view, depth discontinuities), how much detail to apply, and optionally a small sub-pixel offset that corrects depth misalignment. The sampling and blending run in a CUDA kernel, so the network can run at the stage's working resolution while the output is larger.
* **Hard consistency.** The detail is projected to have no low frequencies, `d' = d - up(down(d))`, so downsampling the output reproduces Model 1's rgb exactly. M5 cannot recolour the object, and a finished stage cannot visibly change what Model 1 drew.
* **Zero-initialised heads**, like Model 1: at step 0 the output is the plain detail transfer. M5 can only improve on it.
* **Skip flat regions.** Per-tile band energy is precomputed per source; tiles with no detail get no work.

**Depth precision is the limiting factor** (back-of-envelope, not measured). One pixel at 1024 px spans about 0.0025 R (the full frame covers about 2.6 R at the 2.5 R camera distance). Model 1's held-out depth error is 0.0087 R (12.2). Detail will therefore mostly land in the right place, but not always, and it is most at risk at silhouettes and depth discontinuities, where M4's crisp alpha and depth are needed and where M5 should mask itself out.

### 6b.6 Data

* **1024 px re-renders** of the assets, through `blender_render_asset.py --resolution 1024`. Today all 61 assets in `assets2/` are 256 px, and only 30 GLBs remain in `glbs/` (the curator discards meshes after rendering), so the first training set is limited to whatever meshes are available.
* **Mip chain** per view: 1024, 512, 256. Colour is box-filtered, normals are re-normalised, depth must not be averaged across the `1e10` background, and the mask comes from coverage.
* **Stored as bands**, not full views. M5 needs only a signed rgb detail band per view, about 3 MiB raw per 1024 view (instead of the 12 MiB a full 1024 view takes at the 12 bytes per pixel of 4.5), and bands are sparse, so zstd should shrink them well. Visibility uses the 256 px depth that Model 1 already holds.
* **Random access.** The `.gzc` container already stores every (view, plane) as an independent zstd frame with an offset table (4.6), so a near object can fetch only its 3 bracketing views asynchronously. A stage waits for its views instead of stalling the frame.
* **Calibration** has to be re-run on the new renders so that `R` matches (3.4, 4.7).
* **Training pairs:** Model 1's leave-one-out output (the same task as validation) as input, the high-pass of the 1024 ground truth as target. M5 is therefore trained on Model 1's real errors, not on idealised inputs.

### 6b.7 Scene-mode integration and risks

* **Where it plugs in:** the pass ranking and budget in `scene.rs::build_frame`, the pass cost (`pass_weight`) and the sprite slots in `pipeline/scene_gpu.rs`, and the planning logic in `sr_plan.rs` (replacing its DLSS runner). The README describes these; the code has not been changed.
* **Memory:** a 1024 px sprite slot is 16 MiB. Only the few nearest objects need one (the DLSS planner already caps this at 4), so a handful of refined slots is on the order of 100 MiB.
* **Compute (estimate, to be benchmarked):** Model 1 takes 2.25 ms at 256 px (12.6). A network of similar size run directly at 1024 px would cost roughly 16 times that. Running the network at the stage's working resolution, skipping flat tiles and spreading stages over frames are the mitigations.
* **Shimmer and popping.** When Model 1 re-renders a sprite (the camera moved beyond the 0.5 degree reuse tolerance), the refined detail is thrown away and recomputed, and a completed stage can pop in. Detail transferred from real sources is much more view-consistent than invented texture, so this is milder than for a generative upscaler, but it needs a looser reuse tolerance for refined sprites or a re-projection of the previous result, and probably a cross-fade.
* **What M4 and M5 cannot fix:** Model 1's holes, ghosting and depth errors. An artifact that is sharpened is still an artifact, and Model 1's quality is still evidenced by one seed and three held-out assets (12.2).
* **Lighting.** Normals stay at Model 1's resolution, so fine surface detail does not reach the lighting. A normal band could be added later in the same way.
* **Colour assumptions.** Detail transfer assumes colour is mostly view-independent, which fits the shadow-free renders (4.1) but not strong speculars.
* **Storage.** High-resolution bands add per-asset storage, which cuts against the compact-asset goal of the signature direction (6.1).

### 6b.8 Evaluation and order of work

Baselines every stage has to beat, measured on the held-out assets at the target resolution: **(a)** plain bilinear magnification (what scene mode does today), **(b)** Model 1 plus the non-learned edge filter, **(c)** non-learned detail transfer (average the sampled bands, no network), **(d)** for the "not just a high-resolution Model 1" claim, a Model 1 run natively at 1024 px from 1024 px sources, compared on quality and cost. Metrics: `psnr_fg` and LPIPS at 1024, alpha IoU and boundary accuracy, stability when orbiting, GPU ms per pass, VRAM. A selftest in the style of 5.8: with the target view's own bands and perfect depth the stages must reproduce the ground truth, and the downsampled output must equal Model 1's rgb.

1. Benchmark Model 1 scene mode as it is (12.6 is WIP), so the new passes are not tuned on unknown numbers.
2. Re-render a few assets at 1024 px and prototype the non-learned detail transfer: this measures how much of the gain misalignment costs before any training.
3. Add the non-learned M4 baseline and the three-class pass scheduler with stub passes.
4. Train and export M5 stage 1, then stage 2; then the learned M4 if the baseline is not enough. Add the new architectures to `tools/archs.py` and `tools/export_onnx.py` (dynamic shapes) and a runner in the Rust engine.
5. Benchmark each addition against baseline (a).

---

## 6c. Primary research direction: Co6Funcnet, the function-set model

> **Design only.** Nothing in this section is implemented, trained or measured. Every cost and quality statement is an estimate or a hypothesis, and is marked as such. The numeric thresholds of the pass/fail gates in 6c.7 are to be fixed before the pilot is run, so the results cannot be argued after the fact.

### 6c.1 The idea

`co6funcnet` (Co6Funcnet) is a sibling of Model 1. It keeps everything Model 1 does (the same warp, the same source views, the same training data and the same G-buffer output contract, 3.6) and adds a second kind of input and output: **a set of exact mathematical curves**, one function per curve.

* **Input.** For each of the K source views, the outline of the object and the outlines of its major interior components, as parametric curves (piecewise cubic Bezier or B-spline segments), each with an edge type, a persistent identity and a visibility flag (6c.3).
* **Output.** The same kind of curve set for the **target** view, including novel camera directions the network has never seen, next to Model 1's G-buffer.
* **Use.** The predicted curves are not drawn as an overlay. They are used algorithmically to make Model 1's edges and region boundaries sharp at any output resolution (6c.6).

The curves are derived from the **meshes at render time** (6c.4), so they are exact, and they do not depend on any output of Model 1. Viability is tested first by a function-only model, `fu7functest` (6c.7), before any Co6Funcnet sibling is trained.

**How this relates to the other directions.** Model 3 asks whether a compact code can replace the source views. Co6Funcnet keeps the source views and the warp, which is the proven path, and asks whether exact curves in addition give sharper results. M4 and M5 (6b) refine Model 1's pixels; Co6Funcnet adds geometric information that a 256 px raster cannot carry. The curves do not create texture detail (6c.6), so M5 remains the tool for that.

### 6c.2 Scope: only above the native resolution

Curves are used only for sprites larger than the RGB model's native maximum resolution (256 px, the resolution of the source views). At or below it, Model 1 is used as today, with M4's non-learned baseline if wanted.

* Far objects never load curves. Only the nearest objects use this path (the DLSS planner caps near objects at 4, 6b.7), so a generous curve-segment budget per object is affordable (estimate).
* If curves beat the current magnification path, `re4edge` needs only the 256 px and lower data, and the 1024 px mask and depth pack for M4 (6b.4) becomes unnecessary. If curves lose, M4's above-256 px path stays.
* An object growing past 256 px switches paths and can pop. Plan hysteresis or a cross-fade, and a check that both paths agree at 256 px.

### 6c.3 What a curve set contains

| Edge type | View-dependent? | How it transfers to a target view |
|---|---|---|
| Occluding contour (the silhouette and interior depth discontinuities) | yes: it slides across the surface as the camera moves | stored per view; a source's contour only brackets the target's, so this is where the network has to learn |
| Crease (sharp feature edge) | no, fixed in 3D | stored with 3D points and persistent edge IDs; projected into the target, duplicates from the K sources merged by ID; expected to transfer almost exactly |
| Material boundary | no, fixed in 3D | same as crease; only for assets where the mesh splits are meaningful (a single-material asset has none) |

Each curve stores its type, its identity, its control points in 3D (R units, so they can be projected through any camera) and a per-view visibility flag. The final list of types is open: "major interior components" depends on how an artist split the mesh, which is inconsistent across assets, so the first version uses the three types above and adds material boundaries only where they are meaningful.

### 6c.4 Ground truth and data

**The meshes are the source of truth; the renders validate them.** The export is a planned extension of `blender_render_asset.py` (it does not exist yet), run by the curator pipeline so that a new dataset can be produced quickly.

* Curves are computed from the **evaluated, post-modifier geometry**, as `compute_bounds` already does, and projected through exactly the same camera as the render (3.2). A half-pixel convention error would remove the gain, and convention mismatches have caused most of this project's past bugs.
* **Visibility** is set per view by a depth test against that view's rendered depth, with a tolerance on the order of the existing `vis_tol` (0.04 R).
* **Alignment gate** (in the style of `Asset.calibrate`, 3.4): the visible contour curves must agree with the high-resolution mask boundary, and the creases with the depth and normal discontinuities, within a threshold. An asset that fails is **excluded, not corrected**. This also catches the known mesh versus render mismatches: alpha-cutout textures, transparent or emissive materials, displacement, normal-mapped silhouettes, and dense scans whose creases are noise.
* **Poses.** Use the same `--n_views` and `--seed` as `assets2`, and render at 1024 px, so one re-render serves this direction and M4 / M5 (6b.6). The views must share poses and calibrated `R` with the 256 px sources.
* **Leave-one-out.** The target view's own curves must never reach the inputs. The exporter stores every view's curves separately so the loader can enforce this. The static 3D creases and material boundaries are a separate question: see variant B in 6c.7.
* **Storage.** Curves are kilobytes per view (estimate), against about 3 MiB per 1024 px detail band for M5. The `.gzc` random-access scheme (4.6) could fetch the curve data of only the nearest objects.

### 6c.5 The model

Co6Funcnet takes Model 1's inputs plus the source curve sets **warped into the target camera** (the explicit 3D points projected through the target camera; optionally also rasterised into a few low-resolution auxiliary channels for the convolutional trunk). Model 1's heads are unchanged. The curve heads act on the warped curve points:

* a keep-or-drop **gate** and a small **offset** per point, which is the same warp-and-gate pattern as Model 1's blend weights and M5's gates;
* heads zero-initialised, so at step 0 the output is plain non-learned curve transfer and the network can only improve on it;
* losses: a point-to-curve distance (Chamfer-style) per edge type against the exact ground-truth curves, plus Model 1's losses unchanged.

Creases and material boundaries should need little learning. The occluding contours are where learning is expected to help (hypothesis). Curves that appear in none of the K sources cannot be gated in; whether the model should also create curves is open.

**Joint model or separate pass (open).** A shared trunk (Model 1 plus curve heads, trained jointly as multi-task) would run on every Model 1 pass and could not be deferred, which breaks the priority rule of 6b.4. A separate network on the warp inputs can be deferred like M4 and M5 but repeats the encoder cost. The leaning is towards the separate network; the pilot's pipeline test (6c.7) decides.

### 6c.6 Using the curves

The sharpening is non-learned and deferrable:

1. **Alpha** is computed from the distance to the outline curves, with analytic anti-aliasing at the output resolution, instead of bilinear magnification of Model 1's alpha.
2. **Region-constrained upsampling** of rgb, normals and depth: interpolation is blocked across curves, pixels near a curve take their colour from the same side, and interior colour is pushed outward to the curve so that Model 1's soft 256 px silhouette leaves no halo or background fringe. This is expected to be the make-or-break part.
3. **Guide for M5**: detail bands are not applied across a curve.

**Cost (estimate, to be benchmarked).** A raster pass costs per pixel, so doubling the resolution quadruples it; Model 1 run natively at 1024 px would cost about 16 times its 256 px cost (6b.7). Sharpening only touches a thin band around the edges, so its cost should grow roughly with the resolution rather than its square. The network can stay at 128 to 256 px while the curves are evaluated at output size. The curves are flattened to short line segments, binned into screen tiles and evaluated only inside the band, with a per-object segment cap.

**What curves cannot do.** They sharpen only at their own location; they do not restore texture detail inside a region, and a painted detail with no geometric or material boundary has no curve at all. A material boundary does not always coincide with a visible colour change. At 4x magnification a razor-sharp edge over soft interior colour can look mismatched, so the result needs a perceptual check as well as numbers. Ideas for the interior colour are collected in 6c.10 (deferred).

### 6c.7 Pilot first: `fu7functest`, a curve-only model

Before training a Co6Funcnet sibling, train **one small model that does only the curve pipeline**: `fu7functest` (Fu7Functest), the function-only model whose job is to test whether Co6Funcnet is viable. It takes the K source curve sets and the target camera and returns the target curve set, with no rgb and no normals, so it isolates the curve question from everything Model 1 already does. It is not a view-synthesis model and cannot render an object by itself; its curves only become an image through the sharpening algorithm (6c.6) together with a Model 1 render. Checkpoints follow the usual convention, `fu7functest_s<steps>k_a<assets>_r<revision>`. The parameter budget is to be decided; it should be small enough to train quickly on the new curator dataset.

**What its result decides.** If the gates below pass, Co6Funcnet inherits the curve design (inputs, gates and offsets, losses) and the sharpening algorithm, and the open question of a joint model versus a separate pass (6c.5) is settled by the pipeline test. If they fail, Co6Funcnet is not built in this form, and the baseline ladder shows which part failed (transfer, contour learning, or sharpening).

**Two variants.** A uses only the K sources' per-view curves. B adds the static per-asset 3D creases and material boundaries. B is a sparse mesh skeleton, which would change the "no mesh" positioning of this project, so the A versus B result decides whether that cost is worth paying.

**Baseline ladder** (edge error in pixels at 1024 px, on the same held-out split as Model 1, plus more held-out assets):

| # | Baseline | Role |
|---|---|---|
| 1 | Model 1's own sub-pixel contour taken from its soft alpha | the headroom: how far Model 1's contour is from the exact outline |
| 2 | the nearest source's curves, reprojected, no learning | simplest transfer |
| 3 | barycentric transfer of all K sources with a visibility test against the warped target depth, no learning | the non-learned curve baseline |
| 4 | the learned pilot | must beat 3 |

**Metrics, per edge type:** median and 90th-percentile edge error, boundary F-score at 1 px and 2 px, and corner and thin-feature error reported separately, since a median hides exactly the cases the curves are meant to preserve.

**Pipeline test without a sibling.** Run the pilot's curves together with the frozen `co1impostor_s50k_a60_r2` through the sharpening algorithm (6c.6) at 512 and 1024 px, and compare with (a) plain bilinear magnification and (b) M4's non-learned sharp baseline, using alpha edge error, IoU, LPIPS, stability when orbiting, and GPU ms with a fixed curve-segment cap. The existing `re4sharpedge.py` LOD configurations (`256:2`, `256:4`) are the natural way to set this up.

**Go / no-go gates** (thresholds fixed before running):

1. the non-learned transfer (baseline 3) must beat Model 1's own contour on creases and material boundaries;
2. the learned pilot must clearly beat baseline 3 on contours, judged on the 90th percentile and the F-score at 1 px, not only the median;
3. the end-to-end sharpening must beat M4's non-learned baseline.

If the pipeline test already reaches most of the gain, the right architecture is a deferrable pass like M4 and M5, and a joint Co6Funcnet may not be needed. A sibling is justified only if feeding curve information into Model 1 improves hole filling and blend weights beyond that.

### 6c.7b Fu8Curves: a curve-structured successor of the pilot

Status: implemented; a 50,000-step checkpoint runs at 0.37 ms GPU per frame at 256 px (12.6). Edge quality is not reported. Full description: [FU8CURVES.md](FU8CURVES.md).

The per-point Fu7Functest model drew its output as independently gated points, which gave jagged targets reproduced as many short straight
pieces, parallel duplicate strokes where two source views saw the same edge, almost no silhouette class, and no frame-to-frame identity
(flicker). Fu8Curves (`train_fu8curves.py`) keeps the same data, warp, depth test, splits and training harness and changes three things:

* **Targets** (`rebuild_targets.py`, writes `curves2.npz`): the silhouette (type 0) is the boundary of the 1024 px mask, every loop as one
  closed smoothed curve; interior contours (type 3) are the old contour chains kept only where there is a real depth step, merged,
  de-duplicated and capped at 30 per view; crease and material curves are unchanged. `plot_targets.py` draws them over neighbouring views
  (PNG + GIF) for a visual check before training.
* **Output**: the silhouette and interior contours are slots of a set decoder, each a closed (silhouette) or open (interior) cubic B-spline
  with few control points and a presence logit; crease and material curves keep the point-wise keep-or-drop head.
* **Losses**: a cost per present curve and a jerk (smoothness) penalty so fewer, longer, smoother curves win; presence is labelled by whether a
  slot is the nearest curve of some target points, which kills duplicates; and a temporal term: each sample is trained with its nearest
  neighbouring view, the predicted curves are lifted to 3D, re-projected into the neighbour and must land on its curves, penalised only
  beyond the discrepancy the ground-truth curves have themselves.

Data steps that come with it (no re-render): `regate_curves.py` re-judges existing assets with the final alignment gate (version 3, frozen
before any training; 42 of 60 `assets3` assets pass), reading `curves.npz`, the poses and `hr.gzc` (the 1024 px depth pack in the GZC
container, written by `blender_render_asset.py --hires_res 1024 --hires_gzc`; the curator does this by default).

```
python rebuild_targets.py --data_root assets3 --workers 4
python plot_targets.py --data_root assets3 --asset asset14 --compare curves.npz --mask
python train_fu8curves.py --data_root assets3 --cache_dir ./assets3_zstd --data_mode gpuzstd --steps 50000 --compile \
       --out_dir runs/fu8curves --calib_dir <calib_cache used for the cache conversion>
```

### 6c.8 Risks and open questions

* **Prediction accuracy is bounded by geometry.** The network sees the same K warped sources as Model 1, plus the exact source curves. Model 1's held-out depth error of 0.0087 R is roughly 3 to 4 px at 1024 (one pixel at 1024 px spans about 0.0025 R, 6b.5), so the visibility test in the target and the contour position are the weak points.
* **A sharp edge in the wrong place is worse than a soft one in the right place.** Colour must follow the curve (6c.6), or fringes and halos appear.
* **Contours transfer only approximately**, because they move with the view; they are the least certain part and the closest to the silhouette goal.
* **Component labels** depend on artist-made mesh splits and are inconsistent across assets.
* **Mesh versus render mismatches** (6c.4) must be caught by the alignment gate.
* **Thin features and corners** are where an approximate curve representation fails first; report them separately.
* **Threshold crossing** at 256 px can pop (6c.2).
* **Evidence is thin today:** nothing here is measured, and Model 1's own validation rests on one seed and three held-out assets (12.2).

### 6c.9 Order of work

1. Extend the render and curator pipeline: 1024 px passes, per-view curves with types and visibility, static 3D creases and material boundaries with persistent IDs, and the alignment gate. Also export a per-pixel UV pass, a chart-ID pass and an albedo pass: they cost almost nothing at this point and keep the options of 6c.10 open. Try it on a few new assets first.
2. Baselines 1 to 3, in particular the headroom measurement against Model 1's own contour.
3. Train `fu7functest`, variant A and then B.
4. The pipeline test with the frozen Model 1 at 512 and 1024 px, against bilinear magnification and M4's baseline, including GPU ms.
5. Decide: train the Co6Funcnet sibling, or ship the curves as a deferrable pass.

The ideas of 6c.10 are not part of this order of work.

### 6c.10 Deferred ideas: colour without a colour-predicting network

> **Ideas only: not started, not measured, no commitment.** Revisit only after `fu7functest` passes its gates (6c.7). All sizes and times below are estimates from stated assumptions.

The curves of 6c sharpen edges (6c.6) but do not supply the colour inside a region. The question collected here is whether the network can be relieved of filling in colour, so that it predicts a **pointer** (which region, which surface position, which source) and the colour is fetched from something seen or baked.

**6c.10.1 Constraints common to every route**

* **Registration.** The depth error of Model 1 (about 3 to 4 px at 1024 px, 6c.8) turns a pointer into sharp colour in the wrong place. Smooth and stochastic regions tolerate that; text and logos do not.
* **Unseen surface.** Every lookup route needs a deterministic filler for pixels that no source or atlas covers (diffusion from neighbouring colours, region mean, symmetry, a procedural fill). The filler gives plausible colour, not recovered colour.
* **Lighting.** Store albedo and add shading from the normals; lit renders bake lighting into the stored colour. View-dependent effects such as highlights need a material model.
* **Guardrail.** Where a network is kept, restrict it to flagged regions (holes, unseen areas), clamp the size of its correction and report where it was used.

**6c.10.2 UV lookup (sections of the unwrapped texture)**

Idea: break the object into the sections of its UV texture, predict per region which section it is, and apply that section's texture by vector maths. Findings so far:

* **Depth alone cannot give UV.** UV is authored data (seams, packing, rotation, mirroring), not a function of the shape. Closed forms exist only for simple shapes (a cube face by homography, a cylinder by angle and height); an arbitrary mesh has none.
* **It can be carried through the warp instead.** Export per-pixel UV and chart ID for each source view, warp them into the target with the depth as Model 1 does for colour, upsample them with the curves as barriers (UV is smooth inside a region and jumps exactly at a curve), and sample the atlas at full resolution. Colour is then looked up, not generated.
* **Chart borders are not the visible lines.** A seam is often invisible (the wrap-around line of a cylinder), so contours and creases do not enclose charts. Predict a dense chart label per pixel and let the curves sharpen its borders; a flood fill of closed loops leaks through any gap. Chart numbers are arbitrary per asset, so labels must be propagated from the sources, not classified.
* **Costs.** The atlas is per-asset data at runtime (a 4096² texture is tens of MB, estimate); assets without usable UVs (overlapping or mirrored islands, none) must be filtered out, like the alignment gate of 6c.4. Interpolating UV across seams or between charts gives garbage, so interpolation stops at chart changes.
* **Variant:** use all 118 views as a UV-tagged point cloud for wider coverage. It is mesh-like and changes the "no mesh" positioning (as variant B of 6c.7 does).

**6c.10.3 UVW (position-keyed lookup)**

glTF stores only 2D UV, so any W would be built at bake time. Three readings: W as a chart or layer label (adds no information); W as **object-space position**, a solid texture that needs no unwrap and has no seams; W as triplanar projection (re-textures the object, so it does not recover the original). The useful one is position-keyed colour stored in a sparse surface grid, a hash grid or coloured points. Depth error carries through unchanged, thin structures leak colour between nearby surfaces (separate them with normals or a surface ID), and material borders still need the curves as barriers.

**6c.10.4 Colour curves (diffusion curves)**

Extend each curve with the albedo on its left and right side; the interior colour is the smooth solution of a diffusion between the curves, so it is resolution-independent. The screen-space version (project the source curves with their colours into the target camera and solve there) needs no UV and is the one to try first. It suits flat and gradient regions, decals, logos and text, and tolerates small misregistration in smooth regions. Weaknesses: dense textures (grain, fabric, scans) need so many curves that the compression argument disappears; texture edges, unlike geometric ones, are not in the mesh, so vectorising the albedo is an ill-posed fit; fine detail between curves needs a residual.

**6c.10.5 Exponential level of detail with procedural or exemplar fills**

Edge length grows roughly linearly with resolution while detail inside regions grows with area (reasoning, not measured), so an exponential level-of-detail scheme can keep adding curves for structure while a synthesised fill covers the area detail. Three kinds of region:

1. flat or gradient regions: colour curves;
2. stationary or oriented stochastic regions (wood, stone, fabric): a procedural fill, or an exemplar tile synthesised at any resolution, with the orientation taken from the curves;
3. unique detail (text, logos, painted marks): finer curve levels or a raster residual.

A fill keyed to stable object-space coordinates does not care about the registration error that spoils sharp lookups. Hard parts: fitting procedural parameters to an arbitrary region is an inverse problem (hence exemplars); synthesised regions match statistics, not pixels (judge by LPIPS and texture statistics, not PSNR); crawling if the coordinates come from noisy per-frame depth; a classifier is needed to tell the region kinds apart; and it competes with M5's detail transfer.

**6c.10.6 Long-term vision: a line layer plus a fill pass**

A renderer in two layers: first a line layer (the curve set, with visibility resolved among the lines, which is cheap next to per-pixel work), then a fill pass (colour curves, procedural fills, raster residual) at lower resolution and upsampled with the lines as barriers, then shading from normals and depth. Difficulties: smooth surfaces have no lines, so large regions need shading from normals; closed regions are fragile (predict region labels densely); shadows, reflections and transparency do not come from lines; dense creases collapse below a pixel at distance and flicker, so the level of detail must drop minor lines early; a scene needs a streamable set of world curves; animated or skinned assets change their creases per frame; interiors make line visibility the dominant cost. This is a long-term target, not a planned deliverable.

**6c.10.7 Other routes that move colour out of the network**

| Route | What the model still predicts | What stores the colour | Main risk |
|---|---|---|---|
| Pure source copy (Model 1's warp, taken to the limit) | blend weights or a source index only | the K source images | disoccluded areas have nothing to copy |
| View-dependent texturing (best views blended by angle) | little or nothing | all 118 views or a subset | storage per asset, seams between views |
| Coloured surface points or splats | little | per-asset coloured points | mesh-like; needs per-asset fitting |
| Palette indices | region and palette index | a small palette per asset | only suits stylised assets |
| Material library | material class per region | a shared library plus parameters | misclassified regions look wrong |
| Exemplar tiles | region and orientation | one tile per region | plausible, not faithful |
| Symmetry or tiling reuse | the symmetry or repeat | half the data or one repeat | only assets that have it |
| Constrained residual | a small bounded correction | the transfer's own source | guarantees less than the others |

The cheapest first baseline is the existing warp with more of the 118 views, picked by viewing angle. Its coverage (how much of the target it reproduces exactly) is a better guide for choosing among the other routes than any of them is alone.

**6c.10.8 A swarm of tiny overfitted models**

One tiny model per section, overfitted to give that section's RGB; at render time the models of the visible sections are used (the precedent is KiloNeRF, which replaces one large network with thousands of tiny ones; per-texture tiny networks are also known from neural texture compression).

* **Input must be a surface coordinate plus view direction.** If the input is a camera angle and the output a section image, the model must reproduce parallax and foreshortening, which is novel-view synthesis again. With a surface coordinate the swarm is a neural texture: it replaces the atlas and the filling, but not the registration problem of 6c.10.2.
* **Fit to albedo sampled from the atlas at bake time**, not to the 256 px renders.
* **Variant with three low-resolution source views as extra input.** Registered views can add roughly the square root of the number of frames in linear resolution through classical multi-frame super-resolution (from memory), about 1.7x for three views, against a 4x target (256 to 1024 px); the rest comes from the weights. If the weights memorise the section, the views add little beyond alignment and highlights; if the weights are shared, the views carry the information but the tiny model must generalise and can hallucinate. Fit it to 1024 px targets and keep the held-out views out of the fit.
* **Seams and shimmer.** Sections need overlap blending where colour is continuous and a hard cut at curves where it is not, and coordinate inputs must be stable between frames.

**Size, training and inference estimates** (one model per 128x128 tile, 16,384 px). Assumptions: an effective 10 TFLOP/s for fused tiny MLPs (about 5 to 10% of tensor-core peak; the exact GPU is not known here, so scale linearly), fp16 compute, int8 weights in storage, one grouped persistent kernel, CUDA graphs, and many sections trained in one batched kernel. Reference sizes: raw RGB8 is 48 KiB per tile; BC7 is 16 KiB.

| Config | Params | Storage fp16 / int8 | FLOP per pixel |
|---|---|---|---|
| S: 32x32x4 feature grid + MLP 7-16-16-3 | 4.5k | 8.9 / 4.4 KiB | about 0.9k |
| M: 64x64x4 feature grid + MLP 7-32-32-3 | 17.8k | 34.8 / 17.4 KiB | about 2.9k |
| L: Fourier-feature MLP, 4 layers of 64 | 15.1k | 29.5 / 14.8 KiB | about 30k |

| Config | Inference floor per tile | Per 1 MP object | 4 near objects |
|---|---|---|---|
| S | 1.5 us | 0.10 ms | 0.4 ms |
| M | 4.7 us | 0.30 ms | 1.2 ms |
| L | 49.5 us | 3.2 ms | 12.7 ms |

| Config | Steps (assumed) | Training compute floor | Fused, overhead-bound (50 to 300 us/step) | Unfused PyTorch (about 1.5 ms/step) |
|---|---|---|---|---|
| S | 3k | 14 ms | 0.15 to 0.9 s | 4.5 s |
| M | 5k | 70 ms | 0.25 to 1.5 s | 7.5 s |
| L | 20k | 3.0 s | 1 to 6 s | 30 s |

* **Per asset with 100 sections:** about 0.9 MiB (S), 3.4 MiB (M), 2.9 MiB (L) in fp16 (BC7 of the same area is 1.6 MiB); training about 1.4 s (S) to 5 min (L) at the compute floor, and about 7.5 min (S) to 50 min (L) unfused.
* **Practical inference** for S and M is likely 2 to 5 times the floor, because weight fetch and launch overhead dominate; L is compute-bound. Per-section weights do not fit a static TensorRT engine well, so a grouped custom kernel that batches pixels by section is needed. Results can sit in the sprite cache and be re-evaluated only when the view changes.
* **Only S beats BC7 on storage** (about 2 to 3.6 times, for smooth content only); M and L are about equal to BC7 at int8, so they would be justified by view dependence or resolution-free sampling, not by size.
* **Capacity.** Memorising a tile's appearance from all 118 views is 118 x 16,384 x 3, about 5.8M values, against 4.5k to 18k parameters (a ratio of 300 to 1,300), which cannot fit. The estimates above assume the surface-coordinate form with mild view dependence.

**6c.10.9 Cheap tests before any training**

1. **UV oracle.** Ground-truth UV at 256 px, upsampled with the exact curves, sampled from the atlas, against the 1024 px render. This bounds the UV route.
2. **Albedo coverage.** How much of the render the atlas albedo explains; shows whether lighting and view-dependent effects break the premise.
3. **Warp coverage.** Warp the K sources' UV maps and chart IDs with ground-truth depth and measure the holes and errors; then repeat with noise matching Model 1's depth error.
4. **UV versus position lookup**, both with and without that noise, to see which coordinate degrades more gracefully.
5. **Colour-curve rate-distortion.** Ground-truth albedo edges as curves with sampled side colours, reconstructed by diffusion; reconstruction error against curve count per asset.
6. **Hybrid fill.** Reconstruct ground-truth albedo three ways (curves only, curves plus synthesised tiles, M5-style detail transfer); LPIPS and texture statistics against storage per asset, plus orbit videos for flicker.
7. **Swarm.** Fit configs S, M and L to real tiles; LPIPS against bytes and ms per megapixel, with mipmapped BC7 as the baseline.
8. **Views as input.** On the same held-out views: bilinear magnification of the warped sources; classical shift-and-add from three views; an overfitted per-section model without views; the same with the three views. If the last matches the third, the views add nothing.

---

## 7. Setup

### 7.1 Hardware and OS

The project was developed on **Windows 11 with an RTX 5070 Laptop GPU (Blackwell, sm_120, 8 GB)**; training is usually run inside **WSL2** (nvCOMP, CUDA graphs, cooler CPU) and everything else on Windows.
Any NVIDIA GPU with enough VRAM works. **Blackwell (RTX 50-series) needs a PyTorch build with CUDA >= 12.8** and, for the Rust runtime, a CUDA Toolkit >= 12.8. Defaults are sized for 8 GB (`batch 8`, `--gpu_budget_gb 3`).

### 7.2 Python environment

```powershell
python -m venv .venv                      # use a NEW venv on Windows: the existing venv / .venv folders are WSL venvs
.\.venv\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

`requirements.txt`: `Pillow, imageio, lpips, numpy, scipy, torch, torchvision, blosc2==4.14.1 (Python >= 3.11), zstandard==0.25.0, nvidia-nvcomp-cu12==6.0.0.12`.

**Environment the benchmarks in 12.5 were measured in:** WSL2, a Linux venv on Python 3.14, PyTorch 2.15.0 with CUDA 13.2 (`torch 2.15.0+cu132`), Triton 3.9, RTX 5070 Laptop GPU (sm_120, 8 GiB).

| Needed for | Packages |
|---|---|
| Any training / validation / viewers | `torch numpy scipy pillow` (the three training scripts import only these; `lpips` is optional, `zstandard` for the cache) |
| `--data_mode gpuzstd` | `zstandard`, `nvidia-nvcomp-cu12` (the version has **four** numbers; the converter does not need nvCOMP) |
| ONNX export for the runtime | torch with CUDA (fp16 export), optionally `onnxruntime` (verifies the ONNX; the **dynamic** export self-check only runs if it is installed) |
| `tools/bisect_trt.py` | `onnx` plus `trtexec` from the TensorRT package |
| `objaverse_curator.py` | see 4.1 |
| Blender | a Blender install; the curator takes `--blender <path>` (for example `D:\3D\blender.exe`) |

### 7.3 Where the data lives (a trap)

The scripts' default `--data_root` is `D:\project\renders`, but the curator writes to **`D:\project\assets2`**, and every document, the converter and the Rust runtime use `assets2`. **Always pass `--data_root D:\project\assets2`.**
Paths such as `D:\x\y` are converted to `/mnt/d/x/y` automatically when a script runs under Linux/WSL. Reading the renders through `/mnt/d` is slow (9p); with `--data_mode gpuzstd` only poses, calibration and validation assets
are read from it, which is why that mode is the recommended WSL path.

### 7.4 Rust runtime prerequisites (Windows)

| Prerequisite | Notes |
|---|---|
| Rust (stable, MSVC target) + Visual Studio Build Tools (C++) | the `cc` crate compiles the C++ TensorRT shim |
| NVIDIA driver | provides `nvcuda.dll`; `cudarc` loads it dynamically |
| CUDA Toolkit **12.8 or newer** (12.9 recommended) | needed for `cuda_runtime_api.h` at build time and `nvrtc64_*.dll` at run time (kernels are compiled at start-up with NVRTC). `CUDA_PATH` is set by the installer |
| TensorRT 10.x zip matching the CUDA major version | developed and tested with TensorRT 10.16.1 with the "CUDA 12.0 to 12.9" package. For CUDA 13.x take the 13.x zip and change the `cudarc` feature `cuda-12080` to `cuda-13000` in `Cargo.toml` |
| Python with torch + CUDA | **only** for the ONNX export, i.e. for the GUI's "prepare" job |

```powershell
cd D:\project\impostor_trt
$env:TENSORRT_DIR = "C:\TensorRT-10.16.1.x"                  # folder with include\ and lib\
$env:PATH += ";$env:TENSORRT_DIR\lib;$env:TENSORRT_DIR\bin"  # DLLs: in bin\ for TensorRT >= 10.16, in lib\ before
cargo run --release                                          # no arguments = the GUI
```

Build-time environment variables read by `build.rs`: `TENSORRT_DIR` (or `TRT_DIR`), `CUDA_PATH` (or `CUDA_HOME`), `TRT_LIB_SUFFIX` (default autodetected from `nvinfer_<N>.lib`, `_10` on Windows),
`IMPOSTOR_NO_TRT=1` (skip the shim; `cargo check` only, the binary will not link), `IMPOSTOR_NO_PROGRESS=1` (compile without TensorRT's `IProgressMonitor`: no build progress bar or cancel).

### 7.5 First-run checklist

```powershell
# 1. data
python train_neural_impostor.py --mode validate --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
python convert_gpu_cache.py --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache
# 2. code sanity (no data needed)
python train_neural_impostor.py --mode selftest
python train_neural_texture_geometry.py --mode selftest
python train_neural_texture_geometry_signature.py --mode selftest
# 3. speed / memory on your GPU
python train_neural_texture_geometry_signature.py --mode bench
```

---

## 8. Training workflows (end to end)

All commands from `D:\project`. Replace paths as needed; add `--cuda_graph --step_sleep_ms 25` on a laptop.

**Model 1: impostor**
```powershell
python train_neural_impostor.py --mode train --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
python train_neural_impostor.py --mode train --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --multires      # tight crops at random resolutions
```

**Model 2: texture + geometry** (share the calibration with the impostor)
```powershell
python train_neural_texture_geometry.py --mode train --data_root D:\project\assets2 `
    --out_dir D:\project\runs\texture_geometry --calib_dir D:\project\runs\impostor\calib_cache
```

**Model 3: signature (secondary research direction, work in progress)**
```powershell
python train_neural_texture_geometry_signature.py --mode train --data_root D:\project\assets2 `
    --out_dir D:\project\runs\texture_geometry_signature --calib_dir D:\project\runs\impostor\calib_cache
python train_neural_texture_geometry_signature.py --mode bake --checkpoint <ckpt_best.pt> --data_root D:\project\assets2 `
    --out_dir D:\project\runs\texture_geometry_signature --calib_dir D:\project\runs\impostor\calib_cache
```

**How the two current checkpoints were trained** (reconstructed from their stored `args`, defaults omitted; run from the project folder, so the relative paths resolve):
```bash
python3 train_neural_impostor.py --data_root assets2 --out_dir runs/t1_s50k_a60 --steps 50000 \
    --data_mode gpuzstd --cache_dir gpu_cache --compile --multires                      # -> models/co1impostor_s50k_a60_r2.pt
python3 train_neural_texture_geometry.py --data_root assets2 --out_dir runs/t1_s50k_a60 --steps 50000 \
    --data_mode gpuzstd --cache_dir gpu_cache --compile --multires                      # -> models/co2texgeo_s50k_a60_r1.pt
```
The stored `args` do not record the exact command line, only the resulting values. Use a different `--out_dir` per run to avoid the overwrite described in 2.

**WSL fast path** (whole set compressed in VRAM, CUDA graphs, cool CPU):
```bash
python train_neural_impostor.py --data_root /mnt/d/project/assets2 --out_dir ~/runs/impostor --data_mode gpuzstd \
    --cache_dir /mnt/d/project/gpu_cache --step_sleep_ms 25 --cuda_graph
```
Copy `runs/impostor/calib_cache` into the WSL `--out_dir` (or pass `--calib_dir`) so the cache's baked `R` matches.

**Inspect a checkpoint (Python)**
```powershell
python test_neural_impostor.py --ckpt runs\impostor\ckpt_best.pt                  # tk viewer: every output next to ground truth, baselines, error maps, view-sphere minimap
python test_neural_impostor.py --mode export --assets val                         # headless: metrics.csv, summary.json/txt, PSNR maps, worst-view montages
python view_impostor_3d.py --ckpt runs\impostor\ckpt_best.pt                      # live browser viewer on http://localhost:8765
```
These Python tools target `ImpostorNet`; use the Rust viewer for Model 2 and the PyTorch scripts for Model 3.

**Take a model to the runtime**: copy the checkpoint into `models\` and follow section 9, or run `tools\export_onnx.py` yourself (10.5).

---

## 9. The Rust GUI

`cargo run --release` (no arguments) opens an egui window (`eframe 0.31`, OpenGL backend, 1360x860) for the whole workflow:

```
pick a checkpoint ─► it is inspected (architecture, standard/multires, resolutions, step) ─► big button
   ─► missing ONNX files / TensorRT engines are exported and built in the background (log, progress bar, Cancel)
   ─► the model renders live in the same window
```

### 9.1 The workflow

1. **Model panel.** Everything under `..\runs` and `..\models` is listed; *Browse* picks others. `tools\inspect_ckpt.py` reads the checkpoint (architecture, signature / conditioning dims, multires, `res_set`, resolution, `k_max`, base channels, step, best validation PSNR, parameter count, file size)
   without importing the training code.
2. **Build.** Missing ONNX files are exported (`tools\export_onnx.py`) and compiled to engines with progress and **Cancel**. Engines are **cached** in `engines\<run>__<checkpoint>\<weights>_k<K>_<precision>_r<res or dyn>.{onnx,engine,meta.json}`, stamped with the
   checkpoint size / mtime, the GPU name and the TensorRT version, and **rebuilt automatically** when any of them changes.
3. **View.** Orbit (drag), dolly (wheel), double-click resets. Settings are saved to `impostor_gui.json`.
4. **Python.** Point *Python* at a Windows interpreter with torch + CUDA, **or** tick *Advanced > Run Python inside WSL* and give the interpreter as seen from WSL (e.g. `/mnt/d/project/.venv/bin/python`). The WSL option shells out through `wsl.exe -d <distro> -e <python>` and converts `D:\x` to `/mnt/d/x`.
   *Test Python* (header bar) shows what was found.
5. **Multires models** add a *Target resolutions* list (each ticked resolution is its own cached engine; *Add resolution* accepts any multiple of 8 up to the source resolution), or **one dynamic-resolution engine** (tick *One dynamic-resolution engine*, set the smallest size, default 32)
   that renders any multiple of 8 chosen at run time. A *Multires target camera* panel offers resolution (`T`), crop **Tight / Fit to zoom / Full frame** (`X`) and *loosen crop* (`,` `.`). Ground truth, compare and error views are cropped identically.

### 9.2 Controls (GUI and `impostor_trt run`; same as the browser viewer)

| Input | Action |
|---|---|
| drag / wheel / double-click or `R` | orbit / dolly (1.6 to 4.0 R; the models train at 2.5 R) / reset |
| `1` `2` `3` `4` | RGB / normals / RGB + normals / RGB + normals + depth |
| `N`, `D` | toggle normals, toggle depth |
| `O`, `C` | cycle source (neural, original, compare, error) / toggle compare |
| `V`, `H` | snap to dataset views / hold-out (remove that view from the sources so the network is not given the answer) |
| arrows, `Space` | rotate 5 deg / auto-orbit |
| `P`, `+` `-` | smooth or pixelated scaling / tile size |
| `[` `]` | previous / next asset (assets tagged `VAL` were held out of training) |
| `T`, `X`, `,` `.` | multires: target resolution / crop mode / tighter, looser crop |
| `Esc` | quit |

The **error** views are heat-maps against the real render: colour error scale 0.25, normal error scale 30 deg, depth error scale 0.1 R. Elevation is clamped to +-88 deg (the roll convention is undefined on the poles).
The window title shows fps, GPU ms per frame and the source views in use.

### 9.3 Scene mode ("4 Scene")

Walk through a 3D world and place neural assets in it. **Every object is drawn by the network** (warp plus engine); the floor, sky and light blocks are ray-traced analytically in the same CUDA pass.
The network does not run for every object on every frame: a frame is only rendered when something changed, an object's network output is cached and re-used while it still looks right, and the passes that are needed are prioritised, budgeted and sized by how big the object is on screen. These optimisations are described in 9.3.1.

* **Player:** first-person capsule (eye 1.7 m, radius 0.3, height 1.8; walk 3.2 m/s, sprint 6.5 m/s, jump 6.5 m/s, gravity 20 m/s^2), WASD + mouse look, collision with placed assets (cylinders).
* **Placing:** pick an asset in the panel (or `1`-`9` / wheel; slot 1 is the light block), aim at the floor, left click to place, right click or `X` to remove. `Q`/`E` rotate, `R`/`F` scale, `G` snaps to a 0.5 m grid, `F5` / `F9` save / load `scene.json`. A translucent ghost shows the landing spot (red = blocked). Reach 12 m, pick reach 16 m, draw distance 120 m.
* **Light blocks** (up to 64 placed, 8 shading a frame): glowing cubes whose Lambert light uses **the network's predicted normals**; colour, intensity and range are adjustable; lower *ambient* for night.
* **How an object is drawn:** a "sprite camera" sits exactly at the player's eye, looks at the object and is expressed in the object's local frame as the target camera of the unchanged warp / network. Far objects use a virtual camera within 4 R and the sprite is zoomed back to size. The network's rgb / normal / alpha / depth are z-buffer composited (`k_sprite`),
  alpha-weighted so transparent texels do not bleed. Up to **8 different assets** stay resident in VRAM; the **256 nearest** visible objects are drawn (`MAX_OBJ`; nothing beyond 120 m); off-screen objects skip their network run.
* **Per-object LOD** (*Per-object resolution (LOD)*, default on for multires + dynamic engines): each object runs the network at a size matching its screen size (steps 32, 48, 64, 96, 128, 192, 256, 384, 512), with a *LOD quality* slider. See `DYNAMIC_RESOLUTION.md`.
* **Limitations:** no shadows, perspective of far objects is a billboard approximation, standing right next to an object is outside the 1.6-4 R range the models trained on. A cached sprite can lag the camera slightly (by at most the reuse tolerance), and under load a new object can appear a few frames after it comes into view (9.3.1).

#### 9.3.1 Scene workload optimisations

A scene frame has a fixed cost (sky, floor, light cubes, compositing, read-back) plus one network pass per object that needs one. The optimisations below cut the number and the size of those passes, and skip frames that would be identical. None of them changes the network, the warp maths or the orbit viewer (which keeps its CUDA graph); scene frames are issued eagerly because the object list changes every frame (`render_scene` in `pipeline/scene_gpu.rs`).

| Optimisation | What it does | Where |
|---|---|---|
| **Render only when needed** | `Session::render_scene_on_demand` hashes everything that decides the image (window size, K, resolution, LOD settings and ladder, and `SceneState::fingerprint()`: player pose, FOV, ambient, fog, every object and light, the placement ghost and its settings, the crosshair target and what it hits, the resident assets). If the hash equals the last submitted frame's and the `dirty` flag is not raised, **nothing is submitted**: the GPU idles and the last frame is only flushed to the window. The player pose and aim point are quantised (1 um / 1 urad) so float jitter from collision push-out never causes a redraw. egui is asked to repaint only after a submitted frame, while the benchmark checkbox (*continuous*) is on, or to hide the on-screen message; otherwise it wakes on input events by itself | `session.rs`, `scene.rs::fingerprint`, `gui/scene_ui.rs` |
| **Sprite cache** (re-use) | An object's network output (fp16 rgb, normal, alpha, depth) stays in a GPU **sprite slot**. The sprite camera sits at the player's eye, so turning the head, changing lights, fog, ambient or the crosshair highlight never changes what the network would produce: those frames only composite. A cached sprite is re-used while all of these hold: same asset and placement, the same K source views selected, the virtual sprite camera moved by less than the **sprite reuse** tolerance (default 0.5 deg, relative to its distance), and the cached resolution is between 1x and 2x of what is needed now (more than 2x would alias without mip-maps). A re-used sprite is composited with the *current* camera, framed by its own crop and virtual distance, so walking toward a far object just rescales it (far objects use a virtual camera clamped to 1.6-4 R, so only a change of bearing makes them stale). Any change of model, K, resolution list or LOD quality invalidates every sprite (`cache_cfg`). The placement ghost has one fixed cache entry of its own, because it moves every frame | `scene.rs::SpriteCache`, `SpriteEntry::reusable` |
| **Re-render priority and budget** | Walking moves many sprite cameras at once, and turning brings new objects into view; re-rendering them all in one frame is what makes movement stutter. Stale sprites are ranked: the placement ghost first, then objects with no sprite at all (largest on screen first), then stale ones by how far past the tolerance they are times their size on screen. Passes are taken from the top while they fit **both** the count limit (*re-render budget / frame*, default 8, 0 = no limit) and the cost limit (below); at least one pass always runs, so there is progress. The rest keep their slightly older sprite (composited with the current camera). A new object that gets no pass is not drawn until it does. While anything is deferred the frame is repeated even if the view stands still | `scene.rs::build_frame` (pass 2) |
| **Frame-time governor** | Each pass has a relative cost `pass_weight(res) = 1 + (res / 64)^2` (a fixed launch part plus a part that grows with the pixels). `frame_ms_target` (default 25 ms, 0 = off) is a **ceiling, not a target**: the measured frame time (CPU work plus the wait for the GPU, smoothed, not vsync or UI) steers an adaptive weight budget `pass_budget_w` (start 16, range 2 to 600). When a frame runs over the ceiling the budget is cut in proportion to the overshoot (at most halved per frame); it only grows back, by about 5% per frame, while frames are under 70% of the ceiling and sprites are waiting. Short frames are never padded, so the frame rate is not pinned at 1000 / ceiling. The fixed per-frame cost cannot be cut this way; that is what the render scale is for | `scene.rs::adapt_pass_budget`, `pass_weight` |
| **Visibility culling** | `object_view` skips an object that is beyond 120 m, entirely behind the eye, or whose screen rectangle is empty after clipping: **no warp and no network run**. The sprite window is clipped against the near plane before it is projected, so an object beside you whose window reaches behind the eye is culled instead of drawn full screen. An object that is big but mostly off screen still gets the resolution its full frame needs. Compositing (`k_sprite`) is launched only over the object's screen rectangle | `scene.rs::object_view` |
| **Per-object LOD** | Each object picks the smallest resolution of the ladder that gives about one network pixel per screen pixel of its sprite frame (`pick_res`, scaled by *LOD quality*). The ladder of a dynamic engine is `32, 48, 64, 96, 128, 192, 256, 384, 512` limited to its range; for static engines it is the resolutions that have an engine. The warp's hole-closing iterations follow the crop and resolution of each object (2 to 12) | `scene.rs::pick_res`, `session.rs::scene_ladder` |
| **Passes grouped by resolution** | The passes of a frame are sorted by resolution before they run, because on a dynamic engine every change of resolution re-binds all tensor shapes and costs more than a small pass. Compositing still goes far to near | `pipeline/scene_gpu.rs` |
| **Sprite slots** | 256 slots (one per drawable object), allocated lazily, 16 bytes per pixel (rgb 3 + normal 3 + alpha 1 + depth 1, fp16). A slot starts at 128 x 128 pixels and, the first time an object needs more, jumps straight to the full source resolution, so a slot is re-allocated at most once instead of at every LOD step (an allocation synchronises the stream). A re-used sprite keeps its slot, a stale one overwrites its own, a new one takes a free slot or the least recently used slot whose owner is not drawn this frame | `scene_gpu.rs::sprite_ptrs`, `scene.rs::build_frame` (slots) |
| **Resident assets without copies** | Up to 8 assets live in VRAM at once. Rendering an object only re-points the pipeline's cached device pointers at that asset's buffers (restored after the frame, so the orbit viewer's graph stays valid): no copies and no engine re-binding | `scene_gpu.rs::add_resident` |
| **Warm-up** | On entering scene mode every resolution of the LOD ladder gets one eager pass, so the first frame that picks a size does not stall on TensorRT's lazy initialisation | `Pipeline::warm_resolutions` |
| **Render scale and light limit** | The scene is rendered at *render scale* (default 0.6) of the window, at most 1920 x 1080, and upscaled by the GUI: the main knob for the fixed cost. Only the 8 nearest light blocks (of up to 64) shade a frame, plus the placement ghost | `gui/scene_ui.rs`, `settings.rs` |

**One scene frame**

```
CPU  build_frame   cull + plan every object  ->  LOD resolution  ->  K source views
                   ->  look up the sprite cache (re-usable? how stale?)  ->  pick the stale sprites that get a pass now
                   ->  draw list far to near, one sprite slot per object
GPU  upload the scene block + per-object parameters (pinned, double-buffered)
     k_scene_base                                              sky, floor, light cubes, z
     for each object that needs a pass, sorted by resolution:  warp kernels + TensorRT, then k_copy_u16 x4 into its sprite slot
     for each object, far to near:                              k_sprite  (fresh or cached sprite, current camera)
     k_scene_present  ->  pinned read-back; the window shows frame N-1
CPU  commit_sprites (what the GPU now holds)  ->  adapt_pass_budget (frame time)  ->  dirty = (deferred sprites remain)
```

**Scene knobs** (Scene panel). Only *render scale*, the scene file and `vsync` are saved in `impostor_gui.json`; the others are per session.

| Control | Default | Range | Effect |
|---|---|---|---|
| Render scale | 0.6 | 0.25 to 1.0 | internal resolution as a fraction of the window |
| Sprite reuse (deg) | 0.5 | 0 to 3 | how far a sprite camera may move before the object is re-rendered; 0 = only when exactly unchanged |
| Max frame time (ms) | 25 | 0 to 100 | frame-time ceiling for the governor; 0 = off |
| Re-render budget / frame | 8 | 0 to 64 | most network passes per frame; 0 = no limit. It applies together with the frame-time ceiling (the stricter one wins) |
| Per-object resolution (LOD) | on | multires models only | on = each object picks its size; off = one resolution for all |
| LOD quality | 1.0 | 0.5 to 2.0 | network pixels per screen pixel; lower = faster and softer |
| Populate | 5 / 10 / 50 / 100 objects in 4-10 / 10-25 / 25-60 / 60-115 m, 6 assets | | scatters a reproducible (seeded) population to stress these paths |

**Reading the HUD.** The overlay shows `N objects drawn [counts x resolution], R network passes (D deferred), work ms / max ms`. `R` close to `N` while you stand still means sprites are being re-rendered needlessly (raise *sprite reuse*); a `D` that stays above 0 means the budget or frame-time ceiling is what limits you.

**Super resolution (work in progress, not active).** `sr_plan.rs` plans per-object NVIDIA DLSS Super Resolution: an object would use it only when its sprite needs more pixels than the top of the LOD ladder (render at the ladder cap, upscale up to 3x per axis), with hysteresis (enter above 1.15x, leave below 1.05x of the cap) and a budget of the 4 nearest objects. The planning logic is unit-tested, and a Streamline 2.14 backend (`--features dlss`, Windows + RTX, commands `dlss-info` and `dlss-selftest`) exists, but **neither is wired into scene mode yet** and `SrCfg` defaults to disabled. Scene mode currently magnifies a sprite beyond the cap with the plain bilinear sprite sampler. The refinement stages M4 and M5 (6b) are the planned project-native alternative for this same case: they would take the place of the DLSS slot, ordered by the same pass budget (design only).

No scene-mode benchmark has been measured yet (12.6 is WIP): the optimisations above are described from the code, not from timings.

### 9.4 Settings (`impostor_gui.json`)

`python / use_wsl / wsl_distro / python_wsl` (how to start Python), `ckpt, weights (ema / raw), precision (fp16 / fp32), k (3 / 6)`, `opt_level` (TensorRT 0-5, default 5), `workspace_mb` (4096), `cache_dir, data_root, calib_dir, engines_dir`,
`use_graph`, `smooth`, `auto_tile / tile`, `wanted_res`, `dynamic_res / dynamic_min`, `scene_scale` (internal render scale as a fraction of the window, default 0.6, at most 1920 x 1080), `scene_file`, `vsync` (off by default so the scene is not capped at the monitor refresh; takes effect on restart).
Saved values override defaults key by key, so new settings appear with sensible defaults in old files.

### 9.5 Source layout

| File | Role |
|---|---|
| `main.rs` | clap CLI: `gui` (default), `build`, `run`, `bench`, `check`; loads engine metadata and wires up a `Pipeline` |
| `gui.rs`, `gui/scene_ui.rs` | the egui application. The **GPU session lives on the UI thread** (CUDA context + CUDA graph); Python, TensorRT builds and file dialogs run on worker threads and report through channels |
| `prep.rs` | everything between a checkpoint and an engine: running helper Python (native or WSL), the engine cache and its staleness stamps, the background export + build job with log / progress / cancel |
| `settings.rs` | `Paths::detect()` (finds the crate by looking for `tools/export_onnx.py`; the project root is its parent) and the persisted `Settings` |
| `session.rs` | one model + one asset + camera / display state + frame pipelining; knows nothing about windows. Also scene-mode glue (`MAX_RESIDENT = 8`, LOD ladder, `render_scene_on_demand`, populate) |
| `viewer.rs` | the lightweight `impostor_trt run` window (winit + softbuffer) |
| `scene.rs`, `pipeline/scene_gpu.rs` | scene world (objects, lights, player, collision, picking, per-frame draw planning, sprite cache, pass budget) and its GPU side (resident assets, sprite slots, passes, compositing). See 9.3.1 |
| `sr_plan.rs`, `dlss/` | per-object DLSS Super Resolution planning and the optional Streamline backend (`--features dlss`); **work in progress**, not yet wired into scene mode |

---

## 10. The Rust + TensorRT + CUDA + ONNX inference engine

The runtime replaces the Python viewer's per-frame work with a few hundred microseconds of GPU time and almost no CPU work. It supports all three models: **Model 1 (`impostor`) and Model 2 (`texgeo`)** feed the engine the same warp tensors,
so the CUDA warp, the compose kernel, the CUDA graph and the viewers are shared. **Model 3 (`signature`)** has no warp and runs only the decode half, without scene mode (6.6, `impostor_trt/SIGNATURE_MODEL.md`).

### 10.1 What replaced what

| Python viewer (per frame) | `impostor_trt` |
|---|---|
| scipy / numpy view selection + about 15 small host-to-device copies | `Selector` on the CPU (microseconds) + **one 160-byte parameter upload** |
| PyTorch warp (scatter_reduce splat, max-pool hole closing, two `grid_sample`, dozens of elementwise ops, each a kernel launch) | **hand-written CUDA kernels** (`src/kernels.cu`, compiled at start-up with NVRTC) |
| U-Net in PyTorch eager, bf16 autocast | **TensorRT engine**, strongly-typed fp16, builder optimisation level 5 |
| 100+ kernel launches, CPU-bound | the whole frame captured as **one CUDA graph** (1 launch) |
| panels / heat-map / `.cpu()` / PIL JPEG / HTTP / browser decode | compose + upscale + heat-map **on the GPU**, double-buffered pinned read-back, native window |
| CPU waits for each frame | CPU presents frame N-1 while the GPU renders frame N |

### 10.2 One frame

```
CPU:  Selector picks the K bracketing source views + barycentric weights  ──►  FrameParams (float[40])  ──pinned──► device (160 bytes)
GPU (all inside ONE CUDA graph):
   k_fill_u32     clear the K z-buffers to +inf
   k_splat        one thread per SOURCE pixel (grid Ws*Ws x K): unproject, transform, atomicMin of the bit-cast float depth into the target grid
   k_close        (hole_iters - 1) ping-pong passes: an empty pixel takes the min of its 3x3 neighbourhood
   k_close_min    the last pass fused with the min over K  ->  fused target depth d0
   k_warp         one thread per TARGET pixel: backward-sample all K sources, visibility test  ->  feats, glob, wrgb, wnrm, vv (fp16, same layout as PyTorch)
   TensorRT       enqueueV3 on the same stream  ->  rgb, nrm, alpha_logit, [depth]
   k_d0_to_half   only if the engine has no depth output (Model 1): the warp depth feeds the depth view
   k_compose      panel layout (rgb / normals / depth x neural / original / compare / error), heat-maps, smooth or pixelated upscale ->  u32 image
D2H copy into the pinned slot (2 slots, double-buffered)  ──►  the window presents the PREVIOUS frame
```

* **Asset upload** (`load_asset`): the host `u8 [n][11][H][W]` goes to VRAM in one copy; `k_prep_views` derives world-space masked normals (fp16, converting camera-space ones with the view rotation) and fp16 depth.
* **Cameras.** Source views are the full frame at `src_res`; `focal_s = (src_res / 2) / tan(fov / 2)`. The target camera is `(res, ht)`: pixel `(px, py)` has ray `(xn * ht, yn * ht, -1)` with `xn = (px + .5) / res * 2 - 1`, `yn = 1 - (py + .5) / res * 2`.
  `ht = h_full` and `res = src_res` is the classic same-camera case.
* **Parameter block** `float[40]`: `[0:3]` target position, `[3:12]` rotation (row-major), `[12:18]` source indices, `[18:24]` barycentric weights, `[24:30]` valid flags, `[30]` dataset view shown as "original", `[31]` channel mode,
  `[32]` source mode, `[33]` `ht`, `[34]` `ht / h_full`.
* **Memory.** All device buffers are allocated **once**, sized for the largest asset (`max_views` = the maximum over the cache) and the largest target resolution, so an asset or resolution switch never invalidates the graph. The output buffer holds up to `3 * 2 * 1024 * 1024` pixels.
* **Graph lifecycle.** The first frame runs eagerly (TensorRT initialises lazily on its first enqueue), then the stream is captured (`THREAD_LOCAL` capture mode). The graph is re-captured when the target resolution, hole-closing iterations (2 to 16) or display layout change (a few ms), and after scene mode re-binds a dynamic engine's shapes.
* **Timing.** Each slot records start / end / done events; the GPU time shown in the title is `elapsed(start, end)`.
* **Scene mode** does not use this graph: its frames are issued eagerly (one warp + network pass per stale object, then one composite per object), and only when something changed. See 9.3.1.

### 10.3 The CUDA kernels (`src/kernels.cu`)

NVRTC compiles the file at start-up for the GPU's own `compute_<major><minor>`, falling back to `compute_90`, then `compute_80`. No `nvcc` is needed. It is a line-by-line port of `warp_sources_cam` and `view_impostor_3d.panels`, with `grid_sample` semantics
(bilinear, zero padding, `align_corners=False`) reproduced explicitly.

| Kernel | Grid | Role |
|---|---|---|
| `k_prep_views` | `HW x n_views` | `raw` -> `depth16`, `nrm16` (world, normalised, masked) |
| `k_fill_u32`, `k_d0_to_half` | 1-D | z-buffer clear; copy warp depth into the depth output slot |
| `k_splat` | `Ws*Ws x K` | forward splat (z-buffer via `atomicMin` on positive floats, which order like unsigned ints) |
| `k_close`, `k_close_min` | `Wt*Wt x K`, `Wt*Wt` | hole closing; fused last pass and min over views |
| `k_warp` | `Wt*Wt` | backward sampling, visibility, all 13 + 5 feature channels |
| `k_compose` | 16x16 tiles over the output | panels, heat-maps, upscaling |
| `k_scene_base`, `k_sprite`, `k_scene_present` | per screen pixel / per object rectangle | scene mode: analytic sky / checker floor / light cubes, z-buffered alpha-weighted compositing of each neural sprite with Lambert lighting from the network normals, float to packed RGB |
| `k_copy_u16` | 1-D | scene mode: copies an object's fp16 network output (rgb, normal, alpha, depth) into its sprite slot, so later frames can re-composite it without running the network (9.3.1) |

### 10.4 The TensorRT shim (`csrc/trt_shim.cpp`, `src/trt.rs`)

A tiny C ABI over TensorRT 10.x so the Rust side does not bind the C++ API:

| Function | Purpose |
|---|---|
| `trt_build3` (+ `trt_build2`, `trt_build`) | ONNX -> serialized plan. **Strongly typed network** (precision comes from the ONNX types; TensorRT 11 is always strongly typed). Workspace limit, builder optimisation level, optional **progress callback and cancel** (`IProgressMonitor`), optional optimisation profile `min / opt / max` for dynamic resolution |
| `trt_load`, `trt_free` | deserialize a plan (fails with a clear message if built with another TensorRT version or GPU) and create an execution context |
| `trt_num_io`, `trt_io_desc` | tensor names, dtype, dims (`-1` = dynamic) |
| `trt_set_addr`, `trt_enqueue` | bind device pointers by name; `enqueueV3` (capturable in a CUDA graph once it has run) |
| `trt_is_dynamic`, `trt_res_range`, `trt_set_res` | dynamic resolution: detect, read the profile range, `setInputShape` for a square resolution (cached, host-side only so it is safe during graph capture) |
| `trt_version` | runtime version, used to stamp and invalidate cached engines |

`IMPOSTOR_TRT_VERBOSE=1` prints every builder message (including the real NVRTC error text). `pipeline.rs::ensure_engine` verifies every tensor's name, **fp16 dtype** and dims against what the runner needs and binds the shared buffers.

### 10.5 ONNX export (`tools/export_onnx.py`, `tools/archs.py`)

Only the **learned** part is exported; the warp runs in the CUDA kernels. For `impostor` and `texgeo` the graph takes five fp16 tensors and returns three or four outputs (the `signature` export takes `signature [1,D]` and `view [1,16]` instead, 6.6):

| Inputs | Shape | | Outputs | Shape |
|---|---|---|---|---|
| `feats` | `[1, K, 13, H, W]` | | `rgb` | `[1, 3, H, W]` |
| `glob` | `[1, 5, H, W]` | | `nrm` (unit) | `[1, 3, H, W]` |
| `vv` | `[1, K]` | | `alpha_logit` | `[1, 1, H, W]` |
| `wrgb`, `wnrm` | `[1, K, 3, H, W]` | | `depth` (texgeo; R units) | `[1, 1, H, W]` |

`H, W` is the **target** resolution. `archs.detect_arch` recognises the family **from the weights alone** (`encoder.in0.c.weight`, `texture.h_view.weight`, `geometry.h_view.weight`, `view.mlp.0.weight` for `texgeo`; `in0.c.weight`, `h_view.weight` for `impostor`; `texture_decoder.fc.weight`, `geometry_engine.fc.weight`, `upscaler.to_rgbd.weight` for `signature`) and `shapes_of`
recovers the constructor arguments from tensor shapes rather than trusting stored args.

```powershell
cd D:\project\impostor_trt
python tools\export_onnx.py --ckpt ..\models\co2texgeo_s50k_a60_r1.pt --out engines\texgeo_k3_fp16.onnx
python tools\export_onnx.py --ckpt X.pt --res 64,128,256 --out engines\m\r{res}.onnx         # one static graph per resolution (multires models)
python tools\export_onnx.py --ckpt X.pt --dynamic --res_min 32 --out engines\m\dyn.onnx      # ONE graph with symbolic H, W
cargo run --release -- build --onnx engines\texgeo_k3_fp16.onnx --engine engines\texgeo_k3_fp16.engine
```

Flags: `--weights ema / raw`, `--k 3 / 6` (6 needs a `k_max = 6` checkpoint), `--precision fp16 / fp32` (fp32 keeps fp32 maths inside, I/O stays fp16: the first thing to try when debugging precision), `--opset 17`, `--depth auto / yes / no`, `--fuse on / off`, `--u0 split / orig`, `--no_verify`.

**Mathematically identical rewrites** (same weights; they make the TensorRT graph smaller and avoid Myelin/NVRTC compile failures seen on Blackwell):

* `repeat_interleave` is replaced by `unsqueeze -> expand -> reshape` (the tracer builds its index on the CPU).
* `select(...)` instead of `Slice` on graph inputs (a graph starting with `Slice` failed to compile on Blackwell).
* **`u0` split** (`--u0 split`, default): `conv(cat(a, b)) = conv_a(a) + conv_b(b)`, removing the full-resolution Resize + Concat that broke TensorRT's NVRTC step (both models).
* **`h_view` fusion** (Model 2, `--fuse on`): the blend-logit 1x1 conv is split along its input channels so the decoder half is evaluated **once** and broadcast over the K views.
* A dtype-safe view embedding for a pure-fp16 network (Fourier phase computed in fp32 on the tiny `[B,3]` vector).

Export also **verifies against onnxruntime** if it is installed and writes `<name>.meta.json` next to the ONNX (and the engine; the stem must match):
`res, src_res, fov_rad, vis_tol, k, dynamic, res_min, res_max, bg, arch, has_depth, signature_dim, multires, model_type, res_set, p_loose, ckpt, ckpt_path, weights, precision, step, best_val_psnr, split` (the GUI adds `built` and `stamp`).
Impostor engines are exported with **three** outputs by default so previously built engines stay valid; the runner then derives a depth view from the warp.

### 10.6 Commands

```powershell
cargo run --release -- gui                                              # same as no arguments
cargo run --release -- build --onnx X.onnx --engine X.engine [--opt-level 5] [--workspace-mb 4096] [--dynamic --res-min 32 --res-opt 128 --res-max 256]
cargo run --release -- run   --engine X.engine [--asset asset7] [--scale 3] [--tile N] [--continuous] [--sync] [--max-fps N] [--no-graph]
cargo run --release -- bench --engine X.engine [--frames 2000]          # wall fps, GPU ms, per-stage breakdown
cargo run --release -- check --engine X.engine --reference refs\frame0  # parity against PyTorch
```

Shared data flags: `--cache-dir ../gpu_cache`, `--data-root ../assets2`, `--calib-dir ../runs/impostor/calib_cache`. Repeat `--engine` to load several target resolutions of one multires model (they must agree on architecture, K, source resolution and camera).
`run` only renders when something changes (so it does not heat the laptop at idle); `--continuous` renders flat out for FPS measurements; `--sync` presents the frame just submitted (lower latency, lower throughput).
`bench` measures four layouts (rgb, rgb + normals, all, and a compare/error layout) pipelined the way the viewer runs, then prints a per-stage GPU time table from 200 eager frames.

### 10.7 Dynamic resolution and per-object LOD

Multires checkpoints can be exported as **one dynamic engine** (optimisation profile `res_min / res_opt / res_max`, default 32 / 128 / 256) that renders any multiple of 8 chosen at run time; no retraining, because the networks are fully convolutional
(the decoder resizes to the skip tensor, pooling is global). The ONNX export always re-checks the graph at smaller sizes with onnxruntime, so a size baked in by tracing fails loudly at export rather than as a TensorRT shape error later.
Scene mode uses it for **LOD**: object resolution follows screen size, so a scene of many distant objects is far cheaper. A dynamic engine is usually a little slower than a static one tuned for one size; several optimisation profiles per engine are the next step if the gap matters.
Full details, file-by-file change list and a bring-up checklist: `impostor_trt/DYNAMIC_RESOLUTION.md`.

### 10.8 Engine cache layout

```
engines/
  <run>__<checkpoint>/ema_k3_fp16_r256.{onnx,engine,meta.json}     static, per target resolution
                      ema_k3_fp16_rdyn.{onnx,engine,meta.json}     dynamic resolution
                      ema_k3_fp32_r256.{onnx,meta.json}            fp32 reference ONNX (debugging)
  bisect/                                                          leftovers of tools\bisect_trt.py (safe to delete)
```

An engine is valid only for the **GPU and TensorRT version** it was built with (the stamp records both). Rebuild after changing either, the checkpoint, or the precision.

---

## 11. Verification, benchmarking and troubleshooting

### 11.1 Verify the Rust port before trusting it (2 minutes)

```powershell
python tools\dump_reference.py --ckpt ..\models\co2texgeo_s50k_a60_r1.pt --out refs\tg0 --az 35 --el 20      # freeze one frame of the ORIGINAL PyTorch pipeline (no export patches)
cargo run --release -- check --engine engines\...\ema_k3_fp16_r256.engine --reference refs\tg0
```

`check` first compares the **view selection** (Rust hull vs. scipy), then per feature channel (`rgb.r ... cos_s`) the mean / max difference and the fraction above 0.05 between the CUDA warp and the PyTorch warp, then the global channels, the **composited-RGB PSNR**,
the mean **normal angular error** and, for Model 2, the **depth error** in R units. It prints PASS above 35 dB (fp16 TensorRT versus bf16 PyTorch). A handful of boundary pixels may differ by one texel (different `floor` rounding); mean feature differences should be about 1e-4 or less.
If features agree but PSNR is low, export with `--precision fp32` to rule out fp16.

### 11.2 Benchmarking

* Runtime: `impostor_trt bench` (section 10.6).
* Training: `--mode bench` of each script (peak VRAM, step breakdown, batch-1 inference). `--cuda_graph` and `--data_mode gpuzstd` are the two big levers; `trainer-thread CPU xx%` in the `[train]` line shows whether the CPU is idle.
* Data: `bench_gpu_decode.py` and `bench_cache.py` (4.10).
* Rust unit tests: `cargo test` covers the view selector (hull is a closed triangulation with `2n - 4` faces, barycentric reconstruction, no duplicate sources) and the camera axes.

### 11.3 Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `GPU cache is missing or stale, run convert_gpu_cache.py` | re-run the converter (`--only_missing`); make sure training sees the same `calib_cache` (`--calib_dir`) as the converter |
| `the compressed training set is X GiB, above --gpu_budget_gb` | raise `--gpu_budget_gb` or use `--data_mode gpu` |
| `the nvCOMP Python bindings are not usable` | wrong interpreter or a broken install: `pip uninstall -y nvidia-nvcomp-cu12 nvidia-libnvcomp-cu12`, delete `site-packages/nvidia/nvcomp`, then `pip install --no-cache-dir nvidia-nvcomp-cu12==6.0.0.12` |
| `Need at least 2 usable assets` | run `--mode validate`, read `validation_report.json`; wrong `--data_root` (see 7.3) is the usual cause |
| `high reprojection error` / `foreground fraction 1.000` | renders from the old renderer: run `repair_renders.py` |
| Warnings about the Windows drive under WSL | copy renders to ext4 or use `gpuzstd` |
| Loss is `nan` / `non-finite gradient norm` | optimiser steps are skipped automatically; if it persists lower `--lr`, try `--no_amp`, check the data with `--mode validate` |
| `sig_div` near 0 (Model 3) | the signature collapsed: lower `--w_material`, check the data |
| `--cuda_graph disabled: ...` | one of its requirements is not met (the message names it) |
| `UserWarning: TRITON_DEFAULT_FP_FUSION is unset` with `--compile` | harmless Triton 3.9 notice; set `TRITON_DEFAULT_FP_FUSION=1` to keep the current behaviour or `=0` to adopt the future default and silence it |
| TensorRT build fails inside Myelin / NVRTC | try `--fuse off`, `--u0 orig`, `--precision fp32`; `IMPOSTOR_TRT_VERBOSE=1`; then `python tools\bisect_trt.py engines\X.onnx` binary-searches the ONNX node that breaks the build (needs `onnx` and `trtexec`) |
| `deserializeCudaEngine failed` | engine built with another TensorRT version or GPU: rebuild (the GUI does it) |
| `cargo build` cannot find `NvInfer.h` / `cuda_runtime_api.h` | set `TENSORRT_DIR` / `CUDA_PATH`; see 7.4 |
| Missing DLLs at start-up | `nvrtc64_*.dll` (CUDA `bin\`) and the TensorRT `lib\` / `bin\` folders must be on `PATH` |
| `cargo` compile error about `IProgressMonitor` | `$env:IMPOSTOR_NO_PROGRESS = "1"` before `cargo build` |
| `export_onnx: a size is baked into the graph` | dynamic export only: try `--u0 orig` and / or `--fuse off` |
| Engine tensor `... is [...] dtype ... but the runner needs ... fp16; re-export it` | the engine is stale or from an older exporter: re-export |
| GUI shows a Python error | *Test Python*; torch with CUDA is required for export; check WSL vs Windows interpreter |

---

## 12. Results

> Scope for now: the **two current checkpoints** (`co1impostor_s50k_a60_r2` = Model 1, `co2texgeo_s50k_a60_r1` = Model 2) and the **benchmark timings of all three architectures**.
> A three-model comparison is deferred, and the signature model (Model 3) is work in progress: it has checkpoints and a runtime engine, but only one stored quality figure (12.2) and no diagnostics.
> Data come from the checkpoints' stored `args`, the controller log row, and `--mode bench` runs. **Work in progress** (marked WIP below): `check` parity, Model 2's final-step validation metrics, the three-model comparison, figures, and a dedicated benchmark section (12.8).

### 12.1 Experiment setup

Settings stored in both checkpoints (identical except where noted):

| Item | Value |
|---|---|
| Data | `--data_root assets2`, `--data_mode gpuzstd`, `--cache_dir gpu_cache`, 256 px, FOV default (54.8 deg), `bg` white |
| Assets | 62 folders (`asset1` to `asset61` + `eevee_test`), 2 flagged (`asset44`, `eevee_test`) = **60 usable (the `a60` in the checkpoint names): 57 train, 3 held-out validation (`asset17`, `asset21`, `asset28`)**. Views per asset: about 120 (`asset17`: 118 kept views, `R` = 1.005, world-space normals); other assets: WIP (the counts are stored in each asset's `calib_cache` JSON) |
| Sampling | K = 3 (`k_max 3`, `p_extra 0.5` unused), `view_dropout 0`, `vis_tol 0.04` |
| Multires | yes, `res_set 64,96,128,192,256`, `p_loose 0.3` |
| Optimisation | 50,000 steps, batch 8, accum 1, AdamW `lr 2e-4`, warm-up 500, `wd 1e-4`, EMA 0.999, clip 1.0, bf16 autocast, `--compile` on, no CUDA graph |
| Loss weights | `w_comp 0.5, w_fg 1.0, w_alpha 1.0, w_depth 0.2, w_normal 0.2, w_grad 0.1, w_lpips 0.05, edge_w 4.0` |
| Validation | `val_assets 3`, `val_stride 5`, `val_batches 40`, every 1000 steps, EMA weights, K = 3 |
| Seed | 0 |
| Model sizes | Model 1: `base_ch 32`. Model 2: `base_ch 32`, `signature_dim 512`, `cond_dim 128`, `view_freqs 4`. `calib_dir` was null for Model 2, i.e. `runs/t1_s50k_a60/calib_cache` |
| Output folder (both runs) | `runs/t1_s50k_a60` |
| Training hardware / software | RTX 5070 Laptop GPU (sm_120, 8 GiB), WSL2, Python 3.14, PyTorch 2.15.0+cu132 (CUDA 13.2 build), Triton 3.9 |
| Runtime hardware / software (Windows) | same GPU, driver 610.74 (CUDA UMD 13.3), Python 3.14.3, PyTorch 2.12.0+cu132, `rustc` / `cargo` 1.99.1, CUDA 12.8 (as reported by the environment check), TensorRT 10.16.1 (from the engine metadata) |
| Git commit | `09b94e977693207a0009dae8bb32d629551ed362` (recorded when the runtime benchmark was run; the training runs may predate it) |

### 12.2 Quality on held-out assets (EMA weights, K = 3, full-frame validation)

**`co1impostor_s50k_a60_r2` (Model 1): final log row (`train_step` 50000), the last validation of the run**

| Metric | Value |
|---|---|
| `val_psnr_fg` (foreground PSNR, the selection metric) | **26.03 dB** |
| `val_psnr` (full composited image) | 33.02 dB |
| `val_iou` (alpha vs mask) | 0.976 |
| `val_depth_l1` | 0.0087 R |
| `val_normal_deg` | 3.87 deg |
| `val_blend_psnr_fg` (non-learned warp-blend baseline on the same views) | 21.95 dB |
| Gain of the network over the warp-blend baseline (`psnr_fg`) | +4.09 dB |

**Both checkpoints**

| Model | Checkpoint | Steps | Params | Best `val_psnr_fg` during training | `val_psnr_fg` at step 50,000 |
|---|---|---|---|---|---|
| Baseline: warp blend (non-learned) | n/a | n/a | n/a | n/a | 21.95 dB |
| Baseline: nearest source (non-learned) | n/a | n/a | n/a | n/a | WIP |
| `co1impostor` (multires) | `co1impostor_s50k_a60_r2.pt` | 50,000 | 0.42 M | 26.49 dB | 26.03 dB |
| `co2texgeo` (multires) | `co2texgeo_s50k_a60_r1.pt` | 50,000 | 0.92 M | 25.56 dB | WIP |
| `co3signature` (WIP) | `co3signature_s70k_a60_r1.pt` | 70,000 | 49.77 M | 14.19 dB (engine metadata) | WIP |

**Model 3 caveat.** The signature checkpoint's stored best validation `psnr_fg` is 14.19 dB (from the engine metadata of `co3signature_s70k_a60_r1`, step 70,000, same held-out assets). That is about 12 dB below Model 1's best (26.49 dB) and below the 21.95 dB non-learned warp-blend baseline. By the rule in 5.5 (a learned model that does not beat the baselines is not learning anything useful), **Model 3 does not yet beat the baselines on held-out assets**. Whether this comes from too little training, too little data for a 49.77 M parameter model, or a design limit has not been diagnosed (12.4). Its other metrics and its train-versus-held-out gap are WIP. The runtime path (6.6) is working infrastructure and does not change these quality numbers.

**How to read the two PSNR columns.** The `best` stored in a checkpoint (and shown as `best_val_psnr` in the engine metadata and the GUI) is the **best value seen at any validation during the run**.
Both checkpoints are at `step = 50000` while `best` differs from the final validation (Model 1: 26.49 vs 26.03), which is consistent with these being the **final-step weights, not the best-step weights**.
So 26.49 / 25.56 dB overstate the quality of the stored weights by the drift since the best step. Use the step-50,000 values when comparing; Model 2's step-50,000 row is WIP.
The baseline comes from the Model 1 run's validation; Model 2 used the same split and seed (0), so the same held-out views, which its own log will confirm (WIP).

**Final training-loss terms, Model 1 (log row at step 50,000, window mean)**

| `loss` | `comp` | `fg` | `alpha` | `depth` | `normal` | `grad` | `lpips` | `lr` |
|---|---|---|---|---|---|---|---|---|
| 0.0917 | 0.00615 | 0.0204 | 0.0569 | 0.0117 | 0.0345 | 0.0109 | 0.0203 | 4.0e-6 |

The final `lr` of 4e-6 is the cosine schedule's floor (2% of 2e-4). These are multires training losses (random target resolutions with tight crops), so they are not directly comparable to the full-frame validation numbers above.

### 12.3 Generalisation gap and three-model comparison

**Work in progress.** A like-for-like comparison of the three models (and train-versus-held-out gaps) is planned as part of the dedicated benchmark section (12.8). Model 3 is not trained yet. Like-for-like engine results on the held-out assets are in 12.6; the train-side metrics below are still missing.

| Model | Train metric | Held-out metric | Gap |
|---|---|---|---|
| Model 1 | WIP | 26.03 dB (`psnr_fg`, step 50,000) | WIP |
| Model 2 | WIP | WIP | WIP |
| Model 3 | WIP | WIP | WIP |

### 12.4 Signature diagnostics (Model 3), work in progress

Signature checkpoints exist (up to 70,000 steps), but the diagnostics below have not been run, so there are none to report. Planned measurements (see 6.3 and 6.5): `sig_div` and `material` over training, baked-signature decode versus encode-then-decode, signature swap and interpolation, and the held-out gap.

### 12.5 Training cost

**Real training run, `co1impostor_s50k_a60_r2` (Model 1), from the final log row:** 161.0 img/s, peak VRAM 2.80 GB, **2,551.6 s (about 42.5 min) for 50,000 steps**
(the log's `time_s` column; 50,000 steps x batch 8 / 161 img/s agrees). Multires with random target resolutions, so it is faster than the fixed-256 bench below. Model 2's real-run speed: WIP.

**`--mode bench`, all three architectures.** Same settings: batch 8, K = 3, 256 px, bf16 autocast, `--compile`, WSL2, RTX 5070 Laptop GPU, PyTorch 2.15.0+cu132. Bench uses **synthetic data** and a fixed 256 px target (no multires), so `--data_mode` has no effect;
run A used `--data_mode gpuzstd` and run B did not, which makes them two repeat measurements and gives a feel for run-to-run noise.

| Model | Params (breakdown) | Run | Train step | Samples/s | Peak VRAM | Phase breakdown (ms) |
|---|---|---|---|---|---|---|
| 1 Impostor | 0.42 M | A | 54 ms | 147.7 | 2.16 GiB | warp 5.4, forward 15.6, loss 2.5, backward 33.5, optim 0.3 |
| 1 Impostor | | B | 54 ms | 147.0 | 2.16 GiB | warp 6.1, forward 15.4, loss 1.7, backward 33.6, optim 0.3 |
| 2 Texture + Geometry | 0.92 M (encoder 0.35, view + cond 0.15, texture 0.21, geometry 0.21) | A | 74 ms | 108.2 | 2.41 GiB | warp 5.4, forward 26.1, loss 1.8, backward 43.4, optim 0.5 |
| 2 Texture + Geometry | | B | 73 ms | 109.8 | 2.41 GiB | warp 6.2, forward 25.8, loss 2.6, backward 44.2, optim 0.4 |
| 3 Signature (WIP) | 49.77 M (encoder 9.23, texture 19.97, geometry 20.12, upscaler 0.45) | A | 63 ms | 126.2 | 1.73 GiB | inputs 0.5, forward 22.1, loss 2.4, backward 39.3, optim 4.6 |
| 3 Signature (WIP) | | B | 64 ms | 124.1 | 1.73 GiB | inputs 0.5, forward 22.2, loss 2.4, backward 41.5, optim 4.7 |

The parameter counts and breakdowns match the hand-derived values in 5.1 to 5.3. Observations: Model 3 has about 50 times the parameters of Model 2 but a cheaper training step and the lowest VRAM, because it has no warp and its decoders run at 64 px;
its optimiser step is about 10x longer (4.6 ms vs 0.3 to 0.5 ms) because of the parameter count.

**Inference in PyTorch eager (batch 1, bf16).** These are **not** the deployed numbers: the Rust + TensorRT engine is much faster (12.6).

| Model | Run A | Run B |
|---|---|---|
| 1 Impostor | warp 2.9 + net 6.5 = 9.4 ms | warp 3.7 + net 4.5 = 8.2 ms |
| 2 Texture + Geometry | warp 2.6 + net 7.0 = 9.6 ms | warp 2.8 + net 8.1 = 10.8 ms |
| 3 Signature (WIP) | encode 3 views 2.5 ms (once per asset), decode one view 10.3 ms | encode 3.1 ms, decode 11.2 ms |

The benches' own budget line is 20 ms per frame. Eager timings at batch 1 are launch-bound and noisy (about +-1 ms between runs above), so treat differences smaller than that as noise.

### 12.6 Runtime (Rust + TensorRT)

Measured with `impostor_trt bench` on the Impostor model (Model 1) as a dynamic-resolution fp16 engine. The `check` parity run and scene-mode numbers are work in progress. Model 2, Model 3 and curve-model timings are in the per-model benchmark below. Build times are from the engine metadata (RTX 5070 Laptop GPU, TensorRT 10.16.1, optimisation level 5):

| Engine | Precision | Resolution | Wall fps | GPU ms / frame | `clear / splat / close / warp / network / compose` (ms) | Engine build time | `check` PSNR |
|---|---|---|---|---|---|---|---|
| `co1impostor_s50k_a60_r2`, dynamic engine, run at 256 px | fp16 | 32 to 256 (256 shown) | 404 (rgb panel) | 2.25 | see below | 17 s | WIP |
| `co2texgeo_s50k_a60_r1`, static (per-model benchmark) | fp16 | 256 | 370 | 2.62 | not listed | 33 s | WIP |
| Scene (N objects) | fp16 | LOD | WIP | WIP | | | |
| `co3signature_s70k_a60_r1`, static, decode only (per-model benchmark) | fp16 | 256 | 987 | 0.94 | not listed | 29 s | WIP |

**`impostor_trt bench`, Model 1** (`ema_k3_fp16_rdyn.engine`: EMA weights, fp16, K = 3, FOV 54.8 deg, dynamic 32 to 256 px, depth taken from the warp; asset `asset17`, 118 views, a held-out validation asset; CUDA graph on; 256 px target, 256 px source).
The asset loaded in 446 ms. The model was exported with the multires target list 256 / 32 to 248 in steps of 8.

| Layout | Window size | Wall ms / frame | Wall fps | GPU ms / frame |
|---|---|---|---|---|
| rgb, neural | 768 x 768 | 2.477 | 404 | 2.249 |
| rgb + normals, neural | 1536 x 768 | 2.685 | 372 | 2.290 |
| rgb + normals + depth, neural | 2304 x 768 | 2.938 | 340 | 2.378 |
| rgb + normals, error view | 2304 x 1536 | 3.602 | 278 | 2.546 |

Per-stage GPU time (eager launches, rgb / neural, 200-frame mean; graph replay removes the launch gaps, so wall and GPU times above are lower):

| Stage | ms | Share |
|---|---|---|
| clear | 0.009 | 0.4% |
| splat | 0.016 | 0.7% |
| close | 0.019 | 0.8% |
| warp | 0.040 | 1.6% |
| network (TensorRT) | 2.301 | 94.7% |
| compose | 0.046 | 1.9% |
| **total** | **2.431** | |

**Reading the numbers.** The TensorRT network is 95% of the frame; the whole CUDA warp (clear + splat + close + warp) costs 0.084 ms. For comparison with the PyTorch eager inference in 12.5 (warp 2.9 to 3.7 ms + network 4.5 to 6.5 ms = 8.2 to 9.4 ms per frame):
the full frame here is about 3.3 to 3.8 times faster (2.48 ms wall, which also includes the panel composition and the pipelined read-back), the warp stage alone roughly 35 to 45 times faster, and the network about 2 to 3 times faster.
The PyTorch figures were measured on a different software stack (WSL2, PyTorch 2.15) and without the compose stage, so treat the ratios as indicative. Larger windows and the error view cost mostly in compose and read-back (GPU time rises only 2.25 to 2.55 ms).

#### Per-model benchmark (`impostor_trt/bench_results`)

All engines are EMA fp16, K = 3, at 256 px. Quality is the mean over 24 views (8 each of `asset17`, `asset21`, `asset28`). This protocol differs from the training validation in 12.2 and from the engine benchmark above, so do not compare figures across them.

| Checkpoint | Steps | `psnr_fg` (dB) | PSNR (dB) | SSIM | LPIPS | Alpha IoU | Depth L1 (R) | Normal (deg) | GPU ms | Wall ms | FPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `co1impostor_s50k_a60_r2` | 50,000 | 27.28 | 33.46 | 0.9795 | 0.0221 | 0.953 | 0.0268 | 7.02 | 2.328 | 2.406 | 416 |
| `co1impostor_s50k_a60_r3` (`--fast`) | 50,000 | 25.03 | 31.07 | 0.9679 | 0.0334 | 0.928 | 0.0268 | 7.08 | 0.447 | 0.527 | 1899 |
| `co2texgeo_s50k_a60_r1` | 50,000 | 27.13 | 33.15 | 0.9786 | 0.0214 | 0.953 | 0.0140 | 6.65 | 2.616 | 2.703 | 370 |
| `co3signature_s70k_a60_r1` | 70,000 | 5.74 | 12.79 | 0.8062 | 0.3714 | 0.370 | 0.2645 | 48.74 | 0.938 | 1.013 | 987 |
| `fu7functest_s50k_a60_r3` | 18,000 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.228 | 0.322 | 3104 |
| `fu8_s50k_a60_r2` | 50,000 | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0.372 | 0.446 | 2241 |

* The curve models output curves, so image metrics do not apply. Their edge scores are not in these results.
* The `fu7` checkpoint is named `s50k` but stores step 18,000.
* The two Model 1 rows share the same depth error because their engines take depth from the warp.
* The Model 3 `psnr_fg` here (5.74 dB) is far below its stored validation figure (14.19 dB). Its `check` parity run has not been done, so a runtime or protocol fault is not ruled out.

Model 1 across resolutions, standard (`r2`) against `--fast` (`r3`):

| Resolution | `psnr_fg` r2 | `psnr_fg` fast | GPU ms r2 | GPU ms fast |
|---|---|---|---|---|
| 64 | 26.43 | 24.25 | 0.496 | 0.185 |
| 96 | 27.28 | 25.62 | 0.630 | 0.163 |
| 128 | 27.89 | 26.88 | 0.848 | 0.170 |
| 192 | 28.00 | 27.44 | 1.459 | 0.280 |
| 256 | 27.28 | 25.03 | 2.328 | 0.447 |

### 12.7 Figures and qualitative results

Work in progress (figures will be added). Planned sources: validation montages in `runs/t1_s50k_a60/samples/stepNNNNNN.png` (rows: ground truth, prediction, nearest, blend, predicted normals, ground-truth normals), GUI error views, orbit sequences of held-out assets.
**Caution:** both current runs used the same `--out_dir`, so the Model 2 run's montages overwrote Model 1's at the same step numbers; only the last writer's images survive for each step. Regenerate Model 1's from its checkpoint or use the GUI.
Signature interpolation figures: work in progress.

### 12.8 Dedicated benchmark section (work in progress)

A proper, reproducible benchmark is planned. It will replace the single-run numbers above and is expected to cover:

* a like-for-like comparison of the three models on identical held-out views, against the non-learned nearest-source and warp-blend baselines;
* multiple seeds and, because only three assets are held out, several train / validation splits, with confidence intervals;
* per-asset results and the train-versus-held-out generalisation gap;
* ablations for the signature model (`--w_material`, `--signature_dim`, `--low_res`, K) and its signature swap / interpolation tests (6.5);
* training cost under a fixed protocol (data mode, CUDA graph, multires) and runtime cost of every supported engine (static, dynamic, scene mode), with `check` parity results;
* the software and hardware versions and the git commit for every table.

---

## 13. Status, limitations and repository hygiene

**Working today (all components are still being improved)**

* Data generation, calibration, the three loading modes and the `.gzc` cache (converter self-checks and the training-time bit-exactness test).
* Training of Models 1 and 2 with the shared pipeline (Model 3's training script exists and benchmarks, but its training is work in progress); Models 1 and 2 have been exported and built into TensorRT engines on an RTX 5070 Laptop GPU with TensorRT 10.16.1 (the engine metadata records the build), including a dynamic-resolution engine.

**Known limitations**

* **Model 3 (signature) is work in progress**: checkpoints exist but validate poorly (best `psnr_fg` 14.19 dB vs 26.49 dB for Model 1), the runtime is decode-only without scene mode (6.6), and no diagnostics have been run.
* The runtime's own notes (`impostor_trt/README.md`, `DYNAMIC_RESOLUTION.md`) were written before the first GPU run and still carry "not executed on a GPU" disclaimers. The existing engines show the build path works; **run `check` after any change** rather than relying on those notes.
* Scene mode: no shadows, billboard approximation for far objects, collision cylinders. Sprite re-use and the pass budget trade a little freshness for speed (9.3.1). DLSS super resolution is **work in progress** (`sr_plan.rs`) and not active.
* `render_rotation.py` and `diagnose_render.py` are stale (5.9).
* TensorRT engines are tied to the GPU and TensorRT version.
* The scripts' default `--data_root` points at `renders\`, not `assets2\` (7.3).

**Work in progress / roadmap**

* Primary direction (Co6Funcnet, 6c): export mesh-derived curves in the render pass with the alignment gate, measure the headroom against Model 1's own contours, then train the curve-only pilot `fu7functest` and run the pipeline test with the frozen Model 1 (6c.9). Design only today.
* Signature model (Model 3, secondary direction): complete training, evaluation, diagnostics (`sig_div`, `material`, bake-versus-encode consistency, signature swap and interpolation) and finish the inference side (scene mode, plus `check` parity for the baked-signature runtime, 6.6).
* Engineering direction (6b): benchmark Model 1 scene mode first (12.6), then prototype the non-learned detail transfer, then M4, then M5, each measured against the bilinear magnification scene mode uses today.
* Dedicated benchmark section (12.8), three-model comparison and generalisation gap, more validation assets and seeds.
* Model 2: final-step validation row, Rust runtime benchmark and `check` parity; Model 1 `check` parity.
* Scene mode: benchmarks of the optimisations in 9.3.1 (network passes per frame with and without the sprite cache, frame time under *Populate*, idle GPU time with render-on-demand), and wiring DLSS super resolution into it (**WIP**).
* Figures: validation montages, error maps, orbit sequences.
* Dataset statistics for all assets (views per asset, compressed cache size).
* Housekeeping: port or retire the stale legacy tools (5.9), factor the training loop that is duplicated across the three scripts into a shared harness, choose a licence.

**Repository hygiene**

* `.gitignore` excludes `/target`, `/assets2/`, `/renders/`, `/glbs/`, `/rotation_frames/`, `/rotation_frames2/` and `/runs/`. Checkpoints (`*.pt`, including `models/` and `poc_signature.pt`) are tracked with Git LFS.
  `gpu_cache/` is **not** ignored at the repository root: check before committing.
* `impostor_trt/engines/bisect/` contains leftovers of a debugging session and can be deleted.
* The stale `training_dashboard.jsonl` at the root is controller output, not source.
* After any change to a model, run its `--mode selftest`; after any change to the warp, run both the Python selftest and `impostor_trt check`.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **Impostor** | an image-based stand-in for a 3D object rendered from nearby views |
| **G-buffer** | per-pixel `rgb`, world `normal`, `alpha`, `depth` |
| **R** | per-asset scale recovered by calibration; depth and positions are in R units; the camera is at 2.5 R |
| **Source / target view** | a real render used as input / the held-out real render used as ground truth |
| **Leave-one-out** | the target view is removed from the pool before sources are selected |
| **Spherical Delaunay / bracketing triangle** | the triangle of source directions containing the target direction on the unit sphere |
| **K** | number of source views (3, or 6 with the opposite vertices) |
| **Warp** | the non-learned reprojection (splat, hole closing, backward sampling) that feeds Models 1 and 2 |
| **Hole slot** | the extra softmax weight that lets the network paint where no source sees the surface |
| **Signature** | fixed-size asset code. In Model 2 a conditioning vector; in Model 3 the only information path from sources to output |
| **FiLM** | feature-wise linear modulation: `x * (1 + scale) + shift`, with scale / shift predicted from a conditioning vector |
| **Multires / tight crop** | training the target camera at several resolutions with a per-asset crop that tightly frames the object |
| **EMA** | exponential moving average of the weights; used for validation, export and viewing |
| **`.gzc`** | the per-asset zstd container of the GPU cache (4.6) |
| **nvCOMP** | NVIDIA's GPU compression library, used to decode `.gzc` frames in `gpuzstd` mode |
| **Engine / plan** | a TensorRT serialized network, valid for one GPU + TensorRT version |
| **Strongly typed** | TensorRT network whose precision comes from the ONNX element types |
| **Myelin / NVRTC** | TensorRT's graph compiler and its runtime kernel compiler, the source of the Blackwell build failures worked around in the export |
| **CUDA graph** | a captured sequence of GPU work launched with a single call |
| **LOD** | level of detail: per-object network resolution in scene mode |
| **Curve set (function set)** | the per-view set of exact parametric curves (outline and major interior components) with edge types, persistent identities and visibility flags, which Co6Funcnet takes as input for the source views and predicts for the target view (6c) |
| **Fu7Functest** | `fu7functest`: the small function-only model (curves in, curves out, no rgb) that tests whether Co6Funcnet is viable before a Co6Funcnet sibling is trained (6c.7) |

---

## 15. Authorship and AI assistance

The research direction, the model architectures and the system design are the author's own. AI coding assistants were used to help **write the code**, and this README was **generated with AI assistance** from the repository's source code and the author's results, then reviewed. Where this document states a figure, it comes from the checkpoints' stored arguments, training logs or the benchmark commands named in section 12; items not yet measured are marked WIP.
