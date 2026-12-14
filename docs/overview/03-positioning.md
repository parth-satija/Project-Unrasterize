---
title: Positioning vs NeRF and 3DGS
description: How the three models differ from NeRF and 3D Gaussian Splatting, with pros, cons and what is not claimed.
---

# Positioning: how this differs from NeRF and 3D Gaussian Splatting

This page states what the three models here are, what they are not, and where they stand against NeRF and 3D Gaussian Splatting (3DGS). It is deliberately conservative.

> [!WARNING]
> **Nothing in this repository has been benchmarked against NeRF or 3DGS.** Every statement about those methods below comes from the public literature and general knowledge, not from our own runs. Statements about our models come from the [model pages](../models/01-the-three-architectures.md), the [asset signature docs](../asset-signature/01-the-idea.md) and [section 12](../../README.md#12-results) and are marked WIP where not measured.

## The one-paragraph version

NeRF and 3DGS **fit one scene at a time**: given posed photos, they optimise a representation (an MLP / feature grid, or millions of Gaussians) that reproduces that scene, and the result is a scene-specific model.

This project trains **one network that is shared by all assets**, then renders a *new* asset without any per-asset optimisation. Models 1 and 2 do this by warping nearby source views using their depth and having a small network blend them (view interpolation with explicit geometry). Model 3 tries to go further and replace the sources with a 512-number code.

That makes our problem **different, and in one respect easier, than what NeRF/3DGS solve**: Models 1 and 2 are given ground-truth depth and normals for their source views, which NeRF/3DGS must recover from RGB alone.

## What each approach takes in, stores and produces

| | NeRF (vanilla and fast variants) | 3D Gaussian Splatting | `co1impostor` / `co2texgeo` (warp-based) | `co3signature` (WIP) |
|---|---|---|---|---|
| What is learned | one scene per optimisation run | one scene per optimisation run | one network for all assets | one network for all assets |
| Training input | posed RGB images of the scene (geometry is recovered) | posed RGB images, usually plus an SfM point cloud | multi-view renders **with** depth, normals, mask and pose (from Blender) | the same data |
| Input at render time | the trained scene model | the trained Gaussians | K source views (rgb, normals, depth) of the asset + target camera | a 512-d asset code + a 16-d viewpoint |
| Per-asset storage | network / grid weights (from about a megabyte to tens of MB) | typically tens to hundreds of MB per scene | the source views: about 88 MiB uncompressed for a 118-view asset at 256 px ([memory arithmetic](../data-pipeline/03-gzc-cache.md#memory-arithmetic)); compressed size in the `.gzc` cache is WIP | 512 numbers (2 KiB in fp32), **if it works** |
| Cost to add a new asset | minutes to hours of optimisation | minutes of optimisation | **no training**; needs a Blender render pass + [calibration](../core-concepts/02-views-and-calibration.md#calibration-and-validation) | **no training**; needs one encoder pass (`--mode bake`) |
| Output | RGB (and depth), appearance baked with the capture lighting | RGB (and depth), appearance baked with the capture lighting | **G-buffer**: rgb, world normal, alpha, depth | the same G-buffer |
| Scene scope | whole scenes, including unbounded real captures | whole scenes, including unbounded real captures | **single objects**, camera at about 2.5 R (runtime range 1.6 to 4 R) | single objects, fixed 2.5 R |
| Rendering primitive | volume rendering (ray marching) | depth-sorted rasterisation of Gaussians | CUDA warp + a small U-Net (TensorRT) producing a 2D sprite | a decoder producing a 2D sprite |

## Where our approach differs in kind

1. **Amortised versus per-scene.** The defining difference. NeRF/3DGS pay an optimisation cost for every scene and get very high fidelity on that scene. We pay one training cost (about 42.5 minutes for the Model 1 run, [12.5](../../README.md#125-training-cost)) and then pay nothing per asset. The price is that quality on an unseen asset is bounded by what a small shared network can do.
2. **We are given geometry.** The data pipeline produces exact depth, normals and masks ([generating assets](../data-pipeline/01-generating-and-validating.md#generating-assets)). Models 1 and 2 use them at runtime. This is a real advantage in difficulty and the reason they can be so small (0.42 M and 0.92 M parameters). NeRF/3DGS need only RGB and poses.
3. **G-buffer output instead of baked radiance.** We output normals, alpha and depth, so the engine can light the object itself (scene mode shades with the predicted normals, [9.3](../../README.md#93-scene-mode-4-scene)). Our renders use bright, shadow-free lighting, so there is no baked-in shadow to fight. Vanilla NeRF/3DGS bake the capture lighting into view-dependent colour; relightable variants exist but are separate research lines and are not what is being compared here.
4. **Object sprites, not scene reconstruction.** Our output is a 2D sprite per object, composited by depth. This is cheap and fits a conventional scene (and LOD, [10.7](../../README.md#107-dynamic-resolution-and-per-object-lod)), but it is a billboard approximation for far objects, has no shadows, and cannot reproduce parallax inside a sprite that the cached view does not contain ([9.3](../../README.md#93-scene-mode-4-scene)). NeRF/3DGS render a true 3D representation from any camera inside their capture region.
5. **Both families are static.** None of the three models, nor vanilla NeRF/3DGS, handles animation or deformation.

> [!NOTE]
> A fair statement of what Models 1 and 2 are is *"image-based rendering with learned blending on synthetic data with perfect geometry"*, not *"a mesh-free NeRF replacement"*. The opening description ("without a mesh, a texture or a rasterizer") is accurate in that no mesh or texture is stored or rasterised, but Models 1 and 2 still depend on depth maps, which are geometry.

## Speed and quality: what can and cannot be said

**Speed (measured, Model 1 only).** The TensorRT engine runs the Impostor model at **2.25 ms GPU / 404 fps wall at 256 px** on an RTX 5070 Laptop GPU ([12.6](../../README.md#126-runtime-rust--tensorrt)), with the network being 95% of the frame. 3DGS is known for real-time rendering of full scenes at high resolution on desktop GPUs, so the two are in the same general territory, but **the workloads differ** (a 256 px object sprite versus a full-frame scene), so we do not claim to be faster or slower. Vanilla NeRF is far slower to render; fast variants (hash grids and similar) close much of that gap.

**Quality (not comparable).** Our headline number is **26.03 dB foreground PSNR on three held-out assets at 256 px** for Model 1 ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)), against a 21.95 dB non-learned warp-blend baseline. NeRF/3DGS papers report PSNR on their own benchmark scenes (on the order of 30+ dB for synthetic object scenes and the high 20s for real unbounded scenes, per the original papers, not re-measured here).

Those numbers are **per-scene fits evaluated on held-out views of the same scene**, at different resolutions and with different masking. Ours measure **generalisation to assets never seen in training**, foreground only. The two kinds of number must not be compared directly, and we make no claim of matching NeRF/3DGS fidelity.

**Closest relatives.** Models 1 and 2 are in the spirit of learned image-based rendering (IBRNet-style blending of warped neighbours) rather than NeRF/3DGS. Model 3 is in the spirit of feed-forward / amortised 3D approaches that map a few images to a representation in one pass, at a much smaller scale than the published ones. A proper literature comparison against those methods is not done.

## The three models side by side

Parameter counts, speeds and PSNR values are the ones reported on the [model pages](../models/01-the-three-architectures.md) and in [section 12](../../README.md#12-results). "WIP" means not measured yet. Co6Funcnet ([docs](../co6funcnet/01-the-idea.md)) is design only and is not in this table.

| | `co1impostor` (Model 1) | `co2texgeo` (Model 2) | `co3signature` (Model 3, WIP) |
|---|---|---|---|
| Idea | warp neighbouring views with their depth, learn the blend and the hole fill | same warp, plus an asset code and separate texture / geometry decoders | encode the asset into one 512-d code, decode any view from code + camera |
| Parameters | 0.42 M | 0.92 M | 49.77 M |
| Needs source views at runtime | yes | yes | no (code only) |
| Needs ground-truth depth at runtime | yes (warp) | yes (warp) | no |
| Held-out `psnr_fg` | 26.03 dB at step 50,000 (best seen 26.49) | 25.56 dB best seen; step-50,000 value WIP | 14.19 dB best seen (`co3signature_s70k_a60_r1`, step 70,000) |
| GPU time at 256 px (TensorRT, [per-model benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark)) | 2.33 ms (0.45 ms `--fast`) | 2.62 ms | 0.94 ms |
| Training step (bench) | 54 ms | 74 ms | 63 ms |
| Runtime / multires / LOD | yes / yes / yes | exportable (`texgeo`) / yes / yes | decode-only engine, no scene mode / no / no |

## Advantages and disadvantages of each approach

### `co1impostor` (Model 1)

The strongest measured result today.

| Advantages | Disadvantages |
|---|---|
| Smallest and fastest: 0.42 M parameters, 2.25 ms GPU per 256 px frame in TensorRT, which makes many-object scenes plausible | Quality is capped by the warp: depth errors, occlusions and holes in the source views flow straight into the output (the hole slot only paints what no source sees) |
| Beats the non-learned warp blend by +4.09 dB `psnr_fg` on held-out assets, so the learning adds measurable value over plain reprojection | Needs the source views, depth and normals of every asset in VRAM at run time (about 88 MiB uncompressed per 118-view asset at 256 px), so per-asset storage is large |
| No per-asset training; new assets only need renders and calibration | Needs dense, calibrated multi-view data with ground-truth depth (Blender), which real photographs do not provide |
| Multires and dynamic-resolution engine give per-object LOD ([10.7](../../README.md#107-dynamic-resolution-and-per-object-lod)) | Fixed camera distance in training (2.5 R); no learned asset prior to fall back on when sources are poor |
| Cheapest to train (about 42.5 minutes for 50,000 steps in the real run) | Evidence is one seed and three held-out assets, so the 26 dB figure is noisy ([caveats](../asset-signature/02-caveats-and-experiments.md)) |

### `co2texgeo` (Model 2)

| Advantages | Disadvantages |
|---|---|
| Splits appearance (texture decoder: rgb, alpha) from shape (geometry decoder: normal, depth), which is cleaner for relighting and for diagnosing which part fails | Not shown to beat Model 1 so far: its best validation `psnr_fg` (25.56 dB) is below Model 1's best (26.49 dB), with a single seed and three assets, so this is weak evidence either way |
| Asset-level and view-level conditioning (signature + Fourier view embedding, FiLM at every stage) is a stepping stone towards Model 3 | About 2.2x the parameters and a slower training step (74 ms vs 54 ms) for no demonstrated quality gain yet |
| Same runtime path as Model 1 (exportable as `texgeo`) | Its "signature" is only a conditioning vector on top of the full warp, so it carries none of Model 3's storage or generalisation benefits |
| | Final-step training validation and parity check are WIP; [runtime benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark) available |

### `co3signature` (Model 3)

Secondary research direction, work in progress.

| Advantages (by design, **not yet demonstrated**) | Disadvantages and open risks |
|---|---|
| Asset storage would be about 2 KiB (512 numbers) instead of tens of MB of source views | Checkpoints exist but validate far below Model 1 and below the warp-blend baseline (best `psnr_fg` 14.19 dB vs 26.49 dB and 21.95 dB), with no diagnostics yet ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation), [12.4](../../README.md#124-signature-diagnostics-model-3-work-in-progress)); the runtime is decode-only with no scene mode ([runtime path](../asset-signature/03-runtime-path.md)) |
| Decode cost would not depend on geometric complexity, and no depth or source images are needed at run time | 49.77 M parameters trained on only 57 assets: whether a 512-d code generalises to unseen assets rather than memorising training ones is **the open question** ([caveats](../asset-signature/02-caveats-and-experiments.md)); the first stored validation figure is poor, which fits a generalisation problem but has not been diagnosed |
| Encode once, decode per view (`encode` / `decode` split, `--mode bake`) | A fixed-size code will probably lose fine texture and thin geometry compared with the warp models, which copy detail directly from the source pixels (a hypothesis, not a measurement) |
| Closest in spirit to amortised / feed-forward 3D methods, so it is the route to a compact neural asset format | Fixed output resolution (64 px decoders + upscaler, no multires), low-resolution normals and alpha, no distance in the viewpoint vector ([caveats](../asset-signature/02-caveats-and-experiments.md)) |
| | Train / bake mismatch: the signature averages 3 bracketing views in training but all views when baked |

## What we do not claim

- We do not claim to match or beat NeRF or 3DGS in visual quality, in speed, or in generality. Those methods reconstruct real, unbounded scenes from photographs; ours render single synthetic objects from a calibrated Blender dataset.
- We do not claim Model 2 improves on Model 1, or that Model 3 works. The first is unmeasured beyond one seed, the second validates far below Model 1 so far ([12.2](../../README.md#122-quality-on-held-out-assets-ema-weights-k--3-full-frame-validation)).
- We do not claim the Model 1 PSNR is comparable with published NeRF/3DGS numbers (different task, resolution, masking and evaluation).
- A direct comparison would need a shared protocol: the same objects and held-out views, NeRF and 3DGS fitted per asset on the same RGB renders, and PSNR / SSIM / LPIPS plus render time and per-asset storage reported for all of them. That is part of the planned benchmark section ([12.8](../../README.md#128-dedicated-benchmark-section-work-in-progress)) and is not done.
