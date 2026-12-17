---
title: Methodology
description: How the full benchmark picks assets and views, builds ground truth, times the engine, stress-tests scene mode and produces the visuals.
---

# Methodology

This page describes what the Rust engine does during a **Full benchmark**, in the order it does it. The code is `src/bench_all.rs` (quality and speed), `src/bench_scene.rs` (scene stress test), `tools/lpips_eval.py` and `tools/bench_visuals.py`. The metric definitions are collected in the [metric reference](03-metrics.md).

## What is measured, and on what

### Assets

A full benchmark uses exactly two assets from the dataset that has a signature for the open model:

| Asset | Chosen as | Why |
|---|---|---|
| Held-out | The first asset whose split is `VAL` | Never seen in training: shows generalisation |
| Trained | The first asset whose split is not `VAL` | Seen in training: the upper bound for the same model |

If either kind is missing the run stops with "the full benchmark needs one held-out (VAL) and one trained asset".

### Views

Every view of both assets is measured (the plain **Run benchmark** can subsample evenly instead: view `i` of `want` is dataset view `i * n / want`). Each view is rendered **held out from its own sources**: the K source views that feed the prediction never include the view being scored.

### Resolutions

- Multires model: every target resolution it supports. With a dynamic-resolution engine that is 64, 96, 128, 192, 256, 384 and 512 px, limited to the engine's range; otherwise the resolutions that have an engine.
- Other models: the one resolution of the model.

For every resolution the queue runs both assets, so a multires model gets one quality pass per asset per resolution.

### Framing

During the run the crop mode is forced to **Tight** with no loosening, so every run frames each asset the same way. The viewer's asset, resolution, crop and loosen settings are saved first and restored afterwards, also when a run fails or is stopped. A run is dropped if you open another model, close the model or enter scene mode while it runs.

## Quality pass

One unit of work per GUI frame: load an asset, run the speed test for a resolution, or score one view. For each view the engine:

1. renders the prediction (RGB, normals, alpha logit, depth) and downloads it from the GPU,
2. builds the **ground truth** for the same camera,
3. computes all metrics on the CPU,
4. keeps the composited prediction and the ground truth as 8-bit images for LPIPS and for the sheets.

### Ground truth

The ground truth is the central `rel` part of the source view, the same framing the compose kernel uses, supersampled down to the target resolution:

- RGB: bilinear taps, averaged over a `ceil(source * rel / target)` square grid per target pixel.
- Foreground mask: a target pixel is foreground when more than half of its taps hit a pixel with depth above zero.
- Depth: mean depth of the foreground taps. Normals: sum of the foreground taps' normals, renormalised.

### Composited prediction

The predicted alpha is the sigmoid of the network's alpha logit. The composited image is `alpha * rgb + (1 - alpha) * background`, clamped to 0..1. Most colour metrics compare this against the ground-truth RGB; **foreground PSNR** and the glow metrics use the raw predicted RGB instead.

### LPIPS

LPIPS is computed after the measuring pass by `tools/lpips_eval.py` in the engine's Python environment: AlexNet LPIPS on the composited prediction against the ground truth (8-bit, scaled to -1..1, upscaled to 64 px when smaller because AlexNet needs that), on the GPU when CUDA is available. It yields one value per view. If the `lpips` package is missing the run finishes without it.

### Aggregation

Per resolution, the mean and the **population** standard deviation are taken over all measured views of both assets, ignoring undefined values (empty cells in the CSV). So the headline quality numbers mix the held-out and the trained asset; the [latest results](latest.md) also split them per asset.

## Outline models

Fu7, Fu8 and Fu9 draw lines instead of colour images, so they are scored on what the engine draws. For each view, held out from its own sources, the engine renders a 384 px canvas of the model's outline and one of the original outline, and compares the line pixels (those that differ clearly from the background). The original is the view's own curves for Fu7 and Fu8, and the outline of its mask for Fu9, so scores are only comparable within the same kind.

The full benchmark also saves the compare and error canvases. Best, median and worst sheets (by line F1 at 2 px), a video over all views and comparisons with other outline models show the four canvases: original, model, compare and error. There is no LPIPS and no scene test. Because the scores come from rendered pixels, they can differ from the figures the training scripts report.

## Speed test

Run once per resolution, on the first asset of the queue (the held-out one) and its first view, as a single RGB tile (1 by 1 layout, tile size `max(resolution, 64)`, no smoothing). The numbers therefore describe the neural render path, not the viewer's UI.

| Measurement | How |
|---|---|
| Warm-up | 30 frames, submit then wait, discarded |
| Throughput (FPS) | `frames / total time` of the pipelined loop below |
| Frame time, wall | In a pipelined loop that submits frame N and waits for frame N-1 (two slots, like the viewer), the time between successive completions |
| Frame time, GPU | The per-frame GPU time reported by the engine's CUDA events for the same frames |
| Latency, one frame | 50 frames, each submitted and waited for with nothing else in flight, wall time |
| Distribution | mean, p50, p95, p99; a percentile is the sorted value at index `round((n - 1) * p)` |
| Stage times | A separate 100-frame profiling pass, mean GPU time per stage |
| GPU memory | `nvidia-smi --query-gpu=memory.used,memory.total` right after the test |

The frame count comes from **Speed test frames** (default 300, at least 10).

> [!WARNING]
> GPU memory is the **whole device**, not just this process: other applications on the GPU are included. The throughput numbers are likewise affected by anything else using the GPU while the benchmark runs.

When the GPU name and TensorRT version are recorded (newer exports add them to the performance lines) they appear in the run's model table.

## Scene stress test

After the quality pass, and for image models only, `src/bench_scene.rs` asks: how many neural-impostor objects fit in a 16.7 ms frame (60 FPS)?

- **Assets.** The first held-out and the first trained asset of the dataset, populated into the scene.
- **Bands.** Objects are placed in front of the camera (60 degree arc, fixed seed 1234) in three distance bands: near 2 to 10 m, mid 10 to 40 m, far 40 to 150 m. A fourth group, **all**, fills the three bands together with a third of the objects each.
- **Counts.** 3, 6, 12, 24, 48, 96, 192, 384 requested objects, in that order, for each group.
- **Rendering.** A 1280 by 720 scene frame, with the frame-time cap and sprite budget switched off so stale sprites cannot hide the real cost.
- **Moving.** The worst case: every sprite is invalidated before every frame, so each one needs a new network pass each frame. 48 frames are rendered, the first 8 are discarded, and the mean and p95 of the remaining 40 are recorded.
- **Static.** The same 48 frames with nothing invalidated, as in a scene where nothing moves; the mean of 40 frames is recorded.
- **Stop rule.** A group stops growing once its p95 exceeds twice the budget (33.4 ms), or fewer than half of the requested objects could be placed, or the last count is done. That is why the groups end at different counts.
- **Capacity.** The number reported per band is the largest count drawn whose moving p95 is within 16.7 ms.

The user's own scene is saved before the test (`scene/before.uscn`) and loaded again afterwards, together with the frame budget settings. The last still frame of each step becomes one second of `scene_load.mp4`.

## Visuals

`tools/bench_visuals.py` turns the images kept during the quality pass into:

- **Sheets** for each asset, at its largest resolution only (the metrics cover all of them): the views with the best, median and worst mean colour error. Columns are ground truth, model and error; rows are colour, normals, depth and alpha, with the error colour scales described on the [latest results](latest.md) page.
- **A video** of the sheet over every view of the asset, 12 frames per second, encoded with `ffmpeg` as an MP4 (yuv420p).
- **Comparisons** with the newest export of each *other* model that has the same asset at the same resolution: one sheet (the middle shared view) and a video over all shared views. A model is never compared with its own older checkpoints.
- `report.html` with the summary, scene results and all of the above, and `run.json` with the finish time.

## Limits to keep in mind

- Two assets are a small sample. The standard deviations describe the spread across the measured views, not uncertainty about the model.
- Speed numbers come from one GPU, one resolution at a time, on the held-out asset's first view. Quality-dependent costs (for example more visible source views) are not averaged over assets.
- The depth metrics use the network's depth when the engine has that output, otherwise the warp's depth.
- Ground truth is the dataset's own render, supersampled to the target resolution. At low resolutions the supersampling hides aliasing the model does not have to reproduce.
- LPIPS values are only comparable between runs that were scored with the same LPIPS backbone (AlexNet here).
