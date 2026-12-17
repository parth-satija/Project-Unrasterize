---
title: Overview
description: What the engine's Full benchmark measures, how to run it, what it writes to disk and how this section keeps itself up to date.
---

# Benchmarking overview

The Rust engine (`impostor_trt`) has a **Full benchmark**: one button that measures image and geometry quality against the dataset views, GPU performance, a scene stress test, and then renders sheets, videos and a report. This section of the docs presents its results.

| Page | What is on it |
|---|---|
| [Overview](01-overview.md) | This page: what the benchmark does, how to run it, what it writes |
| [Methodology](02-methodology.md) | Exactly how each number is measured |
| [Metric reference](03-metrics.md) | Definition of the image and outline metrics and every timing figure |
| [Latest results](latest.md) | The newest full benchmark: tables, charts, sheets, videos. **Generated** |
| [All runs](all-runs.md) | Every full benchmark side by side. **Generated** |

> [!NOTE]
> The last two pages are not written by hand. They are rebuilt from `impostor_trt/bench_results` every time the site is built, so running the benchmark again and rebuilding is all it takes to update them. See [keeping this section current](#keeping-this-section-current).

## What the full benchmark covers

For the model that is open in the viewer, it measures, in this order:

1. **Quality and speed**, for every target resolution of the model (all of them for a multires model, the single resolution otherwise) on two assets: one held-out (VAL) asset and one asset the model was trained on. Every view of both assets is rendered and scored (17 image metrics, or 6 line metrics for outline models). At each resolution it also runs the speed test (throughput, frame-time percentiles, single-frame latency, per-stage GPU time, GPU memory).
2. **LPIPS**, computed afterwards in Python from the images kept during the quality pass.
3. **Scene stress test**: how many objects the scene renderer sustains inside a 16.7 ms frame, per distance band.
4. **Export** of the per-view CSV and the text summary.
5. **Visuals**: best, median and worst view sheets, a video across all views, side-by-side comparisons with other models and a standalone `report.html`.

> [!NOTE]
> Outline models (Fu7, Fu8, Fu9) draw lines, not colour images. For them the full benchmark records performance, [line metrics](03-metrics.md#outline-models), and sheets and videos of the drawn outlines. There is no scene test. See [outline models](02-methodology.md#outline-models).

## Running it

1. Start the GUI: `cargo run --release` in `impostor_trt` (the `gui` command is the default).
2. Pick a checkpoint and open the viewer. Missing ONNX files and TensorRT engines are built for you and cached.
3. Open the **Benchmark** window (toggle in the header, top right) and press **Full benchmark**. If `bench_results/<run>` already exists you are asked to **Overwrite**, **Keep both** (the new run gets a `_2`, `_3`, ... suffix) or **Cancel**.
4. Wait for "Report ready.". The measuring is done one small step per GUI frame, so the window stays responsive, but avoid other GPU work while it runs because it disturbs the speed numbers.

**Full benchmark: all latest models** does the same for the highest revision of every properly named checkpoint found in `runs/` and `models/`, building engines first when they are missing. A proper name is `<model>_s<steps>k_a<n>_r<n>.pt`, where `<model>` is `co<digit>` optionally followed by a lowercase name (`co1`, `co1impostor`, `co2texgeo`, `co3signature`) or `fu<digits>` (`fu7`, `fu8`, `fu9`). Examples: `co1impostor_s50k_a60_r2.pt`, `fu8_s50k_a60_r2.pt`. The `_r<n>` part is the revision, so with `co1impostor_s50k_a60_r2.pt` and `co1impostor_s50k_a60_r3.pt` only `r3` is benchmarked. Anything else is skipped: working checkpoints such as `ckpt_last.pt`, `ckpt_best.pt` or `epoch000.pt`, and loose names such as `s50k_a60_r2.pt` or `u_s50k_a60_r1.pt`. Rename a checkpoint to this form when it is ready to be benchmarked. Runs that already have an export are skipped unless **Redo finished ones** is ticked, which deletes and recreates their folders.

The docs site applies the same rules: only the newest revision of each model, and only properly named checkpoints, appear in [Latest results](latest.md) and [All runs](all-runs.md).

### Options in the Benchmark window

| Option | Effect on **Full benchmark** |
|---|---|
| Assets (Current / Held out / All) | Ignored: the full benchmark always uses one held-out and one trained asset |
| Views per asset | Ignored: every view is measured |
| Speed test frames (10 to 5000, default 300) | Used |
| Every target resolution (multires) | Forced on |
| LPIPS | Forced on |

The plain **Run benchmark** button honours all of these and only measures; it can export `<stem>.csv` and `<stem>_summary.txt` straight into `bench_results/`, without sheets, videos or scene test. Those exports are not shown on this site, only full benchmarks are.

### What the Python side needs

| Step | Needs |
|---|---|
| LPIPS | `pip install lpips` (otherwise the run finishes "without LPIPS" and the LPIPS column stays empty) |
| Sheets, report | `numpy` and `Pillow` |
| Videos | `ffmpeg` on the `PATH` (without it, frames stay as PNG files and no video is produced) |

## What it writes

Everything goes to `impostor_trt/bench_results/<run>/`, where `<run>` is the checkpoint's run folder and file name joined, for example `runs/impostor/ckpt_last.pt` becomes `impostor_ckpt_last`.

```text
bench_results/<run>/
  <run>.csv               one line per measured view, every metric
  <run>_summary.txt       checkpoint header, then per resolution: metric mean (sd) and timings
  scene.csv               scene stress test, one line per band and object count
  report.html             standalone report (what the engine opens when it is done)
  run.json                finish time, used to find the newest run
  raw.bin                 all images of the two assets (hundreds of MB, git LFS, not published here)
  sheets/                 <asset>_<res>_best|median|worst.png
  videos/                 <asset>_<res>.mp4, scene_load.mp4, comparison videos
  compare/                <asset>_<res>_vs_<other model>.png
  scene/before.uscn       the scene that was open before the stress test, restored afterwards
```

## Keeping this section current

`scripts/benchmarks.mjs` runs as part of `scripts/build-site.mjs`. For every folder in `bench_results` that has a summary, a CSV and a `report.html` it:

- parses the CSV, the summary, `scene.csv` and `report.html`,
- draws every table and chart (inline SVG, no external libraries),
- copies the CSV, summary, sheets, videos and comparisons next to the page (never `raw.bin`),
- writes [Latest results](latest.md) for the newest run (by `run.json`, falling back to the summary file's time), one page per older run, and [All runs](all-runs.md).

To update the site after a new benchmark, either run `node scripts/build-site.mjs` and serve `_site`, or commit the new `bench_results/<run>` folder: the Pages workflow also triggers on changes there.

> [!TIP]
> `raw.bin` is stored with Git LFS (`*.bin`). The site build does not need it, so the Pages workflow does not fetch it.

## The headless `bench` command

`impostor_trt bench --engine X.engine` is a separate, GUI-free command that prints wall FPS, GPU time and a per-stage table for one engine. It does not measure quality and writes no files. See [commands](../rust-engine/05-commands.md).
