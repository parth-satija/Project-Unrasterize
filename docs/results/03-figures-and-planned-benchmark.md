---
title: Figures and planned benchmark
description: Where figures will come from and what the dedicated benchmark will cover.
---

# Figures and planned benchmark

## Figures and qualitative results

Work in progress. Planned sources:

- Validation montages in `runs/t1_s50k_a60/samples/stepNNNNNN.png` (rows: ground truth, prediction, nearest, blend, predicted normals, ground-truth normals).
- GUI error views.
- Orbit sequences of held-out assets.
- Signature interpolation figures.

> [!CAUTION]
> Both current runs used the same `--out_dir`, so Model 2's montages overwrote Model 1's at the same steps. Regenerate Model 1's from its checkpoint or use the GUI.

## Dedicated benchmark

A reproducible benchmark is planned to replace the single-run numbers. It is expected to cover:

- A like-for-like comparison of the three models on identical held-out views, against the nearest-source and warp-blend baselines.
- Multiple seeds and train / validation splits with confidence intervals, since only three assets are held out.
- Per-asset results and the generalisation gap.
- Signature ablations (`--w_material`, `--signature_dim`, `--low_res`, K) and swap / interpolation tests.
- Training cost under a fixed protocol, and runtime of every supported engine (static, dynamic, scene mode) with `check` parity.
- Software and hardware versions and the git commit for every table.
