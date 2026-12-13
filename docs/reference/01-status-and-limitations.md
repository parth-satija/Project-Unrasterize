---
title: Status and limitations
description: What works today, known limitations, the roadmap and repository hygiene.
---

# Status and limitations

## Working today

All components are still being improved.

- Data generation, calibration, the three loading modes and the `.gzc` cache, with converter self-checks and the training-time bit-exactness test.
- Training of Models 1 and 2 with the shared pipeline. Model 3's script exists and benchmarks, but its training is work in progress.
- Models 1 and 2 have been exported and built into TensorRT 10.16.1 engines on an RTX 5070 Laptop GPU, including a dynamic-resolution engine.

## Known limitations

- **Model 3 (signature)** validates poorly (best `psnr_fg` 14.19 dB against 26.49 dB for Model 1), its runtime is decode-only without scene mode, and no diagnostics have been run.
- The runtime notes (`impostor_trt/README.md`, `DYNAMIC_RESOLUTION.md`) predate the first GPU run and still say "not executed on a GPU".
- Scene mode has no shadows, uses a billboard approximation for far objects and collision cylinders. Sprite re-use and the pass budget trade some freshness for speed.
- DLSS super resolution (`sr_plan.rs`) is work in progress and not active.
- `render_rotation.py` and `diagnose_render.py` are stale.
- TensorRT engines are tied to the GPU and TensorRT version.
- The default `--data_root` points at `renders\`, not `assets2\` (see [data location](../setup/02-data-location-and-rust-prerequisites.md)).

> [!IMPORTANT]
> The existing engines show the build path works. **Run `check` after any change** rather than relying on the old runtime notes. See [verify the Rust port](../verification/01-verify-the-rust-port.md).

## Roadmap

### Co6Funcnet (primary direction)

Design only today.

1. Export mesh-derived curves in the render pass with the alignment gate.
2. Measure the headroom against Model 1's own contours.
3. Train the curve-only pilot `fu7functest`.
4. Run the pipeline test with the frozen Model 1.

### Signature model (secondary direction)

- Complete training, evaluation and diagnostics (`sig_div`, `material`, bake-versus-encode consistency, signature swap and interpolation).
- Finish inference: scene mode, plus `check` parity and timings for the baked-signature runtime.

### Refinement stages (engineering direction)

Benchmark Model 1 scene mode first, then prototype non-learned detail transfer, then M4, then M5. Each is measured against the bilinear magnification scene mode uses today.

### Evaluation and housekeeping

- [ ] Dedicated benchmark, three-model comparison, generalisation gap, more validation assets and seeds
- [ ] Model 2 final-step validation row, runtime benchmark and `check` parity; Model 1 `check` parity
- [ ] Scene-mode benchmarks (passes per frame with and without the sprite cache, frame time under *Populate*, idle GPU time) and DLSS wiring
- [ ] Figures: validation montages, error maps, orbit sequences
- [ ] Dataset statistics (views per asset, compressed cache size)
- [ ] Port or retire legacy tools, factor the duplicated training loop into a shared harness, choose a licence

## Repository hygiene

- `.gitignore` excludes `/target`, `/assets2/`, `/renders/`, `/glbs/`, `/rotation_frames/`, `/rotation_frames2/` and `/runs/`.
- Checkpoints (`*.pt`, including `models/` and `poc_signature.pt`) are tracked with Git LFS.
- `impostor_trt/engines/bisect/` holds debugging leftovers and can be deleted.
- The root `training_dashboard.jsonl` is stale controller output, not source.
- After changing a model, run its `--mode selftest`. After changing the warp, run both the Python selftest and `impostor_trt check`.

> [!WARNING]
> `gpu_cache/` is **not** ignored at the repository root. Check before committing.
