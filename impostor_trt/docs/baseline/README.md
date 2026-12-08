# Baseline (phase 0)

What the restyle (phases 1 to 9 of `docs/architecture/06_MIGRATION_AND_STYLE.md`) must not break, and how it is checked.

## 1. Automatic: the frame plan golden (CPU, runs anywhere)

`crates/unr-render/tests/golden_plan.rs` builds a fixed scene (three synthetic assets, 11 placed objects (two of them deliberately behind the player and beyond the draw distance, so culling is covered),
3 light blocks, a player pose, a placement ghost and a crosshair highlight), runs `SceneState::build_frame` for five frames
(first frame, a settle frame, 1 cm move, 0.6 m move plus turn, light removed) with the sprite cache committed in between, and
compares everything the GPU would receive against `tests/golden/scene_plan.txt`:

* the camera / light header and every object record (floats as bit patterns, compared to 1e-5 relative because sin / cos come
  from the platform libm),
* draw order, resolution (LOD), screen rectangle, sprite slot, reuse flag and the source views, which must match exactly.

`scene_plan.txt` was recorded from the code as it was after the workspace split and BEFORE the world became entities, so a green
test after phase 2 means the entity world produces the same frames as the old `Scene` struct.

```
cargo test -p unr-render --test golden_plan
UPDATE_GOLDEN=1 cargo test -p unr-render --test golden_plan   # only for an intended change; review the diff
```

`crates/unr-render/tests/redraw.rs` pins when the scene is redrawn (`SceneState::fingerprint`): never while standing still, always
after a real edit.

## 1b. Semi-automatic: the GPU frame hash (`#[ignore]`, needs the RTX machine)

`crates/unr-render/tests/gpu_frame_hash.rs` renders the scene of the plan golden (real baked assets instead of synthetic ones, same layout,
lights, highlight and placement ghost) through `Pipeline::render_scene` for a short walk (first frame, the frames that settle the
deferred sprites, a 1 cm move, a 0.6 m move plus turn, a light removed) and hashes the pixels of every frame (FNV-1a). Phase 5c
(`render_scene_inner` -> pass executors) must leave every hash unchanged.

```
cargo test -p unr-render --test gpu_frame_hash -- --ignored --nocapture                  # first run records, later runs compare
UPDATE_GOLDEN=1 cargo test -p unr-render --test gpu_frame_hash -- --ignored --nocapture  # re-record (intended change only)
```

* Recording runs the walk twice on fresh pipelines and refuses to write anything unless both runs are bit-identical, so a recorded
  hash is known to be reproducible on that machine.
* `tests/golden/gpu_frame_hash.txt` names the GPU, the engine file and the assets it was recorded with. It is only valid for that GPU
  and driver (TensorRT picks kernels per GPU): re-record after a driver or engine change.
* Frames are written as `.ppm` to `target/gpu_frame_hash/` (`baseline_*` when recording, `now_*` when comparing); a mismatch is
  reported as the number of differing pixels and the largest channel difference.
* Defaults come from `impostor_gui.json` and the engine `models__s50k_a60_r2/ema_k3_fp16_rdyn.engine`; override with
  `UNR_GOLDEN_ENGINE`, `UNR_GOLDEN_ASSETS=a,b,c`, `UNR_GOLDEN_CACHE`, `UNR_GOLDEN_DATA`, `UNR_GOLDEN_CALIB`, `UNR_GOLDEN_ENGINES`.
* Not covered: DLSS Super Resolution, the orbit viewer, and the pass-budget governor (wall-clock dependent, never called by the test).

## 2. By hand: GPU numbers and pictures (needs the RTX machine)

Record these once on the machine you care about, before a phase that touches the renderer, and again after it. Keep the results
next to this file (`docs/baseline/<date>_<gpu>.md`), plus the screenshots.

| what | how | tolerance |
|---|---|---|
| frame time and network passes of the standard walk | `impostor_trt gui`, load a scene, `Populate`, walk the same path, read the HUD line (fps, gpu ms, objects drawn, passes, deferred) | within 5 % |
| `bench` result | `impostor_trt bench ...` with the same engine and settings (see `impostor_trt --help`) | within 5 % |
| `check` result | `impostor_trt check ...` (PyTorch vs TensorRT agreement) | unchanged |
| one screenshot per scene at a fixed pose | scene panel, Back to start, fixed view, save the image | visually identical; byte-identical when the GPU and driver are the same |
| `cargo test --workspace` | all crates | green |
| `cargo check --features dlss` (Windows) | DLSS build | builds |

The numbers above depend on your GPU, driver and engine files, which is why they are recorded by hand and not asserted in a test.
