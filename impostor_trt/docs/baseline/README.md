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
