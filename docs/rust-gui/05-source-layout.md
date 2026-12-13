---
title: Source layout
description: What each file in the Rust crate does, and where the GPU session lives.
---

# Source layout

| File | Role |
|---|---|
| `main.rs` | clap CLI: `gui` (default), `build`, `run`, `bench`, `check`. Loads engine metadata and wires up a `Pipeline` |
| `gui.rs`, `gui/scene_ui.rs` | The egui application. The **GPU session lives on the UI thread** (CUDA context and CUDA graph); Python, TensorRT builds and file dialogs run on worker threads and report through channels |
| `prep.rs` | Everything between a checkpoint and an engine: running helper Python (native or WSL), the engine cache and its staleness stamps, and the background export and build job with log, progress and cancel |
| `settings.rs` | `Paths::detect()` (finds the crate by looking for `tools/export_onnx.py`; the project root is its parent) and the persisted `Settings` |
| `session.rs` | One model, one asset, camera and display state, and frame pipelining; knows nothing about windows. Also scene-mode glue (`MAX_RESIDENT = 8`, LOD ladder, `render_scene_on_demand`, populate) |
| `viewer.rs` | The lightweight `impostor_trt run` window (winit + softbuffer) |
| `scene.rs`, `pipeline/scene_gpu.rs` | The scene world (objects, lights, player, collision, picking, per-frame draw planning, sprite cache, pass budget) and its GPU side (resident assets, sprite slots, passes, compositing). See [scene workload optimisations](04-scene-workload-optimisations.md) |
| `sr_plan.rs`, `dlss/` | Per-object DLSS Super Resolution planning and the optional Streamline backend (`--features dlss`). **Work in progress**, not yet wired into scene mode |

## Next

- [The Rust + TensorRT + CUDA engine](../rust-engine/01-what-replaced-what.md)
