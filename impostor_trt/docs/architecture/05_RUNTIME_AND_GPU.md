# 05: Runtime, crates and the GPU boundary

## 1. Cargo workspace

Today: one crate (`impostor_trt`) with ~14 modules, `build.rs` compiling `csrc/trt_shim.cpp`, `kernels.cu` loaded through NVRTC at run time (`cudarc` features `driver`, `nvrtc`, `dynamic-loading`).

Target (names are placeholders):

```
impostor_trt/                      (workspace root; Cargo.toml = [workspace])
  crates/
    unr-math/      V3, M3, Transform, camera_axes, azel_to_dir           <- geom.rs (math part)
    unr-world/     World, Entity, Uid, ComponentRegistry, hierarchy,
                   events, SpatialIndex, collision queries               <- scene.rs (Placed/LightBlock/ray_*/push_out)
    unr-scene/     SceneDoc, SceneBuilder, prefabs, scatter, .uscn I/O   <- scene.rs (populate, save/load)
    unr-assets/    .gzc loader, HostAsset, Bounds, ModelSet (Meta,
                   engines), AssetServer residency                      <- asset.rs, pipeline::Meta, geom.rs Selector
    unr-gpu/       CUDA context/streams, kernels.cu, Pinned, TensorRT
                   (trt.rs + csrc/trt_shim.cpp), DLSS/Streamline (dlss/*) <- pipeline.rs core, trt.rs, kernels.cu, dlss/
    unr-render/    render graph, passes, SpriteCache, LOD, governor,
                   SR planner, extract (build_frame)                     <- scene.rs (build_frame...), scene_gpu.rs, sr_plan.rs
    unr-script/    Behavior, Ctx, EngineControl, prelude (PUBLIC API)    <- new
    unr-runtime/   Engine, frame loop, input, time, console, window,
                   script host                                          <- session.rs, viewer.rs
    unr-editor/    egui tool built on unr-script/unr-runtime (optional)  <- gui.rs, gui/*
  apps/
    unr/           CLI: run, build-engine, bench, check, scene *, gui   <- main.rs
  examples/
    walkabout/     the game crate: scripts/ + scenes/ + graphs/ + engine.kdl
  tools/           python (export_onnx.py, dump_reference.py...) unchanged
```

Nine library crates is a deliberate upper bound. A **minimum viable split** that still delivers the architecture: `unr-math+world+scene` (one crate `unr-core`), `unr-gpu`, `unr-assets+render` (`unr-render`), `unr-script`, `unr-runtime`, `apps/unr`. Splitting further is cheap later because of the dependency rules in doc 00; the one split that matters from day one is **`unr-gpu` isolated**.

Compile-time note: the release profile uses `lto = "fat"` and `codegen-units = 1`; a workspace plus a `release-dev` profile (thin LTO, 16 units) keeps iteration times sane.

## 2. GPU isolation (`unr-gpu`)

Contains everything with `unsafe`, `cudarc`, TensorRT or D3D12/Streamline types: `Pipeline` (device buffers, `Ptrs`, streams, events, CUDA graph for the orbit viewer), `trt.rs`, `trt_shim.cpp`, `kernels.cu`, `dlss/*`.

Public face (consumed by `unr-render`):

```rust
pub struct Gpu { /* ctx, stream, module */ }
pub trait NeuralBackend {                         // implemented by the warp+TensorRT pipeline
    fn caps(&self) -> ModelCaps;                  // scene_billboard, dynamic_res, k_sources, needs_signature
    fn add_resident(&mut self, a: &HostAsset) -> Result<()>;
    fn drop_resident(&mut self, name: &str);
    fn render_sprite(&mut self, job: &SpriteJob, out: SpriteSlotRef) -> Result<()>;  // warp + network into a slot
}
pub struct SceneKernels { /* base, composite, present, copy, sr_pack */ }
```

`render_scene_inner` today does three jobs in one function (upload, network passes, composite/present). Target: each is a **pass executor** (`fn execute(&mut self, frame: &SceneFrame, res: &mut Resources)`), called by the graph runner. The shared-pointer trick (`self.p.raw = ptrs[0]` ... then restore) stays inside the neural backend; it is an implementation detail that must not leak into the graph API. *[verify against `pipeline.rs`]*

The orbit viewer (`viewer.rs`, CUDA graph path, signature-model decode-only path) keeps using `Pipeline` directly through the same crate; it is a separate **app mode**, not a scene feature, and is not restyled in phase 1-4.

## 3. Threading

| Phase | Model |
|---|---|
| 1 | Single thread: input -> scripts -> extract -> GPU enqueue -> present (as today). The existing double-buffered slots (`stage[slot]`, `slots[slot].ev_*`, "present the previous frame") remain the only overlap |
| 2 (later) | Sim thread (scripts, world) and render thread (`unr-render` + `unr-gpu`), connected by a bounded channel of `SceneFrame`s. This is the extract boundary already present in `build_frame -> SceneFrame` |

`SceneFrame` must therefore be **owned, `Send`, plain data** (it already is: `Vec<f32> head`, `Vec<ObjDraw>`). Rule to preserve this: nothing in `unr-world` may be referenced by `SceneFrame`. Cache bookkeeping (`SpriteCache`, `commit_sprites`) belongs to the render side and receives GPU completion feedback there.

## 4. Render-on-demand and change tracking

`fingerprint()` hashes every field `build_frame` reads, each frame. Replacement: per-component change ticks (`Changed<T>` bit set per entity when `edit/set` records a write) plus resource ticks (`Environment`, `Camera`, graph config). `needs_frame()` = any tick since last extract OR `deferred > 0` OR `request_frame()` OR continuous mode. The player-pose quantisation (1 um / 1 urad) moves into `move_character`/transform write (skip write if within epsilon), keeping the "standing against an object doesn't redraw" property. Verified by a test that replays the current fingerprint tests' scenarios *[to be written in phase 2]*.

## 5. Config files (replacing `Settings` / `impostor_gui.json`)

`engine.kdl` (KDL for consistency) holds what `settings.rs::Settings` holds today, regrouped:

| Group | Fields from `Settings` |
|---|---|
| `paths` | `cache_dir`, `data_root`, `calib_dir`, `engines_dir` |
| `models` | `ckpt`, `weights`, `precision`, `k`, `opt_level`, `workspace_mb`, `dynamic_res`, `dynamic_min`, `wanted_res` |
| `render` | `scene_scale`, `vsync`, `use_graph`, `smooth`, `auto_tile`, `tile` |
| `dlss` | `dlss_sdk_dir`, `dlss_sr`, `dlss_max_objects` |
| `python` | `python`, `use_wsl`, `wsl_distro`, `python_wsl` (build tooling only) |

GUI-only state stays in the editor's own file. `Settings::load` keeps its useful property (saved values override defaults key by key, new keys appear with defaults) and gains the same for KDL.

## 6. Error handling and logging

- Libraries: `thiserror` enums per crate boundary (`SceneError`, `GpuError`, `ScriptError`), with `anyhow` only in `apps/` and tests. Today `anyhow` is used everywhere including GPU code; that is fine for a single crate, lossy across a public API.
- Logging: replace `println!`/`eprintln!` tags (`[asset]`, `[model]`, `[warn]`) with `tracing` spans/events; the `[tag]` prefixes become `target`s, so output looks similar by default.
- GPU errors that poison the context (`sr_error` pattern: switch the feature off, surface the reason) are the model for all optional backends.

## 7. Testing strategy

| Layer | Tests |
|---|---|
| `unr-math`, `unr-world` | unit + property tests; keep `geom.rs` tests (hull Euler check, barycentric reconstruction, camera axes) |
| `unr-scene` | golden-file round trip (load -> save is byte-identical), `import-json` fixtures from real `scene.json`, scatter determinism by seed, prefab override rules |
| `unr-render` | keep `SpriteEntry::reusable`, `sr_plan`, `jitter_trot` tests; add pure-CPU graph validation (cycles, missing resources, caps) and `build_frame` planning tests with a fake asset (no GPU) |
| `unr-script` | script lifecycle order, command rejection, panic isolation, deterministic replay of an input stream |
| GPU | `#[ignore]` by default; golden-frame comparison against `tools/dump_reference.py` style references; `bench` and `check` subcommands continue to exist |
| Headless | `Engine::headless()` (no window; GPU optional) so CI can run script + scene tests without a display |

## 8. Platform notes

DLSS/Streamline is Windows + RTX only (`feature = "dlss"`, `windows` crate). Everything else should be buildable on Linux (the training venvs run under WSL per `Settings.use_wsl`). The windowing stack today mixes `winit`, `softbuffer` and `eframe` (glow) *[verify in `viewer.rs`/`gui.rs`]*; the runtime should own **one** window abstraction, with the editor embedding into it, rather than two.
