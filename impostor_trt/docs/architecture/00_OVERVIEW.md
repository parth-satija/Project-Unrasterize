# Engine architecture: a scriptable game-engine API over the neural-impostor renderer

Status: **DRAFT v0.1, design only. Nothing here is implemented.**
Working name for the engine: `unr` (placeholder; used only for crate names in this draft).

## 0. What this draft is based on

Read in full: `Cargo.toml`, `main.rs`, `settings.rs`, `geom.rs`, `asset.rs`, `scene.rs`, `pipeline/scene_gpu.rs`, `sr_plan.rs`, and the project README (partly).
**Not read yet** (assumptions about them are marked *[verify]*): `session.rs`, `pipeline.rs`, `gui.rs`, `gui/*`, `viewer.rs`, `prep.rs`, `tools.rs`, `trt.rs`, `kernels.cu`, `dlss/*`.

## 1. Where the engine is today

Scene mode is already a small engine, but it is fused into one concept ("a first-person player walking through placed assets"):

| Concern | Today | Problem for a game-engine-like API |
|---|---|---|
| World | `Scene { objects: Vec<Placed>, lights: Vec<LightBlock>, player: Player, fov, ambient, fog }` | Fixed object kinds, no identity, no hierarchy, no per-object behaviour |
| Player / camera | `Player` is a field of `Scene`; `SceneState::step`, `camera()`, `forward()`, `EYE_HEIGHT`, `WALK_SPEED`... are native | Gameplay is baked into the engine. Cannot have a vehicle, a fixed camera, a free-fly camera, a second camera |
| Authoring | `SceneState::place / remove_aimed / populate_objects / hotbar / update_aim` | Editor tool and gameplay are engine code |
| Storage | `scene.json` = serde dump of `Scene` | Not diffable per object, no prefabs, no comments, no script data |
| Rendering | `build_frame` (CPU planning) then `render_scene_inner`: base, network passes grouped by resolution, composite far-to-near, present; optional DLSS SR | Pass list is hard-coded; objects cannot opt in/out of a pass; limits are scattered consts (`MAX_OBJ`, `MAX_LIGHTS`, `SP_*`) mirrored by hand in `kernels.cu` |
| Control | `Settings` (GUI JSON) + `Session` + GUI panels | Runtime control exists only through the GUI |

What is already good and **must survive the restyle**: the sprite cache and slots, the pass-budget governor (`adapt_pass_budget`), LOD ladder (`pick_res`), render-on-demand via `fingerprint`, resident assets, dynamic-resolution engine, DLSS planner, the unit tests.

## 2. Goals (from the request) and how they are met

| Request | Answer | Doc |
|---|---|---|
| Proper scene builder and object system | Entity/component world + fluent `SceneBuilder`, prefabs, scatter generators | 01 |
| Text-based scene-storage format | `.uscn` files in **KDL v2**, comment-preserving round trip, prefabs, includes, versioned | 02 |
| Control what each object does and which render passes exist | Render graph with named passes + per-object `RenderPolicy`; behaviours attach to entities | 03 |
| Player and camera are not native | `Camera` is a plain component; the player is a `Behavior` script; engine only provides generic services (raycast, character move) | 04 |
| Script = Rust import with scene control and full runtime engine control | `unr-script` crate: `Behavior` trait, `Ctx`, `EngineControl`; static linking first, hot-reload dylib later | 04, 05 |
| Rust + TensorRT, full restyle | Cargo workspace split, GPU isolated in one crate, conventions in doc 06 | 05, 06 |

## 3. Layering

```
                      user game crate  (scripts/*.rs, scenes/*.uscn, graphs/*.kdl)
                                   |  use unr_script::prelude::*;
 +---------------------------------v--------------------------------------------+
 | unr-script    Behavior trait, Ctx, EngineControl, registry, prelude (PUBLIC)  |
 +---------+---------------------+----------------------+------------------------+
           |                     |                      |
 +---------v--------+  +---------v---------+  +---------v----------+
 | unr-scene        |  | unr-runtime       |  | unr-editor (opt.)  |
 | builder, prefabs |  | frame loop, input |  | egui tool, built   |
 | .uscn format     |  | time, console     |  | ON the script API  |
 +---------+--------+  +---------+---------+  +--------------------+
           |                     |
 +---------v--------+  +---------v---------+  +--------------------+
 | unr-world        |  | unr-render        |  | unr-assets         |
 | entities, comps, |  | render graph,     |  | .gzc, residency,   |
 | hierarchy, events|  | sprite cache, LOD,|  | model set (engines |
 | spatial queries  |  | budget governor,SR|  | + meta), VRAM budget|
 +---------+--------+  +---------+---------+  +---------+----------+
           |                     |                      |
           +---------------------v----------------------+
                         unr-gpu  (ONLY crate with `unsafe` + CUDA/TensorRT)
                         cudarc ctx/streams, kernels.cu, csrc/trt_shim.cpp, DLSS interop
                                   |
                              unr-math (f64 world math, f32 GPU structs)
```

Rules:
1. Dependencies point downward only. `unr-world` knows nothing about GPUs; `unr-script` knows nothing about CUDA.
2. `unsafe` and CUDA/TensorRT handles live only in `unr-gpu`.
3. The **extract boundary** is the existing `SceneFrame`: the CPU-side world is turned into a plain-data frame description, then the GPU side executes it. This is the seam that later allows a separate render thread.
4. Scripts never touch GPU objects; they send *commands* (section 5 of doc 04).

## 4. Frame loop (target)

```
poll input -> time step
  -> script.on_update (variable dt)           reads world, issues Commands
  -> script.on_fixed_update (0..n x fixed dt) only for scripts that declare it
  -> apply Commands (spawn/despawn/set/engine control) at one sync point
  -> propagate transforms, update spatial index
  -> script.on_late_update                    camera follow, UI text
  -> needs_frame()?  (change ticks, deferred sprites, request_frame(), continuous)
       yes -> extract (build SceneFrame) -> render graph execute -> present
  -> collect GPU timings -> stats, governor feedback
```

`Scene::fingerprint()` is replaced by per-component change ticks (same effect: only re-render when something the renderer reads changed; the quantisation trick for player pose moves into the character controller where it belongs).

## 5. Principal decisions (and what was rejected)

| Decision | Chosen | Rejected / why |
|---|---|---|
| Object model | Entity + components (`hecs` storage + own reflection registry) | Fixed enum of object kinds (today): blocks scripting. Full Bevy ECS: scheduler and macros are more than needed and fight a custom frame loop |
| Text format | KDL v2 via `kdl` crate (format and comment preserving, v6.x) | JSON (today): no comments. RON: no comment-preserving edit, Rust-only syntax. Custom: reinventing a parser for no gain |
| Scripts | Rust, same-language `Behavior` trait | Embedded Lua/Rhai: the request is explicitly "a Rust import". Rust scripts also get typed access to the full engine API |
| Script delivery | Phase A: static (scripts compiled with the game). Phase B: hot-reload cdylib behind a C-ABI table | Hot reload first: Rust has no stable ABI; it is a risky foundation, so it is added on top |
| GPU threading | Single thread at first, extract boundary kept clean | Render thread from day one: adds sync complexity before the API is stable |
| Native player | Removed. Engine keeps *services* (raycast, character move, overlap) | Keeping "just a default player" natively would recreate the coupling |

## 6. Document map

- `01_SCENE_AND_OBJECTS.md`: world, components, builder, prefabs, scatter
- `02_SCENE_FORMAT.md`: `.uscn` grammar, examples, versioning, migration from `scene.json`
- `03_RENDER_GRAPH.md`: passes, per-object control, AOVs, caps
- `04_SCRIPTING.md`: script API, player/camera as scripts, engine control surface
- `05_RUNTIME_AND_GPU.md`: crates, threading, GPU boundary, panic/ABI notes
- `06_MIGRATION_AND_STYLE.md`: file-by-file mapping, phases, style conventions, risks
- `sketches/*.rs`: API sketches (not compiled; outside `src/`)
