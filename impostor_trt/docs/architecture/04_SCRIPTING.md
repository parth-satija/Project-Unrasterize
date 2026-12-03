# 04: Scripting: player and camera as scripts, full engine control

## 1. Meaning of "script" here

A script is **ordinary Rust**, imported like any library:

```rust
use unr_script::prelude::*;
```

It implements the `Behavior` trait, has a serde parameter struct, is registered by name, and is attached to entities from the scene file. There is no interpreter and no second language. "Just like a game-engine scripting language" is delivered by the *shape* of the API (lifecycle callbacks, `ctx`, entities, events, queries), not by a VM.

See `sketches/script_api.rs` (the API) and `sketches/player_camera_scripts.rs` (today's player, camera and builder tool rewritten against it).

## 2. What leaves the engine core

| Native today (`scene.rs`) | After |
|---|---|
| `Player`, `Player::eye`, `forward`, `EYE_HEIGHT` | `FirstPersonController` script + a `Camera` entity |
| `SceneState::step`, `MoveInput`, `WALK_SPEED`, `SPRINT_SPEED`, `GRAVITY`, `JUMP_SPEED` | the script; constants become params in the scene file |
| `SceneState::camera()` | the renderer reads the **active `Camera` entity's** `Transform` + `Camera` component |
| `update_aim`, `place`, `remove_aimed`, `populate_objects`, `hotbar`, `Item`, `Aim`, `Hit` | `BuilderTool` script |
| `REACH`, `PICK_REACH`, `SNAP_STEP`, `MAX_LIGHT_BLOCKS` | script params |
| `PLAYER_RADIUS`, `PLAYER_HEIGHT` | `Collider` component on the player entity |

What stays native, because it is a *service* any script needs: `raycast`, `ray_plane_z`, `move_character`, `overlap` (extracted from `ray_cylinder`, `ray_box`, `push_out`, `spot_free`); sprite cache; budget governor; LOD; asset residency.

**Test of success**: delete the `FirstPersonController` entity from a scene and the engine still runs and renders from whatever `Camera` is active (or an engine-provided default fixed camera if none exists); replace it with an orbit camera script and nothing in `unr-render` changes.

## 3. Lifecycle

`on_start` (after full scene load) -> `on_update` each frame -> optional `on_fixed_update` (script declares `FIXED_HZ`) -> `on_late_update` -> `on_event` as delivered -> `on_destroy`.
Order across scripts: `ORDER` constant, then registration order. Order across entities: scene order. Both deterministic, so a recorded input stream reproduces a run (useful for the parity/bench tools).

## 4. `Ctx`: what a script can reach

| Area | API | Timing |
|---|---|---|
| Identity / lookup | `entity()`, `find(name)`, `with_tag(tag)` | immediate |
| Components | `get::<C>(e)` immediate; `set`, `edit` **recorded** | read now, write at sync point |
| Lifetime | `spawn()`, `spawn_prefab(name)`, `despawn(e)` | recorded; new entity visible next frame |
| Spatial queries | `spatial().raycast / ray_plane_z / move_character / overlap` | immediate (read-only over the previous sync point's state) |
| Input | named actions/axes from a rebindable `input.kdl` map (`axis("move_forward")`, `just_pressed("jump")`) | immediate |
| Time | `dt()`, `elapsed()`, `frame()`, time scale | immediate |
| Events | `send(E)`, `on_event` | queued |
| Debug | `debug().text/line/gizmo` | recorded |
| Engine | `engine()` (below) | recorded unless noted |

**Why recorded writes**: a half-applied world must never reach the extract step, and GPU-affecting changes (model swap, graph edit, resolution) need `stream.synchronize()` at a safe point. Recording also gives deterministic ordering and makes "dry run" (validate without applying) possible.

Read-your-own-write inside one `on_update` is **not** provided by default (reads see the state at frame start). `edit` returns nothing for that reason. If it proves too surprising, add a per-script overlay cache; flagged as open question 2.

## 5. Full runtime control of the engine (`ctx.engine()`)

| Sub-API | Can do | Backed by (today) *[verify where marked]* |
|---|---|---|
| `scene()` | load, merge, save (format-preserving), reload, clear, snapshot/restore | `SceneState::load/save` |
| `render()` | edit graph, enable/disable passes, set any pass setting by path, active camera, render scale, AOV view, vsync, force/continuous frames, screenshot/readback of any AOV | `Settings.scene_scale/vsync`, `Session` *[verify]* |
| `render().super_resolution()` | enable/disable DLSS, `max_objects`, ratios, query status/error | `Pipeline::enable_sr/reset_sr/sr_ready/sr_error`, `SrCfg` |
| `models()` | list, load an engine file, swap default or per-object model, **async** build engine from ONNX (minutes) with progress | `trt::build_dynamic_with_progress`, `Meta` *[verify]* |
| `assets()` | list assets, preload, evict, VRAM budget / resident limit, residency stats | `add_resident / drop_resident`, `MAX_RESIDENT` *[verify]* |
| `time()` | pause, time scale, single-step, fixed dt | new |
| `window()` | size, fullscreen, cursor grab, title | `viewer.rs`/`gui.rs` *[verify]* |
| `scripts()` | reload, enable/disable by name, attach/detach at runtime, list | new |
| `stats()` | frame ms, per-pass GPU ms, passes run vs deferred, sprite cache hit rate, VRAM, `work_ms`, governor budget | `work_ms`, `deferred`, `ev_start/ev_end` events *[verify]* |
| `console()` | register cvars/commands; every `render().set(path, v)` is also a cvar `render.sprites.lod.scale` | new |
| `quit()` | clean shutdown | |

Long operations return `Pending<T>`: polled via `is_ready()/take()` or awaited through an event (`ModelBuilt`, `CaptureReady`). Nothing blocks the frame loop.

**Failure model**: every recorded engine command is validated at the sync point; invalid ones are dropped and produce an `Event::CommandRejected { script, command, reason }` delivered to the issuing script and logged. A rejected graph edit leaves the previous graph intact.

## 6. Registration and parameters

```rust
pub fn register(reg: &mut ScriptRegistry) { reg.add::<FirstPersonController>(); }
```

- `Behavior::NAME` is the scene-file name; duplicate names are a startup error.
- `Params: Serialize + Deserialize + Default` with `#[serde(deny_unknown_fields)]` recommended: typos in a scene file fail with line/column instead of being ignored.
- `unr scene validate` instantiates `Params` for every `Script` node without running anything.
- Optional `inventory`-based auto-registration was considered; explicit `register` is preferred first (no link-order surprises, works with hot reload).

## 7. Delivery modes

### Phase A: static (default)

The game is a Cargo crate depending on `unr-script` + `unr-runtime`; scripts are compiled in; `main` builds the engine (see sketch). Full type safety, panics handled per script (section 8), nothing exotic.

### Phase B: hot reload (later, optional)

Scripts compile into a `cdylib`. Rust has **no stable ABI**, so:
- the dylib and the host must be built with the *same compiler and same `unr-script` version* (checked at load via a build-id symbol);
- the boundary is a C-ABI table (`HostApi`, `ScriptApi`) with opaque handles; the ergonomic `Ctx`/`Behavior` types are a thin Rust shim compiled into the dylib on top of it, so users still write idiomatic code;
- reload sequence: save each script's `save_state()` (or params) -> drop instances -> unload -> load new dylib -> re-register -> `load_state` -> `on_start` skipped for restored instances.
- On Windows the DLL must be copied to a unique name before loading so the compiler can overwrite the original.

Not promised until Phase A is stable.

## 8. Safety, panics, trust

- **Scripts are trusted code** with full engine control (that was the request). No sandbox is attempted.
- A panicking script should not kill a GPU session: wrap each callback in `catch_unwind`, disable that script instance, log, emit `ScriptFailed`. **This does not work with the current release profile (`panic = "abort"` in `Cargo.toml`).** Decision needed: switch the release profile to `panic = "unwind"` (small size/speed cost) or accept that a script panic aborts. Draft recommends `unwind`.
- Scripts must not hold `Entity` values across scene reloads (generation check makes stale ids resolve to `None`, never to a wrong entity).
- `Ctx` is `!Send`; scripts run on the simulation thread only.

## 9. Open questions

1. Input abstraction: borrow a small crate or write `Input` ourselves (current code uses `winit` + `eframe`/egui; `viewer.rs` and `gui.rs` each have their own handling *[verify]*).
2. Overlay cache for read-your-writes inside a callback (section 4).
3. Do scripts get a `Commands`-style bulk spawn API for thousands of entities (scatter of 1000 objects)? The draw cap is `MAX_OBJ = 256` per frame, so entity count may far exceed draw count; spawn cost, not draw cost, is what matters.
4. Event types across the hot-reload boundary: only `serde`-able events cross; Rust-typed events stay inside one dylib.
