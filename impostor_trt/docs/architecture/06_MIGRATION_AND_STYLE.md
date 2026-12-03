# 06: Migration plan, restyle conventions, risks

## 1. File-by-file mapping

| Today | Lines/size | Goes to | Notes |
|---|---|---|---|
| `geom.rs` | 8.8 KB | `unr-math` (vector/camera maths) + `unr-assets` (`Selector`, view selection) | tests move with it |
| `asset.rs` | 11 KB | `unr-assets` | `HostAsset`, `Bounds`, `.gzc`; `Bounds` also feeds `Collider::from_asset_bounds` |
| `scene.rs` | 51 KB | split: world types -> `unr-world`; `Rng`, populate, save/load -> `unr-scene`; `ray_*`, `push_out`, `spot_free` -> `unr-world` spatial; `SpriteCache/SpriteEntry/pass_weight/adapt_pass_budget/build_frame/object_view/pick_res` -> `unr-render`; player/step/aim/place/hotbar -> **scripts** | the biggest cut; tests split accordingly |
| `pipeline/scene_gpu.rs` | - | `unr-gpu` (kernels, buffers) + `unr-render` (pass executors) | SP_* layout becomes generated header |
| `sr_plan.rs` | 7 KB | `unr-render` (SR pass planner) | pure logic, tests unchanged |
| `dlss/*` | - | `unr-gpu` | feature-gated, unchanged internally |
| `pipeline.rs`, `trt.rs`, `kernels.cu`, `csrc/` | 39 KB / 7.5 KB / 45 KB | `unr-gpu` | *[verify: not read]* |
| `session.rs` | 32 KB | `unr-runtime` (`Engine`) and `unr-assets` (`DIST_MIN/MAX/TRAIN`, model selection) | *[verify: not read]* orchestrates assets/pipeline/scene state today; likely the main source of `EngineControl` implementations |
| `viewer.rs`, `tools.rs`, `prep.rs` | 10 / 10 / 21 KB | `apps/unr` (orbit viewer, bench, check) and `unr-gpu`/`unr-assets` | orbit viewer stays an app mode |
| `gui.rs`, `gui/*` | 66 KB + | `unr-editor` | *[verify: not read]*; rebuilt as a client of `unr-script`/`unr-runtime` so the GUI has no private back door into the engine |
| `settings.rs` | 5 KB | `engine.kdl` loader in `unr-runtime`; GUI-only fields stay in the editor | |
| `main.rs` | 10.6 KB | `apps/unr` | subcommands kept: `gui`, `build`, `run`, `bench`, `check`, `dlss-info`, `dlss-selftest`; new: `scene *`, `run <scene>` |

## 2. Phases

Each phase ends with the project building, tests green, and **no change in rendered output** until phase 5 (checked by the golden-frame test).

| # | Phase | Deliverable | Exit check |
|---|---|---|---|
| 0 | Freeze baseline | Record `bench` timings, one `check` parity run, and a **scene golden frame** (fixed `scene.json`, fixed camera) | Numbers stored in `docs/baseline/` |
| 1 | Workspace split, no behaviour change | Crates from doc 05; `unr-gpu` isolated; all current tests pass; same binaries | Golden frame identical |
| 2 | World + scene doc | `unr-world`, `Transform/NeuralSprite/Light/Collider/Camera/Environment`; old `Scene` converted to entities at load; `build_frame` reads the world; change ticks replace fingerprint; **player and camera still native-coded but as entities** | Golden frame identical; fingerprint-equivalence tests |
| 3 | Text format + builder | `.uscn` I/O, `SceneBuilder`, prefabs, scatter, `import-json`, CLI `scene *` | Round-trip goldens; `scene.json` -> `.uscn` -> same golden frame |
| 4 | Scripts | `unr-script`, registry, lifecycle, commands; port `FirstPersonController` + `BuilderTool`; delete `Player`/`step`/`update_aim`/`place`/`hotbar` from the engine; GUI scene panel calls scripts/engine API | Golden frame identical; walk-through replay matches phase-3 trajectory within epsilon |
| 5 | Render graph | Passes as executors, `.ugraph`, `RenderPolicy`, AOVs, runtime graph edit, generated `scene_layout.h` | Default graph reproduces the golden frame; new AOV outputs verified |
| 6 | Engine control + console | Complete `EngineControl`, async model build, stats API, cvars; `unr-editor` on top | Every GUI action available as an API call |
| 7 | Optional | Hot-reload dylib; render thread; simultaneous cameras; M4/M5 refiner passes (README 6b is design-only) | Separate design review each |

Phases 1-2 carry the risk of "restyle fatigue": a long stretch with no visible features. Keeping the golden frame green at every commit is what makes them safe to do incrementally.

## 3. Restyle conventions (proposal, adjust to taste)

The existing code is dense: long lines (many > 140 columns), struct literals and `match` arms on one line, rich "why" comments at the top of files (these are good and should be kept). Proposed:

1. `rustfmt.toml` with `max_width = 120`, `use_small_heuristics = "Default"`; one-time reformat commit with **no other changes** (use `git blame --ignore-revs-file`).
2. `clippy` in CI at `warn`, with a short allow-list for numeric casting in kernels glue.
3. Every crate has a module-level `//!` doc stating *what it owns and what it must not depend on* (the existing `scene.rs` header is the model).
4. Naming: entities/components/passes nouns; commands imperative (`set_`, `enable_`); no abbreviations in public API (`res` -> `resolution`, `tpos` -> `target_position`) while GPU-facing structs keep short names matching `kernels.cu`.
5. Magic numbers become named config with units in the name or type (`walk_speed_mps`, `fov_deg`), defaults documented in the type, **not** `pub const` in an engine module.
6. Public API items documented; `#![deny(missing_docs)]` only on `unr-script` and `unr-scene` (the user-facing crates).
7. No `println!` in libraries (tracing).
8. `unsafe` only in `unr-gpu`; each `unsafe` block carries a `// SAFETY:` line (the CUDA launches are currently uncommented).
9. Python tools in `tools/` untouched; the Rust side keeps consuming the same `.meta.json` / `.gzc` / ONNX / engine files, so **no retraining or re-export is needed**.

## 4. Risks and decisions needed from you

| # | Item | Why it matters | Draft position |
|---|---|---|---|
| 1 | `panic = "abort"` in release | Defeats per-script panic isolation | Change to `unwind` (doc 04, section 8) |
| 2 | Hot-reload via dylib | No stable Rust ABI; real engineering cost | Phase 7, optional; static scripts first |
| 3 | KDL dependency | MSRV and API stability of `kdl` crate | Pin version; fallback RON; check MSRV vs your toolchain |
| 4 | ECS choice (`hecs` vs own) | Reflection/serialisation needs | `hecs` storage + own registry; revisit after phase 2 prototype |
| 5 | One scene image / one camera at a time | Fixed buffers (`MAX_SCENE_PX`), single `scene_color` | Multi-camera simultaneous = future, not promised |
| 6 | Signature model (Model 3) has no scene mode | README: scene mode refuses it (`SIG_SCENE_MSG`); training still WIP | Capability flag; no promise to support it |
| 7 | M4/M5 refiners | README 6b is design-only | Reserve pass kinds; do not implement |
| 8 | `MAX_OBJ = 256` drawn objects, `MAX_LIGHTS = 8` | Caps visible to script authors | Surface as graph config + stats, document the limit |
| 9 | Unread files | `session.rs`, `pipeline.rs`, `gui.rs`, `viewer.rs`, `kernels.cu`, `dlss/*` | Read before finalising doc 05/06 mappings (marked *[verify]*) |
| 10 | Engine name | `unr`/`unr-*` is a placeholder | Pick a name before creating crates |
| 11 | Scripts are trusted/unsandboxed | By request (full engine control) | State in docs; no mitigation planned |
| 12 | Linux/WSL builds | DLSS is Windows-only; GUI stack is mixed | Keep non-DLSS path buildable in CI |

## 5. What I would do next

1. Read the six unread files and update the `[verify]` items (especially `session.rs`, which is the most likely home of `EngineControl`).
2. Phase 0: capture the baseline and the golden scene frame.
3. Prototype the riskiest two pieces in isolation before committing to the full split: (a) `kdl` round trip of a realistic scene including comment preservation, (b) the `Behavior`/`Ctx`/command-buffer loop driving a fake world with the player script from `sketches/player_camera_scripts.rs`.
