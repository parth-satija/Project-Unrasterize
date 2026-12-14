# impostor_trt

A Rust + CUDA + TensorRT engine that draws 3D objects **with neural networks instead of triangles** (neural impostors), and a
small scriptable scene engine built around it. One package, two uses:

* **Viewer / renderer**: the Rust replacement for `view_impostor_3d.py`. Same model, same controls, built for frame rate: orbit
  viewer, benchmark, and a parity check against the PyTorch pipeline.
* **Scene engine**: an entity/component world, a text scene format (`.uscn`), scripts written in Rust, a render graph, and a GUI
  to walk through a scene and place neural assets in it. Every asset in a scene is drawn by the model, never by a mesh.

The models themselves are trained by the Python code one folder up; see the project README, [`../README.md`](../README.md)
("Project Unrasterize"). This folder only runs them.

## Documentation map

| Read this | For |
|---|---|
| this file | what the engine is, how to build and run it, how its parts fit together |
| [`docs/architecture/00_OVERVIEW.md`](docs/architecture/00_OVERVIEW.md) | the engine design: layering, frame loop, principal decisions |
| [`docs/architecture/01_SCENE_AND_OBJECTS.md`](docs/architecture/01_SCENE_AND_OBJECTS.md) | world model, built-in components, spatial services, scene builder, prefabs |
| [`docs/architecture/02_SCENE_FORMAT.md`](docs/architecture/02_SCENE_FORMAT.md) | the `.uscn` text format: grammar, semantics, CLI tooling, migration from `scene.json` |
| [`docs/architecture/03_RENDER_GRAPH.md`](docs/architecture/03_RENDER_GRAPH.md) | passes, `.ugraph`, per-object `RenderPolicy`, AOV debug views, caps |
| [`docs/architecture/04_SCRIPTING.md`](docs/architecture/04_SCRIPTING.md) | the `Behavior` trait, `Ctx`, input, engine control, panic and trust model |
| [`docs/architecture/05_RUNTIME_AND_GPU.md`](docs/architecture/05_RUNTIME_AND_GPU.md) | the crate split, the GPU boundary, threading |
| [`docs/architecture/06_MIGRATION_AND_STYLE.md`](docs/architecture/06_MIGRATION_AND_STYLE.md) | the phase plan, code-style conventions, risks and open decisions |
| [`docs/architecture/sketches/`](docs/architecture/sketches) | API sketches ([`script_api.rs`](docs/architecture/sketches/script_api.rs), [`player_camera_scripts.rs`](docs/architecture/sketches/player_camera_scripts.rs)); not compiled |
| [`DYNAMIC_RESOLUTION.md`](DYNAMIC_RESOLUTION.md) | one TensorRT engine for any target resolution, and per-object LOD in scene mode |
| [`SIGNATURE_MODEL.md`](SIGNATURE_MODEL.md) | running the asset-signature model (decode half only) |
| [`FU7FUNCTEST.md`](FU7FUNCTEST.md) | the curve model (Fu7Functest): frame stages, files, test plan; summary in [this section](#fu7functest-curves-instead-of-pixels) |
| [`FU8CURVES.md`](FU8CURVES.md) | Fu8Curves: Fu7's point head plus B-spline curve slots for contours / interior curves; what changed, test plan |
| [`docs/baseline/README.md`](docs/baseline/README.md) | what refactors must not break, and the golden tests that check it |
| [`../README.md`](../README.md) | the training side: datasets, models, research direction |

**Which to trust.** The architecture docs were written as a design before the code existed. Docs 00, 04, 05 and 06 still carry
their original "draft, nothing implemented" wording and list some things as targets that are now built, others that are not. When a
doc and the code disagree, **the code is right**: every crate starts with a `//!` header stating what it owns and what it must not
depend on. Docs 02 and 03 and the baseline doc have been kept closer to the code (03 has per-feature status notes).

## Status at a glance

| Area | State | Where |
|---|---|---|
| Orbit viewer, GUI, `build` / `run` / `bench` / `check` | the original purpose; working | `src/` |
| Workspace split into eight `unr-*` crates | done | `crates/`, [Architecture](#architecture) |
| Entity/component world, hierarchy, change ticks, spatial queries | implemented | `crates/unr-world` |
| `.uscn` format, format-preserving save, builder, scatter, importer, `scene` CLI | implemented | `crates/unr-scene`, `src/scene_cli.rs` |
| Scripts: `Behavior`, `Ctx`, host, rebindable input; `FirstPersonController`, `BuilderTool` | implemented; a panicking script is switched off instead of killing the session | `crates/unr-script` |
| Script-facing engine control | **a subset**: 7 commands (see [Scripting](#scripting)). The larger surface in doc 04 section 5 (models, stats, console, scene load/save from scripts) is still a design target | `crates/unr-script/src/ctx.rs` |
| Render graph: parse, validate, order, executors, `custom:kernel`, runtime edits with rollback | implemented | `crates/unr-render/src/graph.rs`, `crates/unr-gpu` |
| AOV debug views | `lod`, `stale`, `slot`, `overdraw` implemented; `normal`, `depth`, `alpha` are not | `crates/unr-render/src/aov.rs` |
| Graph `output` node and resource `format` | validated but **not applied** (window size and render scale still come from the app) | `graph.rs` |
| Several cameras at once | not supported: one active camera per frame | doc 03 section 4 |
| Script hot-reload, separate render thread | not started (optional, doc 06 phase 7) | |
| A separate `unr-editor` crate | not created: the egui GUI stays in this package | `src/gui/` |
| Signature model (Model 3) | orbit viewer only (decode half); scene mode refuses it | [`SIGNATURE_MODEL.md`](SIGNATURE_MODEL.md) |
| Fu7Functest (curve model) | orbit viewer only; draws curves, not pixels; scene mode refuses it. Builds and loads; **its output and the original-curve views are not yet confirmed visually** | [section below](#fu7functest-curves-instead-of-pixels) |
| DLSS Super Resolution per object | **tried, did not work**; leave it off | [section below](#dlss-super-resolution-per-object-tried-did-not-work) |

## Architecture

The engine is a Cargo workspace. This package (`impostor_trt`: GUI, session, orbit viewer, tools) sits on top of the `unr-*` crates.
Dependencies only point downward.

```
 impostor_trt (this package: GUI, Session, orbit viewer, CLI)
        |
 unr-runtime   Engine: world + scripts + input + time, scene load/save      (no GPU, no windows)
        |
 unr-script    Behavior, Ctx, ScriptHost, Input, built-in scripts
 unr-render    CPU-side frame planning, sprite cache, budget governor, render graph, AOVs
        |
 unr-scene     .uscn reader/writer, builder, scatter, importer, validate/fmt/diff/bake
 unr-gpu       CUDA, TensorRT, NVRTC kernels, DLSS    (the ONLY crate with `unsafe`)
        |
 unr-world     entities, components, hierarchy, change ticks, spatial services
 unr-assets    baked asset loading (.gzc), bounds, camera-distance conventions
 unr-math      Z-up vectors, camera axes, view selection  (depends on nothing)
```

| Crate | Owns | Must not depend on |
|---|---|---|
| `unr-math` | pure maths on plain arrays | anything in the workspace |
| `unr-assets` | `HostAsset`, `Bounds`, the `.gzc` container, `DIST_MIN` / `DIST_MAX` / `DIST_TRAIN` | GPU, world, render |
| `unr-world` | `World`, `Entity`, `Uid`, built-in components, the `Tree` value type, the component `Registry`, `spatial` (raycast, `move_character`, overlap), `pose`, the legacy `scene.json` importer | GPU, assets, render, any text-format crate |
| `unr-scene` | the `.uscn` format and its tools | GPU, render |
| `unr-script` | `Behavior`, `Ctx`, `ScriptHost`, `Input`, `FirstPersonController`, `BuilderTool`, `IjklMover` | GPU, render, runtime |
| `unr-runtime` | `Engine`: the frame tick, scene binding (load/save), engine requests from scripts | GPU, render |
| `unr-gpu` | CUDA context and streams, `kernels.cu`, TensorRT (`trt.rs` + `csrc/trt_shim.cpp`), DLSS, the generated scene layout | world, render, app |
| `unr-render` | frame planning (`SceneState::build_frame`), sprite cache and slots, pass-budget governor, LOD, render graph, AOVs, SR planner | |

Ground rules that follow from this (full reasoning in [doc 00](docs/architecture/00_OVERVIEW.md) section 3):

1. `unsafe` and CUDA/TensorRT handles live only in `unr-gpu`. Scripts never see GPU objects.
2. The world is turned into a plain-data frame description (`SceneFrame`), then the GPU side executes it. That seam is the extract boundary.
3. Scripts record their writes; the engine applies them at a **sync point** (after `on_update`, and again after `on_late_update`), so a half-applied
   world never reaches the renderer.
4. Conventions: **Z up, metres, right-handed**; CPU maths in `f64`, GPU structs in `f32`. An asset's local frame is in `R` units and
   `Transform.scale` is metres per `R`.
5. The CPU and GPU agree on the scene buffer layout through one source of truth: `crates/unr-gpu/src/scene_layout.rs` generates the header
   that `kernels.cu` includes, and a test fails if `kernels.cu` redefines any of it.

## Quick start

```powershell
cargo run --release            # no arguments = the GUI
```

First time on a machine: do the [one-time setup](#one-time-setup-windows). Then, in the GUI: pick a checkpoint, press the big
button (ONNX export and TensorRT build happen for you, and are cached), and the viewer opens in the same window. For scenes, open the
Scene section, load a `.uscn` (button or `F9`), click the view to capture the mouse, and walk with `WASD`.

To try the scripting example: load [`scenes/ijkl_demo.uscn`](scenes/ijkl_demo.uscn). One neural asset (the "rover") moves with
`I` / `J` / `K` / `L` while you walk around it with `WASD`. See [Scripting](#scripting).

## One-time setup (Windows)

1. CUDA Toolkit and TensorRT must be the **same CUDA major version**. NVIDIA ships separate Windows zips for
   "CUDA 12.0 to 12.9" and "CUDA 13.0 to 13.2". Recommended: **CUDA Toolkit 12.9 + the TensorRT 10.x "CUDA 12.0 to 12.9"
   zip** (this is what `Cargo.toml` is set up for; RTX 50-series needs CUDA >= 12.8). If you install CUDA 13.x instead, take the
   13.x zip and change the cudarc feature in `crates/unr-gpu/Cargo.toml` from `cuda-12080` to `cuda-13000`.
   Your PyTorch's bundled CUDA version does not matter; only the system toolkit does.
2. Python env that already runs the project (torch + the project scripts). Optional: `pip install onnxruntime` to
   cross-check the ONNX file during export.
3. PowerShell, from `D:\project\impostor_trt`:

```powershell
$env:TENSORRT_DIR = "C:\TensorRT-10.x.x.x"          # folder containing include\ and lib\
$env:PATH += ";$env:TENSORRT_DIR\lib;$env:TENSORRT_DIR\bin"   # DLLs: in bin\ for TensorRT >= 10.16, in lib\ before
# CUDA_PATH is set by the CUDA installer; its bin\ (nvrtc64_*.dll) is on PATH

python tools\export_onnx.py --ckpt ..\runs\impostor\ckpt_best.pt --out engines\impostor_k3_fp16.onnx
cargo run --release -- build --onnx engines\impostor_k3_fp16.onnx --engine engines\impostor_k3_fp16.engine
cargo run --release -- run   --engine engines\impostor_k3_fp16.engine
```

`export_onnx.py` also writes `engines\impostor_k3_fp16.meta.json` (resolution, FOV, background, train/VAL labels).
It must stay next to the engine and share its file stem. Rebuild the engine whenever the checkpoint, GPU or TensorRT
version changes.

If your TensorRT headers lack `IProgressMonitor`, compile without the build-progress/cancel support: set
`$env:IMPOSTOR_NO_PROGRESS = "1"` before `cargo build`.

Optional DLSS code (Windows + RTX, needs the Streamline DLLs under `third_party\streamline\bin\x64`): `cargo build --release --features dlss`.
See [the DLSS section](#dlss-super-resolution-per-object-tried-did-not-work) before using it.

## The GUI (no commands, no ONNX by hand)

1. **Pick a checkpoint** (left panel, *Model*). Everything under `..\runs` and `..\models` is listed; *Browse* finds others.
   It is inspected (training step, best PSNR, **standard or multires**, resolutions) by `tools\inspect_ckpt.py`.
2. Press the big button. Missing ONNX files are exported (`tools\export_onnx.py`) and compiled to TensorRT engines in the
   background, with a progress bar, log and *Cancel*. Engines are **cached** in `engines\<run>__<checkpoint>\` and rebuilt
   automatically when the checkpoint file, the GPU or the TensorRT version changes. The viewer then opens in the same window.
3. Orbit (drag), dolly (wheel), double-click resets. Same keys as before: `1/2/3` channels, `O/C` original/compare/error,
   `V` snap, `H` hold-out, `P` smooth, `Space` orbit, `[ ]` asset. Settings are saved in `impostor_gui.json`.

**Multires checkpoints** (trained with `--multires`) are detected automatically. The target camera of such a model renders a
tight per-asset crop at a selectable resolution, so the GUI adds a *Target resolutions* list (each ticked resolution is its own
cached engine; `Add resolution` accepts any multiple of 8 up to the source resolution) and a *Multires target camera* panel:
resolution switch (`T`), crop **Tight** (what it was trained on) / **Fit to zoom** / **Full frame** (`X`), and *loosen crop*
(`,` `.`). Ground-truth, compare and error views are cropped identically, so they stay comparable at any resolution.
Resolutions can be built while you are viewing. The command-line `run` accepts several `--engine` files for the same.

**Dynamic-resolution engines** (`..._rdyn.engine`): one engine that renders any size from `--res-min` to `--res-max` (multiples of 8),
chosen at run time. This is what lets scene mode run each object at a resolution that matches its size on screen (per-object LOD).
Details, files changed and the checks to run: [`DYNAMIC_RESOLUTION.md`](DYNAMIC_RESOLUTION.md).

**Python**: the GUI needs a Python with torch only for the ONNX export. Your `venv` / `.venv` folders under the project are Linux
(WSL) venvs: if you train in WSL, tick *Advanced > Run Python inside WSL* and give the python path as seen from WSL
(e.g. `/mnt/d/project/.venv/bin/python`); otherwise point *Python* at a Windows interpreter that has torch with CUDA.
*Test Python* shows what was found (header bar).

## Scene mode (walk and edit)

Walk through a 3D scene and place neural assets in it. **Every asset is drawn by the model** (warp + TensorRT network, once per
visible object per frame), never by triangles; the floor, sky and light blocks are ray-traced analytically in the same CUDA pass.

* **Player**: a first-person capsule (eye 1.7 m) driven by the `FirstPersonController` script: `WASD` + mouse look, `Shift` sprint,
  `Space` jump, gravity, collision with placed assets, `V` toggles fly mode (`Space` up, `C` down).
* **Assets**: pick one in the Scene panel (or `1`-`9` / wheel: slot 1 = light block, then recently used assets), aim at the floor, left click
  to place, right click (or `X`) to remove what is under the crosshair. `Q`/`E` rotate, `R`/`F` scale, `G` snaps to a 0.5 m grid. A translucent
  neural ghost shows where it will land (red = blocked). This is the `BuilderTool` script, which is attached to every scene automatically
  and never written into the saved file.
* **Light block**: a glowing cube you can place at an adjustable height. It lights the floor and the neural objects with Lambert
  shading using the *network's predicted normals* (colour / intensity / range in the panel). Lower "ambient light" for night.
* **Save / load**: `F5` / `F9` (or the buttons) write and read a **`.uscn`** scene. The default file is `scene.uscn` next to `Cargo.toml`.
  An old `scene.json` is converted on load. Saving edits the original text in place, so comments and layout survive.
* Click the view to capture the mouse, `Esc` releases it. The minimap (top right) shows you, objects and lights.

How it works: the object's local frame is the asset's frame. A "sprite camera" sits exactly at the player's eye, looks at the object
and is expressed in the object's local frame as the target camera of the unchanged warp / network (far objects use a virtual camera at
<= 4 R and the sprite is zoomed back to size). The network's rgb / normal / alpha / depth are z-buffer composited (`k_sprite`).

**Limits** (the first two are the generated layout caps, doc 03 section 7):

* at most **256 objects drawn per frame** (`MAX_OBJ`, nearest first, within 120 m) and **8 light blocks** (`MAX_LIGHTS`);
* at most **8 different assets resident** in VRAM at once (`MAX_RESIDENT`); scene image at most 1920 x 1080 pixels (`MAX_SCENE_PX`);
* no shadows; objects are collision cylinders taken from the asset bounds; the perspective of far objects is approximate (billboard);
* transparent objects are ordered far to near by their origin depth, with no per-pixel sorting;
* the network was trained for 1.6-4 R views, so standing right next to an object is slightly out of distribution.

Cost scales with the number of visible objects: use the *render scale* slider and a lower target resolution. The sprite cache re-renders an
object only when its view changes by more than a tolerance (0.5 degrees by default), a pass-budget governor spreads the work over frames,
and the scene is redrawn only when something the renderer reads has changed (standing still never redraws).

## Scenes: the `.uscn` format

Scenes are text files in [KDL](https://kdl.dev) v2: one `scene` node holding an `environment`, optional `prefab` templates, `entity` and
`instance` nodes, and `scatter` generators. Components are child nodes named exactly as registered (`Transform`, `NeuralSprite`, `Light`, `Collider`,
`Camera`, `Script`, ...). A real scene, trimmed from [`scenes/ijkl_demo.uscn`](scenes/ijkl_demo.uscn):

```kdl
scene "ijkl_demo" {
  format 1
  units "metres" up="z"

  environment {
    ambient 0.6
    fog density=0.008
    sky "gradient" zenith="#4a7bd0" horizon="#cfe3ff"
    floor "plane" z=0.0 color="#6b7b52"
  }

  entity "main_camera" uid=0x0001 {
    Transform { position 0.0 0.0 1.7; pitch (deg)-5 }
    Camera "perspective" fov=(deg)75 near=0.05 far=250.0
  }

  entity "player" uid=0x0002 {
    Transform { position 0.0 -7.0 0.0; yaw (deg)90 }
    Collider "capsule" radius=0.3 height=1.8
    Children ref="main_camera"
    Script "FirstPersonController" { eye-height 1.7; walk-speed 3.2 }
  }

  entity "rover" uid=0x0010 {
    Transform { position 0.0 0.0 0.0 }
    NeuralSprite asset="asset7"
    Script "IjklMover" speed=4.0 limit=20.0
  }
}
```

* Vectors are several arguments (`position 4.0 12.5 0.0`); angles carry a type annotation (`yaw (deg)30`); booleans are `#true` / `#false`.
* `entity` has a unique name and a stable `uid`; `instance "<prefab>" name=...` overrides only the fields it lists; `scatter` is a
  deterministic, seeded generator that can be re-run or baked into explicit instances.
* An unknown component or script field is an error with line and column, so a typo never goes unnoticed.
* Loading then saving with no edits gives a **byte-identical** file; edits are written back in place and keep your comments.
* Another example with prefabs, a light, a scatter generator and every comment style: [`crates/unr-scene/tests/forest.uscn`](crates/unr-scene/tests/forest.uscn).

Full grammar, load order, override rules and versioning: [doc 02](docs/architecture/02_SCENE_FORMAT.md). The world model behind it
(components, prefabs, the builder API): [doc 01](docs/architecture/01_SCENE_AND_OBJECTS.md).

### Scene tools

```powershell
cargo run --release -- scene validate scenes\ijkl_demo.uscn [--lenient] [--deny-warnings] [--engine X.engine]
cargo run --release -- scene fmt      scenes\ijkl_demo.uscn [--check | --stdout]
cargo run --release -- scene diff     a.uscn b.uscn [--exit-code]          # semantic diff, matched by uid
cargo run --release -- scene bake     scenes\forest.uscn [-o out.uscn]     # scatter generators -> explicit instances
cargo run --release -- scene import-json scene.json [-o forest.uscn] [--name N] [--force]
```

`validate` parses the file, resolves names / uids / references, checks component fields, builds the parameters of every `Script` node without
running anything, runs the scatter generators, and checks that assets exist (it reads `--cache-dir`, default `..\gpu_cache`). A script name this build does
not know is only a warning, because a game crate may register its own. Pass `--engine` so scatter uses the real asset extents; without
it a default extent is assumed (and the tool says so).

## Scripting

A script is **ordinary Rust**: a type implementing `Behavior`, with a serde parameter struct that lives in the scene file. No interpreter and
no second language. It is compiled in with the engine and registered by name.

```rust
use unr_script::prelude::*;

pub struct IjklMover { p: IjklMoverParams }

impl Behavior for IjklMover {
    type Params = IjklMoverParams;           // #[serde(default, deny_unknown_fields)]
    const NAME: &'static str = "IjklMover";  // the name used in scene files
    fn new(p: IjklMoverParams) -> Self { Self { p } }

    fn on_update(&mut self, ctx: &mut Ctx<'_>) {
        let me = ctx.entity();
        let Some(t) = ctx.get::<Transform>(me).copied() else { return };
        let (fwd, right) = (ctx.input().axis("ijkl_forward"), ctx.input().axis("ijkl_right"));
        if fwd == 0.0 && right == 0.0 { return; }          // no write = no redraw
        let step = self.p.speed * ctx.time().dt();
        let mut pos = t.position;
        pos[0] += right * step;
        pos[1] += fwd * step;
        ctx.edit::<Transform>(me, move |t| t.position = pos);  // recorded, applied at the sync point
    }
}
```

(Simplified; the real file normalises diagonals and clamps to `limit`: [`crates/unr-script/src/ijkl_mover.rs`](crates/unr-script/src/ijkl_mover.rs).)

To add a script: write the type, call `reg.add::<MyScript>()` in a `register` function, and add that to `ScriptRegistry::with_builtins()` in
`crates/unr-script/src/host.rs` (or to your own registry via `Engine::with_registry`). Then attach it in a scene: `Script "MyScript" key=value`.
`scene validate` checks the parameter names and types for you.

**Lifecycle**, in this order each frame: `on_update` (variable `dt`), `on_fixed_update` (only if the script sets `FIXED_HZ`), sync point,
`on_late_update` (camera follow, HUD), sync point. `on_start` runs once after the scene is loaded, `on_event` when an event is delivered,
`on_destroy` when the entity goes. Order across scripts is the `ORDER` constant, then registration order; across entities, scene order.
Both are deterministic.

**What a script can reach (`Ctx`)**

| Area | API | When |
|---|---|---|
| Identity and lookup | `entity()`, `find(name)`, `with_tag(tag)`, `world()` | immediate |
| Read components and resources | `get::<C>(e)`, `resource::<R>()` | immediate (the state at frame start) |
| Write components | `set`, `edit`, `remove`, `edit_resource`, `init_resource`, `apply` | **recorded**, applied at the sync point |
| Entities | `spawn_with`, `despawn` | recorded |
| Spatial services | `spatial()`: `raycast`, `ray_plane_z`, `move_character`, `overlap` | immediate |
| Input and time | `input()`, `time()` (`dt`, `elapsed`, `frame`) | immediate |
| Camera | `active_camera()`, `camera_pose()` | immediate |
| Engine control | `engine()`, then `.render()`, `.window()`, `.assets()`, `.say()`, `.quit()` | recorded |

**Engine control available to scripts today**: all of it is reached through `ctx.engine()`, and every command is validated at the sync point (an
invalid one is dropped and the issuing script gets a `CommandRejected` event):

| Call | Effect |
|---|---|
| `ctx.engine().render().set_active_camera(entity)` | render through this camera entity (rejected if it has no `Camera`) |
| `ctx.engine().render().request_frame()` | draw a frame even if nothing changed |
| `ctx.engine().render().set_aov(name)` | show a debug view: `"lod"`, `"stale"`, `"slot"`, `"overdraw"`; `"beauty"` = the normal picture |
| `ctx.engine().window().grab_cursor(bool)` | capture or release the mouse |
| `ctx.engine().assets().preload(asset)` | make an asset resident in VRAM |
| `ctx.engine().say(text)` | show a short HUD message |
| `ctx.engine().quit()` | shut down |

**Built-in scripts**

| Script | What it does | Parameters |
|---|---|---|
| `FirstPersonController` | walk, look, jump, gravity, fly; drives its entity and the camera child | `eye-height`, `walk-speed`, `sprint-speed`, `gravity`, `jump-speed`, `mouse-sensitivity`, `camera` |
| `BuilderTool` | aim, placement ghost, place / remove, hotbar, rotate / scale / snap | `reach`, `pick-reach`, `snap-step`, `max-light-blocks` |
| `IjklMover` | slides its entity with `I` / `J` / `K` / `L` (example script) | `speed` (m/s), `limit` (m from origin, 0 = none) |

The player and the camera are **not** native engine concepts: `Camera` is a plain component, the player is a script. Delete the player entity
and the engine still renders from whichever camera is active.

**Input.** Scripts read named actions, never keys. The defaults:

| Action | Default keys |
|---|---|
| `move_forward` / `move_right` (axes) | `W` / `S`, `D` / `A` |
| `ijkl_forward` / `ijkl_right` (axes) | `I` / `K`, `L` / `J` |
| `sprint`, `jump` | `Shift`, `Space` |
| `fly_toggle`, `fly_vertical` (axis) | `V`, `Space` / `C` |
| `place`, `remove` | left mouse, right mouse / `X` / `Delete` |
| `rotate_left`, `rotate_right`, `scale_up`, `scale_down`, `snap` | `Q`, `E`, `R`, `F`, `G` |
| `slot_1` ... `slot_9` | `1` ... `9` |

To rebind, create `input.kdl` next to `Cargo.toml`; it only lists what differs from the defaults:

```kdl
input {
  axis "move_forward" positive="W" negative="S"
  button "remove" "MouseRight" "X" "Delete"
}
```

Key names are those of `Key` in `crates/unr-script/src/input.rs`. The scene GUI feeds `W A S D I J K L C V Q E R F G X`, `Space`, `Shift`, `Delete`,
`1`-`9` and the left / right mouse buttons. Nothing is fed while a text field has focus or the mouse is not captured, so scripts never need to know about UI focus.

**Safety and trust.** Scripts are trusted code with full access to the engine; there is no sandbox. The release profile uses `panic = "unwind"` so the
script host can catch a panicking script, switch that one instance off and carry on (do not change it back to `abort`). `Ctx` is not `Send`: scripts run
on the simulation thread only. Do not keep an `Entity` across a scene reload; a stale id resolves to nothing, never to the wrong entity.

Full reference and the design reasons: [doc 04](docs/architecture/04_SCRIPTING.md); API sketches:
[`script_api.rs`](docs/architecture/sketches/script_api.rs), [`player_camera_scripts.rs`](docs/architecture/sketches/player_camera_scripts.rs).

## Render graph

Scene rendering is a graph of **named passes**, described in KDL (`.ugraph`), validated when it is loaded and on every runtime change. The
default graph is [`crates/unr-render/src/default.ugraph`](crates/unr-render/src/default.ugraph); put your own at `graphs\default.ugraph` next to
`Cargo.toml` and it is used instead.

| Pass kind | What it is | Settings (examples) |
|---|---|---|
| `builtin:base` | sky, floor and light cubes into the scene colour and depth | `sky`, `floor`, `light-cubes` |
| `neural:sprite` | warp + TensorRT network for the stale / new sprites, sprite cache and slots | `model`, `cache { tolerance-deg slots }`, LOD ladder, budget |
| `neural:superres` | DLSS Super Resolution per object (**do not enable**, see below) | `max-objects`, `enter-ratio`, `exit-ratio`, `max-ratio` |
| `builtin:composite` | far-to-near z-buffered composite, lights from the sprite normals | `lighting`, `max-lights`, `fog` |
| `builtin:present` | tone / format to the display buffer, asynchronous read-back | |
| `builtin:aov` | show a debug view instead of the beauty image | `view "lod"` |
| `custom:kernel` | your own CUDA source and entry point, compiled with NVRTC | `source` or `code` |

Validation names the pass and the setting for every error: an unknown setting, a wrong type or out-of-range value, an unknown pass kind, a missing `after`
target, a cycle, a missing resource, caps beyond what the kernels were compiled for, a model that cannot do what `neural:sprite` needs. A setting the
renderer does not act on yet is **not silently ignored**: it is an error that says what the renderer does instead (for example `sky #false`: "the sky is always drawn").

Runtime edits (`Graph::edited`) are applied to a copy and the whole result is validated again; an error leaves the running graph untouched.

**Per-object control** is the `RenderPolicy` component: layers, pass filters, tint, alpha, LOD and cache overrides, visibility and draw distance
(fields and defaults: [doc 03](docs/architecture/03_RENDER_GRAPH.md) section 3). The placement ghost and the aim highlight in `BuilderTool` are ordinary
uses of it; the renderer does not know what a "ghost" is.

**Debug views.** Select one with `pass "debug" kind="builtin:aov" { view "lod" }`, from a script with `ctx.engine().render().set_aov("lod")`, or from the app.
Implemented: LOD resolution (`lod`), stale sprites (`stale`), sprite cache slots (`slot`), overdraw (`overdraw`). They are painted on the CPU onto the read-back image, per sprite frame (the screen rectangle the
sprite can cover), not per silhouette.

**Caps** come from one generated layout (`crates/unr-gpu/src/scene_layout.rs`): `MAX_OBJ = 256`, `MAX_LIGHTS = 8`, `MAX_SCENE_PX = 1920 x 1080`. Draw distance is 120 m.

## Where the time goes in the Python viewer, and what replaces it

| Python viewer (per frame) | impostor_trt |
|---|---|
| scipy/numpy view selection + ~15 small host->device tensor copies | `Selector` on the CPU (microseconds) + **one 160-byte parameter upload** |
| PyTorch warp: scatter_reduce splat, max-pool hole close, `grid_sample` x2, dozens of elementwise ops, each a kernel launch | **a handful of hand-written CUDA kernels** (`crates/unr-gpu/src/kernels.cu`, compiled at start-up with NVRTC) |
| U-Net in PyTorch eager, bf16 autocast, GroupNorm/SiLU unfused | **TensorRT engine**, strongly-typed FP16, builder opt-level 5 |
| ~100+ kernel launches, CPU-bound launch overhead | **whole frame captured as ONE CUDA graph** (1 launch) |
| panels / heat-map / `.cpu()` sync / PIL JPEG / HTTP / browser decode | compose + upscale + heat-map on the GPU, **double-buffered pinned read-back**, native window (no JPEG, no HTTP) |
| CPU waits for each frame | CPU presents frame N-1 while the GPU renders frame N |

All device buffers are allocated once (sized for the largest asset), so switching assets never invalidates the graph.

## Model types (detected from the checkpoint, nothing to configure)

| | `train_neural_impostor.py` | `train_neural_texture_geometry.py` |
|---|---|---|
| network | `ImpostorNet` (one U-Net decoder) | `TextureGeometryNet`: encoder -> asset signature -> **texture decoder** (rgb, alpha) + **geometry decoder** (normal, depth), FiLM-conditioned on signature + view direction |
| engine outputs | `rgb`, `nrm`, `alpha_logit` | `rgb`, `nrm`, `alpha_logit`, **`depth`** |
| depth view (`D`) | warp depth (no network output) | depth predicted by the network |
| multires, K=3/6, fp16/fp32, GUI, `bench`, `check` | yes | yes |

A third model, the **asset-signature model** (`train_neural_texture_geometry_signature.py`), runs through a decode-only path in the orbit viewer: no warp,
no source views, one fixed resolution. It is not available in scene mode (scene mode refuses it). See [`SIGNATURE_MODEL.md`](SIGNATURE_MODEL.md).

A fourth model family, **Fu7Functest** (`train_fu7functest.py`), does not produce an image at all: it works on curve points and the viewer
draws the outline. See [the next section](#fu7functest-curves-instead-of-pixels).

The first two consume the same warp tensors, so the CUDA warp, the compose kernel, the CUDA graph and the viewer are shared. The
exporter (`tools\export_onnx.py`, helpers in `tools\archs.py`) recognises the architecture from the weights and, for the
texture/geometry network, applies identical-maths rewrites that make the TensorRT graph smaller and faster:

* the blend-logit 1x1 conv (`h_view`) is split along its input channels: the decoder half is evaluated **once** and broadcast
  over the K source views instead of being expanded K times, concatenated and convolved K times (both decoders);
* the last decoder conv (`u0`) is split the same way (`conv(cat(a, b)) = conv_a(a) + conv_b(b)`), which removes the
  full-resolution Resize+Concat that TensorRT's NVRTC step choked on for the impostor (both decoders);
* the view-direction embedding is expressed without `Slice` on the graph input and in a dtype-safe way for a pure-fp16 network.

Options: `--fuse off` disables the first rewrite, `--u0 orig` the second, `--depth no` drops the depth output.
Impostor engines are exported exactly as before (3 outputs), so engines you already built stay valid.

`impostor_trt run` / the GUI show: `1` RGB, `2` normals, `3` RGB+normals, `4` RGB+normals+depth, `D` depth; compare/error
modes (`O`, `C`) work for depth too (error heat-map: 0.1 R = full scale).

## Fu7Functest: curves instead of pixels

**Status: builds and loads, not yet verified on screen.** The Rust compiles, the kernels compile with NVRTC, the ONNX exports (the wrapper check passes), the
TensorRT engine builds and the session reaches the asset load. The drawn curves, the baseline views and the original-curve views (added later, with the
24-feature layout) have not been checked against training yet. Test plan in [`FU7FUNCTEST.md`](FU7FUNCTEST.md).

Fu7Functest is the curve-only pilot of Co6Funcnet. It never draws colour, normals or depth. Its input is a fixed-size set of **points sampled
along the visible curves** of K = 3 source views (contours, creases, material boundaries, interior curves; variant B adds the asset's static 3D
skeleton). For each point it predicts a keep/drop gate and a small 2D offset. The viewer draws what survives as anti-aliased curve segments on a
dark canvas, so you see the **outline and silhouette of the object** and its edges.

**Per frame** (all on the GPU, one CUDA graph like the other models):

| Stage | Where | What |
|---|---|---|
| clear, splat, close holes, min over K | the shared warp kernels | the warped target depth, used only for the visibility test |
| `k_fu7_features` | `kernels.cu` | one thread per point: project through the target camera, test against the warped depth (3x3 min, tolerance `vis_tol`, 2x for contours and interior curves), build the **24 features**. A port of `build_inputs` |
| TensorRT | `x, xy, valid -> dl, off` | point MLP + 32x32 coarse-grid convolution context + head |
| `k_fu7_draw` | `kernels.cu` | a point is kept when `4 * (keep0 - 0.5) + dl > 0`, moved by `off`, and joined to its neighbour on the same curve when both are kept |

The point sets are not computed at run time. `tools\export_fu7.py` bakes them per asset (same resampling and cache as training) into
`engines\<run>__<checkpoint>\fu7_points\<asset>.fu7pts`, and the runner uploads one file per asset into buffers allocated once, so switching asset
never invalidates the CUDA graph. Only assets whose curves passed the alignment gate (and the calibration check) get a file; the viewer starts on
one that has data and skips the others when you press `[` `]`.

**Use.** In the GUI, pick the checkpoint like any other: it is detected as "Fu7Functest (curves)" and exported, baked and built for you. By hand:

```powershell
python tools\export_fu7.py --ckpt ..\models\fu7_s50k_a60_r1.pt --out engines\fu7_fp16.onnx --calib_dir <the training run's calib_cache>
cargo run --release -- build --onnx engines\fu7_fp16.onnx --engine engines\fu7_fp16.engine
cargo run --release -- run   --engine engines\fu7_fp16.engine
```

The exporter finds the curves under the `data_root` stored in the checkpoint (a WSL path such as `/mnt/d/project/assets3` is translated on Windows),
then the `--data_root` you pass, and prints which folder it used and why any asset was skipped.

**Colours.** White = contour (outline / silhouette), orange = crease, cyan = material boundary, violet = interior curve.

**Keys** (the usual orbit-viewer keys, with a different meaning for this model):

| Key | Shows |
|---|---|
| `1` | the learned curves |
| `N` | learned curves + the candidates the model dropped (grey) |
| `3` | baseline 3: the visibility test only, no learning |
| `D` | baseline (magenta, under) against the learned curves |
| `4` | every candidate point (grey, under) + learned curves |
| `O` / `C` | **original curves** of the snapped dataset view: original only / compare (original in green under the learned curves) / error (red = learned curve with no original within ~0.8 % of the canvas, blue = original curve the model missed, dim green = agreement) |
| `V`, `H`, `[` `]` | snap to a dataset view, hold-out, previous / next asset |

The original-curve views need the camera to sit exactly on a dataset view, so choosing one snaps the camera. With hold-out on (the default) that
view is left out of the model's sources, so the comparison is genuinely held out.

**Limits.**

* Source resolution only, K = 3, no multires, no dynamic-resolution engine, no int8. Scene mode refuses it (curves, not objects).
* The runner builds **24 features** per point, the layout of the current `train_fu7functest.py` (4 curve types). Checkpoints trained before the
  "interior" type was added (23 features) are rejected at export with a message. If the training script changes its inputs again, update
  `k_fu7_features` (`kernels.cu`) and `F_IN` (`tools\export_fu7.py`, `pipeline/fu7.rs`) together.
* The target frame is the tight per-asset crop used in training (`half_ext`), so the object fills the canvas; the warp depth stays full-frame.
* The export rewrites the model's scatter pooling as a one-hot matmul (no ScatterElements node for TensorRT). The exporter checks the rewrite against
  the original `Fu7Net.forward` on random inputs and refuses to export when they differ.

## Command line

```
impostor_trt                      # no command = the GUI
impostor_trt gui
impostor_trt build  --onnx X.onnx --engine X.engine [--opt-level 5] [--workspace-mb 4096] [--dynamic --res-min 32 --res-opt 128 --res-max 256]
impostor_trt run    --engine X.engine [--asset asset7] [--scale 3] [--continuous] [--sync] [--max-fps N] [--no-graph]
impostor_trt bench  --engine X.engine [--frames 2000]      # wall fps + GPU ms + per-stage breakdown
impostor_trt check  --engine X.engine --reference refs\frame0
impostor_trt scene  validate | fmt | diff | bake | import-json ...     # see "Scene tools"
impostor_trt dlss-info                                     # needs --features dlss, Windows
impostor_trt dlss-selftest [--sweep]                       # needs --features dlss, Windows
```

Run `impostor_trt <command> --help` for every option. Defaults assume this folder sits inside the project: `--cache-dir ../gpu_cache`,
`--data-root ../assets2`, `--calib-dir ../runs/impostor/calib_cache`.

`run` only renders when something changes (like the web viewer) so it does not heat the laptop at idle; `--continuous`
renders flat out for FPS measurements. The window title shows fps, GPU ms per frame and the source views in use.

**Orbit viewer controls** (identical to the web viewer): drag orbit | wheel dolly | double-click / `R` reset | `1` `2` `3` RGB / normals / both |
`4` all (rgb+normals+depth) | `D` depth | `N` toggle | `O` cycle source (neural / original / compare / error) | `C` compare |
`V` snap to dataset views | `H` hold-out on/off | arrows rotate 5° | `Space` auto-orbit | `P` smooth / pixelated | `+` `-` size |
`[` `]` previous / next asset | `Esc` quit

## Verify before trusting it

**Numerical parity with PyTorch** (recommended, 2 minutes):

```powershell
python tools\dump_reference.py --out refs\frame0 --az 35 --el 20          # freezes one frame of the PyTorch pipeline
cargo run --release -- check --engine engines\impostor_k3_fp16.engine --reference refs\frame0
```

`check` prints, per feature channel, how far the Rust warp is from the PyTorch warp (mean / max / fraction > 0.05),
then the PSNR of the composited image. A small number of boundary pixels can differ by one texel (different float
rounding in `floor`); the mean differences should be ~1e-4 or less. If features agree but PSNR is low, export with
`--precision fp32` to rule out FP16.

**Automated tests**:

```powershell
cargo test --workspace                                                     # all crates (CPU only)
cargo test -p unr-render --test golden_plan                                # the frame plan matches the recorded golden
cargo test -p unr-render --test redraw                                     # when the scene redraws: never idle, always after an edit
cargo test -p unr-runtime --test player_trajectory                         # a recorded walk gives the same trajectory
cargo test -p unr-render --test gpu_frame_hash -- --ignored --nocapture    # needs the RTX machine; pixel hashes of a short walk
cargo check --features dlss                                                # Windows: the DLSS build still compiles
```

What each golden pins, how to update one for an intended change, and what to record by hand: [`docs/baseline/README.md`](docs/baseline/README.md).

## DLSS Super Resolution per object: tried, did not work

**Status: failed. Do not enable it (`--features dlss` builds still contain the code; the Super Resolution checkbox should stay off).**

The idea: objects that need more pixels than the highest native network resolution are rendered by the network at that
resolution every frame with a sub-pixel jittered sprite camera, upscaled by DLSS Super Resolution (one DLSS viewport per object),
and composited by `k_sprite_sr` (colour + alpha from DLSS, normals + depth from the native sprite).

Result on an RTX 5070 (Windows, Streamline 2.14):

* **Frame rate dropped noticeably.** The network has to re-run for every upscaled object on every frame (the sprite cache can no
  longer be reused because the jitter changes each frame), on top of the CUDA -> D3D12 -> DLSS -> CUDA round trip per object.
* **Objects vibrate / shimmer.** The temporal upscaler is fed a per-object sprite that is not a real rendered frame: the sprite
  camera is virtual, the depth is predicted by the network and the motion vectors are derived from it.
* **No visible quality improvement** over the plain sprite path.

Why it probably fails (hypotheses, not verified): the network's output is not temporally consistent from frame to frame under
sub-pixel camera shifts, which is what DLSS' history accumulation assumes; its depth and alpha edges are soft, so history
rejection and reprojection fight each other; and many tiny viewports give DLSS little history to work with.

What was built (still in the tree, all under `--features dlss`, Windows only): `crates/unr-gpu/src/dlss/` (Streamline loader, D3D12 device,
CUDA interop, `SrSession`, self-test), `crates/unr-gpu/src/pipeline/sr_backend.rs` (the renderer's facade), `k_sr_pack` / `k_sprite_sr` in
`crates/unr-gpu/src/kernels.cu`, the planner `crates/unr-render/src/sr_plan.rs`, and the DLSS panel in the GUI. Other approaches should not build on the per-object
jitter / upscale path described here.

## Status and honesty notes

* This README was refreshed by reading the source and the docs, **not by building**: the crate descriptions, status table, command lists and
  parameter names come from the code, but nothing here was compiled or run while writing it.
* The `IjklMover` script, the `ijkl_*` input actions, the `I` `J` `K` `L` key feed in `src/gui/scene_ui.rs` and `scenes/ijkl_demo.uscn` are new and have **not been compiled or run**.
  Expect to fix a typo in `cargo build`. The asset names in the scene (`asset7`, `asset12`) are guesses from `..\assets2`.
* Verified when the first version of this engine was written: the Rust compiled against cudarc 0.19 / winit 0.30 / softbuffer 0.4; the view selector (hull,
  barycentric selection, camera axes) passes unit tests; the CUDA source type-checks.
* The GPU paths were **not** executed in the environment they were written in (no GPU, no TensorRT): run `check` first and report
  anything it flags. Expect to see engine-build or first-launch messages on your machine, not there.
* **Texture/geometry support is likewise untested on a GPU**, and its Python export was not run either. First run, in this order:
  `python tools\dump_reference.py --ckpt ..\runs\texture_geometry\ckpt_best.pt --out refs\tg0`,
  build the engine from the GUI (or `export_onnx.py` + `build`), then `impostor_trt check --engine <engine> --reference refs\tg0`.
  `check` prints the warp feature agreement, composited-RGB PSNR, mean normal error (deg) and mean depth error (R).
  If the TensorRT build fails inside Myelin/NVRTC, `tools\bisect_trt.py` finds the node; `--fuse off` / `--u0 orig` and
  `--precision fp32` are the first things to toggle.
* **Dynamic-resolution engines** were written without being compiled or run ([`DYNAMIC_RESOLUTION.md`](DYNAMIC_RESOLUTION.md) lists the checks).
  With "One dynamic-resolution engine" off (the default) the old static per-resolution engines are used exactly as before.
* The C++ shim targets the TensorRT 10.x API (`enqueueV3`, `setTensorAddress`, strongly-typed networks).
* **Fu7Functest is only partly verified.** Confirmed on the development machine: `cargo build`, NVRTC kernel compilation, the export-wrapper equivalence check
  (relative error ~3e-4), the ONNX export, the TensorRT build, and loading the engine. **Not yet confirmed**: the drawn curves themselves, the 24-feature port after the
  "interior" type was added, and the original / compare / error views. First tests, in order: `run` on a held-out asset with key `3` (baseline: it should
  already look like a clean outline), then `1`, then `C`. If curves look shifted or scaled against the originals, compare `host.half_ext` (Rust) with
  `AssetPlan.half_ext` (training) first; if the engine build complains, try `--precision fp32` or `tools\bisect_trt.py`.
* Remaining headroom, in order of likely payoff once `bench` shows where the time is: CUDA-OpenGL/D3D interop to skip the
  PCIe read-back (small at 256 px x scale), background pre-decoding of neighbouring assets (asset switch currently
  decodes synchronously, ~0.1 s), fusing `k_close`/`k_close_min` into one shared-memory pass.
* Open design decisions (hot reload via a dylib, the ECS choice, the engine's final name, multi-camera): [doc 06](docs/architecture/06_MIGRATION_AND_STYLE.md) section 4.

## Repository layout

```
impostor_trt/
  Cargo.toml                  workspace root + the impostor_trt package; release profile uses panic = "unwind"
  src/                        the app: main.rs (CLI), gui.rs + gui/ (egui panels), session.rs, viewer.rs,
                              scene_cli.rs (the `scene` command), settings.rs, prep.rs, tools.rs
  crates/
    unr-math/  unr-assets/  unr-world/  unr-scene/  unr-script/  unr-runtime/  unr-gpu/  unr-render/
      unr-gpu/src/kernels.cu, csrc/trt_shim.cpp, src/dlss/, src/pipeline/ (fu7.rs = the curve model)
      unr-render/src/graph.rs, default.ugraph, aov.rs, scene.rs, sr_plan.rs, tests/golden/
      unr-script/src/behavior.rs, ctx.rs, host.rs, input.rs, first_person.rs, builder.rs, ijkl_mover.rs
  scenes/                     example scenes (ijkl_demo.uscn)
  graphs/                     optional: default.ugraph overrides the built-in render graph
  input.kdl                   optional: key rebinding (only what differs from the defaults)
  engines/                    ONNX files, TensorRT engines and .meta.json (cached per checkpoint; safe to delete and rebuild)
  tools/                      Python: export_onnx.py, export_fu7.py, archs.py, inspect_ckpt.py, dump_reference.py, bisect_trt.py, sl_abi/gen.py
  refs/                       frozen PyTorch frames for `check`
  docs/architecture/          design docs 00-06 and API sketches
  docs/baseline/              what refactors must not break, and the golden tests
  third_party/streamline/     DLSS / Streamline DLLs (only with --features dlss)
  DYNAMIC_RESOLUTION.md  SIGNATURE_MODEL.md  FU7FUNCTEST.md
```
