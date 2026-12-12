# 03: Render graph, passes and per-object control

## 1. What the renderer does today (scene mode)

From `scene.rs::build_frame` and `pipeline/scene_gpu.rs::render_scene_inner`:

```
CPU plan (build_frame)
  pass 1  visibility + sprite camera + resolution (LOD) per object, cache lookup
  pass 2  network-pass budget (count + weight, ghost first, new before stale)
  pass 3  draw list far -> near, sprite slot assignment (LRU)
GPU
  k_scene_base        sky / floor / light cubes            -> colour + z (scene buffers)
  network passes      only stale/new sprites, grouped by resolution:
                        params upload, clear, splat, close, warp, TensorRT, copy -> sprite slot
                        (+ DLSS Super Resolution for objects above the native cap)
  composite           k_sprite (or k_sprite_sr) per object, far -> near, z-buffer, lights from sprite normals
  k_scene_present     tone / format to the display buffer, async readback
```

This is a fixed pipeline. The graph below makes each stage a **named, configurable pass** without changing what the kernels do.

## 2. Pass model

A **pass** has: a name, a `kind` (implementation), declared **inputs/outputs** (named resources), `after` ordering, settings, and an enable flag. The graph is a DAG validated at load and at every runtime change; execution order is a topological sort with ties broken by declaration order.

### Built-in pass kinds (map 1:1 onto existing code)

| Kind | Existing code | Reads | Writes | Settings |
|---|---|---|---|---|
| `builtin:base` | `k_scene_base` | environment, lights | `scene_color`, `scene_z` | sky, floor, light cubes on/off |
| `neural:sprite` | warp + TensorRT stages, sprite cache/slots | drawables on selected layers | `sprites` (slot pool) | model, LOD ladder, `lod_scale`, cache tolerance, per-frame budget, `frame_ms` ceiling, hole iterations |
| `neural:superres` | `dlss/*`, `sr_plan.rs`, `k_sr_pack`, `k_sprite_sr` | `sprites` | `sprites_sr` | enabled, `max_objects`, enter/exit ratio, `max_ratio` |
| `builtin:composite` | `k_sprite` / `k_sprite_sr` | `sprites`, `sprites_sr`, `scene_z` | `scene_color`, `scene_z` | lighting on/off, `max_lights`, fog |
| `builtin:present` | `k_scene_present` | `scene_color` | `display` | tone map, format |
| `builtin:aov` (new) | trivial kernels | sprites / z | `display` | which AOV to show (section 5) |
| `custom:kernel` (new) | `cudarc` NVRTC is already a dependency | any | any | CUDA source file + entry point |
| `neural:refine_edges`, `neural:refine_detail` (future) | README 6b (M4/M5), **design only today** | `sprites` | `sprites` | model, resolution tier |

`composite` stays a single far-to-near pass because the order is part of its correctness (z-buffer with alpha); the graph does not allow splitting a pass in a way that would change that order.

### Example graph (`graphs/default.ugraph`)

```kdl
render-graph "default" {
  output width=1280 height=720 scale=0.6 max-pixels=2073600     // scale = today's scene_scale

  resource "scene_color" format="rgba16f"
  resource "scene_z"     format="r32f"

  pass "base" kind="builtin:base" {
    sky #true
    floor #true
    light-cubes #true
  }

  pass "sprites" kind="neural:sprite" after="base" {
    model "default"                 // a ModelRef from the model set
    layers "world" "props"
    lod {
      ladder 64 96 128 192 256
      scale 1.0
      hole-iters min=2 max=12
    }
    cache { tolerance-deg 0.5; slots 256 }
    budget {
      max-passes 8                  // 0 = unlimited
      frame-ms 25.0                 // ceiling, as in adapt_pass_budget
      initial-weight 16.0
    }
  }

  pass "superres" kind="neural:superres" after="sprites" enabled=#false {
    max-objects 4
    enter-ratio 1.15
    exit-ratio 1.05
    max-ratio 3.0
  }

  pass "composite" kind="builtin:composite" after="superres" {
    lighting #true
    max-lights 8
    fog #true
  }

  pass "present" kind="builtin:present" after="composite"
}
```

Every number above is a value that exists as a constant or field today (`sprite_tol_deg`, `sprite_budget`, `frame_ms_target`, `pass_budget_w`, `MAX_OBJ`, `MAX_LIGHTS`, `scene_scale`, `SrCfg`).

## 3. Per-object control: `RenderPolicy`

`RenderPolicy` is a component. Defaults make an entity behave exactly like a `Placed` object today.

| Field | Meaning | Today |
|---|---|---|
| `layers: LayerMask` | which camera/pass layer sets see it | n/a (everything visible) |
| `passes: PassFilter` | `All` (default), `Only([..])`, `Except([..])` by pass name | n/a. e.g. `Except(["superres"])` forces plain sprite path |
| `model: Option<ModelRef>` | use another model for this object | one global pipeline model |
| `lod: Lod { bias: f32, min_res, max_res, pin_res: Option }` | shifts `lod_scale` per object, clamps/pins `pick_res` | global ladder only |
| `cache: CachePolicy { tolerance_deg: Option, always_render: bool, priority: f32 }` | per-object sprite reuse and pass-budget priority | global tolerance; ghost is hard-coded priority `1e18` |
| `sr: Auto \| Off \| Force` | per-object DLSS decision | planner only |
| `tint_add: [f32;3]`, `alpha: f32` | composite parameters | the `add` / `alpha` fields written into the `k_sprite` record (aim highlight, ghost) |
| `visible: bool`, `draw_distance: Option<f64>` | culling control | `MAX_DRAW_DIST` constant |

The aim-highlight and placement-ghost look are now ordinary script behaviour: the `BuilderTool` script sets `tint_add` and `alpha` through `ctx.set::<RenderPolicy>()`; the renderer has no idea what a "ghost" is. (`GHOST_KEY`'s special single cache slot becomes a `CachePolicy { priority: MAX, reuse_slot: Some(key) }`.)

## 4. Cameras and layers

- Several `Camera` components may exist; the graph's `output` pass names which one it renders (`camera "main"`), default = highest `priority` among active cameras.
- A camera has a `layers` mask. An object is drawn only if `object.layers & camera.layers != 0` and the pass's own `layers` include it. This is how a minimap or a debug camera could later render a different subset.
- Today the engine can only produce **one** scene image per frame (one `scene_color`/`scene_z`, `MAX_SCENE_PX = 1920*1080`). Multi-camera therefore means "one active camera at a time" in phase 5; **simultaneous** cameras need per-camera buffers and are listed as future work, not promised.

## 5. AOV / debug views (cheap, high value)

Because the network already outputs `rgb`, `normal`, `alpha`, `depth`, the `builtin:aov` pass can show: `Beauty`, `Normal`, `Depth`, `Alpha`, `SpriteSlot` (cache slot ids), `LodResolution` (heat map of per-object network resolution), `Stale` (sprites re-rendered this frame), `Overdraw`. Scripts switch them at runtime (`engine.render().set_aov(Aov::LodResolution)`); this replaces ad-hoc GUI overlays.

**Status (phase 5d).** Implemented: all eight views. `LodResolution`, `Stale`, `SpriteSlot`, `Overdraw` come from the frame plan and are painted on the CPU onto the read-back image of the frame they belong to, per sprite *frame* (the screen rectangle the sprite can cover), not per silhouette (`unr-render/src/aov.rs`). `Normal`, `Alpha` and `Depth` are GPU views: `ScenePass::Aov` switches the composite pass to `k_sprite`'s debug mode (world normal over grey, alpha as grey) or, for depth, turns the finished scene z into a palette (`k_aov_depth`, 0..60 m). A graph selects one with `pass "debug" kind="builtin:aov" { view "lod" }`, a script with `ctx.engine().render().set_aov("lod")`, the app with `Session::set_aov`. A GPU view needs an enabled `builtin:composite` pass. `Beauty` is "no overlay".

## 6. Runtime graph editing

`ctx.engine().render().graph()` returns a `GraphEdit` that records operations (`enable("superres", true)`, `set("sprites.lod.scale", 0.8)`, `insert_after("composite", PassDesc::kernel(...))`, `remove`, `replace_graph(new)`). They are applied **at the frame sync point**, validated as a whole, and **rolled back with an error event if invalid** (e.g. a cycle or a missing resource). Changing a pass's *resource format or size* reallocates buffers after a `stream.synchronize()` (the same rule `sprite_ptrs` and DLSS rebuild already follow).

**Status (phase 5d).** Implemented as `ctx.engine().render().graph()` (`enable`, `set("pass.setting", v)`, `set_list`, `insert_after`, `insert_pass`, `remove`, `replace_graph`). The runtime collects a frame's edits; `Session` applies them as one batch before the next frame: a copy of the graph is edited and validated as a whole (`Graph::edited`), its `custom:kernel` passes are compiled (`Pipeline::set_custom_kernels`, all or nothing), and only then does it replace the running graph. Any failure keeps the old graph and kernels and reports `Event::CommandRejected` (script `"engine"`) plus a HUD line. Not done: reallocating buffers for a changed resource format/size (formats are only declarations today).

Settings changes that invalidate cached sprites (model, LOD ladder, `lod_scale`: what `cache_cfg()` hashes today) clear the sprite cache automatically; the graph tracks that hash.

## 7. Caps and the CPU/GPU contract

Today `SP_*`, `OBJ_STRIDE`, `MAX_LIGHTS`, `MAX_OBJ` are duplicated by hand between `scene_gpu.rs` and `kernels.cu`. Target: the Rust side is the single source of truth and `build.rs` generates `scene_layout.h` that `kernels.cu` includes, so a layout change cannot silently desynchronise. Caps (`max_objects`, `max_lights`, `max_scene_px`) become graph/engine config validated against what the kernels were compiled for.

## 8. Signature model (Model 3) and capabilities

`SIG_SCENE_MSG` shows scene mode refuses the signature model. The design makes that a **capability** rather than an error string: each `ModelSet` entry advertises `ModelCaps { scene_billboard, dynamic_res, k_sources, needs_signature }`; the graph validator rejects `neural:sprite` with a model lacking `scene_billboard` with the same message at load time.

## 9. Open questions

1. Does `neural:sprite` + `neural:superres` + `builtin:composite` stay three passes, or is superres a *mode* of composite? The per-object `RenderPolicy.sr` argues for "mode"; the DLSS viewport lifetime (history per sprite slot) argues for a separate pass. Draft keeps them separate.
2. Transparency order across objects is far-to-near by origin depth (as today); no per-pixel sorting. State this limit in user docs.
3. Pass timing: reuse `ev_start/ev_end` events per pass for the stats API. *[verify against `pipeline.rs` slot/event layout]*
