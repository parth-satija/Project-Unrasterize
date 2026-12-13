---
title: Scene workload optimisations
description: How scene mode cuts the number and size of network passes, skips identical frames, and keeps frame time under a ceiling.
---

# Scene workload optimisations

A scene frame has a fixed cost (sky, floor, light cubes, compositing, read-back) plus one network pass per object that needs one. The optimisations below cut the **number** and the **size** of those passes, and skip frames that would be identical.

> [!NOTE]
> None of them changes the network, the warp maths or the orbit viewer (which keeps its CUDA graph). Scene frames are issued eagerly because the object list changes every frame (`render_scene` in `pipeline/scene_gpu.rs`).

## Overview

| Optimisation | Effect | Where |
|---|---|---|
| [Render only when needed](#render-only-when-needed) | Identical frames are not submitted | `session.rs`, `scene.rs::fingerprint`, `gui/scene_ui.rs` |
| [Sprite cache](#sprite-cache-re-use) | Network output is re-used while it still looks right | `scene.rs::SpriteCache`, `SpriteEntry::reusable` |
| [Re-render priority and budget](#re-render-priority-and-budget) | Stale sprites are ranked and limited per frame | `scene.rs::build_frame` (pass 2) |
| [Frame-time governor](#frame-time-governor) | An adaptive budget keeps frames under a ceiling | `scene.rs::adapt_pass_budget`, `pass_weight` |
| [Visibility culling](#visibility-culling) | Invisible objects cost nothing | `scene.rs::object_view` |
| [Per-object LOD](#per-object-lod) | Each object runs at the size it needs | `scene.rs::pick_res`, `session.rs::scene_ladder` |
| [Passes grouped by resolution](#passes-grouped-by-resolution) | Fewer tensor re-binds | `pipeline/scene_gpu.rs` |
| [Sprite slots](#sprite-slots) | Few allocations, no stream syncs | `scene_gpu.rs::sprite_ptrs`, `scene.rs::build_frame` |
| [Resident assets without copies](#resident-assets-without-copies) | Switching assets is a pointer change | `scene_gpu.rs::add_resident` |
| [Warm-up](#warm-up) | No first-use stall | `Pipeline::warm_resolutions` |
| [Render scale and light limit](#render-scale-and-light-limit) | The knob for the fixed cost | `gui/scene_ui.rs`, `settings.rs` |

## Render only when needed

`Session::render_scene_on_demand` hashes everything that decides the image:

- window size, K, resolution, and the LOD settings and ladder
- `SceneState::fingerprint()`: player pose, FOV, ambient, fog, every object and light, the placement ghost and its settings, the crosshair target and what it hits, and the resident assets

If the hash equals the last submitted frame's and the `dirty` flag is not raised, **nothing is submitted**. The GPU idles and the last frame is only flushed to the window.

- The player pose and aim point are quantised (1 µm and 1 µrad), so float jitter from collision push-out never causes a redraw.
- egui is asked to repaint only after a submitted frame, while the benchmark checkbox (*continuous*) is on, or to hide the on-screen message. Otherwise it wakes on input events by itself.

## Sprite cache (re-use)

An object's network output (fp16 rgb, normal, alpha, depth) stays in a GPU **sprite slot**.

The sprite camera sits at the player's eye, so turning the head, changing lights, fog or ambient, or moving the crosshair highlight never changes what the network would produce. Those frames only composite.

A cached sprite is re-used while **all** of these hold:

1. Same asset and placement.
2. The same K source views are selected.
3. The virtual sprite camera moved by less than the **sprite reuse** tolerance (default 0.5 deg, relative to its distance).
4. The cached resolution is between 1x and 2x of what is needed now. More than 2x would alias without mip-maps.

A re-used sprite is composited with the *current* camera, framed by its own crop and virtual distance. Walking toward a far object just rescales it, because far objects use a virtual camera clamped to 1.6 to 4 R, so only a change of bearing makes them stale.

> [!IMPORTANT]
> Any change of model, K, resolution list or LOD quality invalidates every sprite (`cache_cfg`). The placement ghost has one fixed cache entry of its own, because it moves every frame.

## Re-render priority and budget

Walking moves many sprite cameras at once, and turning brings new objects into view. Re-rendering them all in one frame is what makes movement stutter.

Stale sprites are ranked:

1. The placement ghost.
2. Objects with no sprite at all (largest on screen first).
3. Stale ones, by how far past the tolerance they are, times their size on screen.

Passes are taken from the top while they fit **both** the count limit (*re-render budget / frame*, default 8, 0 = no limit) and the cost limit (see the governor below). At least one pass always runs, so there is progress.

- The rest keep their slightly older sprite, composited with the current camera.
- A new object that gets no pass is not drawn until it does.
- While anything is deferred, the frame is repeated even if the view stands still.

## Frame-time governor

Each pass has a relative cost:

```text
pass_weight(res) = 1 + (res / 64)^2
```

That is a fixed launch part plus a part that grows with the pixels.

`frame_ms_target` (default 25 ms, 0 = off) is a **ceiling, not a target**. The measured frame time (CPU work plus the wait for the GPU, smoothed; not vsync or UI) steers an adaptive weight budget `pass_budget_w` (start 16, range 2 to 600).

| Situation | Budget change |
|---|---|
| Frame runs over the ceiling | Cut in proportion to the overshoot, at most halved per frame |
| Frames under 70% of the ceiling and sprites waiting | Grows back by about 5% per frame |

> [!NOTE]
> Short frames are never padded, so the frame rate is not pinned at 1000 / ceiling. The fixed per-frame cost cannot be cut this way; that is what the [render scale](#render-scale-and-light-limit) is for.

## Visibility culling

`object_view` skips an object, with **no warp and no network run**, when it is:

- beyond 120 m
- entirely behind the eye
- or has an empty screen rectangle after clipping

The sprite window is clipped against the near plane before it is projected, so an object beside you whose window reaches behind the eye is culled instead of drawn full screen.

An object that is big but mostly off screen still gets the resolution its full frame needs. Compositing (`k_sprite`) is launched only over the object's screen rectangle.

## Per-object LOD

Each object picks the smallest resolution of the ladder that gives about one network pixel per screen pixel of its sprite frame (`pick_res`, scaled by *LOD quality*).

- A dynamic engine's ladder is `32, 48, 64, 96, 128, 192, 256, 384, 512`, limited to its range.
- For static engines it is the resolutions that have an engine.
- The warp's hole-closing iterations follow the crop and resolution of each object (2 to 12).

## Passes grouped by resolution

The passes of a frame are sorted by resolution before they run. On a dynamic engine every change of resolution re-binds all tensor shapes and costs more than a small pass. Compositing still goes far to near.

## Sprite slots

| Property | Value |
|---|---|
| Slots | 256, one per drawable object, allocated lazily |
| Size per pixel | 16 bytes (rgb 3 + normal 3 + alpha 1 + depth 1, fp16) |
| Initial size | 128 x 128 pixels |
| Growth | The first time an object needs more, a slot jumps straight to the full source resolution |

A slot is therefore re-allocated at most once instead of at every LOD step, because an allocation synchronises the stream.

- A re-used sprite keeps its slot.
- A stale one overwrites its own.
- A new one takes a free slot, or the least recently used slot whose owner is not drawn this frame.

## Resident assets without copies

Up to 8 assets live in VRAM at once. Rendering an object only re-points the pipeline's cached device pointers at that asset's buffers. They are restored after the frame so the orbit viewer's graph stays valid: no copies and no engine re-binding.

## Warm-up

On entering scene mode every resolution of the LOD ladder gets one eager pass, so the first frame that picks a size does not stall on TensorRT's lazy initialisation.

## Render scale and light limit

The scene is rendered at *render scale* (default 0.6) of the window, at most 1920 x 1080, and upscaled by the GUI. This is the main knob for the fixed cost. Only the 8 nearest light blocks (of up to 64) shade a frame, plus the placement ghost.

## One scene frame

```text
CPU  build_frame   cull + plan every object  ->  LOD resolution  ->  K source views
                   ->  look up the sprite cache (re-usable? how stale?)  ->  pick the stale sprites that get a pass now
                   ->  draw list far to near, one sprite slot per object
GPU  upload the scene block + per-object parameters (pinned, double-buffered)
     k_scene_base                                              sky, floor, light cubes, z
     for each object that needs a pass, sorted by resolution:  warp kernels + TensorRT, then k_copy_u16 x4 into its sprite slot
     for each object, far to near:                              k_sprite  (fresh or cached sprite, current camera)
     k_scene_present  ->  pinned read-back; the window shows frame N-1
CPU  commit_sprites (what the GPU now holds)  ->  adapt_pass_budget (frame time)  ->  dirty = (deferred sprites remain)
```

## Scene knobs

In the Scene panel. Only *render scale*, the scene file and `vsync` are saved in `impostor_gui.json`; the others are per session.

| Control | Default | Range | Effect |
|---|---|---|---|
| Render scale | 0.6 | 0.25 to 1.0 | Internal resolution as a fraction of the window |
| Sprite reuse (deg) | 0.5 | 0 to 3 | How far a sprite camera may move before the object is re-rendered; 0 = only when exactly unchanged |
| Max frame time (ms) | 25 | 0 to 100 | Frame-time ceiling for the governor; 0 = off |
| Re-render budget / frame | 8 | 0 to 64 | Most network passes per frame; 0 = no limit. Applies together with the frame-time ceiling (the stricter one wins) |
| Per-object resolution (LOD) | on | multires models only | On = each object picks its size; off = one resolution for all |
| LOD quality | 1.0 | 0.5 to 2.0 | Network pixels per screen pixel; lower = faster and softer |
| Populate | 5 / 10 / 50 / 100 objects in 4-10 / 10-25 / 25-60 / 60-115 m, 6 assets | | Scatters a reproducible (seeded) population to stress these paths |

## Reading the HUD

The overlay shows:

```text
N objects drawn [counts x resolution], R network passes (D deferred), work ms / max ms
```

> [!TIP]
> - `R` close to `N` while you stand still means sprites are being re-rendered needlessly. Raise *sprite reuse*.
> - A `D` that stays above 0 means the budget or the frame-time ceiling is what limits you.

> [!WARNING]
> **No scene-mode benchmark has been measured yet** ([runtime results](../results/05-runtime.md) are work in progress). The optimisations above are described from the code, not from timings.

## Next

- [Source layout](05-source-layout.md)
