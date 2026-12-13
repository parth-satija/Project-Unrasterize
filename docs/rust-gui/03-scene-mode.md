---
title: Scene mode
description: Walk through a 3D world and place neural assets in it, with lights, LOD and known limitations.
---

# Scene mode ("4 Scene")

Walk through a 3D world and place neural assets in it.

**Every object is drawn by the network** (warp plus engine). The floor, sky and light blocks are ray-traced analytically in the same CUDA pass.

The network does not run for every object on every frame:

- A frame is only rendered when something changed.
- An object's network output is cached and re-used while it still looks right.
- The passes that are needed are prioritised, budgeted and sized by how big the object is on screen.

These optimisations are covered in [scene workload optimisations](04-scene-workload-optimisations.md).

## Player

First-person capsule with collision against placed assets (cylinders). Controls are WASD plus mouse look.

| Property | Value |
|---|---|
| Eye height | 1.7 m |
| Radius / height | 0.3 m / 1.8 m |
| Walk / sprint | 3.2 m/s / 6.5 m/s |
| Jump | 6.5 m/s |
| Gravity | 20 m/s² |

## Placing assets

| Input | Action |
|---|---|
| Panel, `1`-`9` or wheel | Pick an asset (slot 1 is the light block) |
| Left click | Place at the aimed floor point |
| Right click or `X` | Remove |
| `Q` / `E` | Rotate |
| `R` / `F` | Scale |
| `G` | Snap to a 0.5 m grid |
| `F5` / `F9` | Save / load `scene.json` |

A translucent ghost shows the landing spot (red = blocked).

| Distance | Value |
|---|---|
| Reach | 12 m |
| Pick reach | 16 m |
| Draw distance | 120 m |

## Light blocks

Up to 64 can be placed, and 8 shade a frame. They are glowing cubes whose Lambert light uses **the network's predicted normals**. Colour, intensity and range are adjustable. Lower *ambient* for night.

## How an object is drawn

A "sprite camera" sits exactly at the player's eye, looks at the object and is expressed in the object's local frame as the target camera of the unchanged warp and network. Far objects use a virtual camera within 4 R and the sprite is zoomed back to size.

The network's rgb, normal, alpha and depth are z-buffer composited (`k_sprite`), alpha-weighted so transparent texels do not bleed.

| Limit | Value |
|---|---|
| Assets resident in VRAM | Up to 8 different assets |
| Objects drawn | The 256 nearest visible (`MAX_OBJ`; nothing beyond 120 m) |
| Off-screen objects | Skip their network run |

## Per-object LOD

*Per-object resolution (LOD)* is on by default for multires and dynamic engines. Each object runs the network at a size matching its screen size (steps 32, 48, 64, 96, 128, 192, 256, 384, 512), with a *LOD quality* slider. See [dynamic resolution and LOD](../rust-engine/06-dynamic-resolution-and-lod.md).

## Limitations

> [!WARNING]
> - **No shadows.**
> - The perspective of far objects is a billboard approximation.
> - Standing right next to an object is outside the 1.6 to 4 R range the models trained on.
> - A cached sprite can lag the camera slightly (by at most the reuse tolerance).
> - Under load, a new object can appear a few frames after it comes into view.

## Super resolution (work in progress, not active)

`sr_plan.rs` plans per-object NVIDIA DLSS Super Resolution. An object would use it only when its sprite needs more pixels than the top of the LOD ladder: render at the ladder cap, upscale up to 3x per axis.

| Setting | Value |
|---|---|
| Enter | Above 1.15x of the cap |
| Leave | Below 1.05x of the cap |
| Budget | The 4 nearest objects |

The planning logic is unit-tested, and a Streamline 2.14 backend exists (`--features dlss`, Windows + RTX, commands `dlss-info` and `dlss-selftest`). **Neither is wired into scene mode yet**, and `SrCfg` defaults to disabled. Scene mode currently magnifies a sprite beyond the cap with the plain bilinear sprite sampler.

> [!NOTE]
> The [refinement stages M4 and M5](../refinement-stages/01-why-and-how.md) are the planned project-native alternative for this same case. They would take the place of the DLSS slot, ordered by the same pass budget (design only).

## Next

- [Scene workload optimisations](04-scene-workload-optimisations.md)
