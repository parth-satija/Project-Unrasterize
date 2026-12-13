---
title: Dataset and cameras
description: The on-disk dataset layout and the camera model, units and conventions.
---

# Dataset and cameras

These conventions are shared by all three models, the data tools and the Rust runtime.

> [!IMPORTANT]
> Most "mysterious" bugs in this project have been convention mismatches, so the three pages of this category are worth reading once.

## The dataset on disk

One folder per asset (`assets2/asset1`, `asset2`, ...). Per view `XX` (two digits, zero padded):

| File | Content |
|---|---|
| `view_XX_rgb.png` | beauty render, bright shadow-free lighting on a white background |
| `view_XX_normal.png` | normals encoded `(n + 1) / 2`. World space, **or camera space**: the validator detects which ([calibration](02-views-and-calibration.md#calibration-and-validation)) |
| `view_XX_depth.npy` | float32 `[H, W]` **z-depth** in world units. Background is exactly `1e10`. Origin top-left |
| `view_XX_mask.png` | 8-bit foreground mask (0 / 255) |
| `view_XX_pose.json` | `{"vec": [16 floats], "seven_points_px": [...]}` |

### The pose vector

`pose["vec"]` is written by `blender_render_asset.py`:

| Slice | Content |
|---|---|
| `[0:4]` | sin/cos of azimuth and elevation |
| **`[4:7]`** | **camera forward direction (world)** |
| **`[7:10]`** | **camera position divided by the scene radius** |
| `[10:16]` | zero padding |

Only `[4:10]` is used by training. The renderer also writes `seven_points_px` (an older keypoint feature from the legacy script) which the current code ignores.

### Framing and view distribution

The Blender script normalises every asset to a fixed unit bounding radius and centres it at the origin before placing the camera, so tiny props and building-scale assets share the same framing.

The view directions follow a **Fibonacci sphere** distribution. The script docstring describes 60 views per mesh, but the count is the `--n_views` flag; the current assets have on the order of 120 views, for example `asset17` has 118 kept views after pole views are dropped.

## Camera model and units

| Convention | Value |
|---|---|
| Camera frame | Blender: looks down **-Z**, **+Y up**, **+X right**. Roll comes from world +Z as up |
| World up | +Z. Cameras exactly on a pole have an undefined roll and are dropped (`keep = False`) |
| Camera distance | always **2.5 R** from the origin for every training render |
| Field of view | `2 * asin(1.15 / 2.5)` = **54.8 deg** (0.95599 rad), square frame. Override with `--fov_deg` |
| `R` | per-asset scale, **not stored by the renderer**. Recovered by cross-view reprojection ([calibration](02-views-and-calibration.md#calibration-and-validation)). All depths are divided by `R`, so everything downstream is in "R units" |
| Depth | z-depth (not ray length), stored as fp16 `depth / R`; **mask = (depth > 0)** |
| Rotation matrix | columns = camera x, y, z axes in world, so `world = rot * cam + pos` |
| Default resolution | 256 px (`--resolution`, must be divisible by 8). The renders are produced at the resolution you choose in the curator/renderer; the loader resizes if they differ |

The Python camera maths is `camera_axes`, `focal_px`, `Geom`/`Cam` in `train_neural_impostor.py`. The Rust runtime re-implements it in `geom.rs` and `kernels.cu`; a parity test (`impostor_trt check`, [section 11.1](../../README.md#111-verify-the-rust-port-before-trusting-it-2-minutes)) keeps them honest.

## Next

[Views and calibration](02-views-and-calibration.md) explains how training samples are chosen and how `R` is recovered.
