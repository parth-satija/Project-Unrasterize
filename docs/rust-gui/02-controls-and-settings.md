---
title: Controls and settings
description: Keyboard and mouse controls for the viewer, the error heat-maps, and every key in impostor_gui.json.
---

# Controls and settings

## Controls

These apply to the GUI and to `impostor_trt run`, and match the browser viewer.

| Input | Action |
|---|---|
| drag / wheel / double-click or `R` | Orbit / dolly (1.6 to 4.0 R; the models train at 2.5 R) / reset |
| `1` `2` `3` `4` | RGB / normals / RGB + normals / RGB + normals + depth |
| `N`, `D` | Toggle normals, toggle depth |
| `O`, `C` | Cycle source (neural, original, compare, error) / toggle compare |
| `V`, `H` | Snap to dataset views / hold-out (removes that view from the sources so the network is not given the answer) |
| arrows, `Space` | Rotate 5 deg / auto-orbit |
| `P`, `+` `-` | Smooth or pixelated scaling / tile size |
| `[` `]` | Previous / next asset (assets tagged `VAL` were held out of training) |
| `T`, `X`, `,` `.` | Multires: target resolution / crop mode / tighter, looser crop |
| `Esc` | Quit |

> [!TIP]
> Use **hold-out** (`H`) before judging quality on a training asset. Otherwise the view you are looking at is one of the sources and the network is effectively handed the answer.

### Error views

The error views are heat-maps against the real render.

| Channel | Error scale |
|---|---|
| Colour | 0.25 |
| Normal | 30 deg |
| Depth | 0.1 R |

Elevation is clamped to ±88 deg because the roll convention is undefined at the poles. The window title shows fps, GPU ms per frame and the source views in use.

## Settings (`impostor_gui.json`)

| Group | Keys |
|---|---|
| Python | `python`, `use_wsl`, `wsl_distro`, `python_wsl` (how to start Python) |
| Model | `ckpt`, `weights` (`ema` / `raw`), `precision` (`fp16` / `fp32`), `k` (3 / 6) |
| TensorRT | `opt_level` (0 to 5, default 5), `workspace_mb` (default 4096) |
| Paths | `cache_dir`, `data_root`, `calib_dir`, `engines_dir` |
| Display | `use_graph`, `smooth`, `auto_tile` / `tile` |
| Resolution | `wanted_res`, `dynamic_res` / `dynamic_min` |
| Scene | `scene_scale`, `scene_file`, `vsync` |
| Sharpening | `sharpen`, `sharpen_engine`, `sharpen_res`, `sharpen_band`, `sharpen_margin`, `sharpen_cut`, `sharpen_pull` |

- `scene_scale` is the internal render scale as a fraction of the window (default 0.6, at most 1920 x 1080).
- `vsync` is off by default so the scene is not capped at the monitor refresh. It takes effect on restart.

### Fu9 edge sharpening (Co1)

The View tab has a **Sharpen edges with Fu9** switch for Co1 style impostor models (not signature or curve / outline models). It runs the Fu9 silmask engine after the Co1 network and redraws the alpha edge as one anti-aliased pixel from the Fu9 outline, with colour, normals and depth taken from just inside the contour. Scene mode is unchanged.

- `sharpen` is the switch; when it is on, sharpening is applied again each time a supported model is opened.
- `sharpen_engine` is the Fu9 `.engine` (with its `.meta.json` from `tools/export_fu9.py`). Empty means `IMPOSTOR_SHARPEN`, else the first Fu9 engine found in `engines_dir`. The engine must use the same K, source resolution and camera as the Co1 model; a mismatch is reported as a message and the viewer keeps running unsharpened.
- `sharpen_res` is the sharpened output size (0 = the network resolution, at most 512). `sharpen_band`, `sharpen_margin`, `sharpen_cut` and `sharpen_pull` are the `IMPOSTOR_SHARPEN_BAND`, `_MARGIN`, `_CUT` and `_PULL` values from `sharpen.rs` (defaults 2, 1.5, 0, on) and change live under **Sharpen settings**.
- Setting `IMPOSTOR_SHARPEN` still works: the engine is loaded and switched on at start-up, and the controls show its values.

> [!NOTE]
> Saved values override defaults key by key, so new settings appear with sensible defaults in old files.

## Next

- [Scene mode](03-scene-mode.md)
