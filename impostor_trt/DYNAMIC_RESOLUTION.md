# Dynamic resolution + per-object LOD for scene mode

One TensorRT engine that renders any target resolution (multiples of 8) chosen at run time, and a scene mode where every
object runs the network at a size that matches its size on screen. No retraining, no model change: the network is fully
convolutional (the decoder resizes to the skip tensor, pooling is global), only the *export* and the *engine build* fixed
the shape.

**Status: written without being compiled or run** (no shell on the machine it was written from). Expect to fix a typo or two
in `cargo build`, and run the checks below before trusting it. Everything is additive: with "One dynamic-resolution engine"
off (the default) the old static per-resolution engines are used exactly as before.

## What changed

| file | change |
|---|---|
| `tools/export_onnx.py` | `--dynamic [--res_min N]`: one graph with symbolic H, W (traced at the largest size). Always re-checks the graph with onnxruntime at smaller sizes (also with `--no_verify`), so a size baked in by tracing fails loudly at export, not later in TensorRT. Meta gets `dynamic`, `res_min`, `res_max`. |
| `csrc/trt_shim.cpp` | `trt_build3` (adds an optimisation profile min/opt/max to every dynamic input), `trt_set_res` (binds the shapes at run time, cached), `trt_is_dynamic`, `trt_res_range`. `trt_build2` is kept as a wrapper. |
| `src/trt.rs` | `build_dynamic_with_progress`, `Engine::{dynamic, res_range, bind_res}`. |
| `src/pipeline.rs` | `Meta::{dynamic,res_min,res_max,expand}`; one `Rc<Engine>` shared by every resolution slot of a dynamic engine; shapes bound before each enqueue; orbit CUDA graph re-captured after scene mode touched the shapes. |
| `src/pipeline/scene_gpu.rs` | `ObjDraw::res`; per-object `self.res` switch inside `render_scene_inner` (restored after the frame); `warm_resolutions`. |
| `src/scene.rs` | `pick_res` (LOD), unclipped `span_px` per object, `hole_iters` computed from the object's own resolution. |
| `src/session.rs` | `lod`, `lod_scale`, `scene_ladder`, warm-up on `enter_scene`, resolution histogram in the HUD (`3x32 5x64 ...`). |
| `src/prep.rs`, `settings.rs`, `gui.rs`, `gui/scene_ui.rs`, `main.rs` | "One dynamic-resolution engine" option, build job, resolution slider, LOD checkbox + quality slider, `build --dynamic`, `--engine X.engine` expands a dynamic engine. |

## Why this helps scenes most

Scene mode already ran eagerly (no CUDA graph) and the warp / sprite kernels already take the resolution as an argument, but
every object used the single global `pipe.res`. Now each object's network pass costs ~ (its screen size)^2 instead of
256^2, so a scene full of distant objects gets much cheaper. Objects are drawn far -> near, so resolutions mostly rise along
the frame, which keeps the number of shape switches per frame small. The LOD steps are 32/48/64/96/128/192/256 inside the
engine's range.

LOD also works with several *static* engines (it just picks among the ones that are built); the dynamic engine only removes
the need to build and hold them all.

## How to use

GUI: Model -> tick "One dynamic-resolution engine (recommended for scenes)" (multires checkpoints only), set the smallest
size (default 32), press the big button. Scene -> "Per-object resolution (LOD)" is on by default; "LOD quality" 1.0 = one
network pixel per screen pixel, lower = faster/softer.

CLI:
```
python tools\export_onnx.py --ckpt ..\runs\...\ckpt_best.pt --res 256 --dynamic --res_min 32 --out engines\m\dyn.onnx
cargo run --release -- build --onnx engines\m\dyn.onnx --engine engines\m\dyn.engine --dynamic --res-min 32 --res-opt 128 --res-max 256
cargo run --release -- run --engine engines\m\dyn.engine
```

## Check it in this order

1. `export_onnx.py --dynamic` prints `[dynamic] onnxruntime vs torch at 32px / 128px: max|d| ...` with small numbers.
   If it exits with "a size is baked into the graph", tracing froze a shape: try `--u0 orig` / `--fuse off`, or tell me which op.
2. **Before the GUI**, the TensorRT side. Your tree already shows Myelin/NVRTC failures on Blackwell (`engines/bisect`,
   `tools/bisect_trt.py`); dynamic shapes take different Myelin paths, so they may or may not come back:
   ```
   trtexec --onnx=engines\m\dyn.onnx --stronglyTyped --skipInference ^
     --minShapes=feats:1x3x13x32x32,glob:1x5x32x32,vv:1x3,wrgb:1x3x3x32x32,wnrm:1x3x3x32x32 ^
     --optShapes=feats:1x3x13x128x128,glob:1x5x128x128,vv:1x3,wrgb:1x3x3x128x128,wnrm:1x3x3x128x128 ^
     --maxShapes=feats:1x3x13x256x256,glob:1x5x256x256,vv:1x3,wrgb:1x3x3x256x256,wnrm:1x3x3x256x256
   ```
   (K=3 shown; the same string can go to `bisect_trt.py --extra` to localise a failure.)
3. `run` / orbit viewer: slider 32..256 changes size with no rebuild; `bench` should be close to the static engine.
4. Scene: HUD shows e.g. `12 objects drawn [4x32 5x64 3x128]px`. First `Enter scene` pauses briefly while every LOD size is
   initialised (`warm_resolutions`).

## Known limits / things to watch

* Speed: a dynamic engine is usually a little slower than a static one tuned for a single size (kernels are tuned for
  `--res-opt`, 128 by default). If the gap matters, the next step is several optimisation profiles in one engine
  (e.g. 32-96 / 96-192 / 192-256), selected per size; not done here.
* Each shape change per object is a host-side `setInputShape` on one execution context. If the HUD shows many different
  sizes per frame and CPU time grows, reduce the number of LOD steps (`LOD_STEPS` in `session.rs`) or keep one
  execution context per step (shared activation memory).
* Quality at sizes the model was not trained at: a multires checkpoint saw `res_set` only; 48/96/192 are in between. Check
  `[dynamic] ... max|d|` and look at them in the orbit viewer.
* Non-multires checkpoints: dynamic export works but the scene LOD is disabled for them (they only ever saw one size).
* The orbit CUDA graph is captured per resolution as before; after scene mode it is re-captured once on the next orbit frame.

## Roll back

Untick "One dynamic-resolution engine". Static engines and their cache (`..._r<res>.engine`) are untouched; the dynamic one
lives next to them as `..._rdyn.engine`.
