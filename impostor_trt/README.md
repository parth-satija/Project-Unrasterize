# impostor_trt

Rust + TensorRT replacement for `view_impostor_3d.py`: same neural impostor, same controls, built for frame rate.

## Where the time goes in the Python viewer, and what replaces it

| Python viewer (per frame) | impostor_trt |
|---|---|
| scipy/numpy view selection + ~15 small host->device tensor copies | `Selector` on the CPU (microseconds) + **one 160-byte parameter upload** |
| PyTorch warp: scatter_reduce splat, max-pool hole close, `grid_sample` x2, dozens of elementwise ops, each a kernel launch | **5 hand-written CUDA kernels** (`src/kernels.cu`, compiled at start-up with NVRTC) |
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

Both consume the same warp tensors, so the CUDA warp, the compose kernel, the CUDA graph and the viewer are shared. The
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

## The GUI (no commands, no ONNX by hand)

```powershell
cargo run --release            # no arguments = GUI
```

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

**Python**: the GUI needs a Python with torch only for the ONNX export. Your `venv` / `.venv` folders under the project are Linux
(WSL) venvs: if you train in WSL, tick *Advanced > Run Python inside WSL* and give the python path as seen from WSL
(e.g. `/mnt/d/project/.venv/bin/python`); otherwise point *Python* at a Windows interpreter that has torch with CUDA.
*Test Python* shows what was found (header bar).

To compile without the build-progress/cancel support (if your TensorRT headers lack `IProgressMonitor`): set
`$env:IMPOSTOR_NO_PROGRESS = "1"` before `cargo build`.

## One-time setup (Windows)

1. CUDA Toolkit and TensorRT must be the **same CUDA major version**. NVIDIA ships separate Windows zips for
   "CUDA 12.0 to 12.9" and "CUDA 13.0 to 13.2". Recommended: **CUDA Toolkit 12.9 + the TensorRT 10.x "CUDA 12.0 to 12.9"
   zip** (this is what `Cargo.toml` is set up for; RTX 50-series needs CUDA >= 12.8). If you install CUDA 13.x instead, take the
   13.x zip and change the cudarc feature in `Cargo.toml` from `cuda-12080` to `cuda-13000`.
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

## Verify before trusting it (recommended, 2 minutes)

```powershell
python tools\dump_reference.py --out refs\frame0 --az 35 --el 20          # freezes one frame of the PyTorch pipeline
cargo run --release -- check --engine engines\impostor_k3_fp16.engine --reference refs\frame0
```

`check` prints, per feature channel, how far the Rust warp is from the PyTorch warp (mean / max / fraction > 0.05),
then the PSNR of the composited image. A small number of boundary pixels can differ by one texel (different float
rounding in `floor`); the mean differences should be ~1e-4 or less. If features agree but PSNR is low, export with
`--precision fp32` to rule out FP16.

## Commands

```
impostor_trt build  --onnx X.onnx --engine X.engine [--opt-level 5] [--workspace-mb 4096]
impostor_trt run    --engine X.engine [--asset asset7] [--scale 3] [--continuous] [--sync] [--max-fps N] [--no-graph]
impostor_trt bench  --engine X.engine [--frames 2000]      # wall fps + GPU ms + per-stage breakdown
impostor_trt check  --engine X.engine --reference refs\frame0
```

Defaults assume this folder sits inside the project: `--cache-dir ../gpu_cache`, `--data-root ../assets2`,
`--calib-dir ../runs/impostor/calib_cache`.

`run` only renders when something changes (like the web viewer) so it does not heat the laptop at idle; `--continuous`
renders flat out for FPS measurements. The window title shows fps, GPU ms per frame and the source views in use.

## Scene / walk mode (GUI, section "4  Scene")

Walk through a 3D scene and place neural assets in it. **Every asset is drawn by the model** (warp + TensorRT network, once per
visible object per frame), never by triangles; the floor, sky and light blocks are ray-traced analytically in the same CUDA pass.

* **Player**: first-person capsule (eye 1.7 m), WASD + mouse look, Shift sprint, Space jump, gravity, collision with placed assets.
* **Assets**: pick one in the Scene panel (or 1-9 / wheel: slot 1 = light block, then recently used assets), aim at the floor, left click
  to place, right click (or X) to remove what is under the crosshair. Q/E rotate, R/F scale, G snaps to a 0.5 m grid. A translucent
  neural ghost shows where it will land (red = blocked). F5 / F9 save / load `scene.json`.
* **Light block**: a glowing cube you can place at an adjustable height. It lights the floor and the neural objects with Lambert
  shading using the *network's predicted normals* (colour / intensity / range in the panel). Lower "ambient light" for night.
* Click the view to capture the mouse, Esc releases it. The minimap (top right) shows you, objects and lights.

How it works: the object's local frame is the asset's frame. A "sprite camera" sits exactly at the player's eye, looks at the object
and is expressed in the object's local frame as the target camera of the unchanged warp / network (far objects use a virtual camera at
<= 4 R and the sprite is zoomed back to size). The network's rgb / normal / alpha / depth are z-buffer composited (`k_sprite`).
Several assets stay resident in VRAM (up to 8 different ones); only the 64 nearest visible objects are drawn, and objects off screen
skip their network run. Cost scales with the number of visible objects: use the *render scale* slider and a lower target resolution.
Limitations: no shadows, objects are collision cylinders, perspective of far objects is approximate (billboard), and the network was
trained for 1.6-4 R views, so standing right next to an object is slightly out of distribution.

## Controls (identical to the web viewer)

drag orbit | wheel dolly | double-click / `R` reset | `1` `2` `3` RGB / normals / both | `4` all (rgb+normals+depth) | `D` depth |
`N` toggle | `O` cycle source
(neural / original / compare / error) | `C` compare | `V` snap to dataset views | `H` hold-out on/off | arrows rotate 5° |
`Space` auto-orbit | `P` smooth / pixelated | `+` `-` size | `[` `]` previous / next asset | `Esc` quit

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

What was built (still in the tree, all under `--features dlss`, Windows only): `src/dlss/` (Streamline loader, D3D12 device,
CUDA interop, `SrSession`, self-test), `src/pipeline/sr_backend.rs` (the renderer's facade), `k_sr_pack` / `k_sprite_sr` in
`kernels.cu`, the planner `src/sr_plan.rs`, and the DLSS panel in the GUI. Other approaches should not build on the per-object
jitter / upscale path described here.

## Status / honesty notes

* Verified here: the Rust compiles against cudarc 0.19 / winit 0.30 / softbuffer 0.4; the view selector (hull,
  barycentric selection, camera axes) passes unit tests; the CUDA source type-checks.
* **Not** executed on a GPU in the environment this was written in (no GPU, no TensorRT): run `check` first and report
  anything it flags. Expect to see engine-build or first-launch messages on your machine, not mine.
* **Texture/geometry support (added later) is likewise untested on a GPU**, and its Python export was not run either.
  First run, in this order: `python tools\dump_reference.py --ckpt ..\runs\texture_geometry\ckpt_best.pt --out refs\tg0`,
  build the engine from the GUI (or `export_onnx.py` + `build`), then `impostor_trt check --engine <engine> --reference refs\tg0`.
  `check` prints the warp feature agreement, composited-RGB PSNR, mean normal error (deg) and mean depth error (R).
  If the TensorRT build fails inside Myelin/NVRTC, `tools\bisect_trt.py` finds the node; `--fuse off` / `--u0 orig` and
  `--precision fp32` are the first things to toggle.
* The C++ shim targets the TensorRT 10.x API (`enqueueV3`, `setTensorAddress`, strongly-typed networks).
* Remaining headroom, in order of likely payoff once `bench` shows where the time is: CUDA-OpenGL/D3D interop to skip the
  PCIe read-back (small at 256 px x scale), background pre-decoding of neighbouring assets (asset switch currently
  decodes synchronously, ~0.1 s), fusing `k_close`/`k_close_min` into one shared-memory pass.
