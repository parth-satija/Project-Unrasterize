# Fu8Curves in the Rust + CUDA + TensorRT engine

Fu8Curves (`../train_fu8curves.py`) is the curve-structured successor of Fu7Functest. It runs through the **same** code path
(`crates/unr-gpu/src/pipeline/fu7.rs`, `Meta::is_fu7()` is true for both; `Meta::is_fu8()` tells them apart).

**Status: written, not yet compiled or run.** Build locally and follow the test plan below.

## What differs from Fu7Functest

| | Fu7Functest (`arch "fu7"`) | Fu8Curves (`arch "fu8"`) |
|---|---|---|
| input | `x, xy, valid` (24 features per point) | identical |
| point head `dl, off` | every curve type | **static types only** (crease, material boundary) |
| contours (type 0) | gated points | **`ps` / `ys`**: closed B-spline loops |
| interior curves (type 3) | gated points | **`pi` / `yi`**: open B-spline curves |

Engine outputs (all fp16): `dl [1,N]`, `off [1,N,2]`, `ps [1,n_sil]`, `ys [1,n_sil,T,3]`, `pi [1,n_int]`, `yi [1,n_int,T,3]`.
A slot is drawn when its presence logit is > 0. `ys` / `yi` are samples of the spline (the basis is a constant of the network), x / y in the
same frame units as the point positions, so they are drawn as-is by `k_fu8_curve_draw` (`kernels.cu`).

Fu7's point kernels get a `cm` flag: with `cm = 1` contour and interior points are neither kept nor dropped by the point head (training does
the same: `static = typ in {1, 2}`), so dropped-candidate layers show only what the point head really decides.

## Use

```powershell
python tools\export_fu8.py --ckpt ..\runs\fu8curves\ckpt_best.pt --out engines\fu8_fp16.onnx --calib_dir <the training run's calib_cache>
cargo run --release -- build --onnx engines\fu8_fp16.onnx --engine engines\fu8_fp16.engine
cargo run --release -- run   --engine engines\fu8_fp16.engine
```
Or pick the checkpoint in the GUI (detected as "Fu8Curves (curves)"). Keys, colours and the original / compare / error views are those of
[`FU7FUNCTEST.md`](FU7FUNCTEST.md); the error view colours curve segments red when no original curve is near, and the blue "missed" layer
counts a predicted curve as covering the original.

## Files changed / added

* `tools/export_fu8.py` (new), `tools/archs.py` (`fu8` detected BEFORE `fu7`: Fu8CurveNet extends Fu7Net, so its keys include Fu7's),
  `tools/export_onnx.py` (dispatch), `tools/export_fu7.py` (`WrapFu7.encode` split out of `forward`, no behaviour change)
* `crates/unr-gpu/src/kernels.cu`: `k_fu8_curve_draw`, `fu8_near`, `cm` argument of `fu7_pt` / `k_fu7_draw` / `k_fu7_gt_draw`
* `crates/unr-gpu/src/pipeline/fu7.rs`: slot buffers, tensor checks, curve draw launches; `pipeline.rs`: `Meta` (`arch "fu8"`, `is_fu8`)
* `src/prep.rs`: `CkptInfo` recognises `fu8`

## What to test (in this order)

1. `python tools\export_fu8.py ...`: the `[check]` line must show all six rel. errors below 2e-2 (it refuses to export otherwise).
2. `cargo build --release`. NVRTC compiles `kernels.cu` at start-up, so a kernel typo shows when the viewer opens.
3. Engine build: if TensorRT rejects the graph, try `--precision fp32`, or `python tools\bisect_trt.py`.
4. `run` on a held-out asset, key `1`: white closed loops for the silhouette, violet open curves inside, orange / cyan points for creases and
   material boundaries. Then `C` / `O` (compare, error) on a snapped view.
5. If silhouettes are shifted or scaled: same suspects as Fu7 (`host.half_ext` vs `AssetPlan.half_ext`). If curves look right but
   mirrored vertically, check the y sign in `k_fu8_curve_draw` (it uses the same mapping as `fu7_emit`).

## Limits

Same as Fu7Functest: source resolution only, K = 3, no dynamic engine, no int8, no scene mode. The slot depth output (`ys[..., 2]`) is
exported but not used by the viewer.
