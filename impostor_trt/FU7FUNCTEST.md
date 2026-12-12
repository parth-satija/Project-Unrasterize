# Fu7Functest in the Rust + CUDA + TensorRT engine

Fu7Functest (`../train_fu7functest.py`) is the curve-only pilot of Co6Funcnet. It does not produce an image: it decides, for a fixed set of
points sampled along curves, which to keep and where to move them. The viewer draws what survives on a dark canvas, so you see the
**curves forming the outline and silhouette of the object**: contours white, creases orange, material boundaries cyan.

**Status: written, never compiled or run (no GPU here).** Test plan at the bottom.

## Frame, stage by stage

| Stage | Where | What |
|---|---|---|
| clear, splat, close holes, min over K | existing kernels | warped target depth `d0` (full frame, 0 = hole) |
| `k_fu7_features` | `kernels.cu` | one thread per point: project through the target camera, visibility test against `d0` (3x3 min, tolerance `vis_tol`, 2x for contours), 23 features. Port of `build_inputs` |
| TensorRT | `x, xy, valid -> dl, off` | point MLP + 32x32 coarse-grid conv context + head |
| `k_fu7_draw` | `kernels.cu` | gate `4*(keep0-0.5)+dl > 0` keeps a point, `xy+off` moves it; consecutive kept points of one curve are joined as anti-aliased segments. Priority: contour > crease > material |

Point sets are baked once per asset by `tools/export_fu7.py` into `<engine folder>/fu7_points/<asset>.fu7pts` (same resampling and cache as
training) and uploaded into fixed buffers, so switching asset never invalidates the CUDA graph.

## Use

```powershell
python tools\export_fu7.py --ckpt ..\runs\fu7functest\ckpt_best.pt --out engines\fu7_fp16.onnx
cargo run --release -- build --onnx engines\fu7_fp16.onnx --engine engines\fu7_fp16.engine
cargo run --release -- run   --engine engines\fu7_fp16.engine
```
Or pick the checkpoint in the GUI: it is detected as "Fu7Functest (curves)" and prepared like any other model.

Keys (orbit viewer): `1` learned curves | `N` + dropped candidates (grey) | `3` baseline 3 (visibility test only, no learning) |
`D` baseline (magenta) under learned | `4` every candidate point (grey) under learned | `V` snap to a dataset view | `H` hold-out | `[ ]` asset.
The learned-vs-baseline views are the go/no-go comparison of the training log.

## Limits

* Fixed resolution = source resolution, K = 3, no multires, no dynamic engine, no int8. Scene mode refuses it (curves, not objects).
* Only assets whose curves passed the alignment gate (and calibration) have baked points; others are skipped when switching asset.
* The target frame is the per-asset tight crop used in training (`half_ext`); the warp depth stays full-frame.

## What to test first (in this order)

1. `cargo build --release` : fix typos (new: `pipeline/fu7.rs`, the Fu7 section of `kernels.cu`, small edits in `pipeline.rs`, `session.rs`, `viewer.rs`, `prep.rs`).
2. `python tools\export_fu7.py ...` : the `[check]` line must show rel. errors ~1e-3 or less; then the TensorRT build (watch for GridSample / MatMul / Equal complaints).
3. `run` on a held-out asset, key `3` (baseline) first: it should already look like a clean outline. Then `1`: same or cleaner.
4. If curves are shifted or scaled against what training reports: compare `host.half_ext` (Rust) with `p.half_ext` (`co1.AssetPlan`), the likeliest mismatch.
5. If the engine build rejects the graph: `python tools\bisect_trt.py`, or export `--precision fp32`.
