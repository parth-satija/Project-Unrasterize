# Fu7Functest in the Rust + CUDA + TensorRT engine

Fu7Functest (`../train_fu7functest.py`) is the curve-only pilot of Co6Funcnet. It does not produce an image: it decides, for a fixed set of
points sampled along curves, which to keep and where to move them. The viewer draws what survives on a dark canvas, so you see the
**curves forming the outline and silhouette of the object**: contours white, creases orange, material boundaries cyan, interior curves violet.

**Status:** the Rust builds, the kernels compile, the ONNX exports (the wrapper check passes), the TensorRT engine builds and loads. The drawn
output, the 24-feature port (after the "interior" curve type was added) and the original-curve views are **not yet confirmed on screen**.
Test plan at the bottom. Short version for the project README: [`README.md`](README.md#fu7functest-curves-instead-of-pixels).

## Frame, stage by stage

| Stage | Where | What |
|---|---|---|
| clear, splat, close holes, min over K | existing kernels | warped target depth `d0` (full frame, 0 = hole) |
| `k_fu7_features` | `kernels.cu` | one thread per point: project through the target camera, visibility test against `d0` (3x3 min, tolerance `vis_tol`, 2x for contours and interior curves), **24 features**. Port of `build_inputs` |
| TensorRT | `x, xy, valid -> dl, off` | point MLP + 32x32 coarse-grid conv context + head |
| `k_fu7_gt_prep` | `kernels.cu` | the snapped view's own visible curves projected into the target frame (the "original") |
| `k_fu7_draw` | `kernels.cu` | gate `4*(keep0-0.5)+dl > 0` keeps a point, `xy+off` moves it; consecutive kept points of one curve are joined as anti-aliased segments. Priority: contour > crease > material / interior |
| `k_fu7_gt_draw` | `kernels.cu` | the original curves, and the "missed" layer of the error view |

Point sets are baked once per asset by `tools/export_fu7.py` into `<engine folder>/fu7_points/<asset>.fu7pts` (same resampling as training) and
uploaded into fixed buffers, so switching asset never invalidates the CUDA graph. The file format is documented at the top of
`crates/unr-gpu/src/pipeline/fu7.rs`.

## Use

```powershell
python tools\export_fu7.py --ckpt ..\models\fu7_s50k_a60_r1.pt --out engines\fu7_fp16.onnx --calib_dir <the training run's calib_cache>
cargo run --release -- build --onnx engines\fu7_fp16.onnx --engine engines\fu7_fp16.engine
cargo run --release -- run   --engine engines\fu7_fp16.engine
```
Or pick the checkpoint in the GUI: it is detected as "Fu7Functest (curves)" and prepared like any other model.

Data lookup: the exporter takes the curves from the `data_root` stored in the checkpoint (a `/mnt/d/...` WSL path is translated to `D:\...` on
Windows), then from `--data_root`. Its caches (`curve_cache`) go next to the checkpoint, never into the training run's folder. It prints which
folder it used and, per asset, why it was skipped (calibration flagged, curves missing, alignment gate failed).

## Keys (orbit viewer)

`1` learned curves | `N` + dropped candidates (grey) | `3` baseline 3 (visibility test only, no learning) | `D` baseline (magenta) under learned |
`4` every candidate (grey) under learned | `V` snap | `H` hold-out | `[` `]` asset.

Against the original curves of the snapped dataset view (`O` cycles, `C` toggles compare; choosing one snaps the camera, because the originals only
line up on a dataset view, and hold-out keeps that view out of the model's sources):

| Source | Shows |
|---|---|
| model | the learned curves |
| original | the original curves in their type colours |
| compare | original in green under the learned curves |
| error | red = learned curve with no original within ~0.8 % of the canvas; blue = original curve the model missed; dim green = agreement |

## Limits

* Source resolution only, K = 3, no multires, no dynamic engine, no int8. Scene mode refuses it (curves, not objects).
* **24 features per point** (4 curve types). Checkpoints from before the "interior" type (23 features) are rejected at export with a message.
  If the training script changes its inputs again, update `k_fu7_features` and `F_IN` (`tools/export_fu7.py`, `pipeline/fu7.rs`) together.
* Only assets with baked points are shown; the session starts on one and skips the others on `[` `]`.
* The target frame is the per-asset tight crop used in training (`half_ext`); the warp depth stays full-frame.
* The ONNX pools features onto the coarse grid with a one-hot matmul instead of `scatter_add` (identical maths, no ScatterElements for TensorRT).
  The exporter checks the rewrite against `Fu7Net.forward` and refuses to export if they differ by more than 2 %.

## What to test (in this order)

1. `run` on a held-out asset, key `3` (baseline): it should already look like a clean outline. Then `1`: the same or cleaner.
2. `C` (compare) and the error view on a snapped, held-out view: green should hide under the learned curves; large red or blue areas mean a
   real disagreement or an alignment problem.
3. If curves are shifted or scaled against the originals: compare `host.half_ext` (Rust) with `AssetPlan.half_ext` (training), the likeliest mismatch.
4. If the engine build rejects the graph: `python tools\bisect_trt.py`, or export with `--precision fp32`.
5. If the training script changes its inputs again: the export stops with a features-per-point message; update the port as described above.
