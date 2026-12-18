---
title: "Fu9 Silmask: the silhouette from the warped mask"
description: Fu9, a small 2D network that corrects the outline of the warped mask, drawn by marching squares. Design, training, export, runtime and the first benchmark.
---

# Fu9 Silmask: the silhouette from the warped mask

Status: **implemented, trained, exported and benchmarked.** Three checkpoints exist (`fu9_s50k_a60_r1`, `r2`, `r3`); only `r3` has a benchmark in `impostor_trt/bench_results`, and everything under [Results](#results) is from that one. The script is `train_silmask.py`, the exporter is `impostor_trt/tools/export_fu9.py` and the runtime stage is `pipeline/fu9.rs`.

Fu9 draws **only the silhouette**. It replaces the silhouette slots of [Fu8Curves](04-pilot-fu8curves.md) (set `--n_sil 0` there); creases, material lines and interior contours stay with the point head and the interior slots of that model. This page does not cover how the two are combined in one viewer frame, because that was not checked while writing it.

## Why Fu9 exists

The first Fu8Curves checkpoint trained with the matched curve loss drew a jagged silhouette (a saw-tooth whose period matched the control-point spacing) and stopped short of thin tips on a leaf-shaped asset. The cause is structural: a silhouette slot writes 48 control points from one 64-number vector, and no control point can look at the image near its own position. A better loss does not change that.

A silhouette also differs from a crease. A crease is a fixed 3D curve, so points projected from any source view land on it. A silhouette is where the surface turns away from the camera, so it sits at a different place on the object in each view, and the source silhouettes projected into the target can be far from the true outline.

So Fu9 gives the network no 3D coordinates for the outline. It works in the target view's own image space, on data the runtime already builds: the K = 3 source depth maps are splatted into the target camera and the holes are closed (`Geom.splat` + `close_holes`, as in [Model 1](../models/02-impostor.md)). The mask of that warped depth is a picture of the object in the target view, thin spikes included, and its boundary is the silhouette.

## Step 1: the contour of the warped mask (no learning)

This is the baseline Fu9 starts from, and the number it must beat.

1. Erode the warped mask by 2 px (`--erode`).
2. Blur it with a Gaussian of sigma 1 (`--blur`), giving a smooth field in [0, 1].
3. Take the **marching squares** contour at level 0.6 (`--level`).

Marching squares is one thread per cell. Neighbouring cells compute their shared end point from the same two field values, so the contour is connected by construction, sub-pixel, closed, and contains every loop (outer boundaries and holes) with no slot limit and no tracing, sorting or read-back.

Measured with `ref_silhouette_msq.py` on 48 held-out views of `assets3` at 256 px (1 px = 4 px of the 1024 render), scored against `curves2.npz` type 0, distances in px of the 1024 render:

| Setting | P@2 | R@2 | F1@2 | median miss | p90 miss |
|---|---|---|---|---|---|
| raw mask contour (sigma 0, erode 0) | 0.000 | 0.001 | 0.001 | 10.9 px | 14.4 px |
| erode 1 | 0.004 | 0.010 | 0.005 | 6.2 px | 9.5 px |
| erode 2 | 0.258 | 0.564 | 0.354 | 1.75 px | 5.2 px |
| erode 3 | 0.085 | 0.201 | 0.120 | 3.6 px | 7.6 px |
| sigma 1, erode 2, level 0.5 | 0.274 | 0.559 | 0.368 | 1.78 px | 5.7 px |
| **sigma 1, erode 2, level 0.6 (Fu9's starting point)** | 0.337 | 0.671 | **0.449** | 1.38 px | 5.5 px |
| sigma 1, erode 2, level 0.7 | 0.305 | 0.621 | 0.409 | 1.54 px | 5.9 px |
| sigma 1, erode 2, level 0.8 | 0.165 | 0.358 | 0.226 | 2.6 px | 6.7 px |

What this showed:

* **No coordinate error.** The mean vector from the contour to the targets is about (0, 0) in every row.
* **The warped mask is inflated by about 2.4 working pixels** (roughly 10 px at 1024), from the splat footprint and the hole closing. One pixel of erosion moves the contour about 4.4 px at 1024.
* **Specks are not the problem:** `--min_area` 8 and 20 changed nothing.
* **The rest of the error is not uniform:** about two thirds of the contour points were still more than 2 px from the target. That is where the correction network comes in.

## The network

`SilMaskNet` in `train_silmask.py`. It is a small U-Net at a quarter of the working resolution plus one thin full-resolution branch, built to be cheap in TensorRT: a pixel-unshuffle stem, BatchNorm (which folds into the convolution at export), narrow channels and no GroupNorm.

### Input

Seven channels at the working resolution (256 px), built without gradients by `build_x` (in training) and by `k_fu9_input` and `k_fu9_blur` (in the runtime), which must agree:

| Channel | Content |
|---|---|
| 0 | warped mask: the minimum over the K = 3 splatted source depths is finite and positive |
| 1 | warped depth minus 2.5, 0 in holes |
| 2 to 4 | one mask per source view, before the minimum |
| 5 | number of sources that cover the pixel, divided by 3 |
| 6 | the step 1 baseline field (mask eroded by `--erode`, blurred by `--blur`) |

### Layers

```text
x [7,H,H] -> PixelUnshuffle(2) -> [28,H/2,H/2]
in0  Block(28 -> 16)                          x0  (H/2)
d1   Block(16 -> 32, stride 2)                x1  (H/4)
d2   Block(32 -> 48, stride 2)                x2  (H/8)
u1   Block(cat(up(x2), x1)  80 -> 32)         y1
u0   Block(cat(up(y1), x0)  48 -> 16)         y0
head 3x3 conv 16 -> 1, upsampled to H
full 3x3 conv 7 -> 8 + SiLU, then 1x1 conv 8 -> 1   (full resolution, so thin features survive)
d = head + full, then a separable Gaussian blur (--out_blur, sigma 1)
```

A `Block` is a 3x3 convolution without bias, BatchNorm and SiLU. `up` is bilinear interpolation to the size of the skip tensor. The widths are `--widths 16 32 48` and the full-resolution branch is `--full_ch 8`. By a count from these shapes the model has about 0.053 M parameters (computed here from the layer sizes, not logged by the script).

### Output: logits, so step 0 is step 1

```text
logit = base_slope * (baseline - level) + d          base_slope 8, level 0.6
```

`head` and `full_out` are zero-initialised, so `d = 0` at step 0 and **the untrained network reproduces step 1 exactly**. Training can only move the contour away from the baseline if that lowers the loss. The contour is the level **0 contour of the logits**, which is the same set as `sigmoid = 0.5`. Marching squares runs on the logits, not on the sigmoid, because interpolating logits reproduces the step 1 contour exactly and interpolating sigmoids does not quite.

## Training targets

* **Coverage.** The 1024 px render mask (`depth > 0`, read from `hr.gzc`) area-downsampled to the working resolution: the share of each working pixel that the object covers, a soft map in [0, 1]. Its 0.5 contour follows the true outline to a fraction of a working pixel. A binary mask at 256 px could only place it to whole pixels (about 4 px at 1024), the same size as the error being corrected. `hr_mask_store.py` provides it.
* **Outline points.** The `curves2.npz` type 0 points, projected into the target view. They feed the boundary term and every metric.

`HrMaskStore` keeps `views x H x H` bytes on the GPU (about 64 KiB per view at 256 px) and caches `<curve_cache>/<asset>.hrmask<H>.npz`, rebuilt when the size or modification time of `hr.gzc` changes. Its own check prints how well `coverage > 0.5` agrees with the target depth `> 0`; a clean run is agreement above 99% and IoU above 0.98:

```
python hr_mask_store.py --data_root assets3 --data_mode png --calib_dir <calib_cache> --check 8 --save_png plots/hrmask
```

## Losses

| Term | Flag | Default | What it does |
|---|---|---|---|
| `bce` | `--w_bce`, `--edge_w` | 1.0, 4.0 | binary cross-entropy against the soft coverage, weighted `1 + edge_w * near`, where `near` is the max minus the min of the coverage in a 5 x 5 neighbourhood (extra weight at the true outline) |
| `bnd` | `--w_bnd` | 0.1 | at each target outline point, `abs(p - 0.5) / max(abs(grad p), 0.05)`: a first-order estimate of the distance from the 0.5 contour to the target, in working pixels, with a Huber cap. The gradient is detached, so steepening the edge is not rewarded |
| `edge` | `--w_grad` | 1.0 | the difference between the predicted and the true edge profile, from forward differences (central ones cannot see a pixel-to-pixel zig-zag). It penalises ripples and extra contours |
| `temp` | `--w_temp`, `--roll_deg` | 1.0, 3 | the same outline must come out under a small camera roll about the view axis (up to `--roll_deg`) and with one source view removed |

The roll is an exact, depth-free image rotation, so the first view's prediction can be resampled into the rolled view (`roll_image`) and compared with the second prediction, in a band around the outline. Both views go through the network in one batch.

`--stability S` trades accuracy for steadiness: `w_temp` is multiplied by S, and `w_bce` and `w_bnd` are divided by S. At the default of 1 nothing changes.

## Validation and checkpoint selection

Every `--val_every` steps the EMA weights contour the held-out views and are scored as `ref_silhouette_msq.py` scores step 1: precision, recall and F1 at 1 and 2 px, median and p90 of the recall distance, the recall on **thin parts** (target points that an opening of radius 2 would remove) and **wobble**.

Wobble is the mean distance between the contour of a view and the contour of the same view rotated 2 degrees with one source removed, rotated back, with each distance capped at 16 px. The log prints the step 1 row next to every validation so the gain is always visible.

The checkpoint is selected on

```text
score = F1@2 - 0.1 * max(stability - 1, 0) * wobble
```

which is plain F1@2 at stability 1. The logged columns are `loss`, `bce`, `bnd`, `lr`, `img_per_s`, `vram_gb`, `val_p_2`, `val_r_2`, `val_f1_1`, `val_f1_2`, `val_med`, `val_p90`, `val_thin_r2`, `val_step1_f1_2` and `val_wobble`.

## Running it

The held-out assets are the same as for the other models (same seed and permutation), restricted to assets that have passing curves, `curves2.npz` and `hr.gzc`. Defaults: `--data_root D:\project\assets3`, `--out_dir D:\project\runs\silmask`, batch size 16 (plus the second, rolled view of each sample).

```
python train_silmask.py --mode selftest
python train_silmask.py --mode bench
python train_silmask.py --data_root assets3 --data_mode gpuzstd --cache_dir assets3_zstd --calib_dir <calib_cache> --compile
```

`--data_mode none` is refused, because the warped mask needs source depth. `--data_mode png` works without a cache. `--init_from <checkpoint>` starts from a checkpoint's weights with a fresh optimiser and schedule; `--resume` and `--resume_from` continue a run and refuse a checkpoint whose `widths`, `full_ch`, `level`, `base_slope`, `erode`, `blur`, `out_blur` or `resolution` differ. `--cuda_graph` is used only with `--accum 1`, without `--compile`, on CUDA. From the training controller: `/add_scripts silmask D:\project\train_silmask.py`, then `/add_config`, `/run_script`, `/pause`, `/resume` as for the impostor.

### Self-test

`--mode selftest` runs on a synthetic sphere with its outline as the target and prints four checks. All four must pass:

1. the roll warp matches the rolled camera;
2. step 0 equals step 1 (the zero-initialised heads leave the baseline logits unchanged);
3. the target points lie on the mask boundary (mean coverage between 0.25 and 0.75 at those points);
4. the network can overfit: 60 steps lower the loss by at least 20%.

`--mode bench` prints the parameter count and the PyTorch eager fp16 time; it is not the TensorRT time.

## Export

```
python tools\export_fu9.py --ckpt ..\models\fu9_s50k_a60_r3.pt --out engines\fu9_fp16.onnx
cargo run --release -- build --onnx engines\fu9_fp16.onnx --engine engines\fu9_fp16.engine
cargo run --release -- run   --engine engines\fu9_fp16.engine
```

The ONNX graph has one input `x [1, 7, H, H]` and one output `logits [1, 1, H, H]`, and the exporter writes `<name>.meta.json` next to it. The `fu9` section of that file (`erode`, `blur`, `level`) is what the runtime needs to rebuild the input channels and the contour level. The exporter refuses `--precision int8`, `--dynamic`, any `--res` other than the resolution the checkpoint was trained at, and any checkpoint that is not an Fu9 silmask; `K` is always 3. `train_silmask.py --mode export` writes a plain ONNX file without the meta file, which the runtime cannot use on its own, so use `tools/export_fu9.py` for the runner.

## Runtime

`pipeline/fu9.rs` runs, per frame:

1. the shared stages clear and splat the K source depth maps; Fu9 then hole-closes every source layer on its own;
2. `k_fu9_input` and `k_fu9_blur` build the 7 input channels, exactly like `build_x`;
3. the TensorRT engine returns the logits;
4. `k_fu9_draw` draws their level 0 contour on a dark canvas.

At load the runtime checks that the engine's `x` and `logits` tensors have the expected shape and fp16 type and refuses an engine that does not match, with a message to re-export. It needs K = 3.

## Results

Benchmark of `fu9_s50k_a60_r3` (EMA weights, fp16, K = 3, step 50,000), 256 px, RTX 5070 Laptop GPU, TensorRT 10.16.1, held-out assets `asset17` and `asset1` (118 views each, 236 rows in the per-view CSV). The silhouette is the only output, so the colour, depth and normal columns of the CSV are empty.

| Line metric (mean over views) | Value |
|---|---|
| F1 within 1 px | 0.9541 (sd 0.0206) |
| F1 within 2 px | 0.9852 (sd 0.0160) |
| precision at 2 px | 0.9977 (sd 0.0077) |
| recall at 2 px | 0.9734 (sd 0.0305) |
| chamfer distance | 0.3198 (sd 0.1468) |
| Hausdorff 95% | 2.379 (sd 2.687) |

The benchmark tool labels the F1 rows "(up)" and the chamfer and Hausdorff rows "(down)"; read the unit conventions on the [benchmarking page](../verification/02-benchmarking.md) before comparing them with other tables.

Per view, the lowest F1@2 values in the CSV are around 0.93 and the largest Hausdorff 95% values are about 9 to 13 px; both occur mostly on `asset1`, which scores lower than `asset17` throughout. Precision is higher than recall, so the errors that remain are more often a contour that falls short than one that adds outline that is not there.

| Speed at 256 px | Fu9 `r3` | Fu8Curves `r2` | Fu7Functest `r3` (step 18,000) |
|---|---|---|---|
| GPU frame, mean | **0.170 ms** | 0.372 ms | 0.228 ms |
| wall frame, mean | 0.303 ms (p99 0.400) | 0.446 ms | 0.322 ms |
| one-frame latency, mean | 0.355 ms | 0.479 ms | 0.320 ms |
| throughput | 3295 FPS | 2241 FPS | 3104 FPS |

Fu9 per-stage times (eager launches, so the stages add up to more than the graph-replayed GPU frame): clear 0.017, splat 0.021, close 0.020, features 0.037, network 0.210, draw 0.014 ms. Whole-device GPU memory in use during the run was 560 MiB. The Fu7 and Fu8 figures come from the same benchmark tool; Fu8 draws the whole curve set and Fu9 only the outline, so the speed comparison is not like for like.

### What this does not show

* **No same-protocol comparison with step 1 yet.** The 0.449 above comes from 48 views scored by `ref_silhouette_msq.py`, and the 0.9852 from 236 views scored by the benchmark tool. The tolerances and units are not guaranteed to match, so the gain is **not** the difference of these two numbers. The training log prints step 1 next to each validation (`val_step1_f1_2`); that logged comparison, or running both through one scorer, is what should be quoted.
* **No comparison with the Fu8 silhouette slots.** Their silhouette F1 was never measured on these views.
* **Thin features and flicker** are logged during training (`val_thin_r2`, `val_wobble`) but not reported by the benchmark. They are the two things the 2D approach was chosen for.
* **`r1` and `r2`** are not benchmarked, and this page does not say how they differ from `r3`.
* **Two held-out assets** and one run each. Differences of a point or so in F1 are inside what two assets can resolve.

## Limits and risks

* **Holes in the warp** show up as fake outline pieces. Closing the holes helps and the network is expected to repair the rest.
* **Grazing silhouettes**: the splatted depth is least reliable there, so the mask edge can sit a pixel or two off.
* **Blur rounds sharp corners.** The baseline blur is kept at sigma 1; corner error on boxy assets has not been measured.
* **Working resolution.** The outline is extracted at 256 px and is only as fine as the interpolated field. The targets are scored against a 1024 px render, so a 2 px tolerance at 1024 is half a working pixel.
* **Silhouette only.** Creases, material boundaries and interior contours are not predicted by this model.
* **Fixed resolution and K.** The engine runs at the resolution it was trained at and needs exactly three source views.
* **Priority.** The silhouette is drawn at the highest priority (white); check that crease strokes drawn over it do not hide it.

## See also

* [Fu8Curves](04-pilot-fu8curves.md), whose silhouette slots this model replaces.
* [Risks and order of work](05-risks-and-order-of-work.md).
* [Benchmarking](../verification/02-benchmarking.md).
