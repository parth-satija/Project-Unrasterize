# Fu8Curves: a curve-structured model for the Fu7Functest pilot

Status: implemented. A 50,000-step checkpoint (`fu8_s50k_a60_r2`) runs at 0.372 ms GPU and 0.446 ms wall per frame at 256 px (2241 FPS). Its edge quality is not reported here, so everything below describes what the code does. The script is
`train_fu8curves.py`; it imports the data, warp, depth-test and training-harness code of `train_fu7functest.py` and
`train_neural_impostor.py`, so the per-point Fu7Functest model stays available as the baseline to compare against.

## Why a second model

The first Fu7Functest model predicts, for every warped source point, a keep-or-drop gate and a small 2D offset. Looking at its output
(and at the v1 targets) showed three problems that loss weights cannot fix:

* **The targets were jagged.** v1 contours are mesh silhouette edges. On a triangulated mesh that edge set changes combinatorially from
  view to view (flicker), the edges are jagged so the Bezier fit cut them into many short, nearly straight pieces, the true outline of
  boxy assets was typed *crease* rather than *contour*, and every fold counted as an interior contour.
* **The model has no notion of a curve.** Points are kept or dropped independently, so a curve can be cut into pieces at no cost, the
  same edge arrives from two or three source views and is drawn two or three times (parallel strokes), and nothing links one frame to
  the next.
* **The loss rewards coverage.** A Chamfer-style loss is satisfied by many short pieces.

## Data pipeline additions (all work from files that already exist; no re-render)

| Step | Script | Reads | Writes |
|---|---|---|---|
| Render with curves | `blender_render_asset.py --curves --hires_res 1024 --hires_gzc` (the curator does this by default) | mesh | `curves.npz`, `curves_report.json`, `hr.gzc` |
| Re-judge the alignment gate | `regate_curves.py --data_root assets3 [--dry_run] [--workers N]` | `curves.npz`, `hr.gzc`, poses | updated `curves.npz` / `curves_report.json` (originals kept as `*.v1.*`) |
| Rebuild the targets | `rebuild_targets.py --data_root assets3 [--sil_tol_px 3 --sil_sigma 4] [--workers N]` | `curves.npz`, `hr.gzc`, poses | `curves2.npz`, `targets_report.json` |
| Look at them | `plot_targets.py --data_root assets3 --asset asset14 --compare curves.npz --mask` | `curves2.npz`, poses, `hr.gzc` | contact sheet PNG + GIF in `plots/` |

**Alignment gate, version 3 (frozen).** Contours are judged by median distance to the render's silhouette / depth / normal edges
(limit 1.5 px at 1024) and by the share within 2 px (F2 ≥ 0.5); the outline must be covered (≥ 0.80 of the mask boundary within 4 px of a
visible curve); creases need F2 ≥ 0.5 against depth / normal / mask edges. A contour p90 is reported but no longer decides. v1 of the gate
rejected most real assets, so v2/v3 were set from the v1/v2 reports of 60 assets before any training; do not change them after seeing
results (a change is a new gate version). On `assets3` 42 of 60 assets pass.

`hr.gzc` holds the 1024 px depth in the GZC container (2 planes: low / high byte of `fp16(depth / R)`, mask = depth > 0, decodable with the same
nvCOMP path as planes 9/10 of the training cache). It has no normals, so `regate_curves.py` cannot re-test creases; their verdict is carried over.

**`curves2.npz` target types** (static crease / material curves are copied unchanged):

| id | Type | Source |
|---|---|---|
| 0 | silhouette | boundary of the 1024 px mask, every loop (outer boundaries and holes) as one closed, smoothed curve fitted in the image plane (default tolerance 3 px, sigma 4 px) and lifted to 3D through a heavily smoothed boundary depth. `ct_flags` bit 0 = closed |
| 1 | crease | static, persistent ids |
| 2 | material boundary | static, persistent ids |
| 3 | interior contour | the v1 contour chains with a real depth step across them, merged, smoothed, de-duplicated against the silhouette and each other, at most 30 per view |

`targets_report.json` records segments per view, loops per view, interior curves per view, a count-jitter number between neighbouring
views and the silhouette-to-neighbour-view distance (read it relative to the old targets; it includes real silhouette change).

## The model

Per sample the non-learned part is shared with Fu7Functest: the K = 3 source curve sets are projected through the target camera, the source
depth maps are splatted into the target (Co1's `Geom.splat` + `close_holes`) and every point gets a visibility feature.

* **Static curves (types 1, 2)** keep the Fu7Functest point head (keep-or-drop gate plus offset; the gate logit starts from the visibility
  test). They project exactly, so this part is a visibility decision, not a drawing task.
* **Silhouette and interior contours (types 0, 3)** are drawn by a set decoder: learned slot queries (`--n_sil` 6, `--n_int` 24)
  cross-attend over the warped point features (point MLP + coarse-grid conv context, as in Fu7Functest). Every slot outputs a presence logit
  and control points (normalised target-frame x, y and a camera depth).
  * silhouette slot: a **closed** uniform cubic B-spline with `--k_sil` 10 control points: closed and smooth by construction; several slots
    give several loops.
  * interior slot: an **open clamped** cubic B-spline with `--k_int` 6 control points: too few to draw a chain of straight pieces.
  * every curve is sampled at `--samples` 48 points for the losses and the metrics.

## Losses

For each curve family (distances in pixels of a 1024 px render of the full frame, Huber, capped):

* **precision** of the sampled curve points against the nearest same-type target curve (weighted by presence, detached);
* **recall** of the target points, each served by its best point of any slot at a price `--drop_pen` for relying on an absent slot;
* **presence** (BCE): a slot is labelled present only if it is the nearest curve for at least `--min_support` target points, so a duplicate or
  stray slot gets label 0;
* **count**: every present curve costs `--w_count` (interior ×1.5), so merging two curves into one longer one always pays;
* **smoothness** `--w_smooth`: the dimensionless third difference (jerk) of the sampled curve; constant-curvature arcs are free, wiggles are not;
* **depth** `--w_depth`: predicted camera depth against the nearest target point's depth (needed for the temporal term).

**Temporal consistency.** Each training sample is run together with its nearest neighbouring view of the same asset (`--batch_size` counts both
halves). The predicted curves of one view are lifted to 3D with the predicted depth, re-projected into the neighbour and compared with the curves
predicted there (soft Chamfer both ways). The loss is a hinge on how much worse that discrepancy is than the same discrepancy measured on the
ground-truth curves plus `--temporal_margin` px, so real silhouette change is free and flicker is penalised (`--w_temporal`, default 2.0;
0 disables the pairs and halves the cost per step).

## Running it

```
python rebuild_targets.py --data_root assets3 --workers 4
python plot_targets.py --data_root assets3 --asset asset14 --compare curves.npz --mask      # check the targets by eye first
python train_fu8curves.py --data_root assets3 --cache_dir ./assets3_zstd --data_mode gpuzstd --steps 50000 --compile \
       --out_dir runs/fu8curves --calib_dir <calib_cache used when the cache was converted>
```

`--data_mode png` needs no `.gzc` cache and is the easy way to smoke-test. `--curve_file curves.npz` forces the old targets. Held-out assets are the
same as in Co1Impostor and Fu7Functest (same seed and permutation), minus assets without passing curves. Use one `--calib_dir` for the cache
converter and every run, otherwise the cache can look stale (its baked R differs from a fresh calibration).

## What is logged

`val_f1_2_learn` (F1 at 2 px, all types, the model-selection metric), the same for the point baselines (`b2` nearest source only, `b3` all
sources + visibility test), F1@2 per type (`silhouette`, `interior`, `crease`, `material`), `val_n_sil` / `val_n_int` (curves per view with
presence > 0.5), and `val_temp_sil` against `val_temp_gt` (silhouette discrepancy to the neighbour view, predicted vs ground truth). A healthy
run has few curves and a predicted discrepancy close to the ground truth's.

## Limits and open questions

* The loss weights (`--w_count`, `--w_smooth`, `--w_temporal`) are first guesses. If the output
  collapses to nothing or one blob, lower `--w_count`; if curves wobble, raise `--w_smooth`.
* No CUDA-graph step in this script (pair batches and set losses are not captured); `--compile` is supported.
* The silhouette depth comes from the surface around the boundary and is least reliable at grazing silhouettes; a depth error shifts the curve
  slightly when projected into other views.
* Loops shorter than 60 px (at 1024) are dropped, so very thin parts and small holes are missing from the silhouette class.
* Baseline 1 (Model 1's own contour) and the thin-feature metric are not included.
* Checkpoints of the per-point Fu7Functest model cannot be loaded (different model).
