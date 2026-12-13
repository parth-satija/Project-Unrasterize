---
title: Curve sets and data
description: The edge types a curve set contains and how the exact ground truth is produced from meshes.
---

# Curve sets and data

## What a curve set contains

| Edge type | View-dependent? | How it transfers to a target view |
|---|---|---|
| Occluding contour (the silhouette and interior depth discontinuities) | yes: it slides across the surface as the camera moves | stored per view; a source's contour only brackets the target's, so this is where the network has to learn |
| Crease (sharp feature edge) | no, fixed in 3D | stored with 3D points and persistent edge IDs; projected into the target, duplicates from the K sources merged by ID; expected to transfer almost exactly |
| Material boundary | no, fixed in 3D | same as crease; only for assets where the mesh splits are meaningful (a single-material asset has none) |

Each curve stores:

- its type;
- its identity;
- its control points in 3D (R units, so they can be projected through any camera);
- a per-view visibility flag.

> [!NOTE]
> The final list of types is open: "major interior components" depends on how an artist split the mesh, which is inconsistent across assets. The first version uses the three types above and adds material boundaries only where they are meaningful.

## Ground truth and data

**The meshes are the source of truth; the renders validate them.** The export is a planned extension of `blender_render_asset.py` (it does not exist yet), run by the curator pipeline so that a new dataset can be produced quickly ([generating assets](../data-pipeline/01-generating-and-validating.md#generating-assets)).

- **Exact projection.** Curves are computed from the **evaluated, post-modifier geometry**, as `compute_bounds` already does, and projected through exactly the same camera as the render ([camera model](../core-concepts/01-dataset-and-cameras.md#camera-model-and-units)). A half-pixel convention error would remove the gain, and convention mismatches have caused most of this project's past bugs.
- **Visibility** is set per view by a depth test against that view's rendered depth, with a tolerance on the order of the existing `vis_tol` (0.04 R).
- **Alignment gate** (in the style of `Asset.calibrate`, see [calibration](../core-concepts/02-views-and-calibration.md#calibration-and-validation)): the visible contour curves must agree with the high-resolution mask boundary, and the creases with the depth and normal discontinuities, within a threshold. An asset that fails is **excluded, not corrected**.
- **Poses.** Use the same `--n_views` and `--seed` as `assets2`, and render at 1024 px, so one re-render serves this direction and M4 / M5 ([refinement data](../refinement-stages/04-data.md)). The views must share poses and calibrated `R` with the 256 px sources.
- **Leave-one-out.** The target view's own curves must never reach the inputs. The exporter stores every view's curves separately so the loader can enforce this. The static 3D creases and material boundaries are a separate question: see variant B on the [pilot page](04-pilot-fu7functest.md).
- **Storage.** Curves are kilobytes per view (estimate), against about 3 MiB per 1024 px detail band for M5. The [`.gzc` random-access scheme](../data-pipeline/03-gzc-cache.md#the-gzc-container) could fetch the curve data of only the nearest objects.

> [!WARNING]
> The alignment gate also has to catch the known mesh versus render mismatches: alpha-cutout textures, transparent or emissive materials, displacement, normal-mapped silhouettes, and dense scans whose creases are noise.
