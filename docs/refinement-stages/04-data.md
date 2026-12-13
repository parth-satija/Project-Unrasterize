---
title: Data
description: The 1024 px re-renders, mip chains, detail bands and training pairs the refiners need.
---

# Data for the refinement stages

> [!NOTE]
> Design only. None of this exists yet.

- **1024 px re-renders** of the assets, through `blender_render_asset.py --resolution 1024` ([generating assets](../data-pipeline/01-generating-and-validating.md#generating-assets)). Today all 61 assets in `assets2/` are 256 px, and only 30 GLBs remain in `glbs/` (the curator discards meshes after rendering), so the first training set is limited to whatever meshes are available.
- **Mip chain** per view: 1024, 512, 256. Colour is box-filtered, normals are re-normalised, depth must not be averaged across the `1e10` background, and the mask comes from coverage.
- **Stored as bands**, not full views. M5 needs only a signed rgb detail band per view, about 3 MiB raw per 1024 view (instead of the 12 MiB a full 1024 view takes at the [12 bytes per pixel](../data-pipeline/02-loading-modes.md#gpu-default-chunk-streaming)), and bands are sparse, so zstd should shrink them well. Visibility uses the 256 px depth that Model 1 already holds.
- **Random access.** The `.gzc` container already stores every (view, plane) as an independent zstd frame with an offset table ([format](../data-pipeline/03-gzc-cache.md#the-gzc-container)), so a near object can fetch only its 3 bracketing views asynchronously. A stage waits for its views instead of stalling the frame.
- **Calibration** has to be re-run on the new renders so that `R` matches ([calibration](../core-concepts/02-views-and-calibration.md#calibration-and-validation), [refreshing the cache](../data-pipeline/03-gzc-cache.md#building-and-refreshing-the-cache)).
- **Training pairs:** Model 1's leave-one-out output (the same task as validation) as input, the high-pass of the 1024 ground truth as target. M5 is therefore trained on Model 1's real errors, not on idealised inputs.
