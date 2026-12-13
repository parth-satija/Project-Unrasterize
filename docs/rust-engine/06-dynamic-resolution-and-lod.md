---
title: Dynamic resolution and per-object LOD
description: One engine that renders any multiple of 8 chosen at run time, and how scene mode uses it for LOD.
---

# Dynamic resolution and per-object LOD

Multires checkpoints can be exported as **one dynamic engine**. It has an optimisation profile `res_min / res_opt / res_max` (default 32 / 128 / 256) and renders any multiple of 8 chosen at run time.

> [!NOTE]
> No retraining is needed, because the networks are fully convolutional: the decoder resizes to the skip tensor and pooling is global.

## Safety check at export

The ONNX export always re-checks the graph at smaller sizes with onnxruntime. A size baked in by tracing therefore fails loudly at export, rather than as a TensorRT shape error later.

## Use in scene mode

[Scene mode](../rust-gui/03-scene-mode.md) uses it for **LOD**: object resolution follows screen size, so a scene of many distant objects is far cheaper.

> [!TIP]
> A dynamic engine is usually a little slower than a static one tuned for one size. Several optimisation profiles per engine are the next step if the gap matters.

Full details, the file-by-file change list and a bring-up checklist are in `impostor_trt/DYNAMIC_RESOLUTION.md`.

## Next

- [Engine cache layout](07-engine-cache-layout.md)
