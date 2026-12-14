---
title: Runtime path (decode only)
description: The Rust/TensorRT decode-only path for the signature model, and its limits.
---

# Runtime path for the signature model

Implemented, **decode only; no scene mode**.

The Rust runtime has a third architecture, `signature`, that runs only the **decode** half of `Compositor`. The encoder stays in PyTorch and runs once per asset ([`--mode bake`](../training/04-modes.md#bake)).

The engine's I/O contract is much simpler than the warp models':

```text
signature [1,D]  +  view [1,16]   ->   rgb, nrm, alpha_logit, depth        (no warp stage)
```

Details are in `impostor_trt/SIGNATURE_MODEL.md`.

## What exists

- **Export.** `tools/archs.py` recognises the checkpoint from its weights alone (`detect_arch` returns `signature`) and `tools/export_onnx.py` exports the decoder to ONNX. The export also writes `<n>.meta.json` and `<n>.signatures.json` (one baked signature per asset).
- **Signature lookup.** Signatures are looked up in `--signatures`, then `<ckpt>.signatures.json`, then `asset_signatures.pt`. A file baked at a different training step than the checkpoint is rejected, and if none fits the export bakes them itself (needs the renders; slow once). Raw weights are refused because signatures are baked from the EMA weights.
- **CUDA.** `kernels.cu` has `k_view_vec`, which computes the 16-d viewpoint vector on the GPU. Per frame the pipeline runs only that kernel and the network; compose, the CUDA graph and the viewer are shared with the warp models.
- **GUI.** The GUI detects the checkpoint as "Asset Signature" and builds and runs it like the others. A fp16 TensorRT engine (256 px, 78.5 MB, 29 s build) has been built from `models/co3signature_s70k_a60_r1.pt`.

## Limits

From `SIGNATURE_MODEL.md`:

| Limit | Why |
|---|---|
| No scene mode | Refused in the UI; it would need a per-object signature binding and a sprite camera pinned to the model's fixed 2.5 R, which was not validated |
| Dolly distance has no effect | The view vector uses the camera direction only |
| Fixed resolution | No multires or dynamic shapes, and K is meaningless |
| Only baked assets are reachable | "Hold out" cannot apply, because the baked signature averages all views of the asset, including the one shown |

> [!NOTE]
> **Not yet done:** a `check` parity run against PyTorch for this model. Runtime timings are in the [per-model benchmark](../results/02-training-cost-and-runtime.md#per-model-benchmark).
