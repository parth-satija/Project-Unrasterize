---
title: The legacy script
description: The original single-file implementation and the tools that no longer run as-is.
---

# The legacy script and its leftovers

`train_neural_texture_geometry_legacy.py` is the original single-file "Experiment-Zero" implementation: TPU/XLA code, epochs, CSV logs, seven-point and lighting losses, contrastive loss and a 1024 px upscaler.

Its FIX LOG documents why three things exist in [Model 3](04-signature.md):

- FiLM at every stage;
- nearest-upsample + conv (no `ConvTranspose2d`);
- a fixed anti-alias blur after PixelShuffle.

The earlier version produced ghosted, averaged objects, a dotted texture and position-correlated background blobs. Model 3 keeps those fixes.

`runs/poc/` and `poc_signature.pt` come from this script.

## Tools that no longer run

`render_rotation.py` (rotating-object demo from a baked signature) and `diagnose_render.py` (stage-by-stage value statistics) were written for the legacy script and expect its `Compositor`, `TrainConfig`, `forward_from_signature` and `load_base_views`.

> [!CAUTION]
> `diagnose_render.py` imports `TrainConfig` from `train_neural_texture_geometry`, which now holds the Model 2 code, so **both tools no longer run as-is**.

Pointing their imports at the legacy file, or porting them to `Compositor.decode`, would revive them.
