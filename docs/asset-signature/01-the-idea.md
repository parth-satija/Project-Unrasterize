---
title: The asset signature
description: The secondary research direction, its idea, what is implemented and the evaluation protocol.
---

# Secondary research direction: the asset signature

> [!WARNING]
> **Work in progress.** Training is under development and the runtime path is decode-only (see [Runtime path](03-runtime-path.md)). This page describes the design and the plan, not results.

> [!NOTE]
> This was the primary research direction until [Co6Funcnet](../co6funcnet/01-the-idea.md) took over that role. The work and the checkpoints are kept as they were.

## The idea

Instead of keeping a mesh, textures and a renderer, keep **one fixed-size vector per asset** (the signature, 512 numbers) and a shared decoder that turns *(signature, camera)* into a G-buffer.

The runtime path described in the code docstrings is *"encode once at first visibility, cache the signature, then decode per view at near-zero cost"*: the encoder is never called again after baking. If it works, the asset-specific storage is a few KB instead of a mesh plus textures, and decode cost is independent of the asset's geometric complexity.

The warp-based models ([1 and 2](../models/01-the-three-architectures.md)) solve a different, easier problem: **view interpolation with explicit geometry**. They need the source images and depth at run time. They are the yardstick: how much of the quality is "free" from the warp, and how much must the signature model learn on its own?

## What is implemented

- The [architecture](../models/04-signature.md), trained on the same data, losses, split and metrics as models 1 and 2, so numbers are directly comparable.
- A **material-consistency loss**: the K per-view signatures of one asset must agree, so the signature describes the asset and not the view it was computed from.
- A **collapse monitor**, `sig_div`: the standard deviation of the pooled signature across the batch. It logging near zero (the script prints an `[error]` below `1e-3`) means the signature carries no asset information.
- `encode` / `decode` split and `--mode bake`, mirroring the intended runtime path.
- Validation against the non-learned baselines on **held-out assets** (the encoder never saw them).
- `selftest` properties that guard the design (permutation invariance, invalid-view blindness, signature-only decoding, viewpoint dependence).

## Evaluation protocol

For the same split and seed, report for each model: `val_psnr_fg`, `val_psnr`, `val_iou`, `val_depth_l1`, `val_normal_deg`, and the two baselines ([losses and metrics](../training/01-losses-and-metrics.md)). The most informative questions, from cheapest to most expensive:

1. Does Model 3 beat `base_nearest` and `base_blend` on the **held-out** assets, or only on training assets? (The train / val gap is the generalisation test.)
2. How far is Model 3 from Model 1 / 2, per metric? Normals and depth are likely harder for a signature-only model than colour.
3. Does `sig_div` stay healthy while `material` decreases?
4. Qualitative: orbit a held-out asset (`test_neural_impostor.py`-style montage), look for ghosting, texture averaging, silhouette softness.

## Next

- [Caveats before drawing conclusions](02-caveats-and-experiments.md)
- [Runtime path (decode only)](03-runtime-path.md)
