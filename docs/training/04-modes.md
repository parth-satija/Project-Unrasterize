---
title: Modes
description: The selftest, validate, bench and bake modes of the training scripts.
---

# Modes: selftest, validate, bench, bake

Select with `--mode`. The default is `train`.

## selftest

Needs no data. Run it after every change to a model or to the shared code.

All three scripts check that the synthetic-sphere warp is geometrically correct:

- PSNR of the covered foreground above 25 dB;
- splat depth L1 below 0.05 R;
- coverage above 0.8;

and that the model overfits a fixed batch in 60 steps.

Additional checks per model:

| Model | Extra checks |
|---|---|
| Model 1 | the multires camera reproduces the legacy warp |
| Model 2 | the output contract; the view embedding reads the camera forward vector (cosine above 0.99); a tight crop at half resolution |
| Model 3 | the **signature is a per-asset code** (invariant to view order, blind to invalid views, `decode(baked signature)` equals `forward`); the output actually **depends on the target viewpoint** (the FiLM layers are live) |

## validate

The calibration audit. See [Views and calibration](../core-concepts/02-views-and-calibration.md#calibration-and-validation) and [Validation and calibration](../data-pipeline/01-generating-and-validating.md#validation-and-calibration).

```powershell
python train_neural_impostor.py --mode validate --data_root D:\project\assets2 --out_dir D:\project\runs\impostor
```

## bench

Reports:

- peak VRAM;
- train step time with a per-phase breakdown (warp / forward / loss / backward / optim);
- batch-1 inference latency.

Model 3 reports encode-once and decode-per-view latency separately. This is also where the parameter counts on the [architecture pages](../models/01-the-three-architectures.md) come from.

## bake

**Model 3 only.** `--mode bake --checkpoint X.pt`:

1. loads the EMA weights;
2. rebuilds the architecture from the checkpoint's stored `signature_dim, low_res, decoder_ch, resolution`;
3. encodes **all kept views** of every usable asset;
4. writes `<out_dir>/asset_signatures.pt` with `signatures[name] -> [512]`, `n_views`, `step`, `args`.

> [!NOTE]
> Training averages 3 bracketing views into the signature, while baking uses all views. This train / bake mismatch is one of the open risks listed in [Positioning](../overview/03-positioning.md#co3signature-model-3).
