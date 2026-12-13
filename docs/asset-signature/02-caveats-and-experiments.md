---
title: Caveats and experiments
description: What to know before drawing conclusions from the signature model, and experiments worth running.
---

# Caveats and experiments

## Things to know before drawing conclusions

These are observations from the code, **not results**.

> [!WARNING]
> **Few validation assets.** The current split holds out three assets (`asset17`, `asset21`, `asset28`); generalisation estimates will be noisy. Consider cross-validation over several seeds / splits.

| Caveat | Detail |
|---|---|
| **Capacity versus data** | The two decoders hold about 40 M parameters; training uses 57 assets. A bottleneck of 512 numbers does not by itself rule out memorisation: the decoder weights can learn asset identity from the signature's few informative directions. The held-out gap, not the bottleneck width, is the evidence. |
| **Train / inference signature mismatch** | In training the pooled signature averages the **3 (or 6) views that bracket the target**. `--mode bake` averages **all** kept views of the asset. These are different distributions of the same quantity; bake-then-decode results should be checked against encode-then-decode on neighbouring views. |
| **Distance is not in the viewpoint vector** | `view_vector` normalises the camera position, so the dolly distance is invisible to the model (training always uses 2.5 R). A runtime would need to zoom the sprite instead of moving the camera. |
| **Normals are low-resolution** | Alpha and normals come out of the low-res decoders (64 px by default) and are only bilinearly upsampled; only colour and depth pass through Module C. |
| **No multires and no tight crop** | The decoder generates one fixed resolution, so the runtime's per-object level of detail ([10.7](../../README.md#107-dynamic-resolution-and-per-object-lod)) does not apply to this model. |
| **Material loss can over-smooth** | In the [legacy](../models/05-legacy-script.md) FIX LOG, a consistency loss combined with weak view conditioning produced one "average object" instead of angle-specific detail. FiLM at every stage was the fix; `--w_material` is the knob if `sig_div` falls. |

## Experiments worth running

> [!NOTE]
> These are suggestions, not done yet.

- Ablate `--w_material` (0, 0.1, 1, 10) and `--signature_dim` (64 ... 1024); watch `sig_div`, the val gap and baked-versus-encoded consistency.
- `--low_res 256` (no upsampling) versus the default 64 px decoders + Module C.
- K = 6 sources at training time (`--k_max 6`) or `--view_dropout` to make the signature robust to fewer views.
- Signature swap and interpolation test: decode asset A's signature with asset B's cameras, and blend two signatures. A meaningful code should degrade gracefully.
- Per-asset overfit as an upper bound: train Model 3 on one asset (or a few) and see what the architecture can reach when memorisation is allowed.
- Multi-seed runs of all three models on the same splits so differences are larger than seed noise.
