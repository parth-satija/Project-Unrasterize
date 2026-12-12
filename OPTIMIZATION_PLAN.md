# Project Unrasterize: Optimisation Plan for Sub-Millisecond Rendering

*Prepared 10 December 2026. Scope: `co1impostor` (Model 1) first, plus the alternative model families that came up. Every speed-up figure below is an estimate derived from the README's layer shapes and benchmarks, not a measurement, unless it is marked "measured".*

## 1. Goal and baseline

**Goal:** render one asset at 256 px in under 1 ms of GPU time with quality close to today's, without giving up the property that new assets need no per-asset training.

**Baseline (measured, from README section 12):**

| Item | Value |
|---|---|
| Checkpoint | `co1impostor_s50k_a60_r2` (0.42 M parameters) |
| Hardware / stack | RTX 5070 Laptop GPU, TensorRT 10.16.1, fp16, dynamic-resolution engine, CUDA graph on |
| Frame at 256 px | 2.25 ms GPU, 2.48 ms wall (404 fps, rgb panel) |
| Held-out quality | `psnr_fg` 26.03 dB at step 50,000 (best seen 26.49), warp-blend baseline 21.95 dB, IoU 0.976, depth L1 0.0087 R, normal error 3.87 deg |
| Training cost | about 42.5 min for 50,000 steps, 161 img/s, 2.80 GB peak VRAM |
| Validation set | 3 held-out assets (`asset17`, `asset21`, `asset28`), one seed |

**Per-stage GPU time (measured, eager launches, 200-frame mean):**

| Stage | ms | Share |
|---|---|---|
| clear + splat + close + warp (the whole CUDA warp) | 0.084 | 3.5% |
| network (TensorRT) | 2.301 | 94.7% |
| compose | 0.046 | 1.9% |
| total | 2.431 | |

The key fact for everything that follows: **the warp is almost free, and the U-Net is the cost.** To get under 1 ms in total, the network has to fit in roughly 0.8 ms, about 2.9 times faster than today, at close to the same quality.

## 2. Where the network time goes

From the layer shapes in README section 5.1 (`base_ch 32`, K = 3), the cost per output pixel is:

| Level | MACs per full-res pixel | Share |
|---|---|---|
| Full resolution (3 per-view encoders, `in0`, `u0`) | about 46.6k | 59% |
| H/2 (`d1`, `u1`) | about 20.7k | 26% |
| H/4 (`d2`, `u2`) | about 9.8k | 12% |
| H/8 (`d3`) | about 2.2k | 3% |
| **Total** | **about 79k** | |

At 256 x 256 that is about 5.2 GMAC, or roughly 10 GFLOP per frame. In 2.3 ms this is about 4.5 TFLOP/s, far below what the GPU can sustain in fp16.

**Working hypothesis:** the network is limited by memory traffic and by un-fused normalisation and activation passes, not by arithmetic. Channel counts of 16 to 48 also use tensor cores poorly. This hypothesis is cheap to test (section 7, Phase 0) and it decides which optimisations are worth their cost.

## 3. Catalogue of optimisations

### 3.1 After training (no full retrain)

| # | Optimisation | Expected gain | Effort | Quality risk |
|---|---|---|---|---|
| A1 | **Per-layer profile** of the existing engine (diagnostic, no gain by itself) | n/a | Low | None |
| A2 | **Run the existing dynamic engine at 128 px** (diagnostic) | network about 0.6 to 0.8 ms at lower resolution | Low | Lower-res output |
| A3 | **FP8 or INT8 post-training quantisation** on Blackwell | about 1.2 to 1.4x if memory-bound | Medium | Normal and depth regression is sensitive; FP8 is safer than INT8 |
| A4 | **Channel pruning plus a short finetune** (a few thousand steps), 25 to 30% fewer channels | about 1.2 to 1.4x | Medium | Small, recoverable with finetune |
| A5 | **GroupNorm to BatchNorm via a short distillation finetune** (current net as teacher), so the norm folds into the conv | see B1 | Medium | Statistics drift (see B1) |
| A6 | **Batch several objects per engine call** in scene mode | throughput gain, not latency | Medium | None |

### 3.2 During training (larger gains)

| # | Optimisation | Expected gain | Notes |
|---|---|---|---|
| B1 | **Replace GroupNorm with BatchNorm, or remove norms** | 5 to 30% of the frame; best case about 30% | BN folds into the conv, so conv, bias and SiLU fuse into one kernel. GroupNorm usually cannot be fused by TensorRT. Retrain is about 42 min with the same architecture |
| B2 | **Stride-2 stem** (pixel-unshuffle) so the 3 per-view encoders do not run at full resolution | about 1.3 to 1.5x, roughly 40% fewer total MACs | Removes the largest block of full-res work |
| B3 | **Half-resolution network heads with full-resolution compose** | about 2 to 3x, roughly 4x fewer MACs | The output is mostly softmax weights over warped source pixels plus small residuals (0.2 tanh on colour). Predict weights, hole slot and residuals at 128 px, upsample, and blend against the full-res warp output. Detail still comes from the source pixels, and the warp costs 0.084 ms |
| B4 | **Distil a smaller student** (`base_ch` 16 to 24) from `co1impostor_s50k_a60_r2` | about 2.5 to 4x in theory (MACs scale with channels squared), less in practice | Teacher outputs as extra targets alongside ground truth |
| B5 | **Quantisation-aware training** (FP8 or INT8) | recovers the quantisation gain without the PTQ quality loss | Do last, on the final architecture |

**BatchNorm caveat (B1, A5).** Multires training uses tight crops at 64 to 256 px with a lot of white background and a batch of only 8, so running statistics can drift from what inference sees. If that happens, drop norms entirely (zero-initialise the last conv in each block, keep the skip paths) or use a conv-only block with a slightly lower learning rate. The fusion win is kept either way.

**Decision rule for B1.** Sum the norm, reshape and elementwise layer times from the profile. Above 25% of the network: do B1. Below 10%: skip it and go straight to B3.

**B3 risks.** Silhouettes, alpha and thin structures are the likely failure points. A light full-resolution head for alpha and depth is the fallback if they degrade.

### 3.3 Already in place (for reference)

- CUDA warp kernels, about 35 to 45x faster than the PyTorch warp.
- TensorRT strongly typed fp16 engine with CUDA graph replay.
- Dynamic resolution (32 to 256 px) and per-object LOD in scene mode.
- Sprite cache, pass budget and render-on-demand in scene mode (implemented, not yet benchmarked).
- Training side: `gpuzstd` GPU-resident data, `--compile`, EMA, optional `--cuda_graph` (not usable together with `--multires`, so the real runs did not use it).

## 4. Stacked estimate

Gains do not multiply cleanly, but a reasonable stack is:

| Stack | Network time (estimate) | Frame GPU time (estimate) |
|---|---|---|
| Today | 2.30 ms | 2.25 to 2.43 ms |
| B1 (BN fusion) | 1.6 to 2.2 ms | 1.7 to 2.3 ms |
| B1 + B2 (stride-2 stem) | 1.2 to 1.6 ms | 1.3 to 1.7 ms |
| B1 + B2 + B3 (half-res heads) | 0.4 to 0.7 ms | 0.55 to 0.85 ms |
| plus FP8 / QAT | 0.3 to 0.5 ms | 0.45 to 0.65 ms |

Small kernels run less efficiently, so I would plan for **0.6 to 0.9 ms total GPU time**, with sub-ms likely but not guaranteed.

**Wall time versus GPU time.** Today wall is 2.48 ms against 2.25 ms GPU. Below 1 ms the launch gaps, compose and read-back start to matter, so the CUDA graph should cover the whole frame including compose.

## 5. Different model families

When the question was whether a fundamentally different model type could reach sub-ms, the answer split as follows.

| Approach | Estimated GPU ms at 256 px | Quality expectation | Main catch |
|---|---|---|---|
| **Feed-forward Gaussian / surfel splatting** (pixelSplat, MVSplat, LGM, GS-LRM family) | 0.3 to 0.8 (100 to 300k Gaussians, sort-bound) | Possibly near 26 dB because geometry is exact | Needs a custom CUDA splat rasteriser outputting rgb, normal, depth and alpha |
| Tiny blend net on the warp (about 3 convs, 16 ch, 128 px) | 0.2 to 0.4 | Between 21.95 dB and 26 dB | Weak hole filling and occlusion handling |
| Per-asset 3D Gaussians | 0.2 to 0.5 | Likely above 26 dB on dense 118-view assets | Minutes of optimisation per asset; loses the no-per-asset-training property |
| `co3signature` style (code to decoder) | no better than about 10 ms eager today | 14.19 dB | Not a route to sub-ms |
| Triplane / LRM decoders, neural light fields | slower than current | n/a | Need an MLP per ray sample |

**Why feed-forward Gaussians fit this project unusually well:**

- The network runs once at asset load (which already takes about 446 ms) and is cached. Per frame there is no network, only project, sort and alpha-blend.
- Ground-truth depth and normals exist for all roughly 118 views, so Gaussian positions come from unprojecting depth rather than being learned. The network only predicts per-pixel appearance parameters (opacity, scale, colour offset, normal).
- With 118 views little is hidden from every source, so the hole filling that makes the current U-Net expensive mostly disappears.

**Cheap prototype before committing:** unproject the ground-truth depth into surfels with fixed size and opacity, splat them, and measure both ms and `psnr_fg` against the 21.95 dB warp-blend baseline. If that crude version already runs in under 1 ms and reaches about 22 dB, the learned parameters only need to add the last few dB. Raw count (118 views at 128 px is about 1.9M Gaussians) is too high, so hemisphere culling toward the target view plus downsampling or pruning is part of the prototype.

## 6. Evaluation protocol

To keep comparisons honest:

- **Quality bar:** `psnr_fg` of at least 25.7 dB on the same held-out split (`asset17`, `asset21`, `asset28`), compared with 26.03 dB at step 50,000.
- **Noise:** the 26 dB figure comes from 3 assets and one seed, so differences under about 0.3 dB are inside the noise. Use at least 2 seeds, and report IoU, depth L1 and normal error as well, since the half-res heads can hurt silhouettes without moving PSNR much.
- **Speed:** report GPU ms and wall ms from `impostor_trt bench` with identical engine settings (dynamic engine, 256 px, CUDA graph, `asset17`), plus the per-stage table.
- **Parity:** run `impostor_trt check` against a frozen PyTorch frame after every export; it must PASS (above 35 dB composited PSNR).
- **Selftest:** run `--mode selftest` after every model change.
- **Fair baselines:** compare against the non-learned warp blend (21.95 dB) in every table, as the README requires.

## 7. Recommended order of work

**Phase 0: measure (hours)**
1. Run `impostor_trt bench` with the existing dynamic engine at 128 px, to see how much of the 2.25 ms is plain resolution.
2. Profile the engine per layer (`trtexec --loadEngine=... --dumpProfile --separateProfileRun`, or build with detailed profiling verbosity). Sum norm, reshape and elementwise time, apply the decision rule in 3.2.
3. Record the wall-versus-GPU gap so the sub-ms target is judged on the right number.

**Phase 1: student architecture (one to two days)**
1. Add a student variant of `ImpostorNet` in `train_neural_impostor.py`: stride-2 stem, half-res weight and residual heads, BatchNorm (or no norm), with full-resolution compose against the warp output.
2. Distil from `co1impostor_s50k_a60_r2`.
3. Extend the exporter (`impostor_trt/tools/export_onnx.py`, `archs.py`) and the runtime compose kernel in `kernels.cu` for the upsampled weights. Re-verify with `check`.

**Phase 2: quantisation**
1. FP8 post-training quantisation of the student, measure.
2. QAT only if the regression outputs (normal, depth) degrade.

**Phase 3: runtime**
1. Extend the CUDA graph to cover compose and read-back.
2. Batch several objects per engine call in scene mode and benchmark scene mode, which is still unmeasured.

**In parallel (optional): the surfel prototype from section 5.** It is independent of the U-Net work and answers whether a no-network-per-frame design is worth a full effort.

## 8. Risks and open questions

- **Memory-bound hypothesis unverified.** Everything in B1 depends on it. Phase 0 settles it.
- **Half-res heads versus silhouettes and thin structures.** Likely the main quality cost; the fallback is a light full-res alpha and depth head.
- **Efficiency at small sizes.** Narrow convs at 128 px may not scale down as cleanly as MAC counts suggest, so real gains may land below the estimates.
- **Validation is thin.** Three held-out assets and one seed; the README's planned benchmark section (12.8) would make these decisions more reliable.
- **Model 2 and Model 3 are not covered by these numbers.** Model 2 shares the warp path and would benefit from the same changes, but its runtime benchmark is still work in progress.
- **Gaussian route changes the product.** Per-asset 3DGS gives up instant new assets; feed-forward Gaussians keep them but need a new rasteriser in the runtime.
