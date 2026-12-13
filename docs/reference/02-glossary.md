---
title: Glossary
description: Terms used throughout the documentation.
---

# Glossary

| Term | Meaning |
|---|---|
| **Impostor** | An image-based stand-in for a 3D object, rendered from nearby views |
| **G-buffer** | Per-pixel `rgb`, world `normal`, `alpha`, `depth` |
| **R** | Per-asset scale recovered by calibration. Depth and positions are in R units; the camera is at 2.5 R |
| **Source / target view** | A real render used as input / the held-out real render used as ground truth |
| **Leave-one-out** | The target view is removed from the pool before sources are selected |
| **Spherical Delaunay / bracketing triangle** | The triangle of source directions containing the target direction on the unit sphere |
| **K** | Number of source views (3, or 6 with the opposite vertices) |
| **Warp** | The non-learned reprojection (splat, hole closing, backward sampling) that feeds Models 1 and 2 |
| **Hole slot** | The extra softmax weight that lets the network paint where no source sees the surface |
| **Signature** | Fixed-size asset code. A conditioning vector in Model 2; the only path from sources to output in Model 3 |
| **FiLM** | Feature-wise linear modulation: `x * (1 + scale) + shift`, with both predicted from a conditioning vector |
| **Multires / tight crop** | Training the target camera at several resolutions with a per-asset crop that tightly frames the object |
| **EMA** | Exponential moving average of the weights, used for validation, export and viewing |
| **`.gzc`** | The per-asset zstd container of the [GPU cache](../data-pipeline/03-gzc-cache.md) |
| **nvCOMP** | NVIDIA's GPU compression library, used to decode `.gzc` frames in `gpuzstd` mode |
| **Engine / plan** | A TensorRT serialized network, valid for one GPU and TensorRT version |
| **Strongly typed** | A TensorRT network whose precision comes from the ONNX element types |
| **Myelin / NVRTC** | TensorRT's graph compiler and its runtime kernel compiler, the source of the Blackwell build failures worked around in the export |
| **CUDA graph** | A captured sequence of GPU work launched with a single call |
| **LOD** | Level of detail: per-object network resolution in scene mode |
| **Curve set (function set)** | The per-view set of exact parametric curves (outline and major interior components) with edge types, persistent identities and visibility flags. Co6Funcnet takes it for the source views and predicts it for the target view |
| **Fu7Functest** | `fu7functest`: the small function-only model (curves in, curves out, no rgb) that tests whether Co6Funcnet is viable |
