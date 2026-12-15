# Project Unrasterize: neural view synthesis of 3D assets

Train small neural networks that render a 3D object **from any camera direction without a mesh, a texture or a rasterizer**, and run them live on a GPU with a Rust + TensorRT + CUDA engine.

The networks learn from multi-view renders of an asset (RGB, world normals, z-depth, mask, camera pose) and produce a **G-buffer** for a new camera: `rgb`, world-space `normal`, `alpha` and `depth`.

**Full documentation: https://parth-satija.github.io/Project-Unrasterize**

This README is only an overview and a map of the docs. Architecture details, training instructions, results and the rest live on the website.

> **Status:** active research project. No component is final, and anything not yet measured is marked WIP in the docs.

## Pipeline at a glance

```
Blender renders -> validate / calibrate -> .gzc GPU cache -> train (PyTorch) -> checkpoint (.pt)
                                                                   |
        export_onnx.py -> ONNX -> TensorRT engine -> Rust viewer / GUI / scene mode
```

## Models

| ID | Idea | Status |
|---|---|---|
| `co1impostor` | One U-Net that blends warped source views | Trained, exported, runs in the Rust runtime |
| `co2texgeo` | Encoder + asset signature + texture and geometry decoders (still warp-fed) | Trained, exported, runtime benchmarked |
| `co3signature` | Signature-only compositor, no warp (secondary direction) | Training in development |
| `co6funcnet` | Warp model extended with exact curve sets for sharper edges (primary direction) | Design only |
| `fu7functest` | Curve-only viability test for `co6funcnet` | Implemented, edge quality not yet reported |
| `re4edge`, `re5detail` | Refinement stages for sharper output above 256 px | Design only |

Checkpoints are named `<model ID>_s<steps>k_a<assets>_r<revision>`, for example `co1impostor_s50k_a60_r2`.

## Repository layout

| Path | Contents |
|---|---|
| `train_neural_impostor.py` | Model 1 plus the shared library (data, warp, losses, training helpers) |
| `train_neural_texture_geometry.py` | Model 2 |
| `train_neural_texture_geometry_signature.py` | Model 3 |
| `convert_gpu_cache.py`, `gzc_format.py`, `gpu_zstd_data.py` | `.gzc` GPU cache and data-loading modes |
| `objaverse_curator.py`, `blender_render_asset.py`, `repair_renders.py` | Asset selection and rendering |
| `cuda_graph_step.py` | Optional CUDA-graph training step |
| `test_neural_impostor.py`, `view_*.py` | Python viewers and metric reports |
| `impostor_trt/` | Rust GUI, viewer and scene mode, CUDA kernels, TensorRT shim, ONNX export tools |
| `models/` | Exported checkpoints |
| `assets2/`, `gpu_cache/`, `runs/` | Renders, cache files, training output |
| `docs/`, `site/` | Documentation sources and the website build |

## Documentation structure

Each section below is a folder under `docs/` and a section of the [documentation website](https://parth-satija.github.io/Project-Unrasterize).

| Docs section | What it covers |
|---|---|
| `overview/` | Introduction, project status, comparison with NeRF and 3D Gaussian Splatting, what is in the box |
| `getting-started/`, `setup/` | Hardware, Python and Rust prerequisites, first-run checklist |
| `core-concepts/` | Dataset on disk, camera model, leave-one-out task, calibration, the warp, output contract |
| `data-pipeline/` | Generating and repairing renders, train/val split, loading modes, `.gzc` format |
| `models/` | The three model architectures, losses, metrics, training loop, CLI reference |
| `asset-signature/` | Secondary direction: the asset signature model |
| `refinement-stages/` | Engineering direction: `re4edge` and `re5detail` |
| `co6funcnet/` | Primary direction: the function-set model and `fu7functest` |
| `training/` | End-to-end training workflows |
| `rust-gui/` | The Rust GUI, controls, scene mode, settings |
| `rust-engine/` | The Rust + TensorRT + CUDA + ONNX inference engine |
| `verification/` | Verifying the Rust port, benchmarking, troubleshooting |
| `benchmarks/`, `results/` | Benchmark timings and validation results |
| `guides/`, `reference/` | How-to guides, glossary and reference material |
| `assets/` | Images and figures used by the docs |

## Quick start

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_neural_impostor.py --help
```

Requires an NVIDIA GPU. For the Rust runtime prerequisites, data locations and the first-run checklist, see the Setup section of the docs.

## Demo videos

- [Scene representation (earlier version)](https://www.youtube.com/watch?v=mvlTu_DMaM8)
- [Single object rendered by Model 1](https://www.youtube.com/watch?v=E0vxXI5CKW4)

## Authorship

The research direction, model architectures and system design are the author's own. AI coding assistants helped write the code, and the documentation was generated with AI assistance from the source code and the author's results, then reviewed.

## Contact

Questions, feedback or collaboration ideas are welcome. You can reach the author at [parthsatija@icloud.com](mailto:parthsatija@icloud.com).

## License

See [LICENSE](LICENSE).
