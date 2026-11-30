# Model 3 (asset signature) in the TensorRT runner

`train_neural_texture_geometry_signature.py` trains `Compositor`: encoder -> per-asset signature -> FiLM decoder + upscaler.
The runner executes only the **decode** half. No warp, no source views, one fixed resolution (the checkpoint's output size).

| | warp models (impostor, texgeo) | signature model |
|---|---|---|
| engine inputs | feats, glob, vv, wrgb, wnrm | `signature [1,D]`, `view [1,16]` |
| engine outputs | rgb, nrm, alpha_logit (+depth) | rgb, nrm, alpha_logit, depth |
| per frame | clear, splat, close, warp, network | `k_view_vec` (16 threads), network |
| per asset | upload views | upload views (for the original/error panels) + upload the baked signature |
| compose, CUDA graph, viewer | shared | shared |

## Workflow

```
cd D:\project\impostor_trt
python tools\export_onnx.py --ckpt ..\runs\texture_geometry_signature\ckpt_best.pt --out engines\ema_k3_fp16_r256.onnx
cargo run --release -- build --onnx engines\ema_k3_fp16_r256.onnx --engine engines\ema_k3_fp16_r256.engine
cargo run --release -- view  --engine engines\ema_k3_fp16_r256.engine
```
(or just use the GUI: it detects the checkpoint as "Asset Signature" and does the same.)

The export writes, next to the ONNX: `.meta.json` and **`.signatures.json`** (one baked signature per asset). The runner
refuses to start without the latter. Signatures come from, in order: `--signatures FILE`, `<ckpt>.signatures.json`,
`asset_signatures.pt` (written by `--mode bake`). A file baked at a different training step than the checkpoint is rejected.
If none fits, the export bakes them itself (needs the renders: `--data_root`, default `..\assets2`; slow once; cached as
`<ckpt>.signatures.json`). Raw weights are refused: signatures are baked from EMA.

Parity check: `python tools\dump_reference.py --ckpt <ckpt> --asset <name> --az .. --el ..` then `cargo run --release -- check`.
For this model it compares the network outputs only (there are no warp features).

## Behaviour and limits

* The 16-d view vector uses the camera **direction** only; dolly distance has no effect (the model always renders as if the camera is 2.5 R away).
* Only baked assets are listed / reachable; assets the validator flagged are skipped at bake time.
* "Hold out" cannot apply: the baked signature averages all views of the asset, including the one shown.
* **Scene mode is not available** (refused in the UI and in `add_resident` / `render_scene`). It needs a per-object signature binding and a sprite
  camera pinned to the model's fixed 2.5 R; that was not validated, so it is left out rather than drawn wrongly.
* No dynamic shapes, no multires, K is meaningless (forced to 3 in the meta).
