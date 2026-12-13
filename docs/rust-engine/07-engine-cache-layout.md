---
title: Engine cache layout
description: Where built engines are stored and when they become invalid.
---

# Engine cache layout

```text
engines/
  <run>__<checkpoint>/ema_k3_fp16_r256.{onnx,engine,meta.json}     static, per target resolution
                      ema_k3_fp16_rdyn.{onnx,engine,meta.json}     dynamic resolution
                      ema_k3_fp32_r256.{onnx,meta.json}            fp32 reference ONNX (debugging)
  bisect/                                                          leftovers of tools\bisect_trt.py (safe to delete)
```

> [!IMPORTANT]
> An engine is valid only for the **GPU and TensorRT version** it was built with. The stamp records both. Rebuild after changing either, the checkpoint, or the precision. The [GUI](../rust-gui/01-the-workflow.md) does this automatically.
