#!/usr/bin/env python3
r"""
inspect_ckpt.py - tell the Rust GUI what a checkpoint is, without importing the training code (fast, torch only).

    python tools\inspect_ckpt.py runs\impostor\ckpt_best.pt     # one JSON line on stdout
    python tools\inspect_ckpt.py --env                          # which torch / CUDA this Python has

The GUI calls this when you pick a checkpoint. "multires" is True for checkpoints trained with
`train_neural_impostor.py --multires` (target camera at random resolutions with a tight per-asset crop).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import archs  # noqa: E402  (tools/archs.py: state-dict based, does not import the training code)


def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def parse_res_set(v):
    if v is None:
        return []
    if isinstance(v, str):
        v = v.split(",")
    out = []
    for x in v:
        try:
            out.append(int(str(x).strip()))
        except ValueError:
            pass
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?")
    ap.add_argument("--env", action="store_true")
    a = ap.parse_args()
    try:
        import torch
    except Exception as e:  # noqa
        emit({"ok": False, "error": f"cannot import torch: {e}"})
        return 0

    if a.env:
        cuda = bool(torch.cuda.is_available())
        emit({"ok": True, "python": sys.version.split()[0], "torch": torch.__version__, "cuda": cuda,
              "gpu": torch.cuda.get_device_name(0) if cuda else None,
              "onnxruntime": importlib.util.find_spec("onnxruntime") is not None})
        return 0

    if not a.ckpt:
        emit({"ok": False, "error": "no checkpoint given"})
        return 0
    try:
        ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa
        emit({"ok": False, "error": f"cannot read checkpoint: {type(e).__name__}: {e}"})
        return 0
    if not isinstance(ck, dict) or "ema" not in ck or "model" not in ck:
        keys = list(ck.keys())[:8] if isinstance(ck, dict) else type(ck).__name__
        emit({"ok": False, "error": f"not a neural impostor / texture-geometry / signature checkpoint (expected keys 'model' and 'ema', found {keys})"})
        return 0
    sd = ck["ema"]
    arch = archs.detect_arch(sd)
    if arch is None:
        emit({"ok": False, "error": "weights match none of ImpostorNet (in0.c.weight / h_view.weight), TextureGeometryNet "
                                    "(encoder.in0.c.weight / texture.h_view.weight / geometry.h_view.weight) or the signature Compositor "
                                    "(encoder.to_signature.weight / texture_decoder.fc.weight / geometry_engine.fc.weight / upscaler.to_rgbd.weight)"})
        return 0
    sh = archs.shapes_of(arch, sd)

    cfg = ck.get("args", {}) or {}
    # the signature model's output resolution is a property of its layers (decoder doublings x upscaler stages), not of the stored args
    res = int(sh["resolution"]) if arch == "signature" else int(cfg.get("resolution", 256))
    multires = bool(cfg.get("multires", False)) and arch != "signature"
    res_set = parse_res_set(cfg.get("res_set")) if multires else []
    best = ck.get("best")
    n_params = sum(int(v.numel()) for v in sd.values() if hasattr(v, "numel"))
    emit({
        "ok": True,
        "arch": arch,
        "arch_label": archs.ARCH_LABEL[arch],
        "has_depth": archs.default_depth(arch),
        "signature_dim": int(sh.get("signature_dim", 0)),
        "cond_dim": int(sh.get("cond_dim", 0)),
        "low_res": int(sh.get("low_res", 0)),
        "model_type": "multires" if multires else "standard",
        "multires": multires,
        "res_set": res_set,
        "p_loose": float(cfg.get("p_loose", 0.0)) if multires else 0.0,
        "resolution": res,
        "k_max": int(cfg.get("k_max", 3)),
        "base_ch": int(sh["base"]),
        "fast": bool(sh.get("fast", False)),
        "fov_deg": float(cfg["fov_deg"]) if cfg.get("fov_deg") else None,
        "step": int(ck["step"]) if ck.get("step") is not None else None,
        "best": float(best) if best is not None and float(best) > -1e8 else None,
        "params_m": n_params / 1e6,
        "size_mb": os.path.getsize(a.ckpt) / 1e6,
    })
    return 0


if __name__ == "__main__":
    sys.exit(main())
