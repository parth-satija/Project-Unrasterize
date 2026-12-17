#!/usr/bin/env python3
r"""
export_fu9.py - Fu9 silmask checkpoint (train_silmask.py) -> ONNX + <name>.meta.json for the Rust/TensorRT runner.

    x       [1,7,H,H]  warped mask, depth - 2.5, 3 per-source masks, their count / 3, step 1 baseline (built by k_fu9_input / k_fu9_blur)
    logits  [1,1,H,H]  the silhouette is the level 0 contour (drawn by k_fu9_draw)

    python tools\export_fu9.py --ckpt ..\runs\silmask\<checkpoint>.pt --out engines\fu9_fp16.onnx
    cargo run --release -- build --onnx engines\fu9_fp16.onnx --engine engines\fu9_fp16.engine
    cargo run --release -- run   --engine engines\fu9_fp16.engine
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archs  # noqa: E402

K = 3


def run(a, ck_path, ck, sd, cfg, split, calib):
    """Called by export_onnx.py (and by main() below). `a` carries: out, precision, opset, res, k, dynamic, device, weights."""
    T = archs.impostor_module()
    S = archs.silmask_module()
    src_res = int(cfg.get("resolution", 256))
    if a.precision == "int8":
        raise SystemExit("export_fu9: --precision int8 is not supported for Fu9 silmask")
    if a.dynamic:
        raise SystemExit("export_fu9: --dynamic is not supported for Fu9 silmask")
    if a.k != K:
        print(f"[warn] K={a.k} ignored: Fu9 silmask always uses {K} source views")
    if a.res and {int(r) for r in str(a.res).split(",") if r.strip()} != {src_res}:
        raise SystemExit(f"export_fu9: Fu9 silmask runs at the source resolution only ({src_res}px); --res {a.res} is not possible")

    sh = archs.shapes_of("fu9", sd)
    level = float(cfg.get("level", 0.6))
    net = S.SilMaskNet(sh["widths"], sh["full_ch"], level, float(cfg.get("base_slope", 8.0)))
    net.load_state_dict(sd)
    half = a.precision == "fp16"
    dev = torch.device(a.device)
    net = (net.half() if half else net.float()).to(dev).eval()
    x = torch.zeros(1, S.N_CH, src_res, src_res, device=dev, dtype=torch.float16 if half else torch.float32)

    out = Path(str(a.out).replace("{res}", str(src_res)))
    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        kw = dict(input_names=["x"], output_names=["logits"], opset_version=a.opset, do_constant_folding=True)
        try:
            torch.onnx.export(net, (x,), str(out), dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(net, (x,), str(out), **kw)
    print(f"[export] {out} ({out.stat().st_size / 1e6:.2f} MB), precision {a.precision}, {src_res}px")

    fov = math.radians(cfg["fov_deg"]) if cfg.get("fov_deg") else T.fov_default()
    best = ck.get("best")
    meta = dict(res=src_res, src_res=src_res, fov_rad=fov, vis_tol=float(cfg.get("vis_tol", 0.04)), k=K,
                dynamic=False, res_min=src_res, res_max=src_res, bg=[0.0, 0.0, 0.0],
                arch="fu9", has_depth=False, signature_dim=0, fast=False, multires=False, model_type="standard", res_set=[], p_loose=0.0,
                ckpt=ck_path.name, ckpt_path=str(ck_path), weights=a.weights, precision=a.precision, step=ck.get("step"),
                best_val_psnr=None, best_val_f1_2px=float(best) if best is not None and float(best) > -1e8 else None, split=split,
                fu9=dict(erode=int(cfg.get("erode", 2)), blur=float(cfg.get("blur", 1.0)), level=level))
    mp = out.with_suffix(".meta.json")
    json.dump(meta, open(mp, "w"), indent=1)
    print(f"[export] {mp}")
    print("[export] done")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "engines" / "fu9_fp16.onnx"))
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--res", default=None)
    ap.add_argument("--calib_dir", default=None)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.k, a.dynamic = K, False

    import export_onnx as E
    ck_path = Path(a.ckpt)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    cfg = ck.get("args", {}) or {}
    sd = ck["model" if a.weights == "raw" else "ema"]
    if archs.detect_arch(sd) != "fu9":
        raise SystemExit(f"export_fu9: {ck_path.name} is not a Fu9 silmask checkpoint")
    calib = Path(a.calib_dir) if a.calib_dir else next(
        (c for c in (ck_path.parent / "calib_cache", archs.PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
    return run(a, ck_path, ck, sd, cfg, E.split_labels(calib, cfg) if calib else {}, calib)


if __name__ == "__main__":
    sys.exit(main())
