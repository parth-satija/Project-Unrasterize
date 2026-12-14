#!/usr/bin/env python3
r"""
export_fu7.py - Fu7Functest checkpoint (train_fu7functest.py) -> ONNX + <name>.meta.json + baked curve points for the Rust/TensorRT runner.

Fu7Functest is the curve-only pilot of Co6Funcnet: it works on POINTS sampled along the visible curves of K source views, not on pixels.
The runner does the non-learned part on the GPU (project the points through the target camera, test them against the warped depth,
build 24 features per point: `k_fu7_features` in kernels.cu, a port of `build_inputs`) and runs only the learned part in TensorRT:

    x     [1,N,24]  per-point features (masked by validity)
    xy    [1,N,2]   projected position in the target frame, frame units (1 = half the frame)
    valid [1,N]     1 = the point is a real, in-frame point
    ->  dl [1,N]    gate logit residual (the runner adds the prior 4 * (keep0 - 0.5), so step 0 of training is baseline 3)
        off [1,N,2] 2D offset in frame units (already tanh-bounded by max_off)

N = K * ceil(pts / src_stride) [+ ceil(skel_pts / skel_stride) for variant B]; K is always 3.

The coarse-grid pooling of the PyTorch model is a scatter_add; here it is a one-hot MATMUL (identical maths, and no ScatterElements node,
which TensorRT builds are fussy about). The wrapper is checked against the original `Fu7Net.forward` on random inputs before exporting.

Besides the ONNX this writes, into <out folder>/fu7_points/, one `<asset>.fu7pts` per asset: the resampled curve points the model reads
(same resampling and cache as training: `train_fu7functest.asset_points`), in the view order of the .gzc cache. Assets whose curves failed
the alignment gate, or whose calibration was flagged, get none and cannot be shown.

    cd D:\project\impostor_trt
    python tools\export_fu7.py --ckpt ..\runs\fu7functest\ckpt_best.pt --out engines\fu7_fp16.onnx
    cargo run --release -- build --onnx engines\fu7_fp16.onnx --engine engines\fu7_fp16.engine
    cargo run --release -- run   --engine engines\fu7_fp16.engine

(export_onnx.py hands Fu7Functest checkpoints to this module, so the GUI does all of this when you pick one.)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]            # D:\project
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.modules.setdefault("training_controller", None)      # never talk to the training controller
import archs  # noqa: E402

F_IN = 24                                                 # features per point (kernels.cu FU7_F_IN): 4 curve-type one-hots since the "interior" type
K = 3


class WrapFu7(torch.nn.Module):
    """Fu7Net.forward as an export graph: (x, xy, valid) -> (dl, off). Same maths as the original (checked in `check_wrapper`), with the
    scatter_add pooling written as a one-hot matmul and explicit dtype casts so it also works in a pure-half network."""

    def __init__(self, net, grid: int, max_off: float, half: bool):
        super().__init__()
        self.net, self.g, self.max_off, self.half = net, int(grid), float(max_off), half
        self.register_buffer("cells", torch.arange(self.g * self.g, dtype=torch.float32).view(1, 1, -1), persistent=False)

    def encode(self, x, xy, valid):
        """The shared front half (point MLP, coarse-grid pooling, conv context, per-point sample + global max): returns (f, samp, gmax, v) with the
        head input being cat([f, samp, gmax]). Fu8Curves reuses it (tools/export_fu8.py): its encoder IS Fu7Net's."""
        net, g, c = self.net, self.g, self.net.c
        if not self.half:
            x, xy, valid = x.float(), xy.float(), valid.float()
        v = valid > 0.5
        vf = v.float()
        f = net.mlp(x)                                                  # [1,N,c]
        fv = f.float() * vf.unsqueeze(-1)
        xyf = xy.float()
        ix = torch.floor((xyf[..., 0] * 0.5 + 0.5) * g).clamp(0, g - 1)
        iy = torch.floor((0.5 - xyf[..., 1] * 0.5) * g).clamp(0, g - 1)
        cell = (iy * g + ix).unsqueeze(-1)                              # [1,N,1], exact integers in fp32
        oh = (cell == self.cells).float() * vf.unsqueeze(-1)            # [1,N,G]: one-hot cell of every valid point
        grid = torch.matmul(oh.transpose(1, 2), fv)                     # [1,G,c] sum of the point features per cell
        cnt = oh.sum(1)                                                 # [1,G]
        grid = (grid / cnt.clamp_min(1.0).unsqueeze(-1)).transpose(1, 2).reshape(1, c, g, g)
        gf = net.conv(grid.to(f.dtype)).float()
        gxy = torch.stack([xyf[..., 0], -xyf[..., 1]], -1).unsqueeze(2)
        samp = F.grid_sample(gf, gxy, mode="bilinear", padding_mode="border", align_corners=False)[..., 0].transpose(1, 2)
        gmax = fv.masked_fill(~v.unsqueeze(-1), -10.0).amax(1, keepdim=True).clamp_min(-10.0).expand(-1, x.shape[1], -1)
        return f, samp, gmax, v

    def forward(self, x, xy, valid):
        net = self.net
        f, samp, gmax, _ = self.encode(x, xy, valid)
        h = net.head(torch.cat([f.float(), samp, gmax], -1).to(f.dtype)).float()
        return h[..., 0].half(), (torch.tanh(h[..., 1:3]) * self.max_off).half()


def make_inputs(n, dev, seed=0):
    g = torch.Generator().manual_seed(seed)
    valid = (torch.rand(1, n, generator=g) > 0.25)
    x = torch.randn(1, n, F_IN, generator=g) * valid.unsqueeze(-1)
    xy = (torch.rand(1, n, 2, generator=g) * 2 - 1) * 1.2             # some points fall outside the frame, like real invalid ones
    return x.to(dev), xy.to(dev), valid.to(dev)


@torch.no_grad()
def check_wrapper(net, grid, max_off, n):
    """The export graph must equal Fu7Net.forward (fp32, CPU). Always runs: a wrong rewrite would otherwise only show up as bad curves."""
    net = net.float().cpu().eval()
    x, xy, valid = make_inputs(n, "cpu")
    # both models see the SAME fp16-representable inputs: rounding only one side would flip points across grid-cell borders (cells hold
    # 1-2 points, so one flip changes the pooled context a lot) and measure that instead of the graph rewrite
    x, xy = x.half().float(), xy.half().float()
    dl0, off0 = net(x, xy, valid)
    dl1, off1 = WrapFu7(net, grid, max_off, half=False)(x.half(), xy.half(), valid.half())
    e_dl = float((dl0 - dl1.float()).abs().max() / (dl0.abs().max() + 1e-6))
    e_off = float((off0 - off1.float()).abs().max() / (off0.abs().max() + 1e-6))
    print(f"[check] export wrapper vs Fu7Net.forward (fp32): gate residual rel. err {e_dl:.2e}, offset rel. err {e_off:.2e}")
    if max(e_dl, e_off) > 0.02:
        raise SystemExit("export_fu7: the export wrapper does not reproduce Fu7Net.forward (rel. error above 2%); do not use this ONNX")


def write_fu7pts(path, ids, pts, P, Psk):
    """Binary layout read by crates/unr-gpu/src/pipeline/fu7.rs (see its module comment)."""
    n = int(len(ids))
    if pts["pos"].shape[:2] != (n, P) or pts["sk_pos"].shape[0] != Psk:
        raise RuntimeError(f"{path.name}: point arrays are {pts['pos'].shape} / {pts['sk_pos'].shape}, expected ({n}, {P}) / ({Psk},)")
    cols = [(pts["pos"], "<f4"), (pts["tan"], "<f4"), (pts["typ"], "u1"), (pts["vis"], "u1"), (pts["corner"], "u1"), (pts["valid"], "u1"),
            (pts["cid"], "<i4"), (pts["sk_pos"], "<f4"), (pts["sk_tan"], "<f4"), (pts["sk_typ"], "u1"), (pts["sk_valid"], "u1"), (pts["sk_cid"], "<i4")]
    with open(path, "wb") as f:
        f.write(b"FU7P")
        f.write(struct.pack("<IIII", 1, n, P, Psk))
        f.write(np.asarray(ids).astype("<i4").tobytes())
        for arr, dt in cols:
            f.write(np.ascontiguousarray(arr).astype(dt).tobytes())


def bake_points(ck_path, cfg, data_root, calib, out_dir):
    """Resamples the curves of every usable asset exactly like training (and re-uses the training run's curve_cache when it is there)."""
    FU = archs.fu7_module()
    c = FU.parse_args([])
    skip = {"data_root", "out_dir", "calib_dir", "curve_cache", "mode", "resume", "resume_from", "cache_dir"}
    for k, v in cfg.items():
        if k not in skip and hasattr(c, k):
            setattr(c, k, v)
    c.mode = "validate"
    # Where the curves are: the data root the model was TRAINED on (stored in the checkpoint) first, then the one given here. The GUI
    # passes no --data_root and the checkpoint may sit anywhere (D:\project\models), so the default alone is often the wrong folder.
    # The stored path is a WSL path when training ran in WSL (/mnt/d/project/assets3): translate it when running on Windows.
    def winpath(s):
        s = str(s)
        if os.name == "nt" and len(s) > 7 and s.startswith("/mnt/") and s[6] == "/" and s[5].isalpha():
            return s[5].upper() + ":\\" + s[7:].replace("/", "\\")
        return s

    roots = [winpath(r) for r in (cfg.get("data_root"), data_root) if r]
    pick = None
    for r in roots:
        rp = Path(r)
        if rp.is_dir() and any(rp.glob("*/curves_report.json")):
            pick = rp
            break
    if pick is None:
        raise SystemExit("export_fu7: no folder with curves_report.json files among " + ", ".join(roots)
                         + ". Pass --data_root <the folder you trained on> (the one with asset*/curves.npz).")
    print(f"[points] curves from {pick}")
    c.data_root = str(pick)
    # own caches next to the checkpoint: never write into the training run's folder (a different mtime would invalidate ITS cache)
    c.out_dir = str(ck_path.parent)
    c.calib_dir = str(calib) if calib else None
    c.curve_cache = str(ck_path.parent / "curve_cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    done, skipped = [], []
    for asset in FU.build_assets(c):
        if not (asset.ok or cfg.get("no_filter")):
            skipped.append((asset.name, "calibration flagged"))
            continue
        if not FU.curves_ok(asset):
            skipped.append((asset.name, "curves: " + FU.curves_status(asset)))
            continue
        try:
            plan = FU.co1.AssetPlan(asset, c)
            pts = FU.asset_points(asset, plan, c)
            ids = np.asarray(asset.ids)[plan.kept]
            write_fu7pts(out_dir / f"{asset.name}.fu7pts", ids, pts, int(c.pts), int(c.skel_pts))
            done.append(asset.name)
        except Exception as e:  # noqa - one bad asset must not stop the export; it is reported and left out
            skipped.append((asset.name, f"{type(e).__name__}: {str(e)[:160]}"))
    print(f"[points] baked curve points for {len(done)} assets into {out_dir}")
    for n, why in skipped:
        print(f"[points] skipped {n}: {why}")
    if not done:
        from collections import Counter
        why = Counter(w.split(":")[0] if w.startswith("calibration") else w for _, w in skipped)
        raise SystemExit("export_fu7: no asset has usable curves. Reasons: " + "; ".join(f"{n}x {w}" for w, n in why.most_common(4))
                         + f" (data root {c.data_root}, calibration cache {c.calib_dir})")
    return done


def run(a, ck_path, ck, sd, cfg, split, calib):
    """Called by export_onnx.py (and by main() below). `a` carries: out, precision, opset, res, k, dynamic, device, data_root, no_verify, weights."""
    T = archs.impostor_module()
    FU = archs.fu7_module()
    sh = archs.shapes_of("fu7", sd)
    src_res = int(cfg.get("resolution", 256))
    if a.precision == "int8":
        raise SystemExit("export_fu7: --precision int8 is not supported for Fu7Functest")
    if a.dynamic:
        raise SystemExit("export_fu7: --dynamic does not apply to Fu7Functest (its visibility test reads the full-frame warped depth)")
    if a.k != 3:
        print(f"[warn] K={a.k} ignored: Fu7Functest always uses the 3 views of the spherical Delaunay triangle")
    if a.res and {int(r) for r in str(a.res).split(",") if r.strip()} != {src_res}:
        raise SystemExit(f"export_fu7: Fu7Functest runs at the source resolution only ({src_res}px); --res {a.res} is not possible")
    if sh["f_in"] != F_IN:
        old = " (a checkpoint from before the 4th curve type 'interior' was added; it needs the older runner)" if sh["f_in"] == 23 else ""
        raise SystemExit(f"export_fu7: the checkpoint takes {sh['f_in']} features per point but the runner builds {F_IN}{old}; "
                         "if the training script changed again, update build_inputs' port k_fu7_features (kernels.cu) and F_IN here and in fu7.rs")

    variant = str(cfg.get("variant", "A"))
    pts, S = int(cfg.get("pts", 1024)), int(cfg.get("src_stride", 2))
    skel_pts, Q = int(cfg.get("skel_pts", 1024)), int(cfg.get("skel_stride", 2))
    grid, max_off = int(cfg.get("grid", 32)), float(cfg.get("max_off", 0.05))
    per_view = len(range(0, pts, S))
    n_skel = len(range(0, skel_pts, Q)) if variant == "B" else 0
    N = K * per_view + n_skel
    fov = math.radians(cfg["fov_deg"]) if cfg.get("fov_deg") else T.fov_default()
    print(f"[export] {ck_path.name}: Fu7Functest variant {variant}, base {sh['base']}, grid {grid}, max_off {max_off}, source {src_res}px, "
          f"{N} points per frame ({K} x {per_view}{f' + {n_skel} skeleton' if n_skel else ''}), {a.precision}")

    net = FU.Fu7Net(sh["f_in"], sh["base"], grid, max_off)
    net.load_state_dict(sd)
    net.eval()
    check_wrapper(net, grid, max_off, N)

    half = a.precision == "fp16"
    dev = torch.device(a.device)
    net = (net.half() if half else net.float()).to(dev)
    wrap = WrapFu7(net, grid, max_off, half).to(dev).eval()
    x, xy, valid = make_inputs(N, dev)
    args = (x.half(), xy.half(), valid.half())

    out = Path(str(a.out).replace("{res}", str(src_res)))
    out.parent.mkdir(parents=True, exist_ok=True)
    names_in, names_out = ["x", "xy", "valid"], ["dl", "off"]
    with torch.no_grad():
        ref = wrap(*args)
        kw = dict(input_names=names_in, output_names=names_out, opset_version=a.opset, do_constant_folding=True)
        try:
            torch.onnx.export(wrap, args, str(out), dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(wrap, args, str(out), **kw)
    print(f"[export] {out} ({out.stat().st_size / 1e6:.2f} MB), precision {a.precision}, {N} points")

    if not a.no_verify:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            got = sess.run(None, {n: t.cpu().numpy() for n, t in zip(names_in, args)})
            for n, g_, r_ in zip(names_out, got, ref):
                print(f"[verify] onnxruntime vs torch  {n:4s} max|d| = {np.abs(g_.astype(np.float32) - r_.cpu().numpy().astype(np.float32)).max():.4f}")
        except ImportError:
            print("[verify] skipped (pip install onnxruntime to compare the ONNX graph with PyTorch)")
        except Exception as e:  # noqa - ONNX Runtime's CPU provider may lack an fp16 kernel; the engine build is the real test
            print(f"[verify] skipped: onnxruntime could not run the graph ({type(e).__name__}: {str(e)[:200]})")

    pdir = out.parent / "fu7_points"
    names = bake_points(ck_path, cfg, a.data_root, calib, pdir)

    best = ck.get("best")
    meta = dict(res=src_res, src_res=src_res, fov_rad=fov, vis_tol=float(cfg.get("vis_tol", 0.04)), k=K,
                dynamic=False, res_min=src_res, res_max=src_res, bg=[0.0, 0.0, 0.0],
                arch="fu7", has_depth=False, signature_dim=0, fast=False, multires=False, model_type="standard", res_set=[], p_loose=0.0,
                ckpt=ck_path.name, ckpt_path=str(ck_path), weights=a.weights, precision=a.precision, step=ck.get("step"),
                best_val_psnr=None, best_val_f1_2px=float(best) if best is not None and float(best) > -1e8 else None, split=split,
                fu7=dict(points_dir="fu7_points", pts=pts, src_stride=S, skel_pts=skel_pts, skel_stride=Q, variant=variant, grid=grid,
                         max_off=max_off, n_points=N, f_in=F_IN, assets=names))
    mp = out.with_suffix(".meta.json")
    json.dump(meta, open(mp, "w"), indent=1)
    print(f"[export] {mp}  (held-out: {sorted(n for n, s in split.items() if s == 'VAL')})")
    print("[export] done")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(PROJECT / "runs" / "fu7functest" / "ckpt_best.pt"))
    ap.add_argument("--weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "engines" / "fu7_fp16.onnx"))
    ap.add_argument("--precision", choices=["fp16", "fp32"], default="fp16")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--calib_dir", default=None)
    ap.add_argument("--data_root", default=str(PROJECT / "assets2"))
    ap.add_argument("--no_verify", action="store_true")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    a.res, a.k, a.dynamic = None, 3, False
    ck_path = Path(a.ckpt)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    cfg = ck.get("args", {}) or {}
    sd = ck["model" if a.weights == "raw" else "ema"]
    if archs.detect_arch(sd) != "fu7":
        raise SystemExit(f"export_fu7: {ck_path.name} is not a Fu7Functest checkpoint")
    import export_onnx as EO  # noqa: E402  (split_labels: the same train / held-out split as the other models)
    calib = Path(a.calib_dir) if a.calib_dir else next((c for c in (ck_path.parent / "calib_cache", PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
    return run(a, ck_path, ck, sd, cfg, EO.split_labels(calib, cfg) if calib else {}, calib)


if __name__ == "__main__":
    sys.exit(main())
