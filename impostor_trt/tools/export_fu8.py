#!/usr/bin/env python3
r"""
export_fu8.py - Fu8Curves checkpoint (train_fu8curves.py) -> ONNX + <name>.meta.json + baked curve points for the Rust/TensorRT runner.

Fu8Curves is the curve-structured successor of Fu7Functest. Its input is the same (a fixed set of POINTS sampled along the visible curves of the
K = 3 source views, 24 features per point, built on the GPU by `k_fu7_features`) and its point head is the same too: it still decides, per point,
whether to keep it and where to move it, but only the STATIC curves (creases, material boundaries) are drawn from the points. The silhouette and
the interior contours are predicted as CURVES by a set decoder (learned slot queries + cross-attention over the points):

    x     [1,N,24]  per-point features (masked by validity)          (same as Fu7Functest, see export_fu7.py)
    xy    [1,N,2]   projected position in the target frame, frame units (1 = half the frame)
    valid [1,N]     1 = the point is a real, in-frame point
    ->  dl  [1,N]               gate logit residual of the point head (the runner adds the prior 4 * (keep0 - 0.5))
        off [1,N,2]             2D offset of the point head, frame units (tanh-bounded by max_off)
        ps  [1,n_sil]           presence logit of every silhouette slot            (a slot is drawn when its logit is > 0)
        ys  [1,n_sil,T,3]       T samples (x, y, depth) of the slot's CLOSED uniform cubic B-spline, x / y in frame units
        pi  [1,n_int]           presence logit of every interior slot
        yi  [1,n_int,T,3]       T samples of the slot's OPEN clamped cubic B-spline

The B-spline basis is a constant of the network (`B_sil`, `B_int`), so the samples come out of the engine ready to draw. T = --samples of training (48).

The coarse-grid pooling is exported as a one-hot MATMUL (export_fu7.WrapFu7.encode: identical maths, no ScatterElements node) and the decoder's
nn.MultiheadAttention layers are written as explicit matmuls + softmax with an additive key mask (the same maths, a predictable ONNX graph).
The wrapper is checked against the original `Fu8CurveNet.forward` on random inputs before exporting (all six outputs).

Besides the ONNX this writes `<out folder>/fu7_points/<asset>.fu7pts` (the same baked point files as Fu7Functest: same resampling as training) and
the meta file, whose `fu7` section (shared by both curve models) also carries n_sil, n_int and samples. arch is "fu8".

    cd D:\project\impostor_trt
    python tools\export_fu8.py --ckpt ..\runs\fu8curves\ckpt_best.pt --out engines\fu8_fp16.onnx
    cargo run --release -- build --onnx engines\fu8_fp16.onnx --engine engines\fu8_fp16.engine
    cargo run --release -- run   --engine engines\fu8_fp16.engine

(export_onnx.py hands Fu8Curves checkpoints to this module, so the GUI does all of this when you pick one.)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[2]            # D:\project
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.modules.setdefault("training_controller", None)      # never talk to the training controller
import archs  # noqa: E402
import export_fu7 as E7  # noqa: E402  (the shared input layout, the encoder half of the wrapper and the point baking)
from export_fu7 import F_IN, K  # noqa: E402

OUT_NAMES = ["dl", "off", "ps", "ys", "pi", "yi"]


def attention(mod, xq, xkv, add_mask):
    """nn.MultiheadAttention (batch_first, no dropout, no weights returned) as explicit matmuls. `add_mask` [1,1,1,Lk] is added to the scores
    (0 = keep, -1e4 = masked: the softmax runs in fp32, so a masked key gets exactly zero weight, like the -inf of key_padding_mask)."""
    E, H = mod.embed_dim, mod.num_heads
    d = E // H
    W, b = mod.in_proj_weight, mod.in_proj_bias
    B, Lq, _ = xq.shape
    Lk = xkv.shape[1]
    q = F.linear(xq, W[:E], b[:E]).reshape(B, Lq, H, d).transpose(1, 2)
    k = F.linear(xkv, W[E:2 * E], b[E:2 * E]).reshape(B, Lk, H, d).transpose(1, 2)
    v = F.linear(xkv, W[2 * E:], b[2 * E:]).reshape(B, Lk, H, d).transpose(1, 2)
    att = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(d))
    if add_mask is not None:
        att = att + add_mask
    att = torch.softmax(att.float(), -1).to(q.dtype)
    o = torch.matmul(att, v).transpose(1, 2).reshape(B, Lq, E)
    return F.linear(o, mod.out_proj.weight, mod.out_proj.bias)


def dec_layer(layer, q, mem, add_mask):
    """train_fu8curves.DecLayer.forward with the attention written out"""
    x = layer.n1(q)
    q = q + attention(layer.sa, x, x, None)
    q = q + attention(layer.ca, layer.n2(q), mem, add_mask)
    return q + layer.ff(layer.n3(q))


class WrapFu8(E7.WrapFu7):
    """Fu8CurveNet.forward as an export graph: (x, xy, valid) -> (dl, off, ps, ys, pi, yi). Same maths as the original (checked in
    `check_wrapper`), fp16 outputs like every engine of this runtime."""

    def __init__(self, net, cfg, half: bool, n_points: int):
        super().__init__(net, cfg.grid, cfg.max_off, half)
        self.cfg = cfg
        # the model never masks every key of a row: point 0 stays visible to the decoder (`kpm[:, 0] = False` in Fu8CurveNet.forward)
        self.register_buffer("first", (torch.arange(n_points) == 0).view(1, n_points), persistent=False)

    @staticmethod
    def curve(o, k, basis):
        """head output [1,J,1+3k] -> presence logit [1,J] and T samples [1,J,T,3] of the spline (Fu8CurveNet.forward.curve)"""
        o = o.float()
        J = o.shape[1]
        r = o[..., 1:].reshape(1, J, k, 3)
        ctrl = torch.cat([1.2 * torch.tanh(r[..., :2]), 2.5 + torch.tanh(r[..., 2:3])], -1)
        return o[..., 0], torch.matmul(basis.float(), ctrl)             # [T,K] @ [1,J,K,3] -> [1,J,T,3]

    def forward(self, x, xy, valid):
        net, cfg = self.net, self.cfg
        f, samp, gmax, v = self.encode(x, xy, valid)
        feat = torch.cat([f.float(), samp, gmax], -1).to(f.dtype)
        h = net.head(feat).float()
        dl, off = h[..., 0], torch.tanh(h[..., 1:3]) * self.max_off
        mem = net.kv(feat)
        add = (~(v | self.first)).to(mem.dtype).mul(-1e4).view(1, 1, 1, -1)
        q = net.q.unsqueeze(0).to(mem.dtype)
        for layer in net.dec:
            q = dec_layer(layer, q, mem, add)
        ns = cfg.n_sil
        ps, ys = self.curve(net.sil_head(q[:, :ns]), cfg.k_sil, net.B_sil)
        pi, yi = self.curve(net.int_head(q[:, ns:]), cfg.k_int, net.B_int)
        return dl.half(), off.half(), ps.half(), ys.half(), pi.half(), yi.half()


@torch.no_grad()
def check_wrapper(net, cfg, n):
    """The export graph must equal Fu8CurveNet.forward (fp32, CPU), all six outputs. Always runs."""
    net = net.float().cpu().eval()
    x, xy, valid = E7.make_inputs(n, "cpu")
    x, xy = x.half().float(), xy.half().float()                       # both sides see the same fp16-representable inputs (see export_fu7)
    ref = net(x, xy, valid)
    got = WrapFu8(net, cfg, half=False, n_points=n)(x.half(), xy.half(), valid.half())
    worst = 0.0
    msg = []
    for name, a, b in zip(OUT_NAMES, ref, got):
        e = float((a - b.float()).abs().max() / (a.abs().max() + 1e-6))
        msg.append(f"{name} {e:.2e}")
        worst = max(worst, e)
    print("[check] export wrapper vs Fu8CurveNet.forward (fp32), rel. err: " + ", ".join(msg))
    if worst > 0.02:
        raise SystemExit("export_fu8: the export wrapper does not reproduce Fu8CurveNet.forward (rel. error above 2%); do not use this ONNX")


def build_model(FU8, sh, cfg, sd):
    """Fu8CurveNet from the weights' shapes (slot count, decoder depth, control points, samples) and the checkpoint's args (grid, max_off,
    how the slots split into silhouette / interior)."""
    n_sil = int(cfg.get("n_sil", 6))
    n_int = int(sh["n_slots"]) - n_sil
    if n_int < 1:
        raise SystemExit(f"export_fu8: the checkpoint has {sh['n_slots']} slot queries but its args say n_sil={n_sil}; cannot split them")
    if int(cfg.get("n_int", n_int)) != n_int:
        print(f"[warn] args say n_int={cfg.get('n_int')} but the weights hold {sh['n_slots']} - {n_sil} = {n_int} interior slots; using {n_int}")
    samples = int(sh.get("samples") or cfg.get("samples", 48))
    mcfg = SimpleNamespace(base_ch=sh["base"], grid=int(cfg.get("grid", 32)), max_off=float(cfg.get("max_off", 0.05)), n_sil=n_sil, n_int=n_int,
                           k_sil=int(sh["k_sil"]), k_int=int(sh["k_int"]), samples=samples, layers=int(sh["layers"]))
    net = FU8.Fu8CurveNet(sh["f_in"], mcfg)
    missing, unexpected = net.load_state_dict(sd, strict=False)       # a size mismatch still raises; the constant spline bases may be absent
    bad = [k for k in missing if k not in ("B_sil", "B_int")] + list(unexpected)
    if bad:
        raise SystemExit("export_fu8: the checkpoint does not match Fu8CurveNet: " + ", ".join(bad[:6]))
    return net.eval(), mcfg


def run(a, ck_path, ck, sd, cfg, split, calib):
    """Called by export_onnx.py (and by main() below). `a` carries: out, precision, opset, res, k, dynamic, device, data_root, no_verify, weights."""
    T = archs.impostor_module()
    FU8 = archs.fu8_module()
    sh = archs.shapes_of("fu8", sd)
    src_res = int(cfg.get("resolution", 256))
    if a.precision == "int8":
        raise SystemExit("export_fu8: --precision int8 is not supported for Fu8Curves")
    if a.dynamic:
        raise SystemExit("export_fu8: --dynamic does not apply to Fu8Curves (its visibility test reads the full-frame warped depth)")
    if a.k != 3:
        print(f"[warn] K={a.k} ignored: Fu8Curves always uses the 3 views of the spherical Delaunay triangle")
    if a.res and {int(r) for r in str(a.res).split(",") if r.strip()} != {src_res}:
        raise SystemExit(f"export_fu8: Fu8Curves runs at the source resolution only ({src_res}px); --res {a.res} is not possible")
    if sh["f_in"] != F_IN:
        raise SystemExit(f"export_fu8: the checkpoint takes {sh['f_in']} features per point but the runner builds {F_IN}; if the training script changed "
                         "its inputs, update build_inputs' port k_fu7_features (kernels.cu) and F_IN in tools/export_fu7.py and pipeline/fu7.rs")

    variant = str(cfg.get("variant", "A"))
    pts, S = int(cfg.get("pts", 1024)), int(cfg.get("src_stride", 2))
    skel_pts, Q = int(cfg.get("skel_pts", 1024)), int(cfg.get("skel_stride", 2))
    per_view = len(range(0, pts, S))
    n_skel = len(range(0, skel_pts, Q)) if variant == "B" else 0
    N = K * per_view + n_skel
    fov = math.radians(cfg["fov_deg"]) if cfg.get("fov_deg") else T.fov_default()

    net, mcfg = build_model(FU8, sh, cfg, sd)
    print(f"[export] {ck_path.name}: Fu8Curves variant {variant}, base {sh['base']}, grid {mcfg.grid}, max_off {mcfg.max_off}, source {src_res}px, "
          f"{N} points per frame ({K} x {per_view}{f' + {n_skel} skeleton' if n_skel else ''}), "
          f"{mcfg.n_sil} silhouette slots (closed, {mcfg.k_sil} control points) + {mcfg.n_int} interior slots (open, {mcfg.k_int}), "
          f"{mcfg.samples} samples per curve, {mcfg.layers} decoder layers, {a.precision}")
    check_wrapper(net, mcfg, N)

    half = a.precision == "fp16"
    dev = torch.device(a.device)
    net = (net.half() if half else net.float()).to(dev)
    wrap = WrapFu8(net, mcfg, half, N).to(dev).eval()
    x, xy, valid = E7.make_inputs(N, dev)
    args = (x.half(), xy.half(), valid.half())

    out = Path(str(a.out).replace("{res}", str(src_res)))
    out.parent.mkdir(parents=True, exist_ok=True)
    names_in = ["x", "xy", "valid"]
    with torch.no_grad():
        ref = wrap(*args)
        kw = dict(input_names=names_in, output_names=OUT_NAMES, opset_version=a.opset, do_constant_folding=True)
        try:
            torch.onnx.export(wrap, args, str(out), dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(wrap, args, str(out), **kw)
    print(f"[export] {out} ({out.stat().st_size / 1e6:.2f} MB), precision {a.precision}, {N} points, "
          f"{mcfg.n_sil}+{mcfg.n_int} curve slots x {mcfg.samples} samples")

    if not a.no_verify:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            got = sess.run(None, {n: t.cpu().numpy() for n, t in zip(names_in, args)})
            for n, g_, r_ in zip(OUT_NAMES, got, ref):
                print(f"[verify] onnxruntime vs torch  {n:4s} max|d| = {np.abs(g_.astype(np.float32) - r_.cpu().numpy().astype(np.float32)).max():.4f}")
        except ImportError:
            print("[verify] skipped (pip install onnxruntime to compare the ONNX graph with PyTorch)")
        except Exception as e:  # noqa - ONNX Runtime's CPU provider may lack an fp16 kernel; the engine build is the real test
            print(f"[verify] skipped: onnxruntime could not run the graph ({type(e).__name__}: {str(e)[:200]})")

    pdir = out.parent / "fu7_points"
    names = E7.bake_points(ck_path, cfg, a.data_root, calib, pdir)

    best = ck.get("best")
    meta = dict(res=src_res, src_res=src_res, fov_rad=fov, vis_tol=float(cfg.get("vis_tol", 0.04)), k=K,
                dynamic=False, res_min=src_res, res_max=src_res, bg=[0.0, 0.0, 0.0],
                arch="fu8", has_depth=False, signature_dim=0, fast=False, multires=False, model_type="standard", res_set=[], p_loose=0.0,
                ckpt=ck_path.name, ckpt_path=str(ck_path), weights=a.weights, precision=a.precision, step=ck.get("step"),
                best_val_psnr=None, best_val_f1_2px=float(best) if best is not None and float(best) > -1e8 else None, split=split,
                # the section both curve models share (arch tells them apart); n_sil / n_int / samples are the Fu8Curves slot sizes
                fu7=dict(points_dir="fu7_points", pts=pts, src_stride=S, skel_pts=skel_pts, skel_stride=Q, variant=variant, grid=mcfg.grid,
                         max_off=mcfg.max_off, n_points=N, f_in=F_IN, assets=names,
                         n_sil=mcfg.n_sil, n_int=mcfg.n_int, k_sil=mcfg.k_sil, k_int=mcfg.k_int, samples=mcfg.samples, layers=mcfg.layers))
    mp = out.with_suffix(".meta.json")
    json.dump(meta, open(mp, "w"), indent=1)
    print(f"[export] {mp}  (held-out: {sorted(n for n, s in split.items() if s == 'VAL')})")
    print("[export] done")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(PROJECT / "runs" / "fu8curves" / "ckpt_best.pt"))
    ap.add_argument("--weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "engines" / "fu8_fp16.onnx"))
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
    if archs.detect_arch(sd) != "fu8":
        raise SystemExit(f"export_fu8: {ck_path.name} is not a Fu8Curves checkpoint")
    import export_onnx as EO  # noqa: E402  (split_labels: the same train / held-out split as the other models)
    calib = Path(a.calib_dir) if a.calib_dir else next((c for c in (ck_path.parent / "calib_cache", PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
    return run(a, ck_path, ck, sd, cfg, EO.split_labels(calib, cfg) if calib else {}, calib)


if __name__ == "__main__":
    sys.exit(main())
