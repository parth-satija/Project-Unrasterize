#!/usr/bin/env python3
r"""
export_onnx.py - checkpoint -> ONNX (+ <name>.meta.json) for the Rust/TensorRT runner.

Handles all three model families (detected from the weights, see tools/archs.py):
    impostor : train_neural_impostor.py            (ImpostorNet)
    texgeo   : train_neural_texture_geometry.py    (TextureGeometryNet: encoder -> signature -> texture + geometry decoders)
    signature: train_neural_texture_geometry_signature.py  (MODEL 3, Compositor: DECODE half only, see below)

    cd D:\project\impostor_trt
    python tools\export_onnx.py --ckpt ..\runs\impostor\ckpt_best.pt --out engines\impostor_k3_fp16.onnx
    python tools\export_onnx.py --ckpt ..\runs\texture_geometry\ckpt_best.pt --out engines\texgeo_k3_fp16.onnx
    python tools\export_onnx.py --ckpt ..\runs\texture_geometry_signature\ckpt_best.pt --out engines\sig_fp16.onnx
    cargo run --release -- build --onnx engines\texgeo_k3_fp16.onnx --engine engines\texgeo_k3_fp16.engine

(The GUI - `cargo run --release` with no arguments - runs this script and the engine build for you.)

Only the learned part is exported: the (non-learned) warp runs in the runner's CUDA kernels. The warp-based models' graph takes five
fp16 tensors and returns three (impostor) or four (texgeo, which also returns depth):

    feats [1,K,13,H,W]  per-view features (masked by target validity)       vis    = feats[:, :, 6:7]
    glob  [1,5,H,W]     depth/3, valid, world ray                           d0     = glob[:,0:1]*3,  valid_t = glob[:,1:2] > .5
    vv    [1,K]         source-valid flags
    wrgb  [1,K,3,H,W]   un-masked warped colours      wnrm [1,K,3,H,W]  un-masked warped normals
    ->  rgb [1,3,H,W], nrm [1,3,H,W] (unit), alpha_logit [1,1,H,W]   (+ depth [1,1,H,W] in R units)

The SIGNATURE model has no warp. Its graph is Compositor.decode, two fp16 inputs and four outputs:

    signature [1,D]     the asset's baked signature (D = signature_dim, 512 by default)
    view      [1,16]    target viewpoint: [dir(3), cam x(3), cam y(3), cam z(3), sin/cos elevation, sin/cos azimuth]  (k_view_vec on the GPU)
    ->  rgb [1,3,H,H], nrm [1,3,H,H] (unit), alpha_logit [1,1,H,H], depth [1,1,H,H] (R units)

H is fixed at the checkpoint's output resolution (no multires, no dynamic shapes: the decoder generates one resolution). The encoder
is never exported: it ran once per asset when the signatures were baked (`train_..._signature.py --mode bake`). The runtime needs those
signatures, so the export also writes `<name>.signatures.json` next to the ONNX. Where they come from, in order: `--signatures FILE`,
`<ckpt>.signatures.json` (our cache), `asset_signatures.pt` next to the checkpoint (what `--mode bake` writes). A file baked from
a different training step than the checkpoint is rejected (the signatures would be garbage for these weights). If none fits, the export
bakes them itself (needs `--data_root`, slow the first time) and caches the result as `<ckpt>.signatures.json`.

H, W are the TARGET camera resolution. For normal checkpoints that is the training resolution. Checkpoints trained with
`--multires` render the target camera at any resolution (multiple of 8, 16 .. training resolution) with a tight crop, and
TensorRT engines have static shapes, so export one graph per resolution:

    python tools\export_onnx.py --ckpt X.pt --res 64,128,256 --out engines\m\r{res}.onnx

{res} in --out is replaced by the resolution (with several resolutions and no {res}, "_r<res>" is inserted before the suffix).

--precision fp16 (default) converts the whole network to half (TensorRT strongly-typed network, fastest);
--precision fp32 keeps fp32 weights/maths inside (I/O stays fp16) to rule precision out when debugging.
--precision int8 post-training static quantization, written as explicit Q/DQ nodes (what a strongly-typed TensorRT network needs):
                      the fp32 graph is exported, then onnxruntime.quantization (QDQ, symmetric int8, per-channel weights) calibrates it on real
                      frames (--calib_frames, default 64: the original PyTorch warp on random views of the dataset; for the signature model
                      real baked signatures x random cameras). I/O stays fp16. Conv / Gemm / MatMul nodes whose name contains an --int8_keep
                      pattern (default h_,to_: the output heads) stay fp32. Everything that is not quantized runs fp32 in the engine, so
                      CHECK QUALITY (`impostor_trt check`) AND SPEED (`impostor_trt bench`) against fp16 before adopting it.
                      A static graph must be exported at the source resolution (use --dynamic for other sizes). Needs onnxruntime.
--depth auto|yes|no   export the depth output (auto: texgeo yes, impostor no, so already built impostor engines stay valid; signature always yes).
--fuse on|off         texgeo only: evaluate the blend-logit conv's decoder half once instead of once per source view.
--signatures FILE     signature model: baked signatures to use (default: see above)
--data_root DIR       signature model: the renders (assets2) to bake from when no matching signatures exist (default <project>\assets2)
--dynamic             ONE graph with symbolic H, W: the target resolution is chosen at run time (multiples of 8 from --res_min up to
                      --res / the checkpoint's source resolution). Built into one TensorRT engine with an optimisation profile
                      (`impostor_trt build --dynamic ...`, or the GUI's "one dynamic-resolution engine"). Meant for scene mode, where
                      every object picks its own resolution (LOD). The graph is checked with onnxruntime at other sizes.
--res_min N           smallest resolution of the dynamic range (default 32)
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import sys
import textwrap
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]            # D:\project
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.modules.setdefault("training_controller", None)      # never talk to the training controller
import train_neural_impostor as T                        # noqa: E402
import archs                                             # noqa: E402


def natural_key(n):
    return (len(n), n)


def _patch_repeat_interleave():
    """torch.jit tracing builds repeat_interleave's index tensor on the CPU even for CUDA inputs (device-mismatch error).
    For an integer repeat count it is exactly unsqueeze -> expand -> reshape, which traces cleanly and exports as plain
    Expand/Reshape."""
    orig = torch.Tensor.repeat_interleave

    def ri(self, repeats, dim=None, *args, **kw):
        # while tracing, K = x.shape[1] arrives as a 0-dim tensor; shapes are static here, so bake it as an int
        if isinstance(repeats, torch.Tensor) and repeats.numel() == 1:
            repeats = int(repeats)
        if not isinstance(repeats, int) or dim is None or args or kw:
            return orig(self, repeats, dim, *args, **kw)
        d = dim % self.dim()
        shape = list(self.shape)
        e = self.unsqueeze(d + 1)
        ex = list(e.shape)
        ex[d + 1] = repeats
        shape[d] *= repeats
        return e.expand(ex).reshape(shape)

    torch.Tensor.repeat_interleave = ri
    torch.repeat_interleave = lambda t, repeats, dim=None, **kw: t.repeat_interleave(repeats, dim, **kw)


def split_labels(calib_dir: Path, cfg: dict):
    """Same train / held-out split as run_train and view_impostor_3d.split_labels (needs numpy's RNG, hence done here)."""
    names = sorted((p.stem for p in calib_dir.glob("*.json") if not p.stem.startswith(".")), key=natural_key)
    ok = {}
    for n in names:
        try:
            ok[n] = bool(json.load(open(calib_dir / f"{n}.json"))["report"].get("ok", False))
        except Exception:
            ok[n] = False
    usable = names if cfg.get("no_filter") else [n for n in names if ok[n]]
    if len(usable) < 2:
        return {}
    order = np.random.default_rng(int(cfg.get("seed", 0))).permutation(len(usable))
    nval = min(int(cfg.get("val_assets", 3)), max(1, len(usable) // 5))
    val = {usable[i] for i in order[:nval]}
    return {n: ("VAL" if n in val else "train" if n in usable else "flagged") for n in names}


def split_u0(net):
    """ImpostorNet export workaround for TensorRT (Myelin/NVRTC compile failure on the last decoder conv, /net/u0/c/Conv, whose
    input is Resize+Concat at full resolution). conv(cat([a, b])) == conv_a(a) + conv_b(b) with the weight split along the input
    channels, so the Concat disappears from the graph. Same maths (up to fp16 rounding), same trained weights.
    The model's own forward is patched in memory by source substitution; if the line is not found it stops instead of
    silently exporting something different. (The texgeo network gets the same treatment in archs.patch_texgeo_for_export.)"""
    blk = net.u0
    conv = blk.c
    ca = conv.in_channels - net.in0.c.out_channels            # channels coming from up(y1); the rest is the skip x0
    mk = lambda cin, bias: torch.nn.Conv2d(cin, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=bias)
    blk.conv_a, blk.conv_b = mk(ca, True), mk(conv.in_channels - ca, False)
    with torch.no_grad():
        blk.conv_a.weight.copy_(conv.weight[:, :ca])
        blk.conv_a.bias.copy_(conv.bias)
        blk.conv_b.weight.copy_(conv.weight[:, ca:])
    blk.split_forward = lambda a, b: blk.a(blk.n(blk.conv_a(a) + blk.conv_b(b)))

    name = "_forward_fast" if getattr(net, "fast", False) else "forward"      # a --fast checkpoint runs the half-resolution forward
    src = textwrap.dedent(inspect.getsource(getattr(T.ImpostorNet, name)))
    old = "g = self.u0(torch.cat([up(y1, x0), x0], 1))"
    if old not in src:
        raise SystemExit(f"export_onnx: ImpostorNet.{name} changed (u0 line not found); update split_u0() or use --u0 orig")
    ns = {}
    exec(src.replace(old, "g = self.u0.split_forward(up(y1, x0), x0)"), T.__dict__, ns)
    setattr(T.ImpostorNet, name, ns[name])


class Wrap(torch.nn.Module):
    def __init__(self, net, half: bool, depth: bool):
        super().__init__()
        self.net, self.half, self.depth = net, half, depth

    def forward(self, feats, glob, vv, wrgb, wnrm):
        if not self.half:
            feats, glob, vv, wrgb, wnrm = (t.float() for t in (feats, glob, vv, wrgb, wnrm))
        # select(...).unsqueeze(...) exports as Gather+Unsqueeze instead of Slice: TensorRT's Myelin compiler failed (NVRTC)
        # on a graph starting with Slice on Blackwell GPUs. Values are identical to feats[:, :, 6:7] etc.
        w = dict(feats=feats, glob=glob, vv=vv, wrgb=wrgb, wnrm=wnrm,
                 vis=feats.select(2, 6).unsqueeze(2), d0=glob.select(1, 0).unsqueeze(1) * 3.0,
                 valid_t=glob.select(1, 1).unsqueeze(1) > 0.5)
        o = self.net(w)
        outs = (o["rgb"].half(), o["nrm"].half(), o["alpha_logit"].half())
        return outs + (o["depth"].half(),) if self.depth else outs


class WrapSig(torch.nn.Module):
    """Compositor.decode as an ONNX graph: (signature [1,D], view [1,16]) -> rgb, nrm, alpha_logit, depth. Same maths as the PyTorch
    decode() (the encoder is not part of the graph); outputs are fp16 like every other engine in this runtime."""

    def __init__(self, net, half: bool):
        super().__init__()
        self.net, self.half = net, half

    def forward(self, signature, view):
        if not self.half:
            signature, view = signature.float(), view.float()
        o = self.net.decode(signature, view)
        return o["rgb"].half(), o["nrm"].half(), o["alpha_logit"].half(), o["depth"].half()


def parse_res(txt, default):
    if not txt:
        return [int(default)]
    out = sorted({int(p) for p in str(txt).split(",") if p.strip()})
    return out or [int(default)]


def parse_res_set(v):
    if not v:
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


def dyn_axes(names_out):
    """dynamic_axes for --dynamic: H and W of every tensor except `vv` are symbolic (the same two names everywhere)."""
    ax = {"feats": {3: "h", 4: "w"}, "glob": {2: "h", 3: "w"}, "wrgb": {3: "h", 4: "w"}, "wnrm": {3: "h", 4: "w"}}
    for n in names_out:
        ax[n] = {2: "h", 3: "w"}
    return ax


def check_dynamic(wrap, onnx_path, names_in, names_out, r_min, r_max, K, dev):
    """A dynamic ONNX must run, and agree with PyTorch, at sizes other than the one it was traced at: tracing silently bakes a
    shape in when some op went through a Python int. Always runs (also with --no_verify) because a baked shape would only show up
    later as a TensorRT shape error. Needs onnxruntime; without it the check is skipped with a warning."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("[dynamic] onnxruntime is not installed: could not check the graph at other resolutions (pip install onnxruntime)")
        return
    sizes = sorted({r_min, max(r_min, (r_min + r_max) // 16 * 8)})
    sizes = [s for s in sizes if s != r_max]
    if not sizes:
        return
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    h = lambda *s: torch.rand(*s, device=dev).half()
    for S in sizes:
        args = (h(1, K, 13, S, S), h(1, 5, S, S), torch.ones(1, K, device=dev).half(), h(1, K, 3, S, S), h(1, K, 3, S, S))
        with torch.no_grad():
            ref = wrap(*args)
        try:
            got = sess.run(None, {n: t.cpu().numpy() for n, t in zip(names_in, args)})
        except Exception as e:  # noqa
            raise SystemExit(f"export_onnx: the dynamic graph does not run at {S}px ({str(e)[:300]}). A size was baked in while tracing; "
                             f"try --u0 orig and/or --fuse off, or report this.")
        worst = 0.0
        for n, g, r in zip(names_out, got, ref):
            if tuple(g.shape) != tuple(r.shape):
                raise SystemExit(f"export_onnx: output '{n}' is {tuple(g.shape)} at {S}px but PyTorch gives {tuple(r.shape)}: a size is baked into the graph")
            worst = max(worst, float(np.abs(g.astype(np.float32) - r.cpu().numpy().astype(np.float32)).max()))
        print(f"[dynamic] onnxruntime vs torch at {S}px: max|d| = {worst:.4f}{'   <-- LARGE, check the graph' if worst > 0.5 else ''}")


def collect_warp_calib(arch, ck_path, a, K, n, sh):
    """Real (feats, glob, vv, wrgb, wnrm) frames for int8 calibration: the ORIGINAL PyTorch warp on random views of the dataset (same
    construction as dump_reference.py). Must run BEFORE the export patches touch the network classes. Frames are at the source resolution."""
    import view_impostor_3d as V
    ns = argparse.Namespace(ckpt=str(ck_path), weights=a.weights, cache_dir=str(PROJECT / "gpu_cache"), data_root=str(PROJECT / "assets2"),
                            calib_dir=a.calib_dir, k=K, fmt="png", quality=95, grid_cols=0, max_assets=12)
    orig = T.ImpostorNet
    if arch == "texgeo":
        TG = archs.texgeo_module()
        T.ImpostorNet = lambda base=32, fast=False, _sh=sh: TG.TextureGeometryNet(
            base=_sh["base"], c=_sh["c"], widths=_sh["widths"], signature_dim=_sh["signature_dim"],
            cond_dim=_sh["cond_dim"], view_freqs=_sh["view_freqs"])
    try:
        r = V.Renderer(ns)
    finally:
        T.ImpostorNet = orig
    rng = np.random.default_rng(0)
    names = [x for x in r.names if r.split.get(x) != "flagged"] or list(r.names)
    names = [names[i] for i in rng.permutation(len(names))[:8]]            # a handful of assets, several views each
    per = max(1, -(-n // len(names)))
    dev, frames = r.dev, []
    for name in names:
        r.set_asset(name)
        asset = r.asset
        for _ in range(per):
            if len(frames) >= n:
                break
            q = V.azel_to_dir(float(rng.uniform(0, 360)), float(rng.uniform(-70, 70)))
            idx, bary, valid = asset.sel.select(q, K)
            trot = T.camera_axes((-q)[None])[0][0]
            it = torch.as_tensor(idx, dtype=torch.long, device=dev)
            t = lambda x, dt: torch.as_tensor(np.array(x), dtype=dt, device=dev)[None]
            g = dict(src_rgb=(asset.pad[it].float() / 255.0)[None], src_nrm=asset.nrm[it].float()[None],
                     src_depth=asset.depth[it].float()[None], src_mask=asset.mask[it].float()[None],
                     src_pos=asset.pos[it][None], src_rot=asset.rot[it][None],
                     src_bary=t(bary, torch.float32), src_valid=t(valid, torch.bool),
                     tgt_pos=t(2.5 * q, torch.float32), tgt_rot=t(trot, torch.float32))
            with torch.no_grad():
                w = T.warp_sources(g, K, r.geom, r.vis_tol)
            frames.append(tuple(w[k].detach().float().cpu().numpy().astype(np.float16) for k in ("feats", "glob", "vv", "wrgb", "wnrm")))
    return frames


def sig_calib_frames(sigs, S, n, dev=None):
    """Calibration inputs for the signature decoder: real baked signatures x random viewpoints (same camera construction as the export)."""
    rng = np.random.default_rng(0)
    names = sorted(sigs)
    frames = []
    for i in range(n):
        el, az = np.radians(rng.uniform(-70, 70)), np.radians(rng.uniform(0, 360))
        z = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        yv = np.array([0.0, 0.0, 1.0]) - z[2] * z
        yv /= max(np.linalg.norm(yv), 1e-9)
        rot = np.stack([np.cross(yv, z), yv, z], axis=1)
        view = S.view_vector(torch.tensor(2.5 * z, dtype=torch.float32)[None], torch.tensor(rot, dtype=torch.float32)[None])
        sig = np.asarray(sigs[names[i % len(names)]], dtype=np.float32).reshape(1, -1)
        frames.append((sig.astype(np.float16), view.cpu().numpy().astype(np.float16)))
    return frames


def int8_quantize(fp_onnx, out_onnx, names_in, names_out, frames, method, keep):
    """fp32 ONNX (fp16 I/O) -> QDQ int8 ONNX via onnxruntime static quantization. Returns a dict for the meta file.
    TensorRT wants symmetric int8 activations and symmetric (per-channel) weights, with explicit Q/DQ nodes."""
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static

    ops = ("Conv", "Gemm", "MatMul")
    m = onnx.load(str(fp_onnx))
    cand = [n for n in m.graph.node if n.op_type in ops]
    excl = [n.name for n in cand if n.name and any(p and p in n.name for p in keep)]
    print(f"[int8] {len(cand) - len(excl)} of {len(cand)} Conv/Gemm/MatMul nodes get quantized, {len(excl)} stay fp32 (names containing {keep})")
    if len(cand) == len(excl):
        raise SystemExit("export_onnx: --int8_keep matches every Conv/Gemm/MatMul, nothing would be quantized")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([dict(zip(names_in, f)) for f in frames])

        def get_next(self):
            return next(self.it, None)

    cm = dict(minmax=CalibrationMethod.MinMax, percentile=CalibrationMethod.Percentile, entropy=CalibrationMethod.Entropy)[method]
    print(f"[int8] calibrating on {len(frames)} frames ({method}) ...")
    quantize_static(str(fp_onnx), str(out_onnx), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, calibrate_method=cm,
                    op_types_to_quantize=list(ops), nodes_to_exclude=excl,
                    extra_options={"ActivationSymmetric": True, "WeightSymmetric": True, "QuantizeBias": False})
    mq = onnx.load(str(out_onnx))
    nq = sum(1 for n in mq.graph.node if n.op_type == "QuantizeLinear")
    print(f"[int8] wrote {out_onnx} ({Path(out_onnx).stat().st_size / 1e6:.1f} MB, {nq} QuantizeLinear nodes)")
    # quantization error on real inputs: fp32 graph vs int8 graph in onnxruntime (CPU)
    try:
        sf = ort.InferenceSession(str(fp_onnx), providers=["CPUExecutionProvider"])
        sq = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
        errs = {n: [] for n in names_out}
        for f in frames[:4]:
            feed = dict(zip(names_in, f))
            for n, a_, b_ in zip(names_out, sf.run(None, feed), sq.run(None, feed)):
                errs[n].append((a_.astype(np.float32), b_.astype(np.float32)))
        for n, pairs in errs.items():
            mse = float(np.mean([np.mean((a_ - b_) ** 2) for a_, b_ in pairs]))
            mx = float(max(np.abs(a_ - b_).max() for a_, b_ in pairs))
            psnr = f"  PSNR {10 * np.log10(1.0 / max(mse, 1e-12)):.1f} dB" if n == "rgb" else ""
            print(f"[int8] int8 vs fp32  {n:12s} mean sq err {mse:.2e}  max|d| {mx:.4f}{psnr}")
    except Exception as e:  # noqa
        print(f"[int8] error report skipped ({type(e).__name__}: {str(e)[:160]})")
    return dict(frames=len(frames), method=method, keep=list(keep), quantized_nodes=len(cand) - len(excl), fp32_nodes=len(excl))


def out_path(template: str, res: int, n_res: int) -> Path:
    if "{res}" in template:
        return Path(template.replace("{res}", str(res)))
    p = Path(template)
    return p if n_res == 1 else p.with_name(f"{p.stem}_r{res}{p.suffix}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(PROJECT / "runs" / "impostor" / "ckpt_best.pt"))
    ap.add_argument("--weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "engines" / "impostor_k3_fp16.onnx"))
    ap.add_argument("--res", default=None,
                    help="target camera resolution(s), comma separated (default: the checkpoint's training resolution). "
                         "Only --multires checkpoints are meant to run at other resolutions")
    ap.add_argument("--k", type=int, default=3, choices=[3, 6], help="source views per frame (6 needs a k_max=6 checkpoint)")
    ap.add_argument("--precision", choices=["fp16", "fp32", "int8"], default="fp16")
    ap.add_argument("--calib_frames", type=int, default=64, help="int8: number of real calibration frames")
    ap.add_argument("--calib_method", choices=["minmax", "percentile", "entropy"], default="percentile", help="int8: activation range estimator")
    ap.add_argument("--int8_keep", default="h_,to_", help="int8: comma separated name patterns of Conv/Gemm/MatMul nodes kept in fp32 (default: the output heads)")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--u0", choices=["split", "orig"], default="split",
                    help="split: u0 conv as conv(a)+conv(b) instead of conv(concat) (TensorRT NVRTC workaround); orig: unchanged")
    ap.add_argument("--depth", choices=["auto", "yes", "no"], default="auto",
                    help="export the network's depth output as a 4th engine output (auto: texgeo yes, impostor no)")
    ap.add_argument("--fuse", choices=["on", "off"], default="on",
                    help="texgeo and --fast impostor: evaluate the decoder half of the blend-logit conv once, not once per source view")
    ap.add_argument("--dynamic", action="store_true",
                    help="export ONE graph with symbolic H, W (any multiple of 8 from --res_min to --res); see the module docstring")
    ap.add_argument("--res_min", type=int, default=32, help="--dynamic: smallest resolution (multiple of 8, >= 16)")
    ap.add_argument("--calib_dir", default=None)
    ap.add_argument("--signatures", default=None,
                    help="signature model: baked signatures (.json from this tool, or asset_signatures.pt from `--mode bake`); "
                         "default: <ckpt>.signatures.json, then asset_signatures.pt next to the checkpoint, otherwise they are baked now")
    ap.add_argument("--data_root", default=str(PROJECT / "assets2"),
                    help="signature model: the renders to bake signatures from when no matching baked file exists")
    ap.add_argument("--no_verify", action="store_true", help="skip the (slow, CPU) ONNX Runtime comparison")
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cuda" if torch.cuda.is_available() else "cpu",
                    help="export device (fp16 export needs cuda; use cpu with --precision fp32 as a fallback)")
    a = ap.parse_args()
    _patch_repeat_interleave()

    ck_path = Path(a.ckpt)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    cfg = ck.get("args", {}) or {}
    sd = ck["model" if a.weights == "raw" else "ema"]
    arch = archs.detect_arch(sd)
    if arch is None:
        raise SystemExit(f"export_onnx: {ck_path.name} is not an ImpostorNet, TextureGeometryNet, signature Compositor or Fu7Net checkpoint")
    if arch == "fu9":
        # Fu9 silmask: an image network for the silhouette only; its own exporter (ONNX + meta)
        import export_fu9
        calib0 = Path(a.calib_dir) if a.calib_dir else next((c for c in (ck_path.parent / "calib_cache", PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
        return export_fu9.run(a, ck_path, ck, sd, cfg, split_labels(calib0, cfg) if calib0 else {}, calib0)
    if arch == "fu8":
        # Fu8Curves = Fu7Functest's points + a set decoder that emits B-spline curve slots: its own exporter (ONNX + meta + the same baked points)
        import export_fu8
        calib0 = Path(a.calib_dir) if a.calib_dir else next((c for c in (ck_path.parent / "calib_cache", PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
        return export_fu8.run(a, ck_path, ck, sd, cfg, split_labels(calib0, cfg) if calib0 else {}, calib0)
    if arch == "fu7":
        # Fu7Functest works on curve points, not pixels: its own exporter (ONNX + meta + baked curve points)
        import export_fu7
        calib0 = Path(a.calib_dir) if a.calib_dir else next((c for c in (ck_path.parent / "calib_cache", PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
        return export_fu7.run(a, ck_path, ck, sd, cfg, split_labels(calib0, cfg) if calib0 else {}, calib0)
    sh = archs.shapes_of(arch, sd)
    sig_model = arch == "signature"
    if sig_model:
        # the weights, not the stored args, say what resolution the decoder generates
        src_res = int(sh["resolution"])
        multires = False
        if a.weights != "ema":
            raise SystemExit("export_onnx: the signature model's signatures are baked with the EMA weights; export --weights ema "
                             "(raw weights would be paired with signatures that do not belong to them)")
        if a.dynamic:
            raise SystemExit("export_onnx: --dynamic does not apply to the signature model (the decoder generates one fixed resolution)")
        if a.res and parse_res(a.res, src_res) != [src_res]:
            raise SystemExit(f"export_onnx: the signature model renders at {src_res}px only; --res {a.res} is not possible")
        if a.k != 3:
            print(f"[warn] K={a.k} is meaningless for the signature model (no source views are used at run time); exporting with K=3")
            a.k = 3
    else:
        src_res = int(cfg.get("resolution", 256))
        multires = bool(cfg.get("multires", False))
    res_list = parse_res(a.res, src_res)
    for r in res_list:
        if r % 8 or r < 16 or r > src_res:
            raise SystemExit(f"export_onnx: --res {r} must be a multiple of 8 between 16 and the checkpoint's source resolution {src_res}")
        if not multires and r != src_res:
            print(f"[warn] {ck_path.name} was not trained with --multires; {r}px is outside what it saw ({src_res}px)")
    if a.dynamic:
        res_hi = max(res_list)
        if a.res_min % 8 or a.res_min < 16 or a.res_min > res_hi:
            raise SystemExit(f"export_onnx: --res_min {a.res_min} must be a multiple of 8 between 16 and {res_hi}")
        if not multires:
            print(f"[warn] {ck_path.name} was not trained with --multires: a dynamic engine will run at other sizes but the model never saw them")
        res_list = [res_hi]                              # trace once, at the largest size
    fov = math.radians(cfg["fov_deg"]) if cfg.get("fov_deg") else T.fov_default()
    k_max = int(cfg.get("k_max", 3))
    if a.k == 6 and k_max < 6:
        print(f"[warn] checkpoint was trained with k_max={k_max}; K=6 is extrapolation")
    with_depth = archs.default_depth(arch) if a.depth == "auto" else a.depth == "yes"
    if sig_model:
        if a.depth == "no":
            print("[warn] --depth no is ignored: the signature engine always predicts depth (the runner has no warp to take it from)")
        with_depth = True
    print(f"[export] {ck_path.name}: {archs.ARCH_LABEL[arch]} ({arch}){' FAST (BatchNorm, half-res net, folded into the convs at export)' if sh.get('fast') else ''}, "
          f"{'multires' if multires else 'standard'} model, source {src_res}px, "
          f"exporting target resolution(s) {res_list}, {a.precision}, K={a.k}, depth output {'on' if with_depth else 'off'}")

    int8 = a.precision == "int8"
    int8_frames = int8_info = None
    if int8:
        try:
            import onnx  # noqa: F401
            import onnxruntime.quantization  # noqa: F401
        except ImportError:
            raise SystemExit("export_onnx: --precision int8 needs onnx and onnxruntime (pip install onnx onnxruntime)")
        if not sig_model and not a.dynamic and any(r != src_res for r in res_list):
            raise SystemExit(f"export_onnx: --precision int8 calibrates on full-frame warp inputs, so a static graph must be exported at the "
                             f"source resolution ({src_res}px); use --dynamic for other sizes")
        if not sig_model:                                  # before the export patches below change the network classes
            int8_frames = collect_warp_calib(arch, ck_path, a, a.k, a.calib_frames, sh)
            print(f"[int8] collected {len(int8_frames)} real calibration frames")
    net, _ = archs.build_net(arch, sd)
    net.eval()
    if arch == "impostor":
        if a.u0 == "split":
            split_u0(net)
        archs.patch_impostor_fast_for_export(net, fuse_view=a.fuse == "on")      # no-op unless the checkpoint was trained with --fast
    elif arch == "texgeo":
        archs.patch_texgeo_for_export(net, split_u0=a.u0 == "split", fuse_view=a.fuse == "on")
    # signature: Compositor.decode exports as it is (it has no concat-at-full-resolution or per-view blend to rewrite)
    half = a.precision == "fp16"
    dev = torch.device(a.device)
    net = (net.half() if half else net.float()).to(dev)
    wrap = (WrapSig(net, half) if sig_model else Wrap(net, half, with_depth)).to(dev).eval()

    calib = Path(a.calib_dir) if a.calib_dir else next((c for c in (ck_path.parent / "calib_cache", PROJECT / "runs" / "impostor" / "calib_cache") if c.exists()), None)
    split = split_labels(calib, cfg) if calib else {}
    best = ck.get("best")

    sigs = sig_path = sig_args = None
    if sig_model:
        sigs, sig_path, why = archs.find_signatures(ck_path, ck, int(sh["signature_dim"]), a.signatures)
        if sigs is None:
            for w in why:
                print(f"[signatures] not usable: {w}")
            data_root = Path(a.data_root)
            if not data_root.is_dir():
                raise SystemExit(
                    f"export_onnx: no baked signatures match {ck_path.name} and the renders folder {data_root} does not exist, so they cannot be "
                    f"baked here. Run  python train_neural_texture_geometry_signature.py --mode bake --checkpoint {ck_path} "
                    f"--data_root <assets2> --calib_dir <calib_cache>  and export again (or pass --data_root / --signatures).")
            sig_path = ck_path.with_name(ck_path.stem + ".signatures.json")
            print(f"[signatures] baking one signature per asset from {data_root} with the EMA weights of {ck_path.name} (once; cached as {sig_path.name})")
            sigs = archs.bake_signatures(ck_path, data_root, calib, sig_path)
        print(f"[signatures] {len(sigs)} asset signatures x {sh['signature_dim']} from {sig_path}")
        # example inputs for tracing / verification: a real signature and a real camera (same convention as the Rust runner)
        S = archs.signature_module()
        q = np.array([1.5, 1.2, 0.9])
        z = q / np.linalg.norm(q)
        yv = np.array([0.0, 0.0, 1.0]) - z[2] * z
        yv /= max(np.linalg.norm(yv), 1e-9)
        rot = np.stack([np.cross(yv, z), yv, z], axis=1)                  # columns = camera x, y, z axes in world
        view = S.view_vector(torch.tensor(q, dtype=torch.float32)[None], torch.tensor(rot, dtype=torch.float32)[None])
        sig0 = torch.tensor(next(iter(sigs.values())), dtype=torch.float32).view(1, -1)
        sig_args = (sig0.to(dev).half(), view.to(dev).half())
        if int8:
            int8_frames = sig_calib_frames(sigs, S, a.calib_frames)
            print(f"[int8] built {len(int8_frames)} calibration frames (baked signatures x random viewpoints)")

    if sig_model:
        names_in = ["signature", "view"]
    else:
        names_in = ["feats", "glob", "vv", "wrgb", "wnrm"]
    names_out = ["rgb", "nrm", "alpha_logit"] + (["depth"] if with_depth else [])
    h = lambda *s: torch.rand(*s, device=dev).half()

    for H in res_list:
        K = a.k
        if sig_model:
            args = sig_args
        else:
            args = (h(1, K, 13, H, H), h(1, 5, H, H), torch.ones(1, K, device=dev).half(), h(1, K, 3, H, H), h(1, K, 3, H, H))
        out = out_path(a.out, H, len(res_list))
        out.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            ref = wrap(*args)
            kw = dict(input_names=names_in, output_names=names_out, opset_version=a.opset, do_constant_folding=True)
            if a.dynamic:
                kw["dynamic_axes"] = dyn_axes(names_out)
            try:
                torch.onnx.export(wrap, args, str(out), dynamo=False, **kw)      # classic exporter: GroupNorm decomposes to ops TensorRT fuses
            except TypeError:
                torch.onnx.export(wrap, args, str(out), **kw)
        print(f"[export] {out} ({out.stat().st_size / 1e6:.1f} MB), precision {a.precision}, K={K}, target {H}px, source {src_res}px")

        if int8:
            # the graph just written is the fp32 one (fp16 I/O); quantize it into the final file
            fp_onnx = out.with_name(out.stem + ".fp32tmp.onnx")
            out.replace(fp_onnx)
            try:
                int8_info = int8_quantize(fp_onnx, out, names_in, names_out, int8_frames, a.calib_method,
                                          [p.strip() for p in a.int8_keep.split(",") if p.strip()])
            finally:
                fp_onnx.unlink(missing_ok=True)

        # sanity: ONNX Runtime must agree with PyTorch (optional dependency)
        if not a.no_verify:
            try:
                import onnxruntime as ort
                sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
                got = sess.run(None, {n: t.cpu().numpy() for n, t in zip(names_in, args)})
                for n, g, r in zip(names_out, got, ref):
                    print(f"[verify] onnxruntime vs torch  {n:12s} max|d| = {np.abs(g.astype(np.float32) - r.cpu().numpy().astype(np.float32)).max():.4f}")
            except ImportError:
                print("[verify] skipped (pip install onnxruntime to compare the ONNX graph with PyTorch)")
            except Exception as e:  # noqa - e.g. ONNX Runtime's CPU provider lacks an fp16 kernel; the engine build is the real test
                print(f"[verify] skipped: onnxruntime could not run the graph ({type(e).__name__}: {str(e)[:200]}). "
                      f"Not verified; compare with `impostor_trt check` (try --precision fp32 here to verify the graph itself)")

        if a.dynamic:
            check_dynamic(wrap, out, names_in, names_out, a.res_min, H, K, dev)
        meta = dict(res=H, src_res=src_res, fov_rad=fov, vis_tol=float(cfg.get("vis_tol", 0.04)), k=K,
                    dynamic=bool(a.dynamic), res_min=int(a.res_min) if a.dynamic else H, res_max=H,
                    bg=[float(x) for x in cfg.get("bg", [1.0, 1.0, 1.0])],
                    arch=arch, has_depth=with_depth, signature_dim=int(sh.get("signature_dim", 0)), fast=bool(sh.get("fast", False)),
                    multires=multires, model_type="multires" if multires else "standard",
                    res_set=parse_res_set(cfg.get("res_set")) if multires else [],
                    p_loose=float(cfg.get("p_loose", 0.0)) if multires else 0.0,
                    ckpt=ck_path.name, ckpt_path=str(ck_path), weights=a.weights, precision=a.precision, step=ck.get("step"),
                    best_val_psnr=float(best) if best is not None else None, split=split)
        if sig_model:
            meta.update(low_res=int(sh["low_res"]), view_dim=archs.VIEW_DIM, signatures=out.with_suffix(".signatures.json").name)
        if int8_info:
            meta["int8"] = int8_info
        mp = out.with_suffix(".meta.json")
        json.dump(meta, open(mp, "w"), indent=1)
        # the runner looks for <engine>.meta.json: it must share the stem of the .onnx / .engine
        print(f"[export] {mp}  (held-out: {sorted(n for n, s in meta['split'].items() if s == 'VAL')})")
        if sig_model:
            # ... and for <engine>.signatures.json (the baked per-asset signatures the runner uploads when it loads an asset)
            sp = out.with_suffix(".signatures.json")
            json.dump(dict(dim=int(sh["signature_dim"]), step=ck.get("step"), ckpt=ck_path.name, signatures=sigs), open(sp, "w"))
            print(f"[export] {sp}  ({len(sigs)} asset signatures)")
    print("[export] done")


if __name__ == "__main__":
    main()
