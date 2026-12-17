#!/usr/bin/env python3
r"""
archs.py - the model families the Rust/TensorRT runner supports. Shared by inspect_ckpt.py, export_onnx.py and
dump_reference.py.

  impostor : train_neural_impostor.ImpostorNet                       (U-Net, one decoder)
  texgeo   : train_neural_texture_geometry.TextureGeometryNet        (encoder -> asset signature -> texture decoder +
                                                                      geometry decoder, FiLM-conditioned on signature + view)
  signature: train_neural_texture_geometry_signature.Compositor       (MODEL 3: only the DECODE half is exported. The encoder
                                                                      runs once per asset in PyTorch (`--mode bake`); the engine
                                                                      maps (signature [1,D], view [1,16]) -> G-buffer)

impostor and texgeo consume the SAME warp tensors (feats, glob, vv, wrgb, wnrm), which the runner's CUDA kernels produce.
signature has NO warp: its engine inputs are `signature` and `view` (the runner computes the 16-d viewpoint vector on the GPU,
k_view_vec in kernels.cu, and uploads the asset's baked signature when an asset is loaded).
All three return the same G-buffer: rgb, nrm (unit world normal), alpha_logit, depth (R units). So the compose stage, the CUDA
graph and the viewer are shared; only the network behind the ONNX file (and what feeds it) differs.

detect_arch() / shapes_of() only look at the state-dict (no training code imported), so the GUI can inspect a checkpoint
quickly. The export helpers import the training modules lazily.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]            # D:\project
ARCHS = ("impostor", "texgeo", "signature", "fu7", "fu8", "fu9")
ARCH_LABEL = {"impostor": "Impostor U-Net", "texgeo": "Texture + Geometry", "signature": "Asset Signature", "fu7": "Fu7Functest (curves)",
              "fu8": "Fu8Curves (curves)", "fu9": "Fu9 Silmask (outline)"}
VIEW_DIM = 16                                            # viewpoint vector of the signature model (train_..._signature.VIEW_DIM)


# ---- recognising a checkpoint (state-dict only) ---------------------------------------------------------------------
def detect_arch(sd):
    keys = set(sd.keys())
    # signature FIRST: texgeo also has `encoder.to_signature.weight`; the decoder / upscaler keys below are what tell them apart
    if {"encoder.to_signature.weight", "texture_decoder.fc.weight", "geometry_engine.fc.weight", "upscaler.to_rgbd.weight"} <= keys:
        return "signature"
    if {"encoder.in0.c.weight", "texture.h_view.weight", "geometry.h_view.weight", "view.mlp.0.weight"} <= keys:
        return "texgeo"
    if {"in0.c.weight", "h_view.weight"} <= keys:
        return "impostor"
    # Fu8Curves (train_fu8curves.Fu8CurveNet) EXTENDS Fu7Net, so its state-dict holds every Fu7Net key too: it has to be recognised first.
    # The set decoder's own keys: learned slot queries `q`, the memory projection `kv`, the decoder layers `dec.N.*` and the two curve heads
    # (Sequential LayerNorm, Linear, SiLU, Linear: the output Linear is index 3)
    if {"mlp.0.weight", "conv.0.weight", "head.2.weight", "q", "kv.weight", "dec.0.sa.in_proj_weight", "dec.0.ca.in_proj_weight",
            "sil_head.3.weight", "int_head.3.weight"} <= keys:
        return "fu8"
    # Fu7Functest (train_fu7functest.Fu7Net): point MLP + coarse-grid conv + head. Its keys are un-prefixed `mlp.0` / `conv.0` / `head.2`,
    # which no other family has (texgeo's view embedding is `view.mlp.0`)
    if {"mlp.0.weight", "mlp.2.weight", "conv.0.weight", "head.0.weight", "head.2.weight"} <= keys:
        return "fu7"
    # Fu9 silmask (train_silmask.SilMaskNet): the thin full-resolution branch is unique to it
    if {"in0.0.weight", "u0.0.weight", "full.0.weight", "full_out.weight", "head.weight"} <= keys:
        return "fu9"
    return None


def _count_keys(sd, pattern):
    import re
    rx = re.compile(pattern)
    return sum(1 for k in sd if rx.match(k))


def shapes_of(arch, sd):
    """Constructor arguments recovered from the weights themselves (do not trust args stored in the checkpoint)."""
    shp = lambda k: tuple(sd[k].shape)
    if arch == "fu9":
        w = (int(shp("in0.0.weight")[0]), int(shp("d1.0.weight")[0]), int(shp("d2.0.weight")[0]))
        return dict(base=w[0], widths=w, full_ch=int(shp("full.0.weight")[0]), fast=False)
    if arch == "fu7":
        # the coarse grid size and max_off are not recoverable from the weights (the convs are size-agnostic): they come from the stored args
        return dict(base=int(shp("mlp.0.weight")[0]), f_in=int(shp("mlp.0.weight")[1]), fast=False)
    if arch == "fu8":
        # Fu7Net's shapes plus the set decoder's: the slot count (silhouette + interior), the decoder depth and the number of control points
        # of each family. How the slots split into silhouette / interior, the grid size, max_off and the number of samples per curve come from
        # the stored args (the spline bases B_sil / B_int hold the sample count when they are in the state-dict).
        out = dict(base=int(shp("mlp.0.weight")[0]), f_in=int(shp("mlp.0.weight")[1]), fast=False,
                   n_slots=int(shp("q")[0]), layers=_count_keys(sd, r"^dec\.\d+\.n1\.weight$"),
                   k_sil=(int(shp("sil_head.3.weight")[0]) - 1) // 3, k_int=(int(shp("int_head.3.weight")[0]) - 1) // 3)
        if "B_sil" in sd and "B_int" in sd:
            out.update(samples=int(shp("B_sil")[0]), k_sil=int(shp("B_sil")[1]), k_int=int(shp("B_int")[1]))
        return out
    if arch == "impostor":
        # a --fast checkpoint is recognised by its BatchNorm running statistics (the baseline uses GroupNorm, which has none)
        return dict(base=int(shp("in0.c.weight")[0]), fast="in0.n.running_mean" in sd)
    if arch == "signature":
        # Compositor(signature_dim, low_res, high_res, decoder_ch): 8x8 seed, one FiLMUpBlock per doubling up to low_res, then
        # one PixelShuffle stage per doubling from low_res up to the output resolution (none when low_res == resolution)
        decoder_ch = int(shp("texture_decoder.fc.weight")[0]) // (8 * 8)
        n_up = _count_keys(sd, r"^texture_decoder\.up_blocks\.\d+\.conv\.weight$")
        n_ps = _count_keys(sd, r"^upscaler\.upsample_stages\.\d+\.0\.weight$")
        low_res = 8 * 2 ** n_up
        return dict(
            base=decoder_ch,                                  # inspect_ckpt / the GUI call it base_ch
            decoder_ch=decoder_ch,
            signature_dim=int(shp("encoder.to_signature.weight")[0]),
            low_res=low_res,
            resolution=low_res * 2 ** n_ps,
            view_dim=int(shp("texture_decoder.up_blocks.0.film.net.0.weight")[1]),
        )
    return dict(
        base=int(shp("encoder.in0.c.weight")[0]),
        c=int(shp("encoder.enc.0.c.weight")[0]),
        widths=(int(shp("encoder.d1.0.c.weight")[0]), int(shp("encoder.d2.0.c.weight")[0]), int(shp("encoder.d3.0.c.weight")[0])),
        signature_dim=int(shp("encoder.to_signature.weight")[0]),
        cond_dim=int(shp("cond_tex.0.weight")[0]),
        view_freqs=int((shp("view.mlp.0.weight")[1] - 3) // 6),
    )


def default_depth(arch):
    """Whether the exported engine carries a `depth` output by default. Impostor engines stay 3-output so that engines
    that were already built keep working; the runner derives a depth view from the warp for those."""
    return arch in ("texgeo", "signature")


# ---- building the PyTorch model -------------------------------------------------------------------------------------
def _import(name):
    sys.path.insert(0, str(PROJECT))
    sys.modules.setdefault("training_controller", None)      # never talk to the training controller
    return __import__(name)


def impostor_module():
    return _import("train_neural_impostor")


def texgeo_module():
    return _import("train_neural_texture_geometry")


def signature_module():
    return _import("train_neural_texture_geometry_signature")


def fu7_module():
    return _import("train_fu7functest")


def fu8_module():
    return _import("train_fu8curves")


def silmask_module():
    return _import("train_silmask")


def build_net(arch, sd):
    """Instantiates the network that matches `sd` (an EMA / raw state-dict) and loads it. Returns (net, T_module)."""
    sh = shapes_of(arch, sd)
    if arch == "fu7":
        raise SystemExit("archs.build_net: Fu7Net needs the grid size and max_off from the checkpoint's args; use tools/export_fu7.py")
    if arch == "fu8":
        raise SystemExit("archs.build_net: Fu8CurveNet needs its slot / grid configuration from the checkpoint's args; use tools/export_fu8.py")
    if arch == "impostor":
        T = impostor_module()
        net = T.ImpostorNet(base=sh["base"], fast=sh["fast"])
    elif arch == "signature":
        S = signature_module()
        T = impostor_module()
        if sh["view_dim"] != S.VIEW_DIM:
            raise SystemExit(f"archs: the checkpoint's viewpoint vector has {sh['view_dim']} entries but the training script uses {S.VIEW_DIM}")
        net = S.Compositor(sh["signature_dim"], sh["low_res"], sh["resolution"], sh["decoder_ch"])
    else:
        TG = texgeo_module()
        T = impostor_module()
        net = TG.TextureGeometryNet(base=sh["base"], c=sh["c"], widths=sh["widths"], signature_dim=sh["signature_dim"],
                                    cond_dim=sh["cond_dim"], view_freqs=sh["view_freqs"])
    net.load_state_dict(sd)
    return net, T


# ---- ONNX / TensorRT export patch for the --fast ImpostorNet ------------------------------------------------------------
def patch_impostor_fast_for_export(net, fuse_view=True):
    """--fast ImpostorNet: the blend-logit conv h_view is a 1x1 conv over cat([per-view features f, decoder features g repeated K
    times]). Split along the input channels, the g half is evaluated ONCE and broadcast over the K views (same maths, same trained
    weights; saves the [B*K, base, H/2, W/2] repeat and a concat). Must run BEFORE the network is converted to half."""
    import torch
    if not getattr(net, "fast", False) or not fuse_view:
        return net
    c_feat = net.enc[-1].c.out_channels
    hv = net.h_view
    mk = lambda cin, bias: torch.nn.Conv2d(cin, 1, 1, bias=bias)
    net.h_view_f, net.h_view_g = mk(c_feat, True), mk(hv.in_channels - c_feat, False)
    with torch.no_grad():
        net.h_view_f.weight.copy_(hv.weight[:, :c_feat])
        net.h_view_f.bias.copy_(hv.bias)
        net.h_view_g.weight.copy_(hv.weight[:, c_feat:])

    def view_logits(f, g):
        B, K, _, h, w = f.shape
        return net.h_view_f(f.flatten(0, 1)).view(B, K, h, w) + net.h_view_g(g)

    net._view_logits = view_logits
    return net


# ---- ONNX / TensorRT export patches for the texture + geometry network ------------------------------------------------
# Every patch below is mathematically identical to the original forward (up to fp16 rounding) and uses the same trained
# weights; they only change how the graph is expressed so that TensorRT compiles it into fewer / simpler kernels.
def patch_texgeo_for_export(net, split_u0=True, fuse_view=True):
    import torch
    import torch.nn.functional as F
    TG = texgeo_module()

    # 1. View embedding: (a) no Slice on the graph input (TensorRT/Myelin failed to compile graphs that start with a Slice on
    #    Blackwell GPUs: select() exports as Gather), (b) dtype-safe in a pure-half network (the original relies on autocast
    #    for float32 direction x half Linear), (c) the Fourier phase is computed in fp32 on the tiny [B,3] vector.
    def view_direction(glob):
        d = torch.stack([glob.select(1, i).float().mean(dim=(1, 2)) for i in (2, 3, 4)], dim=1)
        return F.normalize(d, dim=1, eps=1e-6)

    def view_forward(self, glob):
        d = self.direction(glob)
        n = self.freq.numel()
        freq = (2.0 ** torch.arange(n, device=d.device, dtype=torch.float32)) * math.pi
        a = d.unsqueeze(-1) * freq
        x = torch.cat([d, a.sin().flatten(1), a.cos().flatten(1)], 1)
        return self.mlp(x.to(self.mlp[0].weight.dtype))

    TG.ViewEmbed.direction = staticmethod(view_direction)
    TG.ViewEmbed.forward = view_forward

    # 2. Last decoder conv: conv(cat([up(y1), x0])) == conv_a(up(y1)) + conv_b(x0) with the weight split along the input
    #    channels. Removes the full-resolution Resize+Concat that made TensorRT's NVRTC step fail on the impostor
    #    (same workaround as export_onnx.split_u0), and saves a full-resolution concat copy in both decoders.
    c_skip = net.encoder.in0.c.out_channels
    if split_u0:
        for dec in (net.texture.up, net.geometry.up):
            blk = dec.u0
            conv = blk.c
            ca = conv.in_channels - c_skip
            mk = lambda cin, bias: torch.nn.Conv2d(cin, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=bias)
            blk.conv_a, blk.conv_b = mk(ca, True), mk(conv.in_channels - ca, False)
            with torch.no_grad():
                blk.conv_a.weight.copy_(conv.weight[:, :ca])
                blk.conv_a.bias.copy_(conv.bias)
                blk.conv_b.weight.copy_(conv.weight[:, ca:])
            blk.split_forward = (lambda b: lambda xa, xb, cond: b.a(b.film(b.n(b.conv_a(xa) + b.conv_b(xb)), cond)))(blk)

    def up_forward(self, skips, cond):
        x0, x1, x2, x3 = skips
        up = lambda t, ref: F.interpolate(t, size=ref.shape[-2:], mode="nearest")
        y2 = self.u2(torch.cat([up(x3, x2), x2], 1), cond)
        y1 = self.u1(torch.cat([up(y2, x1), x1], 1), cond)
        if hasattr(self.u0, "split_forward"):
            return self.u0.split_forward(up(y1, x0), x0, cond)
        return self.u0(torch.cat([up(y1, x0), x0], 1), cond)

    TG.UpDecoder.forward = up_forward

    # 3. Blend logits: h_view is a 1x1 conv over cat([per-view features f (K copies), decoder features g repeated K times]).
    #    Split along the input channels, the g half is evaluated ONCE and broadcast over the K views instead of being expanded
    #    K times, concatenated and convolved K times (saves the [B*K, base, H, W] tensor and a concat per decoder).
    c_feat = net.encoder.enc[-1].c.out_channels
    if fuse_view:
        for dec in (net.texture, net.geometry):
            hv = dec.h_view
            mk = lambda cin, bias: torch.nn.Conv2d(cin, 1, 1, bias=bias)
            hv.split_f, hv.split_g = mk(c_feat, True), mk(hv.in_channels - c_feat, False)
            with torch.no_grad():
                hv.split_f.weight.copy_(hv.weight[:, :c_feat])
                hv.split_f.bias.copy_(hv.bias)
                hv.split_g.weight.copy_(hv.weight[:, c_feat:])

    def blend_weights(h_view, h_hole, f, g, w, vis_prior):
        B, K, _, H, W = f.shape
        if hasattr(h_view, "split_f"):
            lk = h_view.split_f(f.flatten(0, 1)).view(B, K, H, W) + h_view.split_g(g)
        else:
            lk = h_view(torch.cat([f.flatten(0, 1), g.repeat_interleave(K, 0)], 1)).view(B, K, H, W)
        lk = lk + vis_prior * (w["vis"][:, :, 0] - 1.0)
        lk = lk.masked_fill(w["vv"][:, :, None, None] == 0, -1e4)
        wts = torch.softmax(torch.cat([lk, h_hole(g)], 1).float(), 1).to(g.dtype)
        return wts[:, :K].unsqueeze(2), wts[:, K:], wts

    TG.blend_weights = blend_weights
    return net


# ---- the signature model: baked per-asset signatures ----------------------------------------------------------------------
# The runtime never runs the encoder. It needs ONE signature per asset: the mean of the encoder's per-view signatures over ALL kept
# views (train_neural_texture_geometry_signature.run_bake, `--mode bake`). A signature is only meaningful for the checkpoint that
# produced it, so every baked file records the training step and is rejected for a checkpoint at another step.
def signature_candidates(ck_path, explicit=None):
    ck_path = Path(ck_path)
    out = []
    if explicit:
        out.append(Path(explicit))
    # our own cache first (written by bake_signatures below; .json so the GUI's checkpoint scan never mistakes it for a .pt checkpoint)
    out.append(ck_path.with_name(ck_path.stem + ".signatures.json"))
    out.append(ck_path.parent / "asset_signatures.pt")          # what `--mode bake` writes next to the run
    return out


def _read_signature_file(p):
    """-> (dict name -> list[float], step or None). Accepts the bake script's .pt and our .json."""
    import json
    if Path(p).suffix.lower() == ".json":
        blob = json.load(open(p))
        return {n: [float(x) for x in v] for n, v in blob["signatures"].items()}, blob.get("step")
    import torch
    blob = torch.load(str(p), map_location="cpu", weights_only=False)
    sigs = {n: [float(x) for x in torch.as_tensor(v).flatten().tolist()] for n, v in blob["signatures"].items()}
    return sigs, blob.get("step")


def find_signatures(ck_path, ck, sig_dim, explicit=None):
    """Looks for baked signatures that belong to this checkpoint. Returns (signatures or None, path or None, [why a candidate was
    rejected]). An explicitly given file that does not fit is an error, not something to silently replace."""
    why = []
    for p in signature_candidates(ck_path, explicit):
        if not Path(p).is_file():
            if explicit and Path(p) == Path(explicit):
                raise SystemExit(f"archs: --signatures {p} does not exist")
            continue
        try:
            sigs, step = _read_signature_file(p)
        except Exception as e:  # noqa
            why.append(f"{p}: unreadable ({type(e).__name__}: {e})")
            continue
        bad = [n for n, v in sigs.items() if len(v) != sig_dim]
        if bad:
            why.append(f"{p}: {len(bad)} signatures are not {sig_dim}-dimensional (e.g. {bad[0]})")
        elif step != ck.get("step"):
            why.append(f"{p}: baked from step {step}, but this checkpoint is at step {ck.get('step')}")
        elif not sigs:
            why.append(f"{p}: contains no signatures")
        else:
            return sigs, Path(p), why
        if explicit and Path(p) == Path(explicit):
            raise SystemExit(f"archs: cannot use --signatures {p}: {why[-1].split(': ', 1)[1]}")
    return None, None, why


def bake_signatures(ck_path, data_root, calib_dir, out_json):
    """Runs the training script's `--mode bake` for `ck_path` (EMA weights) in-process and stores the result as `out_json`.
    Needs the renders (`data_root`) and the calibration; slow the first time (decodes every view of every usable asset)."""
    import json
    import shutil
    import tempfile
    S = signature_module()
    tmp = Path(tempfile.mkdtemp(prefix="sig_bake_"))
    argv = ["bake", "--mode", "bake", "--checkpoint", str(ck_path), "--data_root", str(data_root), "--out_dir", str(tmp)]
    if calib_dir:
        argv += ["--calib_dir", str(calib_dir)]
    old = sys.argv
    try:
        sys.argv = argv
        cfg = S.parse_args()
    finally:
        sys.argv = old
    cfg.data_root, cfg.out_dir = S.norm_path(cfg.data_root), S.norm_path(cfg.out_dir)      # what S.main() does before dispatching
    if cfg.calib_dir:
        cfg.calib_dir = S.norm_path(cfg.calib_dir)
    S.run_bake(cfg)
    produced = tmp / "asset_signatures.pt"
    sigs, step = _read_signature_file(produced)
    json.dump(dict(dim=len(next(iter(sigs.values()))), step=step, ckpt=Path(ck_path).name, signatures=sigs), open(out_json, "w"))
    shutil.rmtree(tmp, ignore_errors=True)
    return sigs
