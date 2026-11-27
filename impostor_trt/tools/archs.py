#!/usr/bin/env python3
r"""
archs.py - the model families the Rust/TensorRT runner supports. Shared by inspect_ckpt.py, export_onnx.py and
dump_reference.py.

  impostor : train_neural_impostor.ImpostorNet                       (U-Net, one decoder)
  texgeo   : train_neural_texture_geometry.TextureGeometryNet        (encoder -> asset signature -> texture decoder +
                                                                      geometry decoder, FiLM-conditioned on signature + view)

Both consume the SAME warp tensors (feats, glob, vv, wrgb, wnrm), which the runner's CUDA kernels produce, and both return
the same G-buffer: rgb, nrm (unit world normal), alpha_logit, depth (R units). So the runner, the engine I/O contract and
the viewer are shared; only the network behind the ONNX file differs.

detect_arch() / shapes_of() only look at the state-dict (no training code imported), so the GUI can inspect a checkpoint
quickly. The export helpers import the training modules lazily.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]            # D:\project
ARCHS = ("impostor", "texgeo")
ARCH_LABEL = {"impostor": "Impostor U-Net", "texgeo": "Texture + Geometry"}


# ---- recognising a checkpoint (state-dict only) ---------------------------------------------------------------------
def detect_arch(sd):
    keys = set(sd.keys())
    if {"encoder.in0.c.weight", "texture.h_view.weight", "geometry.h_view.weight", "view.mlp.0.weight"} <= keys:
        return "texgeo"
    if {"in0.c.weight", "h_view.weight"} <= keys:
        return "impostor"
    return None


def shapes_of(arch, sd):
    """Constructor arguments recovered from the weights themselves (do not trust args stored in the checkpoint)."""
    shp = lambda k: tuple(sd[k].shape)
    if arch == "impostor":
        return dict(base=int(shp("in0.c.weight")[0]))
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
    return arch == "texgeo"


# ---- building the PyTorch model -------------------------------------------------------------------------------------
def _import(name):
    sys.path.insert(0, str(PROJECT))
    sys.modules.setdefault("training_controller", None)      # never talk to the training controller
    return __import__(name)


def impostor_module():
    return _import("train_neural_impostor")


def texgeo_module():
    return _import("train_neural_texture_geometry")


def build_net(arch, sd):
    """Instantiates the network that matches `sd` (an EMA / raw state-dict) and loads it. Returns (net, T_module)."""
    sh = shapes_of(arch, sd)
    if arch == "impostor":
        T = impostor_module()
        net = T.ImpostorNet(base=sh["base"])
    else:
        TG = texgeo_module()
        T = impostor_module()
        net = TG.TextureGeometryNet(base=sh["base"], c=sh["c"], widths=sh["widths"], signature_dim=sh["signature_dim"],
                                    cond_dim=sh["cond_dim"], view_freqs=sh["view_freqs"])
    net.load_state_dict(sd)
    return net, T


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
