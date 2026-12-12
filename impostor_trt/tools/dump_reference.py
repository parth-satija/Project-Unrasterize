#!/usr/bin/env python3
r"""
dump_reference.py - freeze ONE frame of the original PyTorch pipeline so `impostor_trt check` can verify the Rust port.

    cd D:\project\impostor_trt
    python tools\dump_reference.py --out refs\frame0 --az 35 --el 20 --dist 2.5
    cargo run --release -- check --engine engines\impostor_k3_fp16.engine --reference refs\frame0

Writes (float32 .npy): feats, glob (warp outputs fed to the network), rgb, nrm, alpha, comp (network outputs), plus
meta.json with the exact camera and the source views / barycentric weights Python chose.

Signature checkpoints (Model 3) have no warp: the reference is Compositor.decode(baked signature of --asset, view_vector(camera)),
so there is no feats / glob (`check` then skips the warp tables and compares the network outputs only). The signature is the one
the runner uploads (same baked file, see archs.find_signatures), so this isolates the exported network + the GPU view vector.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import archs               # noqa: E402
import view_impostor_3d as V   # noqa: E402  (also imports train_neural_impostor as V.T)

T = V.T


def dump_signature(a, ck_path, ck, sd):
    """Reference frame of the signature model (no warp): decode(baked signature, viewpoint) in the training precision (bf16 autocast)."""
    S = archs.signature_module()
    sh = archs.shapes_of("signature", sd)
    sigs, sig_path, why = archs.find_signatures(ck_path, ck, sh["signature_dim"], a.signatures)
    if sigs is None:
        raise SystemExit("dump_reference: no baked signatures match this checkpoint (" + "; ".join(why or ["none found"]) +
                         "). Export it once (tools\\export_onnx.py bakes and caches them) or run --mode bake.")
    name = a.asset or sorted(sigs, key=lambda n: (len(n), n))[0]
    if name not in sigs:
        raise SystemExit(f"dump_reference: no signature for asset {name!r}; have {sorted(sigs, key=lambda n: (len(n), n))[:8]} ...")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = S.Compositor(sh["signature_dim"], sh["low_res"], sh["resolution"], sh["decoder_ch"])
    net.load_state_dict(sd)
    net.to(dev).eval()
    q = V.azel_to_dir(a.az, a.el)
    trot = T.camera_axes((-q)[None])[0][0]
    t = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=dev)[None]
    view = S.view_vector(t(a.dist * q), t(trot))
    sig = torch.tensor(sigs[name], dtype=torch.float32, device=dev)[None]
    cfg = ck.get("args", {}) or {}
    bg = torch.tensor(cfg.get("bg", [1.0, 1.0, 1.0]), dtype=torch.float32, device=dev).view(1, 3, 1, 1)
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        o = net.decode(sig, view)
    alpha = torch.sigmoid(o["alpha_logit"])
    comp = alpha * o["rgb"] + (1.0 - alpha) * bg
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save = lambda n, x: np.save(out / f"{n}.npy", x.detach().float().squeeze(0).cpu().numpy().astype(np.float32))
    save("rgb", o["rgb"]); save("nrm", o["nrm"]); save("alpha", alpha); save("comp", comp); save("depth", o["depth"])
    save("view", view); save("signature", sig)
    json.dump(dict(asset=name, az=a.az, el=a.el, dist=a.dist, k=3, res=int(sh["resolution"]), vis_tol=0.04, arch="signature",
                   idx=[0, 0, 0], bary=[1.0, 0.0, 0.0], valid=[True, False, False]),      # unused: there are no source views
              open(out / "meta.json", "w"), indent=1)
    print(f"[ref] signature model: {name} az={a.az} el={a.el} (dist {a.dist} is not an input of this model) signature from {sig_path} -> {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="refs/frame0")
    ap.add_argument("--asset", default=None)
    ap.add_argument("--az", type=float, default=35.0)
    ap.add_argument("--el", type=float, default=20.0)
    ap.add_argument("--dist", type=float, default=2.5)
    ap.add_argument("--k", type=int, default=3, choices=[3, 6])
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--weights", choices=["ema", "raw"], default="ema")
    ap.add_argument("--signatures", default=None, help="signature model: baked signatures to use (default: see archs.find_signatures)")
    a = ap.parse_args()

    ns = argparse.Namespace(ckpt=a.ckpt, weights=a.weights, cache_dir=str(PROJECT / "gpu_cache"), data_root=str(PROJECT / "assets2"),
                            calib_dir=None, k=a.k, fmt="png", quality=95, grid_cols=0, max_assets=12)

    # The viewer's Renderer builds T.ImpostorNet. For a texture/geometry checkpoint hand it that network instead (the reference
    # must come from the ORIGINAL PyTorch model: none of the export patches are applied here).
    base = PROJECT / "runs" / "impostor"
    ck_path = Path(T.norm_path(a.ckpt)) if a.ckpt else next((p for p in (base / "ckpt_best.pt", base / "ckpt_last.pt") if p.exists()), base / "ckpt_best.pt")
    arch = "impostor"
    if ck_path.exists():
        _ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
        _sd = _ck["model" if a.weights == "raw" else "ema"]
        arch = archs.detect_arch(_sd) or "impostor"
        if arch == "signature":
            if a.weights != "ema":
                raise SystemExit("dump_reference: signature checkpoints must use --weights ema (the signatures are baked from the EMA weights)")
            dump_signature(a, ck_path, _ck, _sd)
            return
        if arch == "texgeo":
            _sh = archs.shapes_of(arch, _sd)
            TG = archs.texgeo_module()
            T.ImpostorNet = lambda base=32, fast=False, _sh=_sh: TG.TextureGeometryNet(
                base=_sh["base"], c=_sh["c"], widths=_sh["widths"], signature_dim=_sh["signature_dim"],
                cond_dim=_sh["cond_dim"], view_freqs=_sh["view_freqs"])
        del _ck, _sd
    r = V.Renderer(ns)
    name = a.asset or next((n for n in r.names if r.split.get(n) == "VAL"), r.names[0])
    r.set_asset(name)
    asset, dev, K = r.asset, r.dev, a.k

    q = V.azel_to_dir(a.az, a.el)
    idx, bary, valid = asset.sel.select(q, K)
    tpos = a.dist * q
    trot = T.camera_axes((-q)[None])[0][0]
    it = torch.as_tensor(idx, dtype=torch.long, device=dev)
    t = lambda x, dt: torch.as_tensor(np.array(x), dtype=dt, device=dev)[None]
    g = dict(src_rgb=(asset.pad[it].float() / 255.0)[None], src_nrm=asset.nrm[it].float()[None],
             src_depth=asset.depth[it].float()[None], src_mask=asset.mask[it].float()[None],
             src_pos=asset.pos[it][None], src_rot=asset.rot[it][None],
             src_bary=t(bary, torch.float32), src_valid=t(valid, torch.bool),
             tgt_pos=t(tpos, torch.float32), tgt_rot=t(trot, torch.float32))
    with torch.no_grad():
        w = T.warp_sources(g, K, r.geom, r.vis_tol)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=r.amp):
            o = r.net(w)
    alpha = torch.sigmoid(o["alpha_logit"])
    comp = alpha * o["rgb"] + (1.0 - alpha) * r.bg

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save = lambda n, x: np.save(out / f"{n}.npy", x.detach().float().squeeze(0).cpu().numpy().astype(np.float32))
    save("feats", w["feats"]); save("glob", w["glob"]); save("rgb", o["rgb"]); save("nrm", o["nrm"])
    save("alpha", alpha); save("comp", comp); save("depth", o["depth"])
    json.dump(dict(asset=name, az=a.az, el=a.el, dist=a.dist, k=K, res=r.res, vis_tol=r.vis_tol, arch=arch,
                   idx=[int(i) for i in idx], bary=[float(b) for b in bary], valid=[bool(v) for v in valid]),
              open(out / "meta.json", "w"), indent=1)
    print(f"[ref] {name} az={a.az} el={a.el} dist={a.dist} K={K} sources={[int(asset.ids[i]) for i in idx]} -> {out}")


if __name__ == "__main__":
    main()
