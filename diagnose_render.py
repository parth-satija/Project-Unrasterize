"""
One-frame diagnostic for render_rotation.py's black-image issue.

Loads the checkpoint, signature, and one real base view, then prints
min/mean/max at every stage (signature -> viewpoint/lighting -> rgb_lo ->
rgb_hi) so we can see exactly where values collapse toward zero.

Usage (same args as render_rotation.py, minus --n_frames/--out_dir):
    python diagnose_render.py \
        --checkpoint ./runs/poc/checkpoint_epoch0199.pt \
        --signatures ./poc_signature.pt \
        --asset_id my_test_asset \
        --views_dir ./renders/my_test_asset
"""

import argparse

import torch

from train_neural_texture_geometry import Compositor, TrainConfig
from render_rotation import load_base_views


def stats(name, t: torch.Tensor):
    t = t.detach().float()
    n_nan = torch.isnan(t).sum().item()
    n_inf = torch.isinf(t).sum().item()
    print(f"  {name:12s} shape={tuple(t.shape)} "
          f"min={t.min().item():+.4f} mean={t.mean().item():+.4f} "
          f"max={t.max().item():+.4f} nan={n_nan} inf={n_inf}")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--signatures", required=True)
    p.add_argument("--asset_id", required=True)
    p.add_argument("--views_dir", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")

    cfg = TrainConfig()
    model = Compositor(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    print(f"checkpoint keys: {list(ckpt.keys())}")
    if "epoch" in ckpt:
        print(f"checkpoint epoch: {ckpt['epoch']}  val_loss: {ckpt.get('val_loss')}")
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    print(f"missing keys: {missing}")
    print(f"unexpected keys: {unexpected}")
    model.eval()

    # 1) how many parameters are literally all-zero (sign of an
    #    untrained/randomly-reset submodule, e.g. a bad partial load)
    zero_params = sum(1 for p_ in model.parameters() if torch.count_nonzero(p_) == 0)
    total_params = sum(1 for _ in model.parameters())
    print(f"all-zero parameter tensors: {zero_params}/{total_params}")

    signatures = torch.load(args.signatures, map_location=device)
    print(f"signature keys (first 10): {list(signatures.keys())[:10]}")
    if args.asset_id not in signatures:
        raise KeyError(f"'{args.asset_id}' not in {args.signatures}")
    signature = signatures[args.asset_id].to(device).unsqueeze(0)
    stats("signature", signature)

    base_views = load_base_views(args.views_dir, cfg.viewpoint_dim, cfg.lighting_dim)
    print(f"loaded {len(base_views)} base views from {args.views_dir}")
    _, pose_vec, light_vec = base_views[0]
    viewpoint = pose_vec.unsqueeze(0).to(device)
    lighting = light_vec.unsqueeze(0).to(device)
    stats("viewpoint", viewpoint)
    stats("lighting", lighting)

    dummy_ref = torch.zeros(1, 3, cfg.low_res, cfg.low_res, device=device)
    out = model.forward_from_signature(signature, dummy_ref, viewpoint, lighting)
    for key in ["rgb_lo", "depth_lo", "normal_lo", "rgb_hi", "depth_hi"]:
        stats(key, out[key])


if __name__ == "__main__":
    main()