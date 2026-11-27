"""
Rotating-object inference demo.

Loads a trained checkpoint and a baked per-asset signature (from
`train_neural_texture_geometry.py bake`), sweeps a virtual camera in a full
azimuth rotation around the asset, and writes out one PNG frame per angle
(optionally stitched into an mp4 with ffmpeg if available).

This is pure inference: the encoder is NEVER called here. Only
Compositor.forward_from_signature() runs, using the cached signature -- this
is the "near-zero cost, cache at first visibility" runtime path described in
Section 12 of the architecture doc, and it's the actual deliverable that
demonstrates the novel-angle claim from Section 19 in motion rather than at
a single held-out frame.

Viewpoint/lighting vectors are NOT synthesized. They are loaded directly
from the asset's real view_XX_pose.json / view_XX_light.json files (the
same files and loader convention MultiViewAssetDataset uses at training
time), sorted into a ring by an inferred azimuth and smoothly nlerp'd
between neighbours for n_frames. This guarantees every frame is either an
exact training-distribution vector or a blend of two real ones -- never a
guessed encoding. See load_base_views() / _infer_azimuth() for the one
inferred (not renderer-confirmed) piece: which axis ordering counts as
"azimuth" for sorting purposes.

Usage:
    python render_rotation.py \
        --checkpoint ./runs/poc/checkpoint_epoch0199.pt \
        --signatures ./poc_signature.pt \
        --asset_id my_test_asset \
        --views_dir ./renders/my_test_asset \
        --out_dir ./rotation_frames \
        --n_frames 120
"""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from train_neural_texture_geometry_legacy import Compositor, TrainConfig


def _load_vec_json(path: Path, dim: int) -> torch.Tensor:
    """
    Load a "vec" field exactly the way MultiViewAssetDataset does at train
    time: raw floats from JSON, zero-padded/truncated to `dim`. No other
    transform -- this is the one guaranteed-correct way to get a vec in the
    model's expected encoding, since it's the literal training-time loader.
    """
    data = json.loads(Path(path).read_text())
    vec = torch.tensor(data.get("vec", [0.0] * dim), dtype=torch.float32)
    if vec.numel() < dim:
        vec = F.pad(vec, (0, dim - vec.numel()))
    elif vec.numel() > dim:
        vec = vec[:dim]
    return vec


def _infer_azimuth(pose_vec: torch.Tensor) -> float:
    """
    Best-effort azimuth extraction for SORTING/INTERPOLATION ORDER ONLY.

    Inspection of real view_XX_pose.json files shows indices [3:7] form a
    unit-norm 4-vector (quaternion-like: w~0, x~0, y, z for the sampled
    view). We use atan2(z, y) of that block purely to order the 60 base
    views into a ring and interpolate between neighbours -- this is INFERRED
    from data, not confirmed against your renderer's source code. If you
    have the renderer, verify this matches its actual azimuth convention;
    if it's off, frames will still be valid (in-distribution) vecs, just
    possibly out of the order you expect.
    """
    return math.atan2(pose_vec[6].item(), pose_vec[5].item())


def load_base_views(views_dir: str, viewpoint_dim: int = 16, lighting_dim: int = 32):
    """
    Load all real (pose_vec, light_vec) pairs for one asset's base renders
    (the view_XX_pose.json / view_XX_light.json files used at training
    time), sorted by inferred azimuth. These are the actual training-time
    vectors -- no synthesis involved.
    """
    views_dir = Path(views_dir)
    pose_paths = sorted(views_dir.glob("view_*_pose.json"))
    if not pose_paths:
        raise FileNotFoundError(f"No view_*_pose.json files found under {views_dir}")

    entries = []
    for pose_path in pose_paths:
        stem = pose_path.name[: -len("_pose.json")]
        light_path = views_dir / f"{stem}_light.json"
        pose_vec = _load_vec_json(pose_path, viewpoint_dim)
        if light_path.exists():
            light_vec = _load_vec_json(light_path, lighting_dim)
        else:
            light_vec = torch.zeros(lighting_dim, dtype=torch.float32)
        entries.append((_infer_azimuth(pose_vec), pose_vec, light_vec))

    entries.sort(key=lambda e: e[0])
    return entries


def _nlerp_block(a: torch.Tensor, b: torch.Tensor, t: float,
                  start: int = 3, end: int = 7) -> torch.Tensor:
    """
    Linearly interpolate a pose vec, but renormalize the unit-norm block at
    [start:end] (the quaternion-like sub-vector) after blending, since plain
    lerp on unit vectors drifts off the unit sphere. Standard nlerp.
    """
    out = torch.lerp(a, b, t)
    block = out[start:end]
    norm = block.norm()
    if norm > 1e-8:
        out = out.clone()
        out[start:end] = block / norm
    return out


def build_frame_vectors(base_views, n_frames: int):
    """
    Produce n_frames (viewpoint, lighting) pairs by walking around the
    sorted ring of real base-view vectors and nlerp-ing between neighbours.
    Every frame is either an exact real vec or a blend of two real,
    in-distribution vecs -- never a guessed encoding.
    """
    n_base = len(base_views)
    frames = []
    for i in range(n_frames):
        pos = (i / n_frames) * n_base
        idx0 = int(math.floor(pos)) % n_base
        idx1 = (idx0 + 1) % n_base
        t = pos - math.floor(pos)

        _, pose0, light0 = base_views[idx0]
        _, pose1, light1 = base_views[idx1]

        viewpoint = _nlerp_block(pose0, pose1, t)
        lighting = torch.lerp(light0, light1, t)
        frames.append((viewpoint, lighting))
    return frames


@torch.no_grad()
def render_rotation(checkpoint_path: str, signatures_path: str, asset_id: str,
                     views_dir: str, out_dir: str, n_frames: int = 120,
                     resolution: int = None, device: str = None):
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    cfg = TrainConfig()
    model = Compositor(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    signatures = torch.load(signatures_path, map_location=device)
    if asset_id not in signatures:
        available = ", ".join(list(signatures.keys())[:10])
        raise KeyError(f"'{asset_id}' not found in {signatures_path}. "
                        f"Available: {available}{' ...' if len(signatures) > 10 else ''}")
    signature = signatures[asset_id].to(device).unsqueeze(0)  # (1, signature_dim)

    base_views = load_base_views(views_dir, cfg.viewpoint_dim, cfg.lighting_dim)
    frame_vectors = build_frame_vectors(base_views, n_frames)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[render_rotation] device={device} asset_id={asset_id} "
          f"n_frames={n_frames} n_base_views={len(base_views)}")

    # ref_image is unused by forward_from_signature except for shape
    # bookkeeping in this implementation -- pass a dummy tensor of the
    # right batch size.
    dummy_ref = torch.zeros(1, 3, cfg.low_res, cfg.low_res, device=device)

    for i, (viewpoint, lighting) in enumerate(frame_vectors):
        viewpoint = viewpoint.unsqueeze(0).to(device)
        lighting = lighting.unsqueeze(0).to(device)

        out = model.forward_from_signature(signature, dummy_ref, viewpoint, lighting)
        rgb = out["rgb_hi"].clamp(0, 1)[0]  # (3, H, W)

        _save_png(rgb, out_path / f"frame_{i:04d}.png")

        if i % 10 == 0:
            print(f"[render_rotation]  frame {i}/{n_frames}")

    print(f"[render_rotation] wrote {n_frames} frames -> {out_path}")
    print("[render_rotation] to stitch into a video (requires ffmpeg):")
    print(f"  ffmpeg -framerate 30 -i {out_path}/frame_%04d.png "
          f"-c:v libx264 -pix_fmt yuv420p {out_path}/rotation.mp4")


def _save_png(rgb_chw: torch.Tensor, path: Path):
    from PIL import Image
    import numpy as np
    arr = (rgb_chw.permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype("uint8")
    Image.fromarray(arr).save(path)


def parse_args():
    parser = argparse.ArgumentParser(description="Render a 360-degree rotation from a baked signature.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--signatures", type=str, required=True)
    parser.add_argument("--asset_id", type=str, required=True)
    parser.add_argument("--views_dir", type=str, required=True,
                         help="Directory containing this asset's real "
                              "view_XX_pose.json / view_XX_light.json files "
                              "(the same ones used at training time), e.g. "
                              "<data_root>/<asset_id>.")
    parser.add_argument("--out_dir", type=str, default="./rotation_frames")
    parser.add_argument("--n_frames", type=int, default=120)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    render_rotation(args.checkpoint, args.signatures, args.asset_id,
                     args.views_dir, args.out_dir, n_frames=args.n_frames)