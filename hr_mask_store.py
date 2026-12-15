"""
hr_mask_store.py -- exact silhouette coverage targets for the 2D silhouette mask network (docs/co6funcnet/08-plan-2d-silhouette.md).

For every training / validation view this holds the 1024 px render mask (`hr.gzc`, depth > 0) area-downsampled to the working resolution:
a coverage map in [0, 1] whose 0.5 contour lies at sub-pixel accuracy on the true outline (a binary mask at 256 px could only place it to
whole pixels = 4 px of the 1024 render). The store is indexed exactly like the CurveStore: sample index == global view index of the plans.

    store = HrMaskStore(plans, cfg, device)           # decodes once, caches next to the curve cache
    cov = store.get(ids)                              # float32 [B, H, H] in [0, 1]; ids = the sample ids given to CurveStore.gather
                                                      # (stride 1, as CurveStoreN requires: sample index == global view index)

Sanity check (compare with the target depth > 0 of the PNG / zstd store, dump a picture):
    python hr_mask_store.py --data_root assets3 --data_mode png --calib_dir <calib_cache> --check 8 --save_png plots/hrmask
"""
from __future__ import annotations

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch


def coverage(dep, H):
    """Hi-res depth [res, res] (0 = background) -> coverage [H, H] uint8 (0..255): the share of the r x r hi-res pixels inside each working
    pixel that belong to the object. Pixel i of the working image covers hi-res pixels [r*i, r*i + r), the same pixel-centre convention
    as the camera model (cx = res / 2)."""
    res = dep.shape[0]
    if dep.shape != (res, res) or res % H:
        raise ValueError(f"hi-res frame {dep.shape} is not an integer multiple of the working resolution {H}")
    r = res // H
    cov = (dep > 0).astype(np.float32).reshape(H, r, H, r).mean(axis=(1, 3))
    return np.rint(cov * 255.0).astype(np.uint8)


class HrMaskStore:
    def __init__(self, plans, cfg, device, cache_dir=None, workers=4, reader=None):
        """plans: co1.AssetPlan list (needs .asset.dir, .asset.ids, .asset.name, .kept, .n), the same list the CurveStore got.
        reader: optional replacement of regate_curves._hr_depth_reader (path -> (read(view_id) -> depth, res, row)); used by the tests."""
        self.device, self.H = device, int(cfg.resolution)
        self._reader = reader
        cdir = Path(cache_dir or cfg.curve_cache or Path(cfg.out_dir) / "curve_cache")
        cdir.mkdir(parents=True, exist_ok=True)
        parts = []
        for p in plans:
            parts.append(self._asset(p, cdir, workers))
        self.cov = torch.from_numpy(np.concatenate(parts)).to(device)             # uint8 [N, H, H]
        self.n = len(self.cov)
        print(f"[data] hi-res silhouette coverage: {self.n} views at {self.H} px, {self.cov.numel() / 2 ** 20:.0f} MiB on {device}")

    def _asset(self, p, cdir, workers):
        gz = p.asset.dir / "hr.gzc"
        if not gz.exists():
            raise RuntimeError(f"{p.asset.name}: no hr.gzc (it is needed for the silhouette targets; curves2.npz needs it too)")
        ids = [int(p.asset.ids[i]) for i in p.kept]
        st = gz.stat()
        tag = hashlib.sha1(f"{st.st_size}_{st.st_mtime_ns}_{self.H}_{ids}".encode()).hexdigest()
        cf = cdir / f"{p.asset.name}.hrmask{self.H}.npz"
        if cf.exists():
            z = np.load(cf, allow_pickle=False)
            if str(z["tag"]) == tag:
                return z["cov"]
        read, res, row = (self._reader or _default_reader)(gz)
        missing = [v for v in ids if int(v) not in row]
        if missing:
            raise RuntimeError(f"{p.asset.name}: hr.gzc has no depth for views {missing[:5]}")
        with ThreadPoolExecutor(max(1, workers)) as ex:                            # zstd releases the GIL
            cov = np.stack(list(ex.map(lambda v: coverage(read(v), self.H), ids)))
        np.savez(cf, tag=np.array(tag), cov=cov)
        return cov

    def get(self, idx):
        return self.cov[idx.to(self.cov.device).long()].float() / 255.0


def _default_reader(path):
    from regate_curves import _hr_depth_reader
    return _hr_depth_reader(path)


def _check(cfg, n_views, save_png):
    import math
    import train_fu8curves as f8
    fu, co1 = f8.fu, f8.co1
    if fu.tc is None:
        fu.tc = co1.StandaloneTC(f8.norm_path(cfg.out_dir))
    cfg.data_root, cfg.out_dir = f8.norm_path(cfg.data_root), f8.norm_path(cfg.out_dir)
    dev = co1.setup_device(cfg)
    assets = fu.build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    order = np.random.default_rng(cfg.seed).permutation(len(usable))
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    val_a = [a for a in (usable[i] for i in order[:nval]) if fu.curves_ok(a)]
    plans = [co1.AssetPlan(a, cfg) for a in val_a]
    store = HrMaskStore(plans, cfg, dev)
    depth = fu.PngDepth(plans, cfg, dev)
    ids = torch.linspace(0, store.n - 1, min(n_views, store.n), device=dev).long()
    cov, d = store.get(ids), depth.get(ids)
    binary = (cov > 0.5)
    lowres = torch.isfinite(d) & (d > 0)
    agree = (binary == lowres).float().mean().item()
    inter, union = (binary & lowres).sum().item(), (binary | lowres).sum().item()
    edge = ((cov > 0.02) & (cov < 0.98)).float().mean().item()
    print(f"[check] {len(ids)} views: coverage>0.5 agrees with the {cfg.resolution} px depth>0 on {agree * 100:.2f}% of pixels, IoU {inter / max(union, 1):.4f}; "
          f"{edge * 100:.2f}% of pixels are partial coverage (the sub-pixel information a binary mask lacks)")
    print("        a clean result is agreement > 99% and IoU > 0.98; a mirrored or shifted picture would show up as a much lower IoU")
    if save_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        Path(save_png).parent.mkdir(parents=True, exist_ok=True)
        for k in range(min(4, len(ids))):
            fig, ax = plt.subplots(1, 3, figsize=(12, 4))
            ax[0].imshow(cov[k].cpu(), cmap="gray"); ax[0].set_title("hi-res coverage")
            ax[1].imshow(lowres[k].float().cpu(), cmap="gray"); ax[1].set_title(f"{cfg.resolution} px depth > 0")
            ax[2].imshow((cov[k] - lowres[k].float()).cpu(), cmap="coolwarm", vmin=-1, vmax=1); ax[2].set_title("difference")
            for a in ax:
                a.axis("off")
            fig.savefig(f"{save_png}_{k:02d}.png", dpi=110)
            plt.close(fig)


def main():
    import train_fu8curves as f8

    def extra(p):
        f8.extra_args(p)
        p.add_argument("--check", type=int, default=0, help="compare the coverage with the low-resolution depth on this many validation views")
        p.add_argument("--save_png", type=str, default="")
    cfg = f8.fu.parse_args(extra=extra)
    if not cfg.check:
        sys.exit("nothing to do: pass --check N")
    _check(cfg, cfg.check, cfg.save_png)


if __name__ == "__main__":
    main()
