"""
ref_silhouette_msq.py -- step 1 of docs/co6funcnet/08-plan-2d-silhouette.md (no learning, no runtime change).

Question it answers: how good is the outline of the *warped mask* of a target view, drawn as a marching-squares iso-contour of the blurred
mask, compared with the silhouette targets (curves2.npz type 0)?

For every validation view it
  1. warps the K = 3 source depth maps into the target exactly like train_fu7functest.build_inputs (Geom.splat + close_holes, amin over K),
  2. takes mask = the warped depth is finite and > 0, optionally blurs it (--blur_sigma, in working-resolution pixels),
  3. extracts the 0.5 iso-contour with marching squares (segments share end points, so the outline is connected),
  4. scores the contour points against the type-0 target points in pixels of a 1024 px render (the same px scale as val_f1_2_contour):
     precision / recall within 1 and 2 px, F1, median and p90 of the recall distance.

Compare "f1_2" with the F1@2 of the contour class that train_fu8curves.py logs (val_f1_2_contour) for the slot model.

    python ref_silhouette_msq.py --data_root assets3 --cache_dir ./assets3_zstd --data_mode png --calib_dir <calib_cache> \
           --blur_sigma 0 0.7 1.0 1.5 --max_views 200 [--save_png plots/msq]
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train_fu8curves as f8

fu, co1 = f8.fu, f8.co1

# marching squares: corners a=top-left (8), b=top-right (4), c=bottom-right (2), d=bottom-left (1); edges T, R, B, L
_CASES = {1: [("L", "B")], 2: [("B", "R")], 3: [("L", "R")], 4: [("T", "R")], 6: [("T", "B")], 7: [("T", "L")], 8: [("T", "L")],
          9: [("T", "B")], 11: [("T", "R")], 12: [("L", "R")], 13: [("B", "R")], 14: [("L", "B")]}
_SADDLE = {5: ([("T", "L"), ("B", "R")], [("T", "R"), ("L", "B")]),      # (centre inside, centre outside)
           10: ([("T", "R"), ("L", "B")], [("T", "L"), ("B", "R")])}


def marching_squares(Fld, level=0.5):
    """Iso-contour of a 2D field on the pixel-centre grid -> segments [S, 2, 2] of (x, y) in pixel-centre coordinates
    (x = column, y = row, so the centre of pixel (row i, col j) is (j, i))."""
    a, b, c, d = Fld[:-1, :-1], Fld[:-1, 1:], Fld[1:, 1:], Fld[1:, :-1]
    idx = (a >= level) * 8 + (b >= level) * 4 + (c >= level) * 2 + (d >= level) * 1
    H, W = idx.shape
    jj, ii = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))

    def t(p, q):                                                     # where the level lies between two corner values
        den = q - p
        return np.where(np.abs(den) < 1e-12, 0.5, (level - p) / np.where(np.abs(den) < 1e-12, 1.0, den))

    E = {"T": np.stack([jj + t(a, b), ii], -1), "R": np.stack([jj + 1, ii + t(b, c)], -1),
         "B": np.stack([jj + t(d, c), ii + 1], -1), "L": np.stack([jj, ii + t(a, d)], -1)}
    centre = (a + b + c + d) / 4.0 >= level
    segs = []
    for case, pairs in _CASES.items():
        m = idx == case
        if m.any():
            segs += [np.stack([E[p][m], E[q][m]], 1) for p, q in pairs]
    for case, (inside, outside) in _SADDLE.items():
        for m, pairs in ((idx == case) & centre, inside), ((idx == case) & ~centre, outside):
            if m.any():
                segs += [np.stack([E[p][m], E[q][m]], 1) for p, q in pairs]
    return np.concatenate(segs, 0) if segs else np.zeros((0, 2, 2))


def gaussian_blur(x, sigma):
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(3 * sigma)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1))


def warped_mask(b, cfg, geom):
    """The warped target depth of build_inputs (same calls), returned as a float mask [B, H, H]."""
    K = 3
    B = b["tgt_h"].shape[0]
    tp, tR = b["tgt_cpos"], b["tgt_crot"]
    sd = b["src_depth"][:, :K].float()
    N, H = B * K, sd.shape[-1]
    ok = (sd > 0) & b["src_valid"][:, :, None, None]
    D = geom.splat(sd.reshape(N, H, H), ok.reshape(N, H, H), b["src_crot"].reshape(N, 3, 3), b["src_cpos"].reshape(N, 3),
                   tR.repeat_interleave(K, 0), tp.repeat_interleave(K, 0))
    D = co1.close_holes(D.unsqueeze(1)).view(B, K, H, H).amin(1)
    return (torch.isfinite(D) & (D > 0) & (D < 1e6)).float()


def px_to_xy(u, v, geom, h):
    """Pixel-centre coordinates in the working-resolution image -> normalised target-frame x, y (the inverse of build_inputs)."""
    return (u + 0.5 - geom.cx) / (geom.f * h), (geom.cy - (v + 0.5)) / (geom.f * h)


def densify(seg):
    """Segment end points plus the middle: [S, 2, 2] -> [3S, 2]."""
    return np.concatenate([seg[:, 0], seg[:, 1], 0.5 * (seg[:, 0] + seg[:, 1])], 0)


def score(pred, gt):
    """pred [P, 2], gt [G, 2] in px of the 1024 render -> distances (precision side, recall side) and the mean vector from each
    predicted point to its nearest target point (a constant shift shows up here, a uniform growth or shrink averages out to ~0)."""
    if len(pred) == 0 or len(gt) == 0:
        return np.full(len(pred), 64.0), np.full(len(gt), 64.0), np.zeros((0, 2))
    D = torch.cdist(torch.as_tensor(pred, dtype=torch.float32), torch.as_tensor(gt, dtype=torch.float32))
    near = D.argmin(1).numpy()
    return D.min(1).values.clamp(max=64).numpy(), D.min(0).values.clamp(max=64).numpy(), gt[near] - pred


def clean_mask(m, min_area):
    """Drop foreground specks and fill background holes smaller than min_area pixels (the real loops of the targets are >= 60 px at 1024)."""
    if min_area <= 0:
        return m
    from scipy import ndimage as ndi
    for val in (True, False):
        lab, n = ndi.label(m > 0.5 if val else m <= 0.5)
        if n:
            area = np.bincount(lab.ravel())
            small = np.isin(lab, np.nonzero(area < min_area)[0]) & (lab > 0)
            m = np.where(small, 0.0 if val else 1.0, m)
    return m


def extra(p):
    f8.extra_args(p)
    p.add_argument("--blur_sigma", type=float, nargs="+", default=[0.0, 1.0], help="Gaussian sigma(s) in working-resolution pixels to try")
    p.add_argument("--erode", type=int, nargs="+", default=[0], help="erode the warped mask by N working-resolution pixels before the contour (the splat and hole closing can grow it)")
    p.add_argument("--level", type=float, nargs="+", default=[0.5], help="iso level of the blurred mask; above 0.5 shrinks the outline by a sub-pixel amount (needs blur_sigma > 0)")
    p.add_argument("--min_area", type=int, nargs="+", default=[0], help="remove mask specks / fill holes below this many working-resolution pixels")
    p.add_argument("--max_views", type=int, default=200, help="validation views to score")
    p.add_argument("--save_png", type=str, default="", help="prefix: write a few overlays (target white, contour red) with matplotlib")


def main():
    cfg = fu.parse_args(extra=extra)
    if fu.tc is None:
        fu.tc = co1.StandaloneTC(f8.norm_path(cfg.out_dir))
    cfg.data_root, cfg.out_dir = f8.norm_path(cfg.data_root), f8.norm_path(cfg.out_dir)
    cfg.data_mode = "png" if cfg.data_mode == "none" else cfg.data_mode
    dev = co1.setup_device(cfg)
    assets = fu.build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    order = np.random.default_rng(cfg.seed).permutation(len(usable))           # same split as the training scripts
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    val_a = [a for a in (usable[i] for i in order[:nval]) if fu.curves_ok(a)]
    if not val_a:
        sys.exit("No validation asset with curves.")
    plans = [co1.AssetPlan(a, cfg) for a in val_a]
    store = f8.CurveStoreN(plans, cfg, dev, fu.PngDepth(plans, cfg, dev))
    geom = co1.Geom(cfg.resolution, co1.focal_px(cfg.resolution, math.radians(cfg.fov_deg) if cfg.fov_deg else co1.fov_default()), dev)
    h_full = (geom.H / 2.0) / geom.f
    print(f"[data] validation assets {[a.name for a in val_a]}, {store.n_samples} views, scoring up to {cfg.max_views}")

    ids_all = torch.arange(0, store.n_samples, max(1, cfg.val_stride), device=dev)[:cfg.max_views]
    combos = [(s, e, lv, ma) for s in cfg.blur_sigma for e in cfg.erode for lv in cfg.level for ma in cfg.min_area]
    res = {c: dict(P=[], R=[], V=[], n=0) for c in combos}
    shown = 0
    for i in range(0, len(ids_all), max(1, cfg.batch_size // 2)):
        b = store.gather(ids_all[i:i + max(1, cfg.batch_size // 2)], 3)
        w = fu.build_inputs(b, cfg, geom, h_full)
        mask0 = warped_mask(b, cfg, geom)
        if i == 0:
            print(f"[diag] warped depth fills {float(mask0.mean()):.3f} of the frame; frame {mask0.shape[-1]} px, geom.cx {float(geom.cx):.2f} cy {float(geom.cy):.2f} f {float(geom.f):.2f}")
        for e in cfg.erode:
            mask = mask0 if e <= 0 else -F.max_pool2d(-mask0.unsqueeze(1), 2 * e + 1, 1, e)[:, 0]
            for ma in cfg.min_area:
                mk = np.stack([clean_mask(m, ma) for m in mask.cpu().numpy().astype(np.float64)])
                mk = torch.as_tensor(mk, dtype=torch.float32, device=mask.device)
                for s in cfg.blur_sigma:
                  field_all = gaussian_blur(mk.unsqueeze(1), s)[:, 0].cpu().numpy().astype(np.float64)
                  for lv in cfg.level:
                    field = field_all
                    for k in range(field.shape[0]):
                        seg = marching_squares(field[k], lv)
                        pts = densify(seg)
                        h = float(b["tgt_h"][k])
                        x, y = px_to_xy(pts[:, 0], pts[:, 1], geom, h) if len(pts) else (pts[:, 0], pts[:, 1])
                        sc = float(w["sc"][k].reshape(-1)[0])
                        pred = np.stack([np.asarray(x), np.asarray(y)], 1) * sc
                        gm = (w["gt_valid"][k] & (w["gt_typ"][k] == 0)).cpu().numpy()
                        gt = (w["gt_xy"][k].cpu().numpy()[gm]) * sc
                        if len(gt) == 0:
                            continue
                        dp, dr, vec = score(pred, gt)
                        r_ = res[(s, e, lv, ma)]
                        r_["P"].append(dp); r_["R"].append(dr); r_["V"].append(vec); r_["n"] += 1
                        if cfg.save_png and (s, e, lv, ma) == combos[-1] and shown < 6:
                            try:
                                import matplotlib
                                matplotlib.use("Agg")
                                import matplotlib.pyplot as plt
                                fig, ax = plt.subplots(figsize=(6, 6), facecolor="#101419")
                                ax.set_facecolor("#101419"); ax.set_aspect("equal"); ax.invert_yaxis(); ax.axis("off")
                                ax.scatter(gt[:, 0], gt[:, 1], s=1, c="white", label="target (curves2 type 0)")
                                ax.scatter(pred[:, 0], pred[:, 1], s=1, c="#ff5555", label="mask contour")
                                Path(cfg.save_png).parent.mkdir(parents=True, exist_ok=True)
                                fig.savefig(f"{cfg.save_png}_{shown:02d}.png", dpi=150, facecolor=fig.get_facecolor())
                                plt.close(fig)
                                shown += 1
                            except ImportError:
                                cfg.save_png = ""
    print("\nsigma  erode  level  min_area  views   P@1    R@1    F1@1   P@2    R@2    F1@2   median(R)  p90(R)  mean shift to target (px: x, y)")
    for (s, e, lv, ma), r in res.items():
        if not r["P"]:
            print(f"{s:<6} {e:<6} {lv:<6} {ma:<9} no scored views")
            continue
        P, R, V = np.concatenate(r["P"]), np.concatenate(r["R"]), np.concatenate(r["V"])
        f = lambda px: (lambda p, q: (p, q, 2 * p * q / max(p + q, 1e-9)))(float((P <= px).mean()), float((R <= px).mean()))
        p1, r1, f1 = f(1.0)
        p2, r2, f2 = f(2.0)
        print(f"{s:<6} {e:<6} {lv:<6} {ma:<9} {r['n']:<7} {p1:.3f}  {r1:.3f}  {f1:.3f}  {p2:.3f}  {r2:.3f}  {f2:.3f}  {np.median(R):<9.2f}  {np.quantile(R, 0.9):<6.2f}  ({V[:, 0].mean():+.1f}, {V[:, 1].mean():+.1f})")
    print("\nshare of contour points (precision side) and target points (recall side) within d px of the other set, 1024 px units; 1 working pixel = "
          f"{1024 / cfg.resolution:.0f} px")
    print("sigma  erode  level  min_area   side   <=1     <=2     <=3     <=4     <=6     <=8     <=12")
    for (s, e, lv, ma), r in res.items():
        if not r["P"]:
            continue
        for name, key in (("P", "P"), ("R", "R")):
            X = np.concatenate(r[key])
            print(f"{s:<6} {e:<6} {lv:<6} {ma:<9}  {name}      " + "  ".join(f"{float((X <= d).mean()):.3f}" for d in (1, 2, 3, 4, 6, 8, 12)))
    print("\nCompare F1@2 with val_f1_2_contour in the Fu8Curves log (slot silhouette).")


if __name__ == "__main__":
    main()
