"""
test_neural_impostor.py
=======================
Visualization / testing layer for train_neural_impostor.py.

It loads one or more checkpoints (EMA weights by default), rebuilds the exact same assets / calibration /
train-val split that the training run used, and lets you inspect what the impostor network does:

  * every output next to ground truth: colour, normals, depth, alpha
  * the two non-learned baselines from the validation code (nearest source, warp blend)
  * error heat-maps (RGB, normal angle, depth, alpha) and warp coverage
  * what the network was fed: the K source views, the warped sources and the learned blend weights
  * a view-sphere minimap (azimuth / elevation) coloured by per-view PSNR, click to jump
  * several checkpoints side by side (cycle with M, metrics table lists all of them)
  * "free" mode: orbit to ANY direction (no ground truth) to look for artefacts between the dataset views

Usage (Windows, from D:\\project)

    python test_neural_impostor.py                                   # interactive viewer, ckpt_best.pt + ckpt_last.pt
    python test_neural_impostor.py --ckpt runs\\impostor\\ckpt_best.pt
    python test_neural_impostor.py --assets asset3,asset7 --k 6
    python test_neural_impostor.py --mode export --assets val        # headless report (see below)

Viewer keys
    Left / Right      previous / next view   (Shift = 10 views)        [free mode: azimuth +-5 deg (Shift = 15)]
    Up / Down         +-10 views                                         [free mode: elevation +-5 deg]
    PageUp / PageDown, P / N   previous / next asset  (held-out validation assets come first)
    M                 cycle checkpoint shown in the prediction panels
    K                 toggle K=3 / K=6 source views
    F                 toggle dataset (leave-one-out, with ground truth) <-> free orbit (no ground truth)
    1..6              toggle panel groups: 1 main, 2 geometry, 3 mask/warp, 4 sources, 5 warped sources, 6 blend weights
    E                 evaluate the whole current asset (colours the minimap, prints a summary + worst views)
    Space             autoplay (next view / orbit)
    S                 save the current montage as PNG to <report_dir>/
    + / -             larger / smaller tiles
    Click minimap     jump to the nearest view (dataset) or to that direction (free)
    H                 help      Q / Esc  quit

Export mode (--mode export) writes to --report_dir (default <ckpt dir>/test_report):
    metrics.csv              one row per (asset, view): every model + both baselines
    summary.json / summary.txt
    psnrmap_<asset>_<model>.png   view-sphere map coloured by PSNR(fg)
    worst_<asset>_<view>.png      montage of the --worst weakest views of each asset

Only torch, numpy, scipy and pillow are needed (tkinter ships with Python on Windows).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_neural_impostor as T   # noqa: E402  (same folder; training_controller is optional there)

NAN = float("nan")
METRIC_KEYS = ("psnr", "psnr_fg", "iou", "depth_l1", "normal_deg")
GROUP_NAMES = {"1": "main", "2": "geometry", "3": "mask / warp", "4": "sources", "5": "warped sources",
               "6": "blend weights"}

HELP = """Left/Right  view (Shift x10)     Up/Down  +-10 views
PgUp/PgDn or P/N  asset            M  next checkpoint
K  K=3 / K=6                       F  dataset <-> free orbit
1 main  2 geometry  3 mask/warp  4 sources  5 warped  6 blend weights
E  evaluate asset                  Space  autoplay
S  save montage                    + / -  tile size
Click minimap: jump to view / direction            Q  quit
Free mode: Left/Right azimuth, Up/Down elevation (no ground truth)"""

# --------------------------------------------------------------------------------------------------
# colour helpers (no matplotlib)
# --------------------------------------------------------------------------------------------------
_VIRIDIS = np.array([(68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)], np.float32)
_INFERNO = np.array([(0, 0, 4), (87, 16, 110), (188, 55, 84), (249, 142, 9), (252, 255, 164)], np.float32)


def colorize(x, pal):
    """x in [0,1] (any shape) -> uint8 [..., 3] through a piecewise-linear palette."""
    x = np.clip(np.nan_to_num(np.asarray(x, np.float32)), 0.0, 1.0)
    xs = np.linspace(0.0, 1.0, len(pal))
    return np.stack([np.interp(x, xs, pal[:, c]) for c in range(3)], -1).astype(np.uint8)


def chw_u8(a):
    return (np.clip(a, 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)


def blank(res, v=36):
    return np.full((res, res, 3), v, np.uint8)


def dir_to_azel(d):
    return math.degrees(math.atan2(d[1], d[0])), math.degrees(math.asin(float(np.clip(d[2], -1, 1))))


def azel_to_dir(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def fmt(x, spec=".2f", width=6):
    return f"{'n/a':>{width}}" if x is None or not math.isfinite(x) else f"{x:{width}{spec}}"


def default_cfg():
    """The training script's argparse defaults (so older checkpoints still work)."""
    old = sys.argv
    sys.argv = [old[0]]
    try:
        return T.parse_args()
    finally:
        sys.argv = old


# --------------------------------------------------------------------------------------------------
# drawing: montage + view-sphere minimap
# --------------------------------------------------------------------------------------------------
def compose(rows, tile, pad=4, title_h=16):
    cols = max(len(r) for r in rows)
    img = Image.new("RGB", (cols * (tile + pad) + pad, len(rows) * (tile + title_h + pad) + pad), (24, 24, 28))
    d = ImageDraw.Draw(img)
    for ri, row in enumerate(rows):
        for ci, (title, arr) in enumerate(row):
            x, y = pad + ci * (tile + pad), pad + ri * (tile + title_h + pad)
            d.text((x + 2, y + 2), title[:max(8, tile // 6)], fill=(225, 225, 225))
            img.paste(Image.fromarray(arr).resize((tile, tile), Image.BILINEAR), (x, y + title_h))
    return img


def draw_minimap(dirs, values=None, cur=None, srcs=None, query=None, size=(480, 240), caption=""):
    """Equirectangular view-sphere map. dirs (n,3); values (n,) optional (viridis, 5-95 percentile range)."""
    W, H = size
    img = Image.new("RGB", (W, H), (22, 22, 26))
    d = ImageDraw.Draw(img)
    for az in range(-180, 181, 30):
        x = (az + 180) / 360 * (W - 1)
        d.line([(x, 0), (x, H)], fill=(44, 44, 50))
    for el in range(-90, 91, 30):
        y = (90 - el) / 180 * (H - 1)
        d.line([(0, y), (W, y)], fill=(44, 44, 50))

    def xy(v):
        az, el = dir_to_azel(v)
        return (az + 180) / 360 * (W - 1), (90 - el) / 180 * (H - 1)

    lo = hi = None
    have = values is not None and np.isfinite(values).any()
    if have:
        lo, hi = float(np.nanpercentile(values, 5)), float(np.nanpercentile(values, 95))
    for i, v in enumerate(dirs):
        x, y = xy(v)
        if have and math.isfinite(values[i]):
            col = tuple(int(c) for c in colorize((values[i] - lo) / (hi - lo + 1e-9), _VIRIDIS))
        else:
            col = (105, 105, 115)
        d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=col)
    for v in (srcs if srcs is not None else []):
        x, y = xy(v)
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 255, 255))
    if cur is not None:
        x, y = xy(cur)
        d.ellipse([x - 10, y - 10, x + 10, y + 10], outline=(255, 70, 70), width=2)
    if query is not None:
        x, y = xy(query)
        d.line([(x - 9, y), (x + 9, y)], fill=(255, 70, 70), width=2)
        d.line([(x, y - 9), (x, y + 9)], fill=(255, 70, 70), width=2)
    cap = caption + (f"   range {lo:.1f}-{hi:.1f}" if have else "")
    d.text((4, H - 14), cap, fill=(205, 205, 205))
    return img


# --------------------------------------------------------------------------------------------------
# Tester: model loading, sample building, inference, metrics, tiles
# --------------------------------------------------------------------------------------------------
class Tester:
    def __init__(self, a):
        self.a = a
        self.dev = T.setup_device(None)
        self.amp = self.dev.type == "cuda" and not a.no_amp
        ckpts = [T.norm_path(p) for p in a.ckpt]
        missing = [p for p in ckpts if not Path(p).exists()]
        if missing:
            raise SystemExit(f"[error] checkpoint not found: {missing}")
        cks = [torch.load(p, map_location=self.dev, weights_only=False) for p in ckpts]

        cfg = default_cfg()
        for k, v in cks[0].get("args", {}).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        if a.data_root:
            cfg.data_root = a.data_root
        if a.out_dir:
            cfg.out_dir = a.out_dir
        cfg.data_root, cfg.out_dir = T.norm_path(cfg.data_root), T.norm_path(cfg.out_dir)
        self.cfg = cfg
        self.res = cfg.resolution
        self.fov = math.radians(cfg.fov_deg) if cfg.fov_deg else T.fov_default()
        self.geom = T.Geom(self.res, T.focal_px(self.res, self.fov), self.dev)
        self.bg = torch.tensor(cfg.bg, device=self.dev).view(1, 3, 1, 1)

        self.models = []
        for p, ck in zip(ckpts, cks):
            net = T.ImpostorNet(base=ck.get("args", {}).get("base_ch", cfg.base_ch),
                                fast=bool(ck.get("args", {}).get("fast", False))).to(self.dev)
            key = "model" if a.weights == "raw" else "ema"
            net.load_state_dict(ck[key])
            net.eval()
            res = ck.get("args", {}).get("resolution", self.res)
            if res != self.res:
                print(f"[warn] {p} was trained at resolution {res}, the first checkpoint at {self.res}")
            name = f"{Path(p).stem}@{ck.get('step', '?')}"
            while any(m["name"] == name for m in self.models):
                name += "'"
            self.models.append(dict(name=name, path=p, net=net, step=ck.get("step"), best=ck.get("best")))
            print(f"[model] {name}: {T.count_params(net):.2f} M params ({key} weights), best val PSNR(fg) "
                  f"{ck.get('best', NAN):.2f}")
        del cks

        # --- assets, calibration cache, and the same train/val split as run_train ---------------------
        calib = [Path(a.calib_dir)] if a.calib_dir else []
        calib += [Path(ckpts[0]).parent / "calib_cache", Path(cfg.out_dir) / "calib_cache"]
        self.cache_dir = next((c for c in calib if c.exists()), calib[0])
        root = Path(cfg.data_root)
        if not root.exists():
            raise SystemExit(f"[error] data_root not found: {root} (pass --data_root)")
        dirs = sorted([p for p in root.iterdir() if p.is_dir() and any(p.glob("view_*_pose.json"))],
                      key=lambda p: (len(p.name), p.name))
        self.assets = OrderedDict()
        t0 = time.time()
        for p in dirs:
            ast = T.Asset(p, cfg, self.cache_dir)
            self.assets[ast.name] = ast
        usable = list(self.assets.values()) if cfg.no_filter else [x for x in self.assets.values() if x.ok]
        order = np.random.default_rng(cfg.seed).permutation(len(usable))
        nval = min(cfg.val_assets, max(1, len(usable) // 5))
        val = {usable[i].name for i in order[:nval]}
        used = {x.name for x in usable}
        self.split = {n: ("VAL" if n in val else "train" if n in used else "flagged") for n in self.assets}
        print(f"[data] {len(self.assets)} assets in {time.time() - t0:.1f}s | held-out validation: {sorted(val)} "
              f"| calib cache: {self.cache_dir}")

        self.views = OrderedDict()      # decoded view LRU
        self.evals = {}                 # (asset, K) -> list of per-view rows

    # -- asset selection ------------------------------------------------------------------------------
    def select_assets(self, spec):
        names = list(self.assets)
        spec = spec or "all"
        if spec in ("val", "train", "flagged"):
            sel = [n for n in names if self.split[n] == spec]
        elif spec == "all":
            sel = sorted(names, key=lambda n: (self.split[n] != "VAL", names.index(n)))
        else:
            sel = [s.strip() for s in spec.split(",") if s.strip()]
            bad = [s for s in sel if s not in self.assets]
            if bad:
                raise SystemExit(f"[error] unknown asset(s) {bad}; available: {names}")
        if not sel:
            raise SystemExit(f"[error] no assets match --assets {spec!r} (splits: {self.split})")
        return sel

    # -- sample building ------------------------------------------------------------------------------
    def view_rec(self, asset, i):
        key = (asset.name, int(asset.ids[i]))
        if key in self.views:
            self.views.move_to_end(key)
            return self.views[key]
        rec = T.decode_view(asset.dir, int(asset.ids[i]), self.res, asset.R)
        self.views[key] = rec
        while len(self.views) > 192:
            self.views.popitem(last=False)
        return rec

    def make_batch(self, asset, K, t=None, q=None):
        kept = np.flatnonzero(asset.keep)
        if t is not None:                                   # leave-one-out: exactly as ImpostorDataset
            pool, qd = kept[kept != t], asset.dirs[t]
        else:                                               # free direction: every kept view may be a source
            qd = np.asarray(q, np.float64) / np.linalg.norm(q)
            pool = kept
        sel, bary, valid = T.select_views(asset.dirs[pool], qd, K)
        src = pool[sel]
        recs = [self.view_rec(asset, int(i)) for i in src]
        st = lambda k: torch.from_numpy(np.stack([r[k] for r in recs]))[None]
        H = self.res
        if t is not None:
            tg = self.view_rec(asset, int(t))
            tgt = dict(tgt_rgb=torch.from_numpy(tg["rgb"])[None], tgt_nrm=torch.from_numpy(tg["nrm"])[None],
                       tgt_depth=torch.from_numpy(tg["depth"])[None], tgt_mask=torch.from_numpy(tg["mask"])[None])
            tpos, trot = asset.pos[t], asset.rot[t]
        else:
            tgt = dict(tgt_rgb=torch.zeros(1, 3, H, H, dtype=torch.uint8), tgt_nrm=torch.zeros(1, 3, H, H, dtype=torch.uint8),
                       tgt_depth=torch.zeros(1, H, H, dtype=torch.float16), tgt_mask=torch.zeros(1, H, H, dtype=torch.uint8))
            tpos = 2.5 * qd                                  # camera distance is always 2.5 R (R units)
            trot = T.camera_axes((-qd)[None])[0][0]
        b = dict(src_rgb=st("pad"), src_nrm=st("nrm"), src_depth=st("depth"), src_mask=st("mask"),
                 src_pos=torch.from_numpy(asset.pos[src]).float()[None],
                 src_rot=torch.from_numpy(asset.rot[src]).float()[None],
                 src_bary=torch.from_numpy(bary)[None], src_valid=torch.from_numpy(valid)[None],
                 tgt_pos=torch.from_numpy(np.asarray(tpos)).float()[None],
                 tgt_rot=torch.from_numpy(np.asarray(trot)).float()[None],
                 nrm_cam=torch.tensor([asset.normal_space == "camera"]), **tgt)
        return b, src, bary, valid, t is not None

    # -- inference + metrics --------------------------------------------------------------------------
    @torch.no_grad()
    def run(self, asset, K, t=None, q=None, images=True):
        b, src, bary, valid, has_gt = self.make_batch(asset, K, t, q)
        g = T.prepare_batch(b, self.dev)
        w = T.warp_sources(g, K, self.geom, self.cfg.vis_tol)
        near, blend, has = T.baselines(w, g, K, self.cfg)
        outs = []
        for m in self.models:
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.amp):
                o = m["net"](w)
            alpha = torch.sigmoid(o["alpha_logit"])
            outs.append(dict(o=o, alpha=alpha, comp=alpha * o["rgb"] + (1 - alpha) * self.bg))
        r = SimpleNamespace(asset=asset.name, t=t, K=K, src=src, src_ids=asset.ids[src], bary=bary, valid=valid,
                            has_gt=has_gt, models=[], base=None, common=None,
                            dir=asset.dirs[t] if t is not None else np.asarray(q) / np.linalg.norm(q))
        if has_gt:
            M = g["tgt_mask"].unsqueeze(1)
            Md = M * (g["tgt_depth"].unsqueeze(1) > 0).float()
            gt = g["tgt_rgb"]
            for e in outs:
                o = e["o"]
                cos = (o["nrm"] * g["tgt_nrm"]).sum(1, keepdim=True).clamp(-1, 1)
                e["metrics"] = dict(
                    psnr=T.psnr(e["comp"], gt).item(), psnr_fg=T.psnr(o["rgb"], gt, M).item(),
                    iou=T.iou(e["alpha"], M).item(),
                    depth_l1=(((o["depth"] - g["tgt_depth"].unsqueeze(1)).abs() * Md).sum() / Md.sum().clamp_min(1)).item(),
                    normal_deg=((torch.rad2deg(torch.acos(cos)) * M).sum() / M.sum().clamp_min(1)).item())
            r.base = dict(
                near=dict(psnr=T.psnr(near, gt).item(), psnr_fg=T.psnr(near, gt, M).item()),
                blend=dict(psnr=T.psnr(blend, gt).item(), psnr_fg=T.psnr(blend, gt, M).item(),
                           iou=T.iou(has, M).item()))
        else:
            for e in outs:
                e["metrics"] = None
        if not images:
            r.models = [dict(name=m["name"], metrics=e["metrics"]) for m, e in zip(self.models, outs)]
            return r

        npf = lambda x: x[0].detach().float().cpu().numpy()
        r.common = dict(
            gt_rgb=npf(g["tgt_rgb"]), gt_nrm=npf(g["tgt_nrm"]), gt_depth=npf(g["tgt_depth"].unsqueeze(1)),
            gt_mask=npf(g["tgt_mask"].unsqueeze(1)), near=npf(near), blend=npf(blend), has=npf(has),
            d0=npf(w["d0"]), valid_t=npf(w["valid_t"].float()),
            src_rgb=g["src_rgb"][0].cpu().numpy(), wrgb=w["wrgb"][0].cpu().numpy(), vis=w["vis"][0].cpu().numpy())
        for m, e in zip(self.models, outs):
            o = e["o"]
            r.models.append(dict(name=m["name"], metrics=e["metrics"], comp=npf(e["comp"]), rgb=npf(o["rgb"]),
                                 alpha=npf(e["alpha"]), nrm=npf(o["nrm"]), depth=npf(o["depth"]),
                                 weights=o["weights"][0].detach().float().cpu().numpy()))
        return r

    def eval_row(self, asset, K, t):
        r = self.run(asset, K, t=int(t), images=False)
        az, el = dir_to_azel(asset.dirs[t])
        return dict(t=int(t), view_id=int(asset.ids[t]), az=az, el=el, n_valid=int(r.valid.sum()),
                    models=[m["metrics"] for m in r.models], near=r.base["near"], blend=r.base["blend"])

    # -- tiles ----------------------------------------------------------------------------------------
    def build_rows(self, r, mi, groups):
        m, c, res = r.models[mi], r.common, self.res
        gt = r.has_gt
        na = blank(res)
        mask = c["gt_mask"][0] > 0.5
        a_pred = m["alpha"][0] > 0.5
        rows = []

        # depth colour range shared by GT and prediction (R units)
        ref = c["gt_depth"][0][mask & (c["gt_depth"][0] > 0)] if gt else m["depth"][0][a_pred]
        if ref.size < 10:
            ref = c["d0"][0][c["valid_t"][0] > 0.5]
        lo, hi = (float(np.percentile(ref, 2)), float(np.percentile(ref, 98))) if ref.size >= 10 else (1.5, 3.5)
        hi = max(hi, lo + 1e-3)
        dcol = lambda d, ok: np.where(ok[..., None], colorize((d - lo) / (hi - lo), _VIRIDIS), 0).astype(np.uint8)

        if "1" in groups:
            err = np.abs(m["comp"] - c["gt_rgb"]).mean(0) if gt else None
            rows.append([
                ("ground truth", chw_u8(c["gt_rgb"]) if gt else na),
                (f"pred  {m['name']}", chw_u8(m["comp"])),
                ("nearest source", chw_u8(c["near"])),
                ("warp blend", chw_u8(c["blend"])),
                ("RGB error (0-0.25)", colorize(err / 0.25, _INFERNO) if gt else na)])

        if "2" in groups:
            pn = np.where(a_pred[None], m["nrm"] * 0.5 + 0.5, 0.5)
            if gt:
                cosv = np.clip((m["nrm"] * c["gt_nrm"]).sum(0), -1, 1)
                nerr = np.where(mask, np.degrees(np.arccos(cosv)), 0)
                derr = np.where(mask & (c["gt_depth"][0] > 0), np.abs(m["depth"][0] - c["gt_depth"][0]), 0)
            rows.append([
                ("GT normals", chw_u8(c["gt_nrm"] * 0.5 + 0.5) if gt else na),
                ("pred normals", chw_u8(pn)),
                ("normal error (0-30 deg)", colorize(nerr / 30.0, _INFERNO) if gt else na),
                (f"GT depth [{lo:.2f},{hi:.2f}]R", dcol(c["gt_depth"][0], mask & (c["gt_depth"][0] > 0)) if gt else na),
                ("pred depth", dcol(m["depth"][0], a_pred)),
                ("depth error (0-0.1 R)", colorize(derr / 0.1, _INFERNO) if gt else na)])

        if "3" in groups:
            has = c["has"][0] > 0.5
            cov = np.stack([mask & ~has, mask & has, has & ~mask], -1).astype(np.uint8) * 200 if gt else na
            rows.append([
                ("GT mask", colorize(mask.astype(np.float32), _VIRIDIS) if gt else na),
                ("pred alpha", np.repeat((m["alpha"][0][..., None] * 255 + 0.5).astype(np.uint8), 3, -1)),
                ("alpha error", colorize(np.abs(m["alpha"][0] - mask) , _INFERNO) if gt else na),
                ("splat depth (warp)", dcol(c["d0"][0], c["valid_t"][0] > 0.5)),
                ("warp coverage R=miss G=ok B=extra", cov)])

        K = r.K
        if "4" in groups:
            rows.append([(f"src{j} id={int(r.src_ids[j]):02d} b={r.bary[j]:.2f}" + ("" if r.valid[j] else " UNUSED"),
                          c["src_rgb"][j].transpose(1, 2, 0)) for j in range(K)])
        if "5" in groups:
            fgc = np.maximum(mask.sum(), 1) if gt else np.maximum((c["valid_t"][0] > 0.5).sum(), 1)
            row = []
            for j in range(K):
                vis = c["vis"][j][0]
                cvg = (vis * (mask if gt else 1)).sum() / fgc
                img = c["wrgb"][j] * (0.25 + 0.75 * c["vis"][j])
                row.append((f"warped src{j} vis={cvg * 100:.0f}%", chw_u8(img)))
            rows.append(row)
        if "6" in groups:
            wts = m["weights"] * m["alpha"]
            row = [(f"weight src{j}" + ("" if r.valid[j] else " (unused)"), colorize(wts[j], _VIRIDIS)) for j in range(K)]
            row.append(("weight hole slot", colorize(wts[K], _VIRIDIS)))
            rows.append(row)
        return rows

    # -- summaries ------------------------------------------------------------------------------------
    def metrics_block(self, r, active):
        if not r.has_gt:
            return "free view: no ground truth, so no metrics.\nLook for holes, ghosting, wobbly silhouettes."
        head = f"{'':24s}{'PSNR':>6}{'fg':>7}{'IoU':>6}{'dL1':>7}{'nrm':>6}"
        lines = [head]
        for j, m in enumerate(r.models):
            x = m["metrics"]
            lines.append(f"{'>' if j == active else ' '}{m['name'][:23]:23s}{fmt(x['psnr'], '.2f')}{fmt(x['psnr_fg'], '.2f', 7)}"
                         f"{fmt(x['iou'], '.3f')}{fmt(x['depth_l1'], '.3f', 7)}{fmt(x['normal_deg'], '.1f')}")
        for nm, key in (("nearest source", "near"), ("warp blend", "blend")):
            x = r.base[key]
            lines.append(f" {nm:23s}{fmt(x['psnr'], '.2f')}{fmt(x['psnr_fg'], '.2f', 7)}{fmt(x.get('iou', NAN), '.3f')}")
        return "\n".join(lines)

    def summarize(self, rows, active=0):
        def mean(vals):
            v = [x for x in vals if x is not None and math.isfinite(x)]
            return float(np.mean(v)) if v else NAN
        head = f"{'':24s}{'PSNR':>6}{'fg':>7}{'IoU':>6}{'dL1':>7}{'nrm':>6}{'win%':>6}"
        lines, S = [head], {}
        for j, m in enumerate(self.models):
            agg = {k: mean([r["models"][j][k] for r in rows]) for k in METRIC_KEYS}
            win = 100.0 * np.mean([r["models"][j]["psnr_fg"] > r["blend"]["psnr_fg"] for r in rows])
            S[m["name"]] = dict(agg, win_vs_blend_pct=float(win))
            lines.append(f"{'>' if j == active else ' '}{m['name'][:23]:23s}{fmt(agg['psnr'], '.2f')}{fmt(agg['psnr_fg'], '.2f', 7)}"
                         f"{fmt(agg['iou'], '.3f')}{fmt(agg['depth_l1'], '.3f', 7)}{fmt(agg['normal_deg'], '.1f')}{win:6.0f}")
        for nm, key in (("nearest source", "near"), ("warp blend", "blend")):
            agg = dict(psnr=mean([r[key]["psnr"] for r in rows]), psnr_fg=mean([r[key]["psnr_fg"] for r in rows]),
                       iou=mean([r[key].get("iou", NAN) for r in rows]))
            S[nm] = agg
            lines.append(f" {nm:23s}{fmt(agg['psnr'], '.2f')}{fmt(agg['psnr_fg'], '.2f', 7)}{fmt(agg['iou'], '.3f')}")
        return S, "\n".join(lines)

    def minimap(self, asset, values=None, cur=None, srcs=None, query=None, caption="", size=(480, 240)):
        kept = np.flatnonzero(asset.keep)
        return draw_minimap(asset.dirs[kept], values, cur, srcs, query, size, caption)


# --------------------------------------------------------------------------------------------------
# interactive viewer (tkinter)
# --------------------------------------------------------------------------------------------------
class Viewer:
    def __init__(self, tester, a):
        import tkinter as tk
        from PIL import ImageTk
        self.tk, self.ImageTk = tk, ImageTk
        self.t = tester
        self.names = tester.select_assets(a.assets)
        self.ai, self.vi, self.mi = 0, 0, 0
        self.mode = "free" if a.free else "dataset"
        self.az, self.el = 30.0, 25.0
        self.K, self.tile = a.k, a.tile
        self.groups = set(a.groups)
        self.playing, self.evaling, self.cache = False, None, OrderedDict()
        self.report_dir = Path(a.report_dir)
        self.last_r = None

        self.root = root = tk.Tk()
        root.title("Neural impostor test viewer")
        root.configure(bg="#18181c")
        self.info = tk.Label(root, text="", font=("Consolas", 10), fg="#dddddd", bg="#18181c", anchor="w", justify="left")
        self.info.grid(row=0, column=0, columnspan=2, sticky="we", padx=6, pady=3)
        self.mont = tk.Label(root, bg="#18181c", bd=0)
        self.mont.grid(row=1, column=0, sticky="nw")
        side = tk.Frame(root, bg="#18181c")
        side.grid(row=1, column=1, sticky="nw", padx=6)
        self.mm = tk.Label(side, bg="#18181c", bd=0, cursor="crosshair")
        self.mm.pack(anchor="nw")
        self.mm.bind("<Button-1>", self.on_click)
        self.txt = tk.Text(side, width=62, height=26, font=("Consolas", 9), bg="#101014", fg="#d8d8d8", bd=0)
        self.txt.pack(anchor="nw", pady=6)
        root.bind("<Key>", self.on_key)
        self.refresh()

    # -- state helpers --------------------------------------------------------------------------------
    @property
    def asset(self):
        return self.t.assets[self.names[self.ai]]

    def kept(self):
        return np.flatnonzero(self.asset.keep)

    def result(self):
        asset, kept = self.asset, self.kept()
        if self.mode == "dataset":
            self.vi %= len(kept)
            t = int(kept[self.vi])
            key = (asset.name, "d", t, self.K)
            q = None
        else:
            self.el = float(np.clip(self.el, -85, 85))
            self.az = ((self.az + 180) % 360) - 180
            t, q = None, azel_to_dir(self.az, self.el)
            key = (asset.name, "f", round(self.az, 1), round(self.el, 1), self.K)
        if key not in self.cache:
            self.cache[key] = self.t.run(asset, self.K, t=t, q=q)
            while len(self.cache) > 24:
                self.cache.popitem(last=False)
        return self.cache[key]

    # -- drawing --------------------------------------------------------------------------------------
    def refresh(self):
        asset, kept = self.asset, self.kept()
        try:
            r = self.result()
        except Exception as e:  # noqa
            self.info.config(text=f"[error] {type(e).__name__}: {e}")
            raise
        self.last_r = r
        rows = self.t.build_rows(r, self.mi, self.groups) if self.groups else [[("no panel group selected", blank(self.t.res))]]
        self.photo = self.ImageTk.PhotoImage(compose(rows, self.tile))
        self.mont.config(image=self.photo)

        ev = self.t.evals.get((asset.name, self.K))
        values = None
        if ev:
            by = {row["t"]: row["models"][self.mi]["psnr_fg"] for row in ev}
            values = np.array([by.get(int(k), NAN) for k in kept])
        srcs = asset.dirs[r.src[r.valid]] if len(r.src) else None
        cap = f"{asset.name} | " + (f"PSNR(fg) of {self.t.models[self.mi]['name']}" if values is not None else "press E to evaluate")
        mm = self.t.minimap(asset, values, cur=r.dir if r.has_gt else None, srcs=srcs,
                            query=None if r.has_gt else r.dir, caption=cap)
        self.mmphoto = self.ImageTk.PhotoImage(mm)
        self.mm.config(image=self.mmphoto)

        text = self.t.metrics_block(r, self.mi)
        text += "\n\nsources: " + ", ".join(f"{int(i):02d}({b:.2f}{'' if v else ' unused'})"
                                            for i, b, v in zip(r.src_ids, r.bary, r.valid))
        if ev:
            S, summ = self.t.summarize(ev, self.mi)
            worst = sorted(ev, key=lambda x: x["models"][self.mi]["psnr_fg"])[:6]
            text += f"\n\nASSET SUMMARY ({len(ev)} views, K={self.K})\n{summ}\nweakest views: " + \
                    ", ".join(f"{w['view_id']:02d}:{w['models'][self.mi]['psnr_fg']:.1f}dB" for w in worst)
        text += "\n\n" + HELP
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", text)

        pos = f"view {int(asset.ids[r.t]):02d} (#{self.vi + 1}/{len(kept)}) " if r.has_gt else "FREE "
        az, el = dir_to_azel(r.dir)
        flag = "" if asset.ok else " FLAGGED by validator"
        self.info.config(text=f"[{self.ai + 1}/{len(self.names)}] {asset.name} ({self.t.split[asset.name]}{flag}) | {pos}"
                              f"az {az:.0f} el {el:.0f} | K={self.K} | model {self.t.models[self.mi]['name']} "
                              f"| groups {''.join(sorted(self.groups))} ({', '.join(GROUP_NAMES[g] for g in sorted(self.groups))})")

    # -- input ----------------------------------------------------------------------------------------
    def move(self, dv):
        if self.mode == "dataset":
            self.vi += dv
        else:
            self.az += dv * 5

    def on_key(self, e):
        k, shift = e.keysym, bool(e.state & 1)
        step = 10 if shift else 1
        if k in ("Left", "Right"):
            self.move((-1 if k == "Left" else 1) * (3 if shift and self.mode == "free" else step))
        elif k in ("Up", "Down"):
            d = -1 if k == "Up" else 1
            if self.mode == "dataset":
                self.vi += d * 10
            else:
                self.el -= d * (15 if shift else 5)
        elif k in ("Prior", "p", "P"):
            self.ai, self.vi = (self.ai - 1) % len(self.names), 0
        elif k in ("Next", "n", "N"):
            self.ai, self.vi = (self.ai + 1) % len(self.names), 0
        elif k in ("m", "M"):
            self.mi = (self.mi + 1) % len(self.t.models)
        elif k in ("k", "K"):
            self.K = 6 if self.K == 3 else 3
        elif k in ("f", "F"):
            if self.mode == "dataset" and self.last_r is not None:
                self.az, self.el = dir_to_azel(self.last_r.dir)
            self.mode = "free" if self.mode == "dataset" else "dataset"
        elif k in "123456" and len(k) == 1:
            self.groups ^= {k}
        elif k in ("e", "E"):
            self.start_eval()
            return
        elif k == "space":
            self.playing = not self.playing
            if self.playing:
                self.root.after(150, self.tick)
            return
        elif k in ("s", "S"):
            self.save()
            return
        elif k in ("plus", "equal"):
            self.tile = min(320, self.tile + 16)
        elif k == "minus":
            self.tile = max(96, self.tile - 16)
        elif k in ("q", "Q", "Escape"):
            self.root.destroy()
            return
        elif k in ("h", "H"):
            print(HELP)
            return
        else:
            return
        self.refresh()

    def on_click(self, e):
        W, H = 480, 240
        az, el = e.x / (W - 1) * 360 - 180, 90 - e.y / (H - 1) * 180
        q = azel_to_dir(az, el)
        if self.mode == "dataset":
            kept = self.kept()
            self.vi = int(np.argmax(self.asset.dirs[kept] @ q))
        else:
            self.az, self.el = az, el
        self.refresh()

    def tick(self):
        if not self.playing:
            return
        self.move(1)
        self.refresh()
        self.root.after(150, self.tick)

    # -- whole-asset evaluation, incremental so the UI stays alive ------------------------------------
    def start_eval(self):
        self.evaling = dict(asset=self.asset, kept=self.kept(), pos=0, rows=[], K=self.K)
        self.eval_step()

    def eval_step(self):
        e = self.evaling
        if e is None:
            return
        for _ in range(2):
            if e["pos"] >= len(e["kept"]):
                break
            e["rows"].append(self.t.eval_row(e["asset"], e["K"], e["kept"][e["pos"]]))
            e["pos"] += 1
        if e["pos"] < len(e["kept"]):
            self.root.title(f"evaluating {e['asset'].name}: {e['pos']}/{len(e['kept'])}")
            self.root.after(1, self.eval_step)
        else:
            self.t.evals[(e["asset"].name, e["K"])] = e["rows"]
            self.evaling = None
            self.root.title("Neural impostor test viewer")
            self.refresh()

    def save(self):
        r = self.last_r
        rows = self.t.build_rows(r, self.mi, set("123456"))
        self.report_dir.mkdir(parents=True, exist_ok=True)
        tag = f"view{int(self.asset.ids[r.t]):02d}" if r.has_gt else f"free_az{self.az:.0f}_el{self.el:.0f}"
        p = self.report_dir / f"{self.asset.name}_{tag}_K{self.K}_{self.t.models[self.mi]['name'].replace('@', '_')}.png"
        compose(rows, self.t.res).save(p)
        print(f"[saved] {p}")
        self.root.title(f"saved {p.name}")

    def run(self):
        self.root.mainloop()


# --------------------------------------------------------------------------------------------------
# headless export
# --------------------------------------------------------------------------------------------------
def export(tester, a):
    out = Path(a.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = tester.select_assets(a.assets or "val")
    flat, per_asset = [], {}
    for n in names:
        asset = tester.assets[n]
        kept = np.flatnonzero(asset.keep)
        t0 = time.time()
        rows = [tester.eval_row(asset, a.k, t) for t in kept[::max(1, a.stride)]]
        per_asset[n] = rows
        S, text = tester.summarize(rows)
        print(f"\n[{n}] {tester.split[n]}  {len(rows)} views  K={a.k}  ({time.time() - t0:.1f}s)\n{text}")
        dirs = asset.dirs[[r["t"] for r in rows]]
        for j, m in enumerate(tester.models):
            vals = np.array([r["models"][j]["psnr_fg"] for r in rows])
            tag = m["name"].replace("@", "_").replace("'", "")
            tester.minimap(asset, vals, caption=f"{n} PSNR(fg) {m['name']}", size=(960, 480)).save(out / f"psnrmap_{n}_{tag}.png")
        order = np.argsort([r["models"][0]["psnr_fg"] for r in rows])[:a.worst]
        for oi in order:
            r = tester.run(asset, a.k, t=rows[oi]["t"])
            compose(tester.build_rows(r, 0, set("123456")), tester.res).save(out / f"worst_{n}_view{rows[oi]['view_id']:02d}.png")
        for r in rows:
            row = dict(asset=n, split=tester.split[n], view_id=r["view_id"], az=round(r["az"], 2), el=round(r["el"], 2),
                       n_valid=r["n_valid"], K=a.k)
            for j, m in enumerate(tester.models):
                for k in METRIC_KEYS:
                    row[f"{m['name']}/{k}"] = r["models"][j][k]
            for nm in ("near", "blend"):
                for k, v in r[nm].items():
                    row[f"{nm}/{k}"] = v
            flat.append(row)
    with open(out / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(flat[0]))
        w.writeheader()
        w.writerows(flat)
    allrows = [r for rows in per_asset.values() for r in rows]
    S, text = tester.summarize(allrows)
    json.dump(dict(assets=names, K=a.k, models=[m["path"] for m in tester.models], summary=S),
              open(out / "summary.json", "w"), indent=1)
    (out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(f"\n[all assets] {len(allrows)} views\n{text}\n\n[export] written to {out}")


# --------------------------------------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    base = Path(r"D:\project\runs\impostor")
    default_ck = [str(c) for c in (base / "ckpt_best.pt", base / "ckpt_last.pt") if c.exists()] or [str(base / "ckpt_best.pt")]
    p.add_argument("--mode", choices=["view", "export"], default="view")
    p.add_argument("--ckpt", nargs="+", default=default_ck, help="one or more checkpoints (compared side by side)")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--data_root", default=None, help="default: the one stored in the checkpoint")
    p.add_argument("--out_dir", default=None, help="default: the one stored in the checkpoint")
    p.add_argument("--calib_dir", default=None, help="calibration cache (default: <ckpt dir>/calib_cache)")
    p.add_argument("--assets", default=None, help="val | train | flagged | all | comma list (viewer default all, export default val)")
    p.add_argument("--k", type=int, default=3, choices=[3, 6])
    p.add_argument("--tile", type=int, default=192, help="viewer tile size in pixels")
    p.add_argument("--groups", default="126", help="initial panel groups, e.g. 1264")
    p.add_argument("--free", action="store_true", help="start in free-orbit mode")
    p.add_argument("--stride", type=int, default=1, help="export: evaluate every Nth view")
    p.add_argument("--worst", type=int, default=5, help="export: montages of the N weakest views per asset")
    p.add_argument("--report_dir", default=None)
    p.add_argument("--no_amp", action="store_true")
    a = p.parse_args()
    a.report_dir = a.report_dir or str(Path(T.norm_path(a.ckpt[0])).parent / "test_report")
    a.groups = "".join(g for g in a.groups if g in GROUP_NAMES)
    return a


def main():
    a = parse()
    tester = Tester(a)
    if a.mode == "export":
        export(tester, a)
    else:
        Viewer(tester, a).run()


if __name__ == "__main__":
    main()
