#!/usr/bin/env python3
r"""
view_impostor_3d.py
===================
Interactive 3D viewer for the neural impostor trained by train_neural_impostor.py.

Every frame is produced live by the network: drag to orbit and the view-selection (spherical Delaunay triangle over
the asset's source views), the geometric warp and the ImpostorNet blend are re-run for that exact camera direction.
There is no mesh and no pre-rendered image being flipped through, so you can orbit to any direction, including ones
that are not in the dataset. The source views come straight from the GPU cache (gpu_cache/<asset>.gzc).

WSL / no GUI toolkit needed
---------------------------
The GPU work happens in this Python process; the window is a page in your browser (Windows or WSL), so it needs no
tkinter, no WSLg and no OpenGL. Run it in WSL and open the printed URL (WSL2 forwards localhost to Windows):

    cd /mnt/d/project                                  # or wherever the project lives in WSL
    python view_impostor_3d.py                         # opens http://localhost:8765
    python view_impostor_3d.py --asset asset7          # start on a given asset
    python view_impostor_3d.py --ckpt runs/impostor/ckpt_last.pt --weights raw
    python view_impostor_3d.py --check 12              # headless: leave-one-out PSNR / normal error vs the cache

If the Windows browser cannot reach it, add  --host 0.0.0.0  and open  http://localhost:8765  (or the WSL IP).

Controls (browser)
    drag            orbit (azimuth / elevation, Z up like the renders)
    wheel           dolly in / out (the network was trained at 2.5 R, other distances are extrapolation)
    double-click    reset camera
    1 / 2 / 3       RGB / Normals / side by side        N  toggle RGB <-> Normals
    arrows          rotate 5 deg                        Space  auto-orbit
    [ / ]           previous / next asset               R  reset camera       P  pixelated / smooth scaling

Original / compare (browser)
    Source: Neural | Original | Compare (neural | original) | Error (neural | original | difference heat-map), for RGB,
    Normals or both.  O cycles the source, C toggles Compare, V toggles snapping.
    The 'original' is the real render from the cache. The cache only holds the dataset views (no mesh is rasterized),
    so an exact original exists only there: 'Snap to dataset views' puts the camera on the nearest one, and 'Hold out'
    removes that view from the network's sources (otherwise the network is handed the answer). Off the dataset views
    the original is the nearest view and the label says how many degrees away it is.

Tiled assets (browser)
    'Tiles' shows N assets at once (the chosen asset + the next N-1, or the held-out ones) in a grid. They share one
    camera and go through the network as ONE batch (B = N), so the cost per asset falls as N grows until the GPU is full.
    python view_impostor_3d.py --tiles 4               start with 4 tiles
    python view_impostor_3d.py --bench_tiles 1,2,4,8   headless: frame time vs number of tiles, batched vs one by one

Data it needs
    gpu_cache/<asset>.gzc          the compressed views (decoded on the CPU with `zstandard`, then kept in VRAM)
    assets2/<asset>/view_*_pose.json   camera poses only (the .gzc does not store them); read once per asset
    runs/impostor/calib_cache/     normal space (world / camera) per asset, same folder training wrote
    runs/impostor/ckpt_best.pt     checkpoint (EMA weights by default)
Only torch, numpy, scipy, pillow and zstandard are required (no nvCOMP: the cache is decoded once on the CPU).
Assets tagged VAL in the list were held out of training (reconstructed from the training seed), so those show how the
model behaves on objects it has never seen.
"""
from __future__ import annotations

import argparse
import http.client
import io
import json
import math
import shutil
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.spatial import ConvexHull

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.modules.setdefault("training_controller", None)      # a viewer must never talk to the training controller

try:
    import zstandard
except ImportError:
    sys.exit("[error] the .gzc cache is zstd-compressed:  pip install zstandard")

import gzc_format as GF              # noqa: E402
import impostor_cache as C           # noqa: E402
import train_neural_impostor as T    # noqa: E402

DIST_TRAIN = 2.5          # camera distance (in R units) of every training render
EL_MAX = 88.0             # elevation clamp: the roll convention (world Z up) is undefined exactly on the poles
DIST_MIN, DIST_MAX = 1.6, 4.0


def azel_to_dir(az, el):
    a, e = math.radians(az), math.radians(el)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)], np.float64)


def natural_key(n):
    return (len(n), n)


# =============================================================================
# View selection: same maths as T.select_views, but the hull is built once per asset
# =============================================================================
class ViewSelector:
    def __init__(self, dirs):
        hull = ConvexHull(dirs)
        self.simp, self.nbr = hull.simplices, hull.neighbors
        A = dirs[self.simp]
        try:
            self.inv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            self.inv = np.linalg.pinv(A)

    def select(self, q, K):
        """q (3,) unit direction -> (idx[K] into the asset's views, bary[K], valid[K])."""
        w = np.einsum("j,sjk->sk", q, self.inv)
        s = int(np.argmax(w.min(axis=1)))
        tri = self.simp[s]
        bw = np.clip(w[s], 0.0, None)
        bw = bw / max(bw.sum(), 1e-9)
        idx, bary, valid = list(tri), list(bw), [True] * 3
        if K == 6:
            for j in range(3):
                nb = self.nbr[s][j]
                extra = [v for v in self.simp[nb] if v not in tri]
                if len(extra) == 1 and extra[0] not in idx:
                    idx.append(extra[0]); bary.append(0.0); valid.append(True)
                else:
                    idx.append(tri[0]); bary.append(0.0); valid.append(False)
        return np.array(idx), np.array(bary, np.float32), np.array(valid)


def split_labels(calib_dir, cfg):
    """Rebuild the train / held-out split exactly like run_train (same seed, same filter) from the calibration cache."""
    names = sorted((p.stem for p in Path(calib_dir).glob("*.json")), key=natural_key)
    ok = {}
    for n in names:
        try:
            ok[n] = bool(json.load(open(Path(calib_dir) / f"{n}.json"))["report"].get("ok", False))
        except Exception:
            ok[n] = False
    usable = names if cfg.get("no_filter") else [n for n in names if ok[n]]
    if len(usable) < 2:
        return {}
    order = np.random.default_rng(int(cfg.get("seed", 0))).permutation(len(usable))
    nval = min(int(cfg.get("val_assets", 3)), max(1, len(usable) // 5))
    val = {usable[i] for i in order[:nval]}
    return {n: ("VAL" if n in val else "train" if n in usable else "flagged") for n in names}


# =============================================================================
# Renderer: checkpoint + asset store on the GPU + frame generation
# =============================================================================
def grid_cols_for(B, w, h, aspect=1.5):
    """Columns for a grid of B blocks of w x h px that comes out close to a landscape window with few empty cells."""
    best, score = 1, float("inf")
    for c in range(1, B + 1):
        rws = -(-B // c)
        s = abs(math.log((c * w) / (rws * h) / aspect)) + 0.05 * (c * rws - B)
        if s < score:
            best, score = c, s
    return best


class Renderer:
    def __init__(self, a):
        self.a = a
        self.dev = T.setup_device(None)
        self.amp = self.dev.type == "cuda"
        self.lock = threading.RLock()
        self.frame_cache = False          # server only: an identical request is answered from the last frame, no GPU work
        self._last = None                 # (signature, encoded bytes, meta) of the last frame produced
        self._frame_id = 0

        ck_path = Path(T.norm_path(a.ckpt)) if a.ckpt else None
        if ck_path is None:
            base = HERE / "runs" / "impostor"
            ck_path = next((p for p in (base / "ckpt_best.pt", base / "ckpt_last.pt") if p.exists()), base / "ckpt_best.pt")
        if not ck_path.exists():
            sys.exit(f"[error] checkpoint not found: {ck_path} (pass --ckpt)")
        ck = torch.load(str(ck_path), map_location=self.dev, weights_only=False)
        cfg = ck.get("args", {}) or {}
        self.cfg = cfg
        self.res = int(cfg.get("resolution", 256))
        self.fov = math.radians(cfg["fov_deg"]) if cfg.get("fov_deg") else T.fov_default()
        self.vis_tol = float(cfg.get("vis_tol", 0.04))
        self.k_max = int(cfg.get("k_max", 3))
        self.k = a.k
        self.fmt, self.quality = a.fmt, a.quality
        self.grid_cols, self.max_keep = a.grid_cols, a.max_assets
        if self.k == 6 and self.k_max < 6:
            print(f"[warn] this checkpoint was trained with k_max={self.k_max}; K=6 is extrapolation")
        key = "model" if a.weights == "raw" else "ema"
        self.net = T.ImpostorNet(base=int(cfg.get("base_ch", 32)), fast=bool(cfg.get("fast", False))).to(self.dev)
        self.net.load_state_dict(ck[key])
        self.net.eval()
        self.geom = T.Geom(self.res, T.focal_px(self.res, self.fov), self.dev)
        self.bg = torch.tensor(cfg.get("bg", [1.0, 1.0, 1.0]), device=self.dev, dtype=torch.float32).view(1, 3, 1, 1)
        best = ck.get("best")
        self.ck_info = dict(ckpt=ck_path.name, step=ck.get("step"), weights=key,
                            best_val_psnr=float(best) if best is not None else None)
        print(f"[model] {ck_path} ({key} weights, step {ck.get('step')}, {T.count_params(self.net):.2f} M params, "
              f"res {self.res}, fov {math.degrees(self.fov):.1f} deg, k_max {self.k_max})")
        del ck

        self.cache_dir = Path(T.norm_path(a.cache_dir))
        self.data_root = Path(T.norm_path(a.data_root))
        calib = [Path(T.norm_path(a.calib_dir))] if a.calib_dir else []
        calib += [ck_path.parent / "calib_cache", HERE / "runs" / "impostor" / "calib_cache"]
        self.calib_dir = next((c for c in calib if c.exists()), calib[0])
        self.names = sorted((p.stem for p in self.cache_dir.glob("*.gzc")), key=natural_key)
        if not self.names:
            sys.exit(f"[error] no .gzc files in {self.cache_dir} (pass --cache_dir)")
        self.split = split_labels(self.calib_dir, cfg)
        self.assets = OrderedDict()
        self.asset = None
        self.active = []                      # names of the tiled assets (all resident, first one = the "main" asset)
        print(f"[data] {len(self.names)} cached assets in {self.cache_dir}; calibration: {self.calib_dir}; "
              f"held-out: {sorted(n for n, s in self.split.items() if s == 'VAL')}")

    # ------------------------------------------------------------------ assets
    def load_asset(self, name, keep_gt=True, protect=()):
        with self.lock:
            if name in self.assets and (self.assets[name].rgb_gt is not None or not keep_gt):
                self.assets.move_to_end(name)
                return self.assets[name]
            if name not in self.names:
                raise KeyError(f"unknown asset {name!r}")
            t0 = time.time()
            path = self.cache_dir / f"{name}.gzc"
            h, ds = GF.read_header(path)
            H, n = int(h["res"]), int(h["n"])
            if H != self.res:
                raise RuntimeError(f"{path.name} was baked at {H}px but the checkpoint is {self.res}px")
            ids = [int(v) for v in h["view_ids"]]

            # --- poses (the .gzc holds none): camera position / R and look direction per kept view
            pdir = self.data_root / name
            try:
                vec = np.array([json.load(open(pdir / f"view_{i:02d}_pose.json"))["vec"] for i in ids], np.float64)
            except FileNotFoundError as e:
                raise RuntimeError(f"pose file missing ({e.filename}); the cache has no poses, point --data_root at the "
                                   f"folder with view_XX_pose.json (default {self.data_root})") from e
            pos_np, fwd = vec[:, 7:10], vec[:, 4:7]
            rot_np, _ = T.camera_axes(fwd)
            dirs = pos_np / np.linalg.norm(pos_np, axis=1, keepdims=True)

            normal_space = "world"
            cj = self.calib_dir / f"{name}.json"
            if cj.exists():
                normal_space = json.load(open(cj)).get("normal_space", "world")
            else:
                print(f"[warn] no calibration file {cj}; assuming world-space normals")

            # --- decode every zstd frame on the CPU
            raw = np.fromfile(str(path), dtype=np.uint8)
            mv = memoryview(raw)
            dctx = zstandard.ZstdDecompressor()
            block = np.empty((n, GF.N_CH, H, H), np.uint8)
            for v in range(n):
                for c in range(GF.N_CH):
                    o = ds + h["offsets"][v][c]
                    block[v, c] = np.frombuffer(dctx.decompress(mv[o:o + h["sizes"][v][c]]), np.uint8).reshape(H, H)
            U = C.unpack_numpy(block)

            # --- upload; normals are converted to world space and masked once, exactly like prepare_batch
            dev = self.dev
            up = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
            depth = up(U["depth"])
            mask = depth > 0
            rot = torch.from_numpy(rot_np).float().to(dev)
            nrm_u8 = up(U["nrm"])
            nrm = torch.empty((n, 3, H, H), dtype=torch.float16, device=dev)
            for i in range(0, n, 16):
                x = F.normalize(nrm_u8[i:i + 16].float() / 255.0 * 2.0 - 1.0, dim=1, eps=1e-6)
                if normal_space == "camera":
                    x = torch.einsum("nij,njhw->nihw", rot[i:i + 16], x)
                nrm[i:i + 16] = (x * mask[i:i + 16, None]).half()
            asset = SimpleNamespace(
                name=name, n=n, ids=np.array(ids), R=float(h["R"]), normal_space=normal_space,
                pos_np=pos_np, rot_np=rot_np, dirs=dirs, sel=ViewSelector(dirs),
                pos=torch.from_numpy(pos_np).float().to(dev), rot=rot,
                pad=up(U["pad"]), nrm=nrm, depth=depth, mask=mask,
                rgb_gt=up(U["rgb"]) if keep_gt else None, loo={})
            del block, U, raw, nrm_u8
            self.assets[name] = asset
            self.assets.move_to_end(name)
            protect = set(protect) | {name}
            while len(self.assets) > self.max_keep:               # LRU, but never evict an active tile
                victim = next((k for k in self.assets if k not in protect), None)
                if victim is None:
                    break
                del self.assets[victim]
            print(f"[asset] {name}: {n} views, R={asset.R:.3f}, normals={normal_space}, "
                  f"{self.split.get(name, '?')}  ({time.time() - t0:.1f}s)")
            return asset

    def set_tiles(self, names):
        """Make these assets the active tiles. All of them stay resident in VRAM while active."""
        with self.lock:
            names = list(dict.fromkeys(names))
            bad = [n for n in names if n not in self.names]
            if not names or bad:
                raise KeyError(f"unknown asset(s) {bad or names!r}")
            self.max_keep = max(self.max_keep, len(names))
            for n in names:
                self.load_asset(n, protect=names)
            self.active = names
            self.asset = self.assets[names[0]]

    def set_asset(self, name):
        self.set_tiles([name])

    # ------------------------------------------------------------------ inference
    @torch.no_grad()
    def forward_batch(self, items, K):
        """items = [(asset, tpos, trot, idx[K], bary[K], valid[K]), ...]: one batch element per asset, one shared network.
        Index arrays go to the GPU once for the whole batch; the per-asset gathers are the only per-asset launches."""
        dev = self.dev
        f32 = lambda i: torch.as_tensor(np.stack([np.asarray(it[i], np.float32) for it in items]), device=dev)
        idx = torch.as_tensor(np.stack([np.asarray(it[3]) for it in items]), dtype=torch.long, device=dev)    # [B,K]
        valid = torch.as_tensor(np.stack([np.asarray(it[5], bool) for it in items]), device=dev)
        gather = lambda field: torch.stack([getattr(it[0], field)[idx[b]] for b, it in enumerate(items)])  # [B,K,...]
        g = dict(
            src_rgb=gather("pad").float() / 255.0, src_nrm=gather("nrm").float(),
            src_depth=gather("depth").float(), src_mask=gather("mask").float(),
            src_pos=gather("pos"), src_rot=gather("rot"),
            src_bary=f32(4), src_valid=valid, tgt_pos=f32(1), tgt_rot=f32(2))
        w = T.warp_sources(g, K, self.geom, self.vis_tol)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=self.amp):
            o = self.net(w)
        alpha = torch.sigmoid(o["alpha_logit"])
        return dict(rgb=o["rgb"], nrm=o["nrm"], alpha=alpha, depth=o["depth"],
                    comp=alpha * o["rgb"] + (1.0 - alpha) * self.bg)

    def forward(self, a, tpos, trot, idx, bary, valid, K):
        """Single asset (used by --check)."""
        return self.forward_batch([(a, tpos, trot, idx, bary, valid)], K)

    _pal = None

    def heat(self, x):
        """[1,1,H,W] in [0,1] -> [1,3,H,W] inferno-like colour map."""
        if self._pal is None:
            self._pal = torch.tensor([(0, 0, 4), (87, 16, 110), (188, 55, 84), (249, 142, 9), (252, 255, 164)],
                                     dtype=torch.float32, device=self.dev) / 255.0
        n = self._pal.shape[0] - 1
        x = x.clamp(0, 1) * n
        i = x.floor().long().clamp(max=n - 1)
        f = (x - i.float())[..., None]
        c = self._pal[i] * (1 - f) + self._pal[i + 1] * f         # [1,1,H,W,3]
        return c[:, 0].permute(0, 3, 1, 2)

    def panels(self, o, act, ts, channel, source):
        """Neural / original / error tiles for the requested channel(s), all B assets at once
        -> (uint8 HWC array, tile cols, tile rows, block cols, block rows). Asset b's original is its dataset view ts[b]
        straight from the cache (rgb render and world-space normals); the assets are tiled into a grid of blocks."""
        al = o["alpha"]
        gt_rgb = torch.stack([a.rgb_gt[t] for a, t in zip(act, ts)]).float() / 255.0
        M = torch.stack([a.mask[t] for a, t in zip(act, ts)])[:, None].float()
        gt_nrm = torch.stack([a.nrm[t] for a, t in zip(act, ts)]).float()
        chans = ["rgb", "normal"] if channel == "both" else [channel]
        srcs = {"neural": ["neural"], "orig": ["orig"], "cmp": ["neural", "orig"], "err": ["neural", "orig", "err"]}[source]

        def tile(c, s):
            if c == "rgb":
                if s == "neural":
                    return o["comp"]
                if s == "orig":
                    return gt_rgb
                return self.heat((o["comp"] - gt_rgb).abs().mean(1, keepdim=True) / 0.25)        # hot = 0.25 abs diff
            if s == "neural":
                return al * (o["nrm"] * 0.5 + 0.5) + (1.0 - al) * 0.5   # world-space normals as colour, grey background
            if s == "orig":
                return M * (gt_nrm * 0.5 + 0.5) + (1.0 - M) * 0.5
            ang = torch.rad2deg(torch.acos((o["nrm"] * gt_nrm).sum(1, keepdim=True).clamp(-1, 1)))
            return self.heat(torch.where(M > 0.5, ang / 30.0, (al > 0.5).float()))              # hot = 30 deg / false silhouette

        if len(srcs) == 1:                                            # one source: channels side by side
            blocks, pc, pr = torch.cat([tile(c, srcs[0]) for c in chans], 3), len(chans), 1
        else:                                                         # several sources: one row per channel
            blocks = torch.cat([torch.cat([tile(c, s) for s in srcs], 3) for c in chans], 2)
            pc, pr = len(srcs), len(chans)
        B, _, h, w = blocks.shape
        gc = min(self.grid_cols, B) if self.grid_cols else grid_cols_for(B, w, h)
        gr = -(-B // gc)
        if B < gc * gr:                                               # empty grid cells stay black
            blocks = torch.cat([blocks, blocks.new_zeros(gc * gr - B, 3, h, w)])
        img = blocks.view(gr, gc, 3, h, w).permute(2, 0, 3, 1, 4).reshape(3, gr * h, gc * w)
        arr = (img.clamp(0, 1) * 255 + 0.5).to(torch.uint8).permute(1, 2, 0).contiguous().cpu().numpy()
        return arr, pc, pr, gc, gr

    def loo_select(self, a, t, K):
        """Sources for dataset view t with t itself removed from the pool (exactly the training-time situation)."""
        key = (int(t), K)
        if key not in a.loo:
            pool = np.delete(np.arange(a.n), t)
            sel, bary, valid = T.select_views(a.dirs[pool], a.dirs[t], K)
            a.loo[key] = (pool[sel], bary, valid)
        return a.loo[key]

    def render(self, az, el, dist, mode, K, source="neural", snap=False, hold=True, names=None):
        """One interactive frame of ALL active assets (or `names`) -> (image bytes, meta).
        The assets share the camera, go through the network as one batch and are tiled into a grid.
        mode = channel(s): rgb | normal | both.   source = neural | orig | cmp | err.
        snap: camera exactly on each asset's nearest dataset view (hold: that view is removed from its sources)."""
        K = 6 if K == 6 else 3
        mode = mode if mode in ("rgb", "normal", "both") else "rgb"
        source = source if source in ("neural", "orig", "cmp", "err") else "neural"
        el = float(np.clip(el, -EL_MAX, EL_MAX))
        dist = float(np.clip(dist, DIST_MIN, DIST_MAX))
        with self.lock:
            act = [self.assets[n] for n in (names or self.active)]
            if not act:
                raise RuntimeError("no asset loaded")
            t0 = time.perf_counter()
            q = azel_to_dir(az, el)
            free_rot = None if snap else T.camera_axes((-q)[None])[0][0]
            items, ts, offs = [], [], []
            for a in act:
                t = int(np.argmax(a.dirs @ q))                    # nearest dataset view = the "original" that is shown
                if snap:
                    qa = a.dirs[t]
                    idx, bary, valid = self.loo_select(a, t, K) if hold else a.sel.select(qa, K)
                    tpos, trot = a.pos_np[t], a.rot_np[t]
                else:
                    qa = q
                    idx, bary, valid = a.sel.select(q, K)
                    tpos, trot = dist * q, free_rot
                items.append((a, tpos, trot, idx, bary, valid))
                ts.append(t)
                offs.append(math.degrees(math.acos(float(np.clip(a.dirs[t] @ qa, -1.0, 1.0)))))
            sig = (tuple(x.name for x in act), mode, source, K, bool(snap), bool(snap) and bool(hold), tuple(ts),
                   None if snap else (tuple(np.round(q, 6)), round(dist, 4)))
            if self.frame_cache and self._last is not None and self._last[0] == sig:
                return self._last[1], dict(self._last[2], cached=True)   # identical frame: no warp, no network, no encode
            o = self.forward_batch(items, K)
            arr, pc, pr, gc, gr = self.panels(o, act, ts, mode, source)   # .cpu() synchronises the GPU
            t1 = time.perf_counter()
            a, t, idx, valid = act[0], ts[0], items[0][3], items[0][5]
        buf = io.BytesIO()                                        # encoded outside the lock: overlaps the next GPU frame
        if self.fmt == "png":
            Image.fromarray(arr).save(buf, "PNG", compress_level=1)
            ctype = "image/png"
        else:
            Image.fromarray(arr).save(buf, "JPEG", quality=self.quality, subsampling=0)   # 4:4:4: no colour fringing on normals
            ctype = "image/jpeg"
        t2 = time.perf_counter()
        data = buf.getvalue()
        meta = dict(ms=(t2 - t0) * 1000.0, gpu_ms=(t1 - t0) * 1000.0, enc_ms=(t2 - t1) * 1000.0,
                                    ctype=ctype, src=[int(a.ids[i]) for i, v in zip(idx, valid) if v],
                                    view=int(a.ids[t]), offset=offs[0], layout=f"{pc},{pr},{gc},{gr}",
                                    names=[x.name for x in act], views=[int(x.ids[u]) for x, u in zip(act, ts)], offsets=offs,
                                    view_az=math.degrees(math.atan2(a.dirs[t][1], a.dirs[t][0])),
                                    view_el=math.degrees(math.asin(float(np.clip(a.dirs[t][2], -1, 1)))))
        with self.lock:
            self._frame_id += 1
            meta["frame_id"] = self._frame_id
            if self.frame_cache:
                self._last = (sig, data, meta)
        return data, meta

    def info(self):
        a = self.asset
        return dict(assets=[dict(name=n, split=self.split.get(n, "?")) for n in self.names],
                    asset=a.name if a else None, active=list(self.active), n_views=a.n if a else 0, k=self.k, k_max=self.k_max,
                    res=self.res, device=str(self.dev), dist_train=DIST_TRAIN, **self.ck_info)

    def warmup(self, n=3):
        for _ in range(n):
            _, meta = self.render(30.0, 20.0, DIST_TRAIN, "both", self.k)
        print(f"[render] warm-up done, last frame {meta['ms']:.1f} ms (warp + network + PNG)")

    # ------------------------------------------------------------------ headless self-check
    def run_check(self, name, n, K):
        """Leave-one-out against the cache's own images: the target view is removed from the source pool first."""
        a = self.load_asset(name, keep_gt=True)
        ts = np.unique(np.linspace(0, a.n - 1, n).round().astype(int))
        print(f"[check] {name} ({self.split.get(name, '?')}): {len(ts)} views, K={K}, leave-one-out")
        print(f"{'view':>5} {'az':>6} {'el':>6} {'PSNR':>7} {'PSNR_fg':>8} {'IoU':>6} {'nrm_deg':>8} {'ms':>6}")
        rows = []
        for t in ts:
            pool = np.delete(np.arange(a.n), t)
            sel, bary, valid = T.select_views(a.dirs[pool], a.dirs[t], K)
            t0 = time.perf_counter()
            o = self.forward(a, a.pos_np[t], a.rot_np[t], pool[sel], bary, valid, K)
            if self.dev.type == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000
            gt = (a.rgb_gt[t][None].float() / 255.0)
            M = a.mask[t][None, None].float()
            cos = (o["nrm"] * a.nrm[t][None].float()).sum(1, keepdim=True).clamp(-1, 1)
            r = dict(psnr=T.psnr(o["comp"], gt).item(), psnr_fg=T.psnr(o["rgb"], gt, M).item(),
                     iou=T.iou(o["alpha"], M).item(),
                     nrm=((torch.rad2deg(torch.acos(cos)) * M).sum() / M.sum().clamp_min(1)).item(), ms=ms)
            rows.append(r)
            az = math.degrees(math.atan2(a.dirs[t][1], a.dirs[t][0]))
            el = math.degrees(math.asin(float(np.clip(a.dirs[t][2], -1, 1))))
            print(f"{int(a.ids[t]):5d} {az:6.0f} {el:6.0f} {r['psnr']:7.2f} {r['psnr_fg']:8.2f} {r['iou']:6.3f} "
                  f"{r['nrm']:8.2f} {r['ms']:6.1f}")
        mean = lambda k: float(np.mean([r[k] for r in rows]))
        print(f"[check] mean: PSNR {mean('psnr'):.2f} dB | PSNR(fg) {mean('psnr_fg'):.2f} dB | IoU {mean('iou'):.3f} | "
              f"normal error {mean('nrm'):.2f} deg | {np.median([r['ms'] for r in rows]):.1f} ms/frame (median, no PNG)")
        bp = self.ck_info.get("best_val_psnr")
        if bp is not None:
            print(f"[check] for reference, the checkpoint's best validation PSNR(fg) during training: {bp:.2f} dB")


# =============================================================================
# Web UI
# =============================================================================
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Neural impostor 3D viewer</title>
<style>
  :root { color-scheme: dark; --bg:#14151a; --panel:#1c1e25; --line:#2c2f39; --fg:#dcdde2; --dim:#8b90a0; --acc:#4f7cff; }
  * { box-sizing: border-box; }
  html, body { height: 100%; margin: 0; }
  body { background: var(--bg); color: var(--fg); font: 14px/1.4 system-ui, sans-serif; display: flex; flex-direction: column; }
  #bar { display: flex; flex-wrap: wrap; gap: 10px 18px; align-items: center; padding: 8px 12px; background: var(--panel); border-bottom: 1px solid var(--line); }
  #bar label { color: var(--dim); display: inline-flex; align-items: center; gap: 6px; }
  select, button { background: #262932; color: var(--fg); border: 1px solid var(--line); border-radius: 6px; padding: 5px 10px; font: inherit; }
  button { cursor: pointer; }
  button:hover, select:hover { border-color: #444a5a; }
  .seg { display: inline-flex; } .seg button { border-radius: 0; margin-left: -1px; }
  .seg button:first-child { border-radius: 6px 0 0 6px; margin-left: 0; } .seg button:last-child { border-radius: 0 6px 6px 0; }
  .seg button.on { background: var(--acc); border-color: var(--acc); color: #fff; }
  #stage { flex: 1; min-height: 0; overflow: auto; display: flex; align-items: center; justify-content: center; padding: 12px; }
  canvas { background: #000; border-radius: 6px; cursor: grab; touch-action: none; max-width: 100%; }
  canvas.drag { cursor: grabbing; } canvas.px { image-rendering: pixelated; }
  #status { padding: 6px 12px; font: 12px ui-monospace, Consolas, monospace; color: var(--dim); background: var(--panel); border-top: 1px solid var(--line); white-space: pre-wrap; }
  #status.err { color: #ff8a8a; }
  #wrap { position: relative; line-height: 0; }
  #labels span { position: absolute; margin: 6px; padding: 2px 7px; font: 12px/1.3 system-ui, sans-serif; background: rgba(0,0,0,.6); color: #fff; border-radius: 4px; pointer-events: none; white-space: nowrap; }
</style></head>
<body>
<div id="bar">
  <label>Asset <select id="asset"></select></label>
  <label title="Show several assets at once: they share the camera and run through the network as one batch">Tiles <select id="ntiles"><option>1</option><option>2</option><option>4</option><option>6</option><option>9</option><option>12</option><option value="val">held-out</option></select></label>
  <span class="seg" id="mode">
    <button data-m="rgb" class="on">RGB</button><button data-m="normal">Normals</button><button data-m="both">Both</button>
  </span>
  <span class="seg" id="source">
    <button data-s="neural" class="on">Neural</button><button data-s="orig">Original</button><button data-s="cmp">Compare</button><button data-s="err">Error</button>
  </span>
  <label title="Put the camera exactly on the nearest dataset view, so the original is exact"><input type="checkbox" id="snap"> Snap to dataset views</label>
  <label title="Remove the snapped view from the network's source views (a fair test)"><input type="checkbox" id="hold" checked> Hold out</label>
  <label id="kwrap" style="display:none">K <select id="k"><option>3</option><option>6</option></select></label>
  <label>Size <select id="scale"><option value="1">1x</option><option value="2">2x</option><option value="3" selected>3x</option><option value="4">4x</option></select></label>
  <label><input type="checkbox" id="auto"> Auto-orbit</label>
  <label><input type="checkbox" id="px"> Pixelated</label>
  <button id="reset">Reset camera</button>
</div>
<div id="stage"><div id="wrap"><canvas id="cv" width="256" height="256"></canvas><div id="labels"></div></div></div>
<div id="status">starting...</div>
<script>
const $ = id => document.getElementById(id);
const DEF = { az: 35, el: 20, dist: 2.5 };
const S = { ...DEF, mode: 'rgb', source: 'neural', snap: false, hold: true, k: 3, scale: 3, auto: false, dirty: true, loading: false,
            info: null, gpu: 0, enc: 0, rtt: 0, fps: 0, src: '', err: '', view: '', off: 0, vaz: 0, vel: 0 };
const cv = $('cv'), ctx = cv.getContext('2d');
let lastFrame = performance.now(), lastTick = performance.now();
// Strictly on demand: nothing is scheduled, polled or drawn unless the view changed (or auto-orbit is on).
// Setting S.dirty = true schedules exactly one pump on the next screen refresh; with nothing dirty there is no loop at all.
let _dirty = false, _pending = false;
Object.defineProperty(S, 'dirty', { get: () => _dirty, set: v => { _dirty = v; if (v) schedule(); } });
function schedule() { if (_pending) return; _pending = true; requestAnimationFrame(() => { _pending = false; pump(); }); }

async function jget(url) {
  const r = await fetch(url);
  if (!r.ok) { let m = r.status + ' ' + r.statusText; try { m = (await r.json()).error || m; } catch (_) {} throw new Error(m); }
  return r;
}
function wrap() { S.az = ((S.az + 180) % 360 + 360) % 360 - 180; }
function status() {
  const i = S.info || {};
  const far = Math.abs(S.dist - (i.dist_train || 2.5)) > 0.05 ? '  (dist != training distance: extrapolating)' : '';
  const t = S.err ? 'error: ' + S.err :
    `${(i.active && i.active.length > 1) ? i.active.length + ' assets: ' + i.active.join(' ') : (i.asset || '-')} | az ${S.az.toFixed(0)} el ${S.el.toFixed(0)} dist ${S.dist.toFixed(2)}R${far}\\n` +
    `view ${S.view || '-'} (${S.off.toFixed(1)}° off${S.snap ? ', snapped' + (S.hold ? ', held out' : ', NOT held out') : ''}) | sources ${S.src || '-'} | K=${S.k} | ${S.nAct > 1 ? S.nAct + ' assets, ' : ''}gpu ${S.gpu.toFixed(1)} ms${S.nAct > 1 ? ' (' + (S.gpu / S.nAct).toFixed(1) + '/asset)' : ''}, encode ${S.enc.toFixed(1)} ms, latency ${S.rtt.toFixed(0)} ms | ${S.auto ? S.fps.toFixed(0) + ' fps | ' : ''}` +
    `${i.ckpt || ''} step ${i.step ?? '?'} (${i.weights || ''}) on ${i.device || ''}`;
  const el = $('status'); el.textContent = S.loading ? 'loading asset ...' : t; el.classList.toggle('err', !!S.err);
}
function layout() {
  const w = Math.min(cv.width * S.scale, innerWidth - 24);
  cv.style.width = w + 'px'; cv.style.height = (w * cv.height / cv.width) + 'px';
}
// Up to MAX_INFLIGHT requests overlap, so the network / decode of one frame hides behind the GPU work of the next.
// A frame is only drawn if it is newer than the last drawn one. The next request is issued the moment a slot frees
// (not at the next screen refresh).
const CH = { rgb: 'RGB', normal: 'Normals' }, SRC = { neural: 'Neural', orig: 'Original', err: 'Error' };
function labels(req, names, views, offs, lay) {
  const [pc, pr, gc, gr] = lay;      // tiles per asset block (cols, rows) and blocks in the grid (cols, rows)
  const chans = req.mode === 'both' ? ['rgb', 'normal'] : [req.mode];
  const srcs = { neural: ['neural'], orig: ['orig'], cmp: ['neural', 'orig'], err: ['neural', 'orig', 'err'] }[req.source];
  const text = (c, s, view, off) => {
    let t = srcs.length > 1 ? `${CH[c]} · ${SRC[s]}` : `${SRC[s]} ${CH[c]}`;
    if (s === 'orig') t += ` (view ${view}${off > 0.05 ? ', ' + off.toFixed(1) + '° off' : ''})`;
    if (s === 'err') t += c === 'rgb' ? ' (hot = 0.25 abs diff)' : ' (hot = 30°)';
    return t;
  };
  const span = (x, y, t) => `<span style="left:${x * 100}%;top:${y * 100}%">${t}</span>`;
  const out = [];
  names.forEach((nm, b) => {
    const gx = b % gc, gy = Math.floor(b / gc);
    const put = (sx, sy, t) => out.push(span((gx + sx / pc) / gc, (gy + sy / pr) / gr, t));
    if (srcs.length === 1) chans.forEach((c, i) => put(i, 0, text(c, srcs[0], views[b], offs[b])));
    else chans.forEach((c, r) => srcs.forEach((s, i) => put(i, r, text(c, s, views[b], offs[b]))));
    if (names.length > 1) {          // asset name tag at the bottom-left of its block
      const sp = ((S.info && S.info.assets || []).find(a => a.name === nm) || {}).split;
      out.push(`<span style="left:${gx / gc * 100}%;bottom:${(1 - (gy + 1) / gr) * 100}%;background:rgba(79,124,255,.85)">${nm}${sp ? ' [' + sp + ']' : ''}</span>`);
    }
  });
  $('labels').innerHTML = out.join('');
}
const MAX_INFLIGHT = 1;   // latest state wins: never render a frame that a newer state has already made obsolete
let seq = 0, drawn = 0, inflight = 0;
async function frame() {
  const my = ++seq; inflight++;
  const t0 = performance.now();
  try {
    const req = { mode: S.mode, source: S.source };     // what THIS frame shows (settings may change while it is in flight)
    const u = `/api/render?az=${S.az.toFixed(2)}&el=${S.el.toFixed(2)}&dist=${S.dist.toFixed(3)}&mode=${S.mode}&k=${S.k}` +
              `&src=${S.source}&snap=${S.snap ? 1 : 0}&hold=${S.hold ? 1 : 0}&last=${S.frameId || ''}`;
    const r = await jget(u);
    if (r.status === 204) { S.err = ''; inflight--; status(); pump(); return; }   // server: identical frame, already on screen
    const gpu = +r.headers.get('X-Gpu-Ms'), enc = +r.headers.get('X-Enc-Ms'), src = (r.headers.get('X-Sources') || '').split(',').join(' ');
    const view = r.headers.get('X-View'), off = +r.headers.get('X-Offset'), vaz = +r.headers.get('X-View-Az'), vel = +r.headers.get('X-View-El');
    const names = (r.headers.get('X-Assets') || '').split(','), views = (r.headers.get('X-Views') || '').split(','),
          offs = (r.headers.get('X-Offsets') || '').split(',').map(Number), lay = (r.headers.get('X-Layout') || '1,1,1,1').split(',').map(Number);
    const bmp = await createImageBitmap(await r.blob());
    if (my > drawn) {
      drawn = my; S.frameId = r.headers.get('X-Frame-Id');
      if (cv.width !== bmp.width || cv.height !== bmp.height) { cv.width = bmp.width; cv.height = bmp.height; }
      ctx.drawImage(bmp, 0, 0); layout();
      const now = performance.now();
      S.gpu = gpu; S.enc = enc; S.src = src; S.rtt = now - t0; S.err = '';
      S.view = view; S.off = off; S.vaz = vaz; S.vel = vel; S.nAct = names.length; labels(req, names, views, offs, lay);
      S.fps = S.auto ? (S.fps ? 0.9 * S.fps + 0.1 * 1000 / Math.max(now - lastFrame, 0.5) : 10) : 0; lastFrame = now;
    }
    bmp.close();
  } catch (e) { S.err = e.message; S.auto = false; S.dirty = false; S.lastKey = null; $('auto').checked = false; }
  inflight--; status(); pump();
}
// Everything that decides what a frame looks like. A request whose key equals the last one issued is skipped entirely
// (clamped drag / wheel / arrow, reset while already at default, re-selecting the same mode, 'Hold out' while not snapped ...).
function stateKey() {
  return [S.az.toFixed(2), S.el.toFixed(2), S.dist.toFixed(3), S.mode, S.k, S.source, S.snap ? 1 : 0, S.snap && S.hold ? 1 : 0,
          (S.info && S.info.active || []).join(',')].join('|');
}
function setAuto(on) {
  S.auto = on; $('auto').checked = on;
  if (on) { lastTick = performance.now(); S.fps = 0; S.dirty = true; }
}
function pump() {
  if (!S.ready || S.loading || document.hidden) return;          // hidden tab: draw nothing (resumes on visibilitychange)
  const now = performance.now(), dt = Math.min((now - lastTick) / 1000, 0.1); lastTick = now;
  if (S.auto && inflight === 0) { S.az += 40 * dt; wrap(); _dirty = true; }
  if (inflight >= MAX_INFLIGHT || !_dirty) return;               // a finishing frame calls pump() again
  _dirty = false;
  const key = stateKey();
  if (key === S.lastKey) return;                                 // nothing visible changed: no request, no draw
  S.lastKey = key;
  frame();
}
// Which assets make up the tiles: the chosen asset + the next N-1 in list order (wrapping), or the held-out ones.
function pickTiles(start) {
  const all = S.info.assets;
  if (S.n === 'val') { const v = all.filter(a => a.split === 'VAL').map(a => a.name); if (v.length) return v; }
  const i = Math.max(0, all.findIndex(a => a.name === start)), n = Math.min(+S.n || 1, all.length);
  return Array.from({ length: n }, (_, j) => all[(i + j) % all.length].name);
}
async function loadAsset(name) {
  S.loading = true; status();
  try { S.info = await (await jget('/api/tiles?names=' + encodeURIComponent(pickTiles(name).join(',')))).json(); S.err = ''; }
  catch (e) { S.err = e.message; }
  S.loading = false; S.dirty = true; $('asset').value = (S.info && S.info.asset) || name; $('asset').blur(); status();
}
function setMode(m) {
  S.mode = m; S.dirty = true;
  document.querySelectorAll('#mode button').forEach(b => b.classList.toggle('on', b.dataset.m === m));
}
function setSource(s) {
  S.source = s; S.dirty = true;
  document.querySelectorAll('#source button').forEach(b => b.classList.toggle('on', b.dataset.s === s));
  if (s !== 'neural' && !S.snap) setSnap(true);      // an exact original only exists at the dataset views
}
function setSnap(on) {
  if (!on && S.snap) { S.az = S.vaz; S.el = S.vel; }  // leave the camera where the snapped view was
  S.snap = on; $('snap').checked = on; S.dirty = true;
}
function stepAsset(d) {
  const names = S.info.assets.map(a => a.name), i = names.indexOf(S.info.asset);
  loadAsset(names[(i + d + names.length) % names.length]);
}
function reset() { Object.assign(S, DEF); S.dirty = true; }

// ---- pointer orbit / wheel dolly
let drag = null;
cv.addEventListener('pointerdown', e => { drag = { x: e.clientX, y: e.clientY }; cv.setPointerCapture(e.pointerId); cv.classList.add('drag');
  S.auto = false; $('auto').checked = false; });
cv.addEventListener('pointermove', e => {
  if (!drag) return;
  const k = 180 / (cv.clientHeight || 512), dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  drag = { x: e.clientX, y: e.clientY };
  S.az -= dx * k; S.el = Math.max(-88, Math.min(88, S.el + dy * k)); wrap(); S.dirty = true;
});
const endDrag = () => { drag = null; cv.classList.remove('drag'); };
cv.addEventListener('pointerup', endDrag); cv.addEventListener('pointercancel', endDrag);
cv.addEventListener('wheel', e => { e.preventDefault(); S.dist = Math.max(1.6, Math.min(4.0, S.dist * Math.exp(e.deltaY * 0.001))); S.dirty = true; }, { passive: false });
cv.addEventListener('dblclick', reset);

// ---- controls
document.querySelectorAll('#mode button').forEach(b => b.addEventListener('click', () => setMode(b.dataset.m)));
document.querySelectorAll('#source button').forEach(b => b.addEventListener('click', () => setSource(b.dataset.s)));
$('snap').addEventListener('change', e => { setSnap(e.target.checked); e.target.blur(); });
$('hold').addEventListener('change', e => { S.hold = e.target.checked; S.dirty = true; e.target.blur(); });
$('asset').addEventListener('change', e => loadAsset(e.target.value));
$('ntiles').addEventListener('change', e => { S.n = e.target.value; loadAsset($('asset').value); e.target.blur(); });
$('scale').addEventListener('change', e => { S.scale = +e.target.value; layout(); e.target.blur(); });
$('k').addEventListener('change', e => { S.k = +e.target.value; S.dirty = true; e.target.blur(); });
$('auto').addEventListener('change', e => { setAuto(e.target.checked); });
$('px').addEventListener('change', e => { cv.classList.toggle('px', e.target.checked); });
$('reset').addEventListener('click', reset);
addEventListener('resize', layout);
addEventListener('visibilitychange', () => { lastTick = performance.now(); if (!document.hidden) schedule(); });
addEventListener('keydown', e => {
  if (e.target.tagName === 'SELECT' || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === '1') setMode('rgb'); else if (k === '2') setMode('normal'); else if (k === '3') setMode('both');
  else if (k === 'n') setMode(S.mode === 'normal' ? 'rgb' : 'normal');
  else if (k === 'o') { const L = ['neural', 'orig', 'cmp', 'err']; setSource(L[(L.indexOf(S.source) + 1) % L.length]); }
  else if (k === 'c') setSource(S.source === 'cmp' ? 'neural' : 'cmp');
  else if (k === 'v') setSnap(!S.snap);
  else if (k === 'arrowleft') { S.az += 5; wrap(); S.dirty = true; } else if (k === 'arrowright') { S.az -= 5; wrap(); S.dirty = true; }
  else if (k === 'arrowup') { S.el = Math.min(88, S.el + 5); S.dirty = true; } else if (k === 'arrowdown') { S.el = Math.max(-88, S.el - 5); S.dirty = true; }
  else if (k === ' ') { setAuto(!S.auto); }
  else if (k === 'r') reset(); else if (k === 'p') { $('px').checked = !$('px').checked; cv.classList.toggle('px', $('px').checked); }
  else if (k === '[') stepAsset(-1); else if (k === ']') stepAsset(1);
  else return;
  e.preventDefault();
});

(async function init() {
  try {
    S.info = await (await jget('/api/info')).json();
    $('asset').innerHTML = S.info.assets.map(a => `<option value="${a.name}">${a.name}  [${a.split}]</option>`).join('');
    $('asset').value = S.info.asset; S.k = S.info.k; $('k').value = String(S.k);
    S.n = String(S.info.active.length);                         // tile count the server started with (--tiles)
    if (![...$('ntiles').options].some(o => o.value === S.n)) $('ntiles').add(new Option(S.n, S.n));
    $('ntiles').value = S.n;
    if (S.info.k_max >= 6) $('kwrap').style.display = '';
  } catch (e) { S.err = e.message; }
  S.ready = !S.err; status(); S.dirty = true;       // the one initial draw
})();
</script></body></html>
"""


def make_handler(r):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        # Without these, headers and body leave as two small TCP segments and Nagle + the browser's delayed ACK
        # stall every response by ~40 ms (measured: 44 ms/request with no rendering at all -> 0.15 ms).
        disable_nagle_algorithm = True
        wbufsize = 1 << 16

        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype, extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, str(v))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode("utf-8"), "application/json")

        def do_GET(self):
            u = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
                elif u.path == "/api/info":
                    self._json(r.info())
                elif u.path == "/api/asset":
                    r.set_asset(q.get("name", ""))
                    self._json(r.info())
                elif u.path == "/api/tiles":
                    r.set_tiles([n for n in q.get("names", "").split(",") if n])
                    self._json(r.info())
                elif u.path == "/api/render":
                    img, meta = r.render(float(q.get("az", 0)), float(q.get("el", 0)), float(q.get("dist", DIST_TRAIN)),
                                         q.get("mode", "rgb"), int(q.get("k", r.k)), source=q.get("src", "neural"),
                                         snap=q.get("snap") == "1", hold=q.get("hold", "1") == "1")
                    if meta.get("cached") and q.get("last") == str(meta["frame_id"]):
                        self._send(204, b"", "text/plain", {"X-Frame-Id": meta["frame_id"]})   # already on screen
                        return
                    self._send(200, img, meta.get("ctype", "image/png"),
                               {"X-Frame-Id": meta["frame_id"], "X-Gpu-Ms": f"{meta.get('gpu_ms', 0):.1f}", "X-Enc-Ms": f"{meta.get('enc_ms', 0):.1f}",
                                "X-Sources": ",".join(str(i) for i in meta["src"]), "X-View": meta["view"],
                                "X-View-Az": f"{meta['view_az']:.1f}", "X-View-El": f"{meta['view_el']:.1f}",
                                "X-Offset": f"{meta['offset']:.2f}", "X-Layout": meta["layout"],
                                "X-Assets": ",".join(meta["names"]), "X-Views": ",".join(str(v) for v in meta["views"]),
                                "X-Offsets": ",".join(f"{x:.2f}" for x in meta["offsets"])})
                else:
                    self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa - report to the page instead of killing the server
                traceback.print_exc()
                try:
                    self._json({"error": f"{type(e).__name__}: {e}"}, 500)
                except Exception:
                    pass

    return Handler


def open_browser(url):
    """Best effort: from WSL open the Windows default browser, otherwise use the normal webbrowser module."""
    try:
        wsl = "microsoft" in Path("/proc/version").read_text().lower()
    except Exception:
        wsl = False
    if wsl:
        for cmd in (["wslview", url], ["explorer.exe", url]):
            if shutil.which(cmd[0]):
                try:
                    subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    return
                except Exception:
                    pass
    try:
        webbrowser.open(url)
    except Exception:
        pass


def bench(r, n):
    """Where does a frame go?  in-process = GPU + encode only;  loopback = the same through the HTTP server."""
    med = np.median
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(r))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    conn = http.client.HTTPConnection("127.0.0.1", srv.server_address[1])
    for mode, src in (("rgb", "neural"), ("both", "neural"), ("both", "err")):
        gpu, enc, tot = [], [], []
        for i in range(n):
            _, m = r.render(30.0 + 3 * i, 20.0, DIST_TRAIN, mode, r.k, source=src, snap=(src == "err"))
            gpu.append(m["gpu_ms"]); enc.append(m["enc_ms"]); tot.append(m["ms"])
        print(f"[bench] {mode + '/' + src:>11} in-process : gpu {med(gpu):5.1f} ms + encode {med(enc):5.1f} ms ({r.fmt}) = {med(tot):5.1f} ms  "
              f"-> {1000 / med(tot):5.0f} fps ceiling")
        ts, size = [], 0
        for i in range(n):
            t0 = time.perf_counter()
            conn.request("GET", f"/api/render?az={30 + 3 * i}&el=20&dist=2.5&mode={mode}&k={r.k}&src={src}&snap={int(src == 'err')}")
            size = len(conn.getresponse().read())
            ts.append((time.perf_counter() - t0) * 1000.0)
        print(f"[bench] {mode + '/' + src:>11} via HTTP   : {med(ts):5.1f} ms/frame ({size / 1024:.0f} KiB) -> {1000 / med(ts):5.0f} fps, one request at a time")
    srv.shutdown()
    srv.server_close()


def bench_tiles(r, counts, iters):
    """How does a frame scale with the number of tiled assets?  Batched (what the viewer does) vs one asset at a time.
    'vs linear' = batched time / (N x the N=1 time): 100% means no gain from batching, lower is better."""
    med, cuda = np.median, r.dev.type == "cuda"
    counts = sorted(set([1] + list(counts)))
    print(f"[tiles] {r.fmt} frames, K={r.k}, rgb/neural, {iters} frames per point; every new batch size warms up first "
          f"(cudnn autotunes per shape, so changing the tile count in the viewer hitches once)")
    print(f"{'N':>3} {'batched gpu':>12} {'per asset':>10} {'N x single':>11} {'batching':>9} {'vs linear':>10} "
          f"{'encode':>8} {'frame':>9} {'fps ceiling':>12} {'peak VRAM':>10}")
    g1 = None
    for N in counts:
        if N > len(r.names):
            print(f"{N:>3}  only {len(r.names)} assets in the cache")
            break
        names = r.names[:N]
        try:
            r.set_tiles(names)
            for _ in range(3):
                r.render(30.0, 20.0, DIST_TRAIN, "rgb", r.k)
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            gpu, enc = [], []
            for i in range(iters):
                img, m = r.render(30.0 + 3 * i, 20.0, DIST_TRAIN, "rgb", r.k)
                gpu.append(m["gpu_ms"]); enc.append(m["enc_ms"])
            w, h = Image.open(io.BytesIO(img)).size
            seq = [sum(r.render(30.0 + 3 * i, 20.0, DIST_TRAIN, "rgb", r.k, names=[n])[1]["gpu_ms"] for n in names)
                   for i in range(max(5, iters // 3))]
            peak = torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else float("nan")
        except Exception as e:  # noqa - e.g. CUDA out of memory at large N
            print(f"{N:>3}  failed: {type(e).__name__}: {e}")
            break
        g, s, e = med(gpu), med(seq), med(enc)
        g1 = g1 or g
        print(f"{N:>3} {g:9.1f} ms {g / N:7.1f} ms {s:8.1f} ms {s / g:8.2f}x {g / (N * g1):9.0%} "
              f"{e:6.1f} ms {f'{w}x{h}':>9} {1000 / (g + e):12.0f} {peak:7.2f} GiB")
    print("[tiles] 'fps ceiling' = 1000 / (gpu + encode), i.e. no overlap and no browser/HTTP cost; encode and bytes grow "
          "linearly with the pixel count, so at large N they, not the GPU, set the limit")


def profile_tiles(r, N, iters=10):
    """Where does a frame go at N tiles?  Warp vs network split (each phase synchronised, so the sum is a little above
    the normal frame time) and the slowest GPU kernels. Use it to decide what to optimise first."""
    from torch.profiler import profile, ProfilerActivity
    cuda = r.dev.type == "cuda"
    N = min(N, len(r.names))
    r.set_tiles(r.names[:N])
    acc = {"warp": 0.0, "net": 0.0}

    def timed(fn, key):
        def wrapped(*a, **k):
            if cuda:
                torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn(*a, **k)
            if cuda:
                torch.cuda.synchronize()
            acc[key] += (time.perf_counter() - t) * 1000.0
            return out
        return wrapped

    for _ in range(5):
        r.render(30.0, 20.0, DIST_TRAIN, "rgb", r.k)
    warp0, net_fwd = T.warp_sources, r.net.forward
    T.warp_sources, r.net.forward = timed(warp0, "warp"), timed(net_fwd, "net")
    tot = 0.0
    try:
        for i in range(iters):
            _, m = r.render(30.0 + 3 * i, 20.0, DIST_TRAIN, "rgb", r.k)
            tot += m["gpu_ms"]
    finally:
        T.warp_sources = warp0
        del r.net.forward
    tot, warp, net = tot / iters, acc["warp"] / iters, acc["net"] / iters
    print(f"[profile] {N} tiles, K={r.k}: frame {tot:.1f} ms = warp {warp:.1f} ms ({100 * warp / tot:.0f}%) + network {net:.1f} ms "
          f"({100 * net / tot:.0f}%) + rest {tot - warp - net:.1f} ms (index gathers, compositing, copy)  ->  {tot / N:.2f} ms per tile")
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda else [])
    with profile(activities=acts) as prof:
        for i in range(5):
            r.render(30.0 + 3 * i, 20.0, DIST_TRAIN, "rgb", r.k)
        if cuda:
            torch.cuda.synchronize()
    key = "self_device_time_total" if cuda else "self_cpu_time_total"
    ev = sorted(prof.key_averages(), key=lambda e: getattr(e, key), reverse=True)
    total = sum(getattr(e, key) for e in ev) or 1
    print(f"[profile] slowest {'GPU kernels' if cuda else 'CPU ops (no CUDA in this process)'}, per frame:")
    for e in ev[:14]:
        print(f"  {getattr(e, key) / 5 / 1000:8.2f} ms {100 * getattr(e, key) / total:5.1f}%  x{e.count // 5:<4} {e.key[:90]}")


def parse_args():
    p = argparse.ArgumentParser(description="Interactive 3D viewer for the neural impostor (browser UI, runs in WSL).",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", default=None, help="checkpoint (default: runs/impostor/ckpt_best.pt, else ckpt_last.pt)")
    p.add_argument("--weights", choices=["ema", "raw"], default="ema")
    p.add_argument("--cache_dir", default=str(HERE / "gpu_cache"), help="folder with the <asset>.gzc files")
    p.add_argument("--data_root", default=str(HERE / "assets2"), help="folder with <asset>/view_XX_pose.json (poses only)")
    p.add_argument("--calib_dir", default=None, help="calibration cache (default: <ckpt dir>/calib_cache)")
    p.add_argument("--asset", default=None, help="asset to start on (default: first held-out asset, else the first one)")
    p.add_argument("--k", type=int, default=3, choices=[3, 6], help="source views per frame (6 needs a k_max=6 checkpoint)")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no_open", action="store_true", help="do not try to open a browser")
    p.add_argument("--fmt", choices=["jpeg", "png"], default="jpeg", help="frame encoding sent to the browser (png = lossless, slower)")
    p.add_argument("--quality", type=int, default=95, help="JPEG quality (4:4:4 chroma)")
    p.add_argument("--bench", type=int, default=0, metavar="N",
                   help="headless: time N frames in-process and through HTTP loopback (separates GPU cost from transport), then exit")
    p.add_argument("--tiles", default=None,
                   help="start with several assets tiled: a count (start asset + the next ones) or a comma list of names")
    p.add_argument("--grid_cols", type=int, default=0, help="columns of the asset grid (0 = automatic)")
    p.add_argument("--max_assets", type=int, default=12, help="assets kept resident in VRAM (active tiles are never evicted)")
    p.add_argument("--bench_tiles", default=None, metavar="N,N,..",
                   help="headless: frame time vs number of tiled assets, e.g. 1,2,4,8 (batched vs one at a time), then exit")
    p.add_argument("--profile_tiles", type=int, default=0, metavar="N",
                   help="headless: warp vs network split and the slowest GPU kernels at N tiles, then exit")
    p.add_argument("--bench_iters", type=int, default=30, help="frames per point for --bench_tiles")
    p.add_argument("--warmup", type=int, default=0, metavar="N",
                   help="render N throw-away frames at startup (0 = none: nothing is drawn until the browser asks)")
    p.add_argument("--check", type=int, default=0, metavar="N",
                   help="headless: leave-one-out metrics on N views of the start asset against the cache, then exit")
    return p.parse_args()


def main():
    a = parse_args()
    r = Renderer(a)
    start = a.asset or next((n for n in r.names if r.split.get(n) == "VAL"), r.names[0])
    if start not in r.names:
        sys.exit(f"[error] asset {start!r} is not in the cache; available: {r.names}")
    if a.check:
        r.run_check(start, a.check, a.k)
        return
    if a.profile_tiles:
        profile_tiles(r, a.profile_tiles)
        return
    if a.bench_tiles:
        bench_tiles(r, [int(x) for x in a.bench_tiles.split(",")], a.bench_iters)
        return
    if a.tiles and "," in a.tiles:
        initial = [s.strip() for s in a.tiles.split(",") if s.strip()]
    else:
        i = r.names.index(start)
        initial = [r.names[(i + j) % len(r.names)] for j in range(max(1, min(int(a.tiles or 1), len(r.names))))]
    r.set_tiles(initial)
    if a.warmup:
        r.warmup(a.warmup)
    if a.bench:
        if not a.warmup:
            r.warmup()                 # benchmarks need cudnn warm; normal viewing draws nothing until a frame is requested
        bench(r, a.bench)
        return
    r.frame_cache = True
    try:
        srv = ThreadingHTTPServer((a.host, a.port), make_handler(r))
    except OSError as e:
        sys.exit(f"[error] cannot listen on {a.host}:{a.port} ({e}); try --port {a.port + 1}")
    srv.daemon_threads = True
    url = f"http://localhost:{a.port}"
    print(f"\n[viewer] open {url}   (Ctrl+C to stop)")
    if not a.no_open:
        threading.Timer(0.8, open_browser, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[viewer] stopped")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
