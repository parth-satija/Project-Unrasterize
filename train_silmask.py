r"""
train_silmask.py -- Fu9: mask correction network for the 2D silhouette (docs/co6funcnet/08-plan-2d-silhouette.md, step 2).

Input  [B,7,H,H]: warped mask, warped depth - 2.5 (0 in holes), 3 per-source masks, their count / 3, step 1 baseline field.
Output [B,1,H,H]: logits. Contour = marching squares on the LOGITS at level 0 (the same set as sigmoid = 0.5).
logit = base_slope * (baseline - level) + net(x), with the net's last layers zero-initialised, so step 0 IS step 1
(erode 2, sigma 1, level 0.6). Interpolating logits reproduces the step 1 contour exactly; interpolating sigmoids does not quite.

Targets: hi-res coverage (hr_mask_store.py) + curves2.npz type 0 points (boundary term and metrics).
Fast by design: pixel-unshuffle stem (U-Net at H/2, H/4, H/8), BatchNorm (folds into conv at export), narrow channels,
one thin full-resolution branch.

  python train_silmask.py --mode selftest
  python train_silmask.py --mode bench
  python train_silmask.py --data_root assets3 --data_mode gpuzstd --cache_dir assets3_zstd --calib_dir <calib_cache> --compile
  python train_silmask.py --mode export --resume_from <checkpoint.pt>

Controller:  /add_scripts silmask D:\project\train_silmask.py   then /add_config, /run_script, /pause, /resume as for impostor.
"""
from __future__ import annotations

import math
import random
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_fu7functest as fu
import train_neural_impostor as co1
import ref_silhouette_msq as ms
from hr_mask_store import HrMaskStore
from train_neural_impostor import NAN, fail, fmt_eta, norm_path

N_CH = 7
LOG_COLUMNS = ["train_step", "loss", "bce", "bnd", "lr", "img_per_s", "vram_gb", "val_p_2", "val_r_2", "val_f1_1",
               "val_f1_2", "val_med", "val_p90", "val_thin_r2", "val_step1_f1_2", "val_wobble"]
DASH_WIDGETS = [("loss", "curve"), ("val_f1_2", "curve"), ("val_p90", "curve"), ("val_thin_r2", "graph"), ("val_wobble", "graph"),
                ("lr", "box"), ("img_per_s", "box"), ("vram_gb", "box")]


def extra_args(p):
    p.add_argument("--widths", type=int, nargs=3, default=[16, 32, 48], help="channels at H/2, H/4, H/8")
    p.add_argument("--full_ch", type=int, default=8, help="channels of the full-resolution branch")
    p.add_argument("--erode", type=int, default=2)
    p.add_argument("--blur", type=float, default=1.0)
    p.add_argument("--level", type=float, default=0.6)
    p.add_argument("--base_slope", type=float, default=8.0)
    p.add_argument("--w_bce", type=float, default=1.0)
    p.add_argument("--w_bnd", type=float, default=0.1)
    p.add_argument("--w_grad", type=float, default=1.0, help="match the edge profile: penalises ripples and extra contours")
    p.add_argument("--out_blur", type=float, default=1.0, help="gaussian sigma on the network's correction")
    p.add_argument("--w_temp", type=float, default=1.0, help="same outline under a camera roll and a missing source")
    p.add_argument("--stability", type=float, default=1.0,
                   help=">1 favours temporal consistency over curve accuracy: w_temp x S, w_bce and w_bnd / S")
    p.add_argument("--roll_deg", type=float, default=3.0)
    p.add_argument("--init_from", default=None, help="start from a checkpoint's weights (fresh optimizer and schedule)")
    p.add_argument("--edge_w", type=float, default=4.0, help="extra BCE weight near the true outline")
    for a in p._actions:
        if a.dest == "mode":
            a.choices = ["train", "selftest", "bench", "export"]
    p.set_defaults(data_root=r"D:\project\assets3", out_dir=r"D:\project\runs\silmask", batch_size=16)


# =============================================================================
# Inputs / model / loss
# =============================================================================
@torch.no_grad()
def build_x(b, cfg, geom):
    """Same splat calls as ref_silhouette_msq.warped_mask, keeping the per-source layers."""
    B, K = b["tgt_cpos"].shape[0], 3
    sd = b["src_depth"][:, :K].float()
    H = sd.shape[-1]
    N = B * K
    ok = (sd > 0) & b["src_valid"][:, :K, None, None]
    D = geom.splat(sd.reshape(N, H, H), ok.reshape(N, H, H), b["src_crot"][:, :K].reshape(N, 3, 3),
                   b["src_cpos"][:, :K].reshape(N, 3), b["tgt_crot"].repeat_interleave(K, 0),
                   b["tgt_cpos"].repeat_interleave(K, 0))
    D = co1.close_holes(D.unsqueeze(1)).view(B, K, H, H)
    per = (torch.isfinite(D) & (D > 0) & (D < 1e6)).float()
    Dm = D.amin(1, keepdim=True)
    valid = torch.isfinite(Dm) & (Dm > 0) & (Dm < 1e6)
    mask = valid.float()
    depth = torch.where(valid, Dm - 2.5, torch.zeros_like(Dm))
    e = cfg.erode
    er = -F.max_pool2d(-mask, 2 * e + 1, 1, e) if e > 0 else mask
    base = ms.gaussian_blur(er, cfg.blur)
    return torch.cat([mask, depth, per, per.sum(1, keepdim=True) / K, base], 1)


def second_view(b, roll, drop):
    """Same target camera rolled about its view axis (an exact, depth-free image rotation), with one source removed."""
    c, s = roll.cos(), roll.sin()
    z, o = torch.zeros_like(c), torch.ones_like(c)
    Rz = torch.stack([c, -s, z, s, c, z, z, z, o], 1).view(-1, 3, 3)
    keep = torch.arange(3, device=drop.device)[None] != drop[:, None]
    return dict(b, tgt_crot=b["tgt_crot"] @ Rz, src_valid=b["src_valid"][:, :3] & keep)


def roll_image(img, roll):
    """Image of the first view resampled into the rolled view."""
    c, s = roll.cos(), roll.sin()
    z = torch.zeros_like(c)
    theta = torch.stack([c, s, z, -s, c, z], 1).view(-1, 2, 3)
    grid = F.affine_grid(theta, list(img.shape), align_corners=False)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def block(cin, cout, stride=1):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU())


class SilMaskNet(nn.Module):
    def __init__(self, widths=(16, 32, 48), full_ch=8, level=0.6, slope=8.0, out_blur=1.0):
        super().__init__()
        r = max(1, int(math.ceil(2 * out_blur)))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1).float() / max(out_blur, 1e-3)) ** 2)
        self.register_buffer("kernel", (k / k.sum()).view(1, 1, 1, -1))
        self.pad = r
        w1, w2, w3 = widths
        self.level, self.slope = level, slope
        self.down = nn.PixelUnshuffle(2)
        self.in0 = block(4 * N_CH, w1)
        self.d1, self.d2 = block(w1, w2, 2), block(w2, w3, 2)
        self.u1, self.u0 = block(w3 + w2, w2), block(w2 + w1, w1)
        self.head = nn.Conv2d(w1, 1, 3, 1, 1)
        self.full = nn.Sequential(nn.Conv2d(N_CH, full_ch, 3, 1, 1), nn.SiLU())
        self.full_out = nn.Conv2d(full_ch, 1, 1)
        for m in (self.head, self.full_out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        x0 = self.in0(self.down(x))
        x1 = self.d1(x0)
        x2 = self.d2(x1)
        up = lambda t, r: F.interpolate(t, size=r.shape[-2:], mode="bilinear", align_corners=False)
        y1 = self.u1(torch.cat([up(x2, x1), x1], 1))
        y0 = self.u0(torch.cat([up(y1, x0), x0], 1))
        d = up(self.head(y0), x) + self.full_out(self.full(x))
        d = F.conv2d(F.pad(d, (self.pad, self.pad, 0, 0), mode="replicate"), self.kernel)
        d = F.conv2d(F.pad(d, (0, 0, self.pad, self.pad), mode="replicate"), self.kernel.transpose(2, 3))
        return self.slope * (x[:, 6:7] - self.level) + d


def make_model(cfg, dev):
    return SilMaskNet(cfg.widths, cfg.full_ch, cfg.level, cfg.base_slope, cfg.out_blur).to(dev)


def target_px(b, h_full):
    """curves2 type-0 points -> px of a 1024 render, centred, y up. [B,P,2], valid [B,P]."""
    c = fu._proj(b["tgt_cpos"], b["tgt_crot"], b["gt_pos"])
    xy = c[..., :2] / (-c[..., 2:3]).clamp_min(1e-3) * (512.0 / h_full)
    return xy, (b["gt_valid"] > 0) & (b["gt_typ"] == 0) & (xy.abs() < 512).all(-1)


def sample_at(field, px):
    """field [B,C,H,H], px [B,P,2] -> [B,C,P]."""
    grid = torch.stack([px[..., 0] / 512.0, -px[..., 1] / 512.0], -1).unsqueeze(2)
    return F.grid_sample(field, grid, mode="bilinear", padding_mode="border", align_corners=False)[..., 0]


def compute_loss(logit, cov, gt, ok, cfg):
    logit = logit.float()
    cov = cov.unsqueeze(1)
    near = F.max_pool2d(cov, 5, 1, 2) + F.max_pool2d(-cov, 5, 1, 2)           # max - min of the neighbourhood
    weight = 1.0 + cfg.edge_w * near
    bce = (F.binary_cross_entropy_with_logits(logit, cov, reduction="none") * weight).sum() / weight.sum()
    p = torch.sigmoid(logit)
    pp = F.pad(p, (1, 1, 1, 1), mode="replicate")
    gx = 0.5 * (pp[:, :, 1:-1, 2:] - pp[:, :, 1:-1, :-2])
    gy = 0.5 * (pp[:, :, 2:, 1:-1] - pp[:, :, :-2, 1:-1])
    grad = torch.sqrt(gx * gx + gy * gy + 1e-12).detach()                      # detached: no reward for steepening
    s = sample_at(torch.cat([p, grad], 1), gt)
    dist = (s[:, 0] - 0.5).abs() / s[:, 1].clamp_min(0.05)                     # working pixels
    m = ok.float()
    bnd = (fu.huber(dist, 1.0) * m).sum() / m.sum().clamp_min(1.0)
    # forward differences (central ones cannot see a pixel-to-pixel zigzag)
    ex = (p[..., :, 1:] - p[..., :, :-1]) - (cov[..., :, 1:] - cov[..., :, :-1])
    ey = (p[..., 1:, :] - p[..., :-1, :]) - (cov[..., 1:, :] - cov[..., :-1, :])
    edge = (ex.abs().sum() + ey.abs().sum()) / near.sum().clamp_min(1.0)
    return dict(total=cfg.w_bce * bce + cfg.w_bnd * bnd + cfg.w_grad * edge, bce=bce, bnd=bnd, edge=edge)


# =============================================================================
# Validation: the same scoring as ref_silhouette_msq.py
# =============================================================================
def thin_flags(cov, gt, r=2):
    """True where a target point lies on a part of the true mask that an opening of radius r removes."""
    m = (cov.unsqueeze(1) > 0.5).float()
    er = -F.max_pool2d(-m, 2 * r + 1, 1, r)
    opened = F.max_pool2d(er, 2 * r + 1, 1, r)
    thin = F.max_pool2d((m - opened).clamp_min(0), 3, 1, 1)
    return sample_at(thin, gt)[:, 0] > 0.25


@torch.no_grad()
def evaluate(model, store, masks, cfg, geom, h_full, dev, amp):
    """model=None scores step 1 (no network)."""
    if model is not None:
        model.eval()
    H = cfg.resolution
    ids_all = torch.arange(0, store.n_samples, cfg.val_stride, device=dev)[:cfg.val_batches * cfg.batch_size]
    P, R, T, W = [], [], [], []
    a = math.radians(2.0)
    rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])

    def contour(field):
        pts = ms.densify(ms.marching_squares(field, 0.0))
        return np.stack([(pts[:, 0] + 0.5 - H / 2), (H / 2 - (pts[:, 1] + 0.5))], 1) * (1024.0 / H)

    for i in range(0, len(ids_all), cfg.batch_size):
        ids = ids_all[i:i + cfg.batch_size]
        b = store.gather(ids, 3)
        x = build_x(b, cfg, geom)
        if model is None:
            logit = cfg.base_slope * (x[:, 6:7] - cfg.level)
        else:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logit = model(x)
        field = logit[:, 0].float().cpu().numpy().astype(np.float64)
        n = len(ids)
        x2 = build_x(second_view(b, torch.full((n,), a, device=dev), torch.full((n,), (i // cfg.batch_size) % 3, device=dev)), cfg, geom)
        if model is None:
            logit2 = cfg.base_slope * (x2[:, 6:7] - cfg.level)
        else:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                logit2 = model(x2)
        field2 = logit2[:, 0].float().cpu().numpy().astype(np.float64)
        gt, ok = target_px(b, h_full)
        thin = thin_flags(masks.get(ids), gt)
        gt, ok, thin = gt.cpu().numpy(), ok.cpu().numpy(), thin.cpu().numpy()
        for k in range(len(ids)):
            g = gt[k][ok[k]]
            if len(g) == 0:
                continue
            pred, pred2 = contour(field[k]), contour(field2[k])
            if len(pred) and len(pred2):
                wa, wb, _ = ms.score(pred2, pred @ rot.T)
                W.append(np.minimum(np.concatenate([wa, wb]), 16.0))
            dp, dr, _ = ms.score(pred, g)
            P.append(dp)
            R.append(dr)
            T.append(dr[thin[k][ok[k]]])
    if model is not None:
        model.train()
    if not R:
        fail("validation found no views with silhouette targets")
    P, R, T = np.concatenate(P), np.concatenate(R), np.concatenate(T)
    out = {}
    for d in (1, 2):
        p = float((P <= d).mean()) if len(P) else 0.0
        r = float((R <= d).mean())
        out[f"p_{d}"], out[f"r_{d}"], out[f"f1_{d}"] = p, r, 2 * p * r / max(p + r, 1e-9)
    out.update(med=float(np.median(R)), p90=float(np.quantile(R, 0.9)),
               thin_r2=float((T <= 2).mean()) if len(T) else NAN,
               wobble=float(np.concatenate(W).mean()) if W else NAN)
    return out


# =============================================================================
# Modes
# =============================================================================
def geometry(cfg, dev):
    fov = math.radians(cfg.fov_deg) if cfg.fov_deg else co1.fov_default()
    geom = co1.Geom(cfg.resolution, co1.focal_px(cfg.resolution, fov), dev)
    return geom, (geom.H / 2.0) / geom.f


def synthetic(cfg, geom, dev, B):
    """Sphere batch from co1 with its outline as world-space target points."""
    g = co1.prepare_batch(co1.synthetic_batch(B, 3, cfg.resolution, geom.f, seed=1), dev)
    b = dict(src_depth=g["src_depth"], src_valid=g["src_valid"], src_cpos=g["src_pos"], src_crot=g["src_rot"],
             tgt_cpos=g["tgt_pos"], tgt_crot=g["tgt_rot"])
    a = torch.linspace(0, 2 * math.pi, 512, device=dev)
    rad = math.tan(math.asin(0.8 / 2.5))                                       # sphere outline in tangent units
    cam = torch.stack([a.cos() * rad, a.sin() * rad, -torch.ones_like(a)], 0) * 2.5
    b["gt_pos"] = (g["tgt_rot"] @ cam[None].expand(B, 3, -1) + g["tgt_pos"][:, :, None]).transpose(1, 2)
    b["gt_typ"] = torch.zeros(B, 512, dtype=torch.uint8, device=dev)
    b["gt_valid"] = torch.ones(B, 512, dtype=torch.uint8, device=dev)
    b["cov"] = g["tgt_mask"]
    return b


def run_selftest(cfg):
    dev = co1.setup_device(cfg)
    if dev.type != "cuda":
        cfg.resolution = 64
    geom, h_full = geometry(cfg, dev)
    b = synthetic(cfg, geom, dev, 4)
    x = build_x(b, cfg, geom)
    gt, ok = target_px(b, h_full)
    model = make_model(cfg, dev)
    base = cfg.base_slope * (x[:, 6:7] - cfg.level)
    with torch.no_grad():
        same = (model(x) - base).abs().max().item() < 1e-5
    on = sample_at(b["cov"].unsqueeze(1), gt)[:, 0][ok].mean().item()
    align = 0.25 < on < 0.75
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = last = None
    for _ in range(60):
        L = compute_loss(model(x), b["cov"], gt, ok, cfg)
        opt.zero_grad()
        L["total"].backward()
        opt.step()
        last = L["total"].item()
        first = last if first is None else first
    fit = last < 0.8 * first
    roll = torch.full((4,), 0.2, device=dev)
    ramp = torch.linspace(0, 1, cfg.resolution, device=dev)
    f = (ramp[None, :] + 2 * ramp[:, None]).expand(4, 1, -1, -1)
    b2 = second_view(b, roll, torch.zeros(4, dtype=torch.long, device=dev))
    gt2, _ = target_px(b2, h_full)
    turned = (sample_at(roll_image(f, roll), gt2) - sample_at(f, gt)).abs().max().item() < 0.02
    print(f"[selftest] roll warp matches the rolled camera: {'PASS' if turned else 'FAIL'}")
    print(f"[selftest] step 0 equals step 1: {'PASS' if same else 'FAIL'}")
    print(f"[selftest] target points on the mask boundary (mean coverage {on:.2f}): {'PASS' if align else 'FAIL'}")
    print(f"[selftest] overfit: loss {first:.4f} -> {last:.4f} {'PASS' if fit else 'FAIL'}")
    return same and align and fit and turned


def run_bench(cfg):
    dev = co1.setup_device(cfg)
    model = make_model(cfg, dev).eval()
    x = torch.rand(1, N_CH, cfg.resolution, cfg.resolution, device=dev)
    if dev.type == "cuda":
        model, x = model.half(), x.half()
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    with torch.no_grad():
        for _ in range(20):
            model(x)
        sync()
        t0 = time.perf_counter()
        for _ in range(200):
            model(x)
        sync()
    print(f"[bench] {co1.count_params(model):.3f} M params, PyTorch eager fp16 forward "
          f"{(time.perf_counter() - t0) / 200 * 1000:.3f} ms at {cfg.resolution} px (not the TensorRT time)")


def run_export(cfg):
    path = cfg.resume_from
    if not path:
        fail("--mode export needs --resume_from <checkpoint.pt>")
    ck = torch.load(norm_path(path), map_location="cpu", weights_only=False)
    a = ck["args"]
    model = SilMaskNet(a["widths"], a["full_ch"], a["level"], a["base_slope"], a["out_blur"])
    model.load_state_dict(ck["ema"])
    model.eval()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "silmask.onnx"
    H = a["resolution"]
    torch.onnx.export(model, torch.zeros(1, N_CH, H, H), str(f), input_names=["x"], output_names=["logits"], opset_version=17)
    print(f"[export] {f}  input [1,{N_CH},{H},{H}] -> logits [1,1,{H},{H}] (erode {a['erode']}, blur {a['blur']})")


def run_train(cfg):
    tc = fu.tc
    if cfg.stability <= 0:
        fail("--stability must be above 0")
    cfg.w_temp *= cfg.stability
    cfg.w_bce /= cfg.stability
    cfg.w_bnd /= cfg.stability
    dev = co1.setup_device(cfg)
    amp = dev.type == "cuda" and not cfg.no_amp
    random.seed(cfg.seed); np.random.seed(cfg.seed); torch.manual_seed(cfg.seed)
    torch.set_num_threads(max(1, cfg.cpu_threads))
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    pause_requested = threading.Event()

    def pause():
        print("[pause] pause method called: finishing the current step, then storing a checkpoint")
        pause_requested.set()

    if not tc.register_pause(pause):
        print("[log] not started by the controller: /pause cannot reach this script")
    print(f"[log] experiment #{tc.init_log(*LOG_COLUMNS)}")
    tc.init_training_dashboard(*[x for w in DASH_WIDGETS for x in w])
    tc.update_hero_text("Preparing run: calibrating assets and loading data...")
    try:
        print(f"[checkpoint] folder: {tc.checkpoint_dir()}")
    except RuntimeError:
        pass
    tc.test(f"Fu9 silmask training: {cfg.steps} steps, batch {cfg.batch_size}x{cfg.accum}, lr {cfg.lr}")

    assets = fu.build_assets(cfg)
    usable = assets if cfg.no_filter else [a for a in assets if a.ok]
    if len(usable) < 2:
        fail("Need at least 2 calibrated assets.")
    order = np.random.default_rng(cfg.seed).permutation(len(usable))           # same split as the other models
    nval = min(cfg.val_assets, max(1, len(usable) // 5))
    good = lambda a: fu.curves_ok(a) and (a.dir / "curves2.npz").exists() and (a.dir / "hr.gzc").exists()
    val_a = [usable[i] for i in order[:nval] if good(usable[i])]
    tr_a = [usable[i] for i in order[nval:] if good(usable[i])]
    print(f"[data] train assets={len(tr_a)}  val assets={[a.name for a in val_a]}")
    if not tr_a or not val_a:
        fail("No training or validation asset with passing curves, curves2.npz and hr.gzc.")
    tr_plans, va_plans = [co1.AssetPlan(a, cfg) for a in tr_a], [co1.AssetPlan(a, cfg) for a in val_a]
    if cfg.data_mode == "none":
        fail("the warped mask needs source depth: use --data_mode gpuzstd or png")
    if cfg.data_mode == "png" or dev.type != "cuda":
        depth = fu.PngDepth(tr_plans, cfg, dev)
    else:
        if not cfg.cache_dir:
            fail("--data_mode gpuzstd needs --cache_dir (the folder written by convert_gpu_cache.py)")
        try:
            depth = fu.ZstdDepth(tr_plans, cfg, dev, norm_path(cfg.cache_dir))
        except RuntimeError as e:
            fail(str(e))
    store = fu.CurveStore(tr_plans, cfg, dev, depth)
    vstore = fu.CurveStore(va_plans, cfg, dev, fu.PngDepth(va_plans, cfg, dev))
    masks, vmasks = HrMaskStore(tr_plans, cfg, dev), HrMaskStore(va_plans, cfg, dev)
    geom, h_full = geometry(cfg, dev)

    model = make_model(cfg, dev)
    ema = co1.EMA(model, cfg.ema)
    use_graph = cfg.cuda_graph
    if use_graph:
        why = "needs CUDA" if dev.type != "cuda" else "needs --accum 1" if cfg.accum != 1 else \
              "cannot be combined with --compile" if cfg.compile else ""
        if why:
            print(f"[warn] --cuda_graph disabled: {why}")
            use_graph = False
    opt, graph_ok = co1.make_optimizer(model, cfg, dev, use_graph)
    use_graph = use_graph and graph_ok
    fwd = torch.compile(model) if cfg.compile else model
    print(f"[model] silmask {co1.count_params(model):.3f} M params  amp={amp}  batch={cfg.batch_size}x{cfg.accum}")

    def next_batch():
        ids = store.sample_ids(cfg.batch_size)
        b = store.gather(ids, 3)
        keys = ("src_depth", "src_valid", "src_cpos", "src_crot", "tgt_cpos", "tgt_crot", "gt_pos", "gt_typ", "gt_valid")
        d = {k: b[k] for k in keys}
        d["cov"] = masks.get(ids)
        d["roll"] = (torch.rand(len(ids), device=dev) * 2 - 1) * math.radians(cfg.roll_deg)
        d["drop"] = torch.randint(0, 3, (len(ids),), device=dev)
        return d

    def fwd_bwd(b):
        x = build_x(b, cfg, geom)
        gt, ok = target_px(b, h_full)
        x2 = build_x(second_view(b, b["roll"], b["drop"]), cfg, geom)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logit, logit2 = fwd(torch.cat([x, x2])).chunk(2)
        L = compute_loss(logit, b["cov"], gt, ok, cfg)
        cov = b["cov"].unsqueeze(1)
        near = roll_image(F.max_pool2d(cov, 5, 1, 2) + F.max_pool2d(-cov, 5, 1, 2), b["roll"])
        diff = (roll_image(torch.sigmoid(logit.float()), b["roll"]) - torch.sigmoid(logit2.float())).abs()
        L["temp"] = diff.sum() / near.sum().clamp_min(1.0)
        L["total"] = L["total"] + cfg.w_temp * L["temp"]
        (L["total"] / cfg.accum).backward()
        return L

    step, best = 0, -1e9
    if cfg.init_from and not (cfg.resume or cfg.resume_from):
        ck = torch.load(norm_path(cfg.init_from), map_location=dev, weights_only=False)
        model.load_state_dict(ck["ema"]); ema.model.load_state_dict(ck["ema"])
        print(f"[log] weights initialised from {cfg.init_from}")
    if cfg.resume or cfg.resume_from:
        ck_path = cfg.resume_from or tc.latest_checkpoint()
        if ck_path:
            try:
                ck = torch.load(ck_path, map_location=dev, weights_only=False)
                for k in ("widths", "full_ch", "level", "base_slope", "erode", "blur", "out_blur", "resolution"):
                    if ck["args"][k] != getattr(cfg, k):
                        raise ValueError(f"checkpoint --{k} is {ck['args'][k]}, this run has {getattr(cfg, k)}")
                model.load_state_dict(ck["model"]); ema.model.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
            except Exception as e:
                fail(f"cannot resume from {ck_path}: {type(e).__name__}: {e}")
            step, best = ck["step"], ck.get("best", best)
            if use_graph:
                co1.norm_graph_lr(opt, dev)
            print(f"[log] resuming from {ck_path}: continuing after step {step}")
        else:
            print("[log] --resume was given but there is no checkpoint; starting at step 0")

    base = evaluate(None, vstore, vmasks, cfg, geom, h_full, dev, amp)
    print("[val] step 1 (no network) " + " ".join(f"{k}={v:.3f}" for k, v in base.items()))

    last_saved, last_loss, last_f1 = step, NAN, NAN
    tmp = out / "_checkpoint_tmp.pt"

    def save_ckpt(is_best, why):
        nonlocal last_saved
        torch.save(dict(model=model.state_dict(), ema=ema.model.state_dict(), opt=opt.state_dict(),
                        step=step, best=best, args=vars(cfg)), tmp)
        metrics = {"loss": last_loss, "val_f1_2": last_f1}
        try:
            stored = tc.save_checkpoint_file(str(tmp), is_best, step=step, move_file=True,
                                             metrics={k: v for k, v in metrics.items() if math.isfinite(v)})
        finally:
            tmp.unlink(missing_ok=True)
        last_saved = step
        print(f"[checkpoint] step {step} ({why}{', best' if is_best else ''}): "
              + (f"stored {stored}" if stored else "not stored (checkpoint settings)"))

    model.train()
    graphed = None
    if use_graph:
        try:
            t0 = time.time()
            buffers = [x.clone() for x in model.buffers()]
            graphed = fu.GraphedFu7(model, ema, opt, cfg, dev, fwd_bwd, next_batch())
            with torch.no_grad():                                              # the warm-up steps moved BatchNorm statistics
                for x, saved in zip(model.buffers(), buffers):
                    x.copy_(saved)
            print(f"[graph] CUDA graphs captured in {time.time() - t0:.1f}s")
        except Exception as e:  # noqa
            print(f"[warn] CUDA graph capture failed ({type(e).__name__}: {e}); using the normal loop")
            opt.zero_grad(set_to_none=True)
    print(f"[train] loop: {'CUDA graphs' if graphed is not None else 'eager'}, finite-gradient check via blocking event")

    t_log, th0, n_img, run = time.time(), time.thread_time(), 0, {}
    finite_flag, skipped, sec_per_step = co1.FiniteFlag(dev), 0, NAN
    step_hist, sleep_note = deque(maxlen=64), False
    dash = {n: NAN for n, _ in DASH_WIDGETS}
    tc.update_hero_text(f"Starting training at step {step}/{cfg.steps}...")
    try:
        while step < cfg.steps and not pause_requested.is_set():
            t_step = time.perf_counter()
            co1.set_lr(opt, co1.cosine_lr(step, cfg))
            if graphed is not None:
                finite = graphed.step(next_batch())
                n_img += cfg.batch_size
            else:
                for _ in range(cfg.accum):
                    L = fwd_bwd(next_batch())
                    n_img += cfg.batch_size
                    for k, v in L.items():
                        run[k] = run.get(k, 0.0) + v.detach() / (cfg.accum * cfg.log_every)
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
                finite = finite_flag(torch.isfinite(gn))
                if finite:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
            if not finite:
                skipped += 1
                if skipped <= 5 or skipped % 50 == 0:
                    print(f"[error] step {step + 1}: non-finite gradient norm, optimizer step skipped ({skipped} so far)")
            step += 1
            step_hist.append(time.perf_counter() - t_step)
            if cfg.step_sleep_ms > 0:
                s = cfg.step_sleep_ms / 1000.0
                if len(step_hist) >= 10:
                    cap = cfg.max_sleep_frac * sorted(step_hist)[len(step_hist) // 2]
                    if cap < s:
                        if not sleep_note:
                            print(f"[train] --step_sleep_ms clamped to {cap * 1000:.1f} ms (--max_sleep_frac)")
                            sleep_note = True
                        s = cap
                time.sleep(s)
            row = None
            if step % cfg.log_every == 0:
                run = graphed.read_run() if graphed is not None else {k: float(v) for k, v in run.items()}
                window = max(time.time() - t_log, 1e-9)
                ips, cur_lr = n_img / window, float(opt.param_groups[0]["lr"])
                mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0
                sec_per_step = window / cfg.log_every
                print(f"[train] step {step:6d} " + " ".join(f"{k}={v:.4f}" for k, v in run.items())
                      + f" | lr={cur_lr:.2e} {ips:.1f} img/s vram={mem:.2f}G | {sec_per_step * 1000:.0f} ms/step, "
                        f"trainer-thread CPU {100.0 * (time.thread_time() - th0) / window:.0f}%")
                row = dict(train_step=step, loss=run.get("total", NAN), bce=run.get("bce", NAN), bnd=run.get("bnd", NAN),
                           lr=cur_lr, img_per_s=ips, vram_gb=mem)
                last_loss = row["loss"]
                if not math.isfinite(last_loss):
                    print(f"[error] step {step}: the loss is {last_loss}; training has probably diverged")
                run, t_log, n_img, th0 = {}, time.time(), 0, time.thread_time()
            if step % cfg.val_every == 0 or step == cfg.steps:
                m = evaluate(ema.model, vstore, vmasks, cfg, geom, h_full, dev, amp)
                print(f"[val] step {step} " + " ".join(f"{k}={v:.3f}" for k, v in m.items()))
                print(f"[val] step {step} step 1 F1@2 {base['f1_2']:.3f} thin R@2 {base['thin_r2']:.3f}")
                row = row if row is not None else dict(train_step=step)
                row.update(val_p_2=m["p_2"], val_r_2=m["r_2"], val_f1_1=m["f1_1"], val_f1_2=m["f1_2"], val_med=m["med"],
                           val_p90=m["p90"], val_thin_r2=m["thin_r2"], val_step1_f1_2=base["f1_2"],
                           val_wobble=m["wobble"])
                last_f1 = m["f1_2"]
                score = last_f1 - 0.1 * max(cfg.stability - 1.0, 0.0) * m["wobble"]     # plain F1 at stability 1
                if score > best:
                    best = score
                    save_ckpt(True, "new best validation score")
            if step % cfg.save_every == 0 and last_saved != step:
                save_ckpt(False, "periodic")
            if row is not None:
                tc.log(*[row.get(c, NAN) for c in LOG_COLUMNS])
                dash.update({k: v for k, v in row.items() if k in dash})
                tc.update_training_dashboard(*[dash[n] for n, _ in DASH_WIDGETS])
                hero = f"Training at step {step}/{cfg.steps}, loss {last_loss:.4f}"
                if math.isfinite(last_f1):
                    hero += f", val F1@2px {last_f1:.3f}"
                tc.update_hero_text(hero + f", ETA {fmt_eta((cfg.steps - step) * sec_per_step)}")
    except KeyboardInterrupt:
        print("[log] interrupted (Ctrl+C): storing a checkpoint before exiting")
        raise
    except Exception:
        tc.update_hero_text(f"Failed at step {step}")
        print(f"[error] training failed at step {step}")
        raise
    finally:
        if step > last_saved:
            try:
                save_ckpt(False, "final")
            except Exception as e:  # noqa
                print(f"[error] could not store the final checkpoint: {type(e).__name__}: {e}")
    if pause_requested.is_set() and step < cfg.steps:
        tc.update_hero_text(f"Paused at step {step}/{cfg.steps}, loss {last_loss:.4f}")
        print(f"[pause] paused at step {step}; /resume continues from the stored checkpoint")
        return
    best_txt = f"{best:.3f}" if best > -1e8 else "n/a"
    tc.update_hero_text(f"Finished: {step} steps, best val F1@2px {best_txt} (step 1: {base['f1_2']:.3f})")
    print(f"[log] training finished at step {step}")
    tc.test(f"Fu9 silmask training finished at step {step}; best validation F1@2px {best_txt}")


def main():
    cfg = fu.parse_args(extra=extra_args)
    try:
        sys.stdout.reconfigure(line_buffering=True, errors="replace")
    except (AttributeError, ValueError):
        pass
    if cfg.mode == "train" and fu.tc is None:
        fu.tc = co1.StandaloneTC(norm_path(cfg.out_dir))
        print("[warn] training_controller is not importable: running standalone (metrics.jsonl, ckpt_last.pt)")
    cfg.data_root, cfg.out_dir = norm_path(cfg.data_root), norm_path(cfg.out_dir)
    if cfg.resolution % 8:
        fail("--resolution must be divisible by 8")
    ok = {"train": run_train, "selftest": run_selftest, "bench": run_bench, "export": run_export}[cfg.mode](cfg)
    if ok is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
