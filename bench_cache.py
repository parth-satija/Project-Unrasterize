"""
bench_cache.py
==============
Benchmark of the proposed one-file-per-asset Blosc2 cache (see impostor_cache.py) on ONE real asset.
It uses Asset and decode_view from train_neural_impostor.py, so the data is exactly what the trainer uses.

Run it in WSL, from the folder that holds train_neural_impostor.py, impostor_cache.py and this file:

    pip install blosc2==4.14.1            # needs Python >= 3.11
    python bench_cache.py --asset_dir /mnt/d/project/assets2/asset1 --work_dir ~/data/impostor_cache_bench

Useful options:
    --quick                 small matrix (about 8 trials) for a first look
    --max_views 40          use 40 views instead of all of them (faster)
    --calib_cache DIR       reuse an existing calib_cache folder (e.g. D:\\project\\runs\\impostor\\calib_cache)
    --threads 1,2,4,8       decode thread counts for the scaling test

What it measures (all on one asset; timings use the OS page cache, i.e. warm reads):
  1. PNG baseline: wall and CPU time of today's decode_view, and the extrapolated CPU per pass at N assets
  2. Raw .npy baseline: read time of the uncompressed block
  3. Trial matrix: codec x filter x chunk x block shape -> size, compress time, decode wall/CPU (1 thread),
     and an exact round-trip check
  4. Thread scaling of the best configs, with the CPU-seconds per full pass extrapolated to --assets_target
  5. GIL check: does Blosc2 decompression let other Python threads run?
  6. Per-channel-group compressed sizes (which planes dominate the cache)
  7. GPU unpack check: the uint8 block -> Chunk-format tensors on the GPU, compared bit-exactly with decode_view
  8. vlmeta + mmap API checks
Everything is also written to <work_dir>/bench_cache_results.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent


def P(*a):
    print(*a, flush=True)


def timed(fn):
    c0, t0 = time.process_time(), time.perf_counter()
    r = fn()
    return r, time.perf_counter() - t0, time.process_time() - c0


def med(x):
    return statistics.median(x) if x else float("nan")


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--asset_dir", required=True, help="one asset folder (view_XX_rgb.png, _depth.npy, ...)")
    p.add_argument("--work_dir", default="~/data/impostor_cache_bench", help="scratch folder, put it on WSL ext4, not /mnt/*")
    p.add_argument("--calib_cache", default=None, help="folder with <asset>.json calibration files (default: <work_dir>/calib_cache)")
    p.add_argument("--train_script_dir", default=None, help="folder with train_neural_impostor.py (default: this file's folder)")
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--max_views", type=int, default=0, help="0 = all kept views")
    p.add_argument("--repeats", type=int, default=3, help="timed repeats per measurement (median is reported)")
    p.add_argument("--threads", default="1,2,4,8", help="decode thread counts for the scaling test")
    p.add_argument("--compress_threads", type=int, default=4, help="threads used for compression only (conversion speed)")
    p.add_argument("--topk", type=int, default=3, help="configs that go to the thread-scaling test")
    p.add_argument("--assets_target", type=int, default=500, help="extrapolate the per-pass cost to this many assets")
    p.add_argument("--views_per_asset", type=int, default=120)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--skip_png_baseline", action="store_true", help="use cached decode instead of timing PNG decode (not recommended)")
    p.add_argument("--no_gpu_check", action="store_true")
    p.add_argument("--keep", action="store_true", help="keep the trial files")
    return p.parse_args()


def build_matrix(quick):
    if quick:
        codecs = [("LZ4", 5), ("ZSTD", 3)]
        filters, cvs, blks = ["NOFILTER", "BITSHUFFLE"], [8], ["auto", "plane"]
    else:
        codecs = [("LZ4", 5), ("LZ4HC", 5), ("ZSTD", 1), ("ZSTD", 3), ("ZSTD", 5)]
        filters, cvs, blks = ["NOFILTER", "BITSHUFFLE"], [4, 8], ["auto", "plane", "view"]
    return [(c, l, f, cv, b) for (c, l) in codecs for f in filters for cv in cvs for b in blks]


def cfg_name(t):
    codec, clevel, filt, cv, bspec = t
    return f"{codec}{clevel}/{filt}/chunk{cv}v/blk-{bspec}"


# ----------------------------------------------------------------------------- measurements
def decode_reps(C, path, nthreads, repeats, expect=None):
    """open + full read, as the loader would do per asset. First pass is an untimed warm-up (and the exactness check)."""
    walls, cpus, ok = [], [], None
    for r in range(repeats + 1):
        out, w, c = timed(lambda: C.open_array(path, nthreads)[:])
        if r == 0:
            if expect is not None:
                ok = bool(np.array_equal(out, expect))
            continue
        walls.append(w)
        cpus.append(c)
        del out
    return med(walls), med(cpus), ok


def write_trial(C, block, path, t, comp_threads):
    codec, clevel, filt, cv, bspec = t
    n, ch, H, W = block.shape
    if Path(path).exists():
        Path(path).unlink()
    cp = C.make_cparams(codec, clevel, filt, comp_threads)

    def go():
        arr = C.write_array(path, block, (min(cv, n), ch, H, W), C.blocks_for(bspec, ch, H, W), cp)
        del arr
    _, w, c = timed(go)
    gc.collect()
    return Path(path).stat().st_size, w, c


def gil_ratio(C, path, seconds=1.5):
    """Python-thread progress while another thread decompresses, relative to idle. ~1.0 = GIL released, << 1 = held."""
    def rate(busy):
        stop, box = threading.Event(), {}

        def spin():
            n, t0 = 0, time.perf_counter()
            while not stop.is_set():
                n += 1
            box["r"] = n / (time.perf_counter() - t0)
        th = threading.Thread(target=spin)
        th.start()
        busy()
        stop.set()
        th.join()
        return box["r"]

    def loop():
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            _ = C.open_array(path, 1)[:]
    idle = rate(lambda: time.sleep(seconds))
    return rate(loop) / idle


def gpu_check(C, block, recs):
    import torch
    if not torch.cuda.is_available():
        return {"skipped": "no CUDA device"}
    dev = torch.device("cuda")
    t = torch.from_numpy(block)
    _ = C.unpack_torch(t.to(dev))                       # warm-up (CUDA init, allocator)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    u = C.unpack_torch(t.to(dev))
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000
    ref = {k: torch.from_numpy(np.stack([r[k] for r in recs])).to(dev) for k in ("rgb", "pad", "nrm", "depth", "mask")}
    res = {k: bool(torch.equal(u[k], ref[k])) for k in ("rgb", "pad", "nrm", "mask")}
    res["depth_bits"] = bool(torch.equal(u["depth"].view(torch.int16), ref["depth"].view(torch.int16)))
    res["upload_plus_unpack_ms_per_asset"] = round(ms, 1)
    res["all_exact"] = all(v for k, v in res.items() if k != "upload_plus_unpack_ms_per_asset")
    return res


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    sys.path.insert(0, str(HERE))
    if a.train_script_dir:
        sys.path.insert(0, a.train_script_dir)
    try:
        import blosc2
    except ImportError:
        sys.exit("blosc2 is missing: pip install blosc2==4.14.1  (needs Python >= 3.11)")
    import impostor_cache as C
    import train_neural_impostor as T

    work = Path(os.path.expanduser(a.work_dir))
    work.mkdir(parents=True, exist_ok=True)
    if str(work).startswith("/mnt/"):
        P("[warn] work_dir is on a Windows drive (/mnt/*): timings will include the 9p bridge. Use a WSL path (e.g. ~/data/...).")
    asset_dir = T.norm_path(a.asset_dir)
    thread_list = [int(x) for x in a.threads.split(",") if x.strip()]
    results = {"env": {"python": platform.python_version(), "numpy": np.__version__, "blosc2": blosc2.__version__,
                       "cpu_count": os.cpu_count(), "asset_dir": asset_dir, "resolution": a.resolution}}
    P(f"[env] python {platform.python_version()}  numpy {np.__version__}  blosc2 {blosc2.__version__}  cpus {os.cpu_count()}")

    # ---- asset + PNG baseline -----------------------------------------------------------------
    cfg = SimpleNamespace(resolution=a.resolution, fov_deg=None, recalibrate=False, min_views=20,
                          pose_resid_max=0.05, reproj_err_max=0.05)
    calib = Path(os.path.expanduser(a.calib_cache)) if a.calib_cache else work / "calib_cache"
    t0 = time.time()
    asset = T.Asset(asset_dir, cfg, calib)
    P(f"[asset] {asset.name}: {len(asset.ids)} views, R={asset.R:.4f}, ok={asset.ok}  (calibration/cache {time.time() - t0:.1f}s)")
    kept = np.flatnonzero(asset.keep)
    if a.max_views and a.max_views < len(kept):
        kept = kept[np.linspace(0, len(kept) - 1, a.max_views).astype(int)]
    vids = [int(asset.ids[i]) for i in kept]
    n, res = len(vids), a.resolution
    scale = a.assets_target * a.views_per_asset / n          # views at target scale / views measured here

    T.decode_view(asset.dir, vids[0], res, asset.R)           # untimed warm-up (imports, page cache)
    recs, w_tot, c_tot = [], 0.0, 0.0
    for v in vids:
        r, w, c = timed(lambda: T.decode_view(asset.dir, v, res, asset.R))
        recs.append(r)
        w_tot += w
        c_tot += c
    png = {"views": n, "wall_ms_per_view": 1000 * w_tot / n, "cpu_ms_per_view": 1000 * c_tot / n,
           "cpu_s_per_pass_at_target": c_tot * scale}
    results["png_baseline"] = png
    where = " (path is under /mnt: includes 9p overhead)" if asset_dir.startswith("/mnt/") else ""
    P(f"\n[1] PNG baseline (decode_view, single process){where}")
    P(f"    {png['wall_ms_per_view']:.1f} ms wall, {png['cpu_ms_per_view']:.1f} ms CPU per view  ->  "
      f"{png['cpu_s_per_pass_at_target']:.0f} CPU-s per full pass at {a.assets_target} assets x {a.views_per_asset} views")

    # ---- pack + raw npy baseline ----------------------------------------------------------------
    block = C.pack_views(recs)
    raw_mb = block.nbytes / 2 ** 20
    results["block"] = {"shape": list(block.shape), "raw_mb": raw_mb}
    npy = work / "baseline.npy"
    np.save(npy, block)
    ws, cs = [], []
    for r in range(a.repeats + 1):
        _, w, c = timed(lambda: np.array(np.load(npy, mmap_mode="r")))
        if r:
            ws.append(w)
            cs.append(c)
    results["npy_baseline"] = {"size_mb": npy.stat().st_size / 2 ** 20, "wall_ms": 1000 * med(ws), "cpu_ms": 1000 * med(cs)}
    P(f"\n[2] Raw packed block {tuple(block.shape)} = {raw_mb:.1f} MiB. Uncompressed .npy read (warm): "
      f"{1000 * med(ws):.0f} ms wall, {1000 * med(cs):.0f} ms CPU per asset")
    if not a.keep:
        npy.unlink()

    # ---- trial matrix ---------------------------------------------------------------------------
    matrix = build_matrix(a.quick)
    P(f"\n[3] Trial matrix: {len(matrix)} configs, 1 decode thread, {a.repeats} timed repeats (median), exact round-trip check")
    P(f"    {'config':36s} {'size MiB':>9s} {'ratio':>6s} {'comp s':>7s} {'dec ms':>7s} {'cpu ms':>7s}  exact")
    trial_path = work / "trial.b2nd"
    rows = []
    for t in matrix:
        try:
            size, cw, _ = write_trial(C, block, trial_path, t, a.compress_threads)
            dw, dc, ok = decode_reps(C, trial_path, 1, a.repeats, expect=block)
            row = dict(cfg=cfg_name(t), t=list(t), size_mb=size / 2 ** 20, ratio=block.nbytes / size, comp_s=cw,
                       dec_ms=1000 * dw, dec_cpu_ms=1000 * dc, exact=ok)
            rows.append(row)
            P(f"    {row['cfg']:36s} {row['size_mb']:9.1f} {row['ratio']:6.2f} {cw:7.2f} {row['dec_ms']:7.0f} {row['dec_cpu_ms']:7.0f}  {ok}")
        except Exception as e:                                   # one unsupported combination must not stop the run
            P(f"    {cfg_name(t):36s} FAILED: {type(e).__name__}: {str(e)[:80]}")
        finally:
            if trial_path.exists() and not a.keep:
                trial_path.unlink()
    results["trials"] = rows
    good = [r for r in rows if r["exact"]]
    if not good:
        sys.exit("[error] no configuration round-tripped exactly; nothing to recommend")
    P(f"    mmap_mode='r' worked: {C.LAST_OPEN['mmap']}")

    by_size = sorted(good, key=lambda r: r["size_mb"])
    by_cpu = sorted(good, key=lambda r: r["dec_cpu_ms"])
    rank = {r["cfg"]: by_size.index(r) + by_cpu.index(r) for r in good}
    best = sorted(good, key=lambda r: (rank[r["cfg"]], r["size_mb"]))
    P(f"    smallest: {by_size[0]['cfg']}  ({by_size[0]['size_mb']:.1f} MiB)")
    P(f"    cheapest decode: {by_cpu[0]['cfg']}  ({by_cpu[0]['dec_cpu_ms']:.0f} ms CPU)")
    P(f"    best balance (rank sum): {best[0]['cfg']}")

    # ---- thread scaling for the top configs ------------------------------------------------------
    P(f"\n[4] Thread scaling (top {a.topk} balanced configs). CPU-s per pass is extrapolated to "
      f"{a.assets_target} assets x {a.views_per_asset} views; compare with the PNG baseline above.")
    P(f"    {'config':36s} {'thr':>3s} {'wall ms':>8s} {'cpu ms':>7s} {'speedup':>8s} {'CPU-s/pass':>11s} {'cache GiB':>10s}")
    scaling = []
    for r in best[:a.topk]:
        t = tuple(r["t"])
        size, _, _ = write_trial(C, block, trial_path, t, a.compress_threads)
        base_w = None
        for th in thread_list:
            dw, dc, _ = decode_reps(C, trial_path, th, a.repeats)
            base_w = base_w or dw
            cpu_pass = dc * scale
            scaling.append(dict(cfg=r["cfg"], threads=th, wall_ms=1000 * dw, cpu_ms=1000 * dc, cpu_s_per_pass=cpu_pass))
            P(f"    {r['cfg']:36s} {th:3d} {1000 * dw:8.0f} {1000 * dc:7.0f} {base_w / dw:8.2f} {cpu_pass:11.1f} "
              f"{size * a.assets_target / 2 ** 30 / (n / a.views_per_asset):10.1f}")
        if not a.keep:
            trial_path.unlink()
    results["scaling"] = scaling

    # ---- GIL check --------------------------------------------------------------------------------
    top = tuple(best[0]["t"])
    write_trial(C, block, trial_path, top, a.compress_threads)
    ratio = gil_ratio(C, trial_path)
    verdict = "GIL released (decode can run in a Python thread)" if ratio > 0.8 else \
              "GIL appears to be held (use a separate worker process)" if ratio < 0.5 else "unclear, rerun"
    results["gil_ratio"] = ratio
    P(f"\n[5] GIL check on {best[0]['cfg']}: other-thread progress during decode = {ratio:.2f} of idle -> {verdict}")

    # ---- vlmeta round trip --------------------------------------------------------------------------
    try:
        arr = C.write_array(trial_path, block, (min(top[3], n), block.shape[1], res, res),
                            C.blocks_for(top[4], block.shape[1], res, res), C.make_cparams(top[0], top[1], top[2], 1))
        C.write_meta(arr, {"version": C.CACHE_VERSION, "R": asset.R, "resolution": res, "view_ids": vids, "channels": C.N_CH})
        del arr
        gc.collect()
        m = C.read_meta(C.open_array(trial_path, 1))
        meta_ok = m["R"] == asset.R and m["view_ids"] == vids
    except Exception as e:
        meta_ok = f"FAILED: {type(e).__name__}: {e}"
    results["vlmeta_ok"] = meta_ok
    P(f"[8] vlmeta round trip: {meta_ok}")
    if trial_path.exists() and not a.keep:
        trial_path.unlink()

    # ---- per-group sizes -----------------------------------------------------------------------------
    P(f"\n[6] Compressed size per channel group with {best[0]['cfg']} (each group stored as its own array)")
    codec, clevel, filt, cv, bspec = top
    groups, total = {}, 0
    for name, chs in C.GROUPS.items():
        sub = np.ascontiguousarray(block[:, chs])
        cnum = len(chs)
        gp = work / f"group_{name}.b2nd"
        arr = C.write_array(gp, sub, (min(cv, n), cnum, res, res), C.blocks_for(bspec, cnum, res, res),
                            C.make_cparams(codec, clevel, filt, a.compress_threads))
        del arr
        gc.collect()
        sz = gp.stat().st_size
        total += sz
        groups[name] = dict(raw_mb=sub.nbytes / 2 ** 20, comp_mb=sz / 2 ** 20)
        gp.unlink()
    for name, g in groups.items():
        P(f"    {name:9s} raw {g['raw_mb']:6.1f} MiB -> {g['comp_mb']:6.1f} MiB  ({g['raw_mb'] / g['comp_mb']:5.1f}x, "
          f"{100 * g['comp_mb'] * 2 ** 20 / total:4.1f}% of total)")
    results["groups"] = groups

    # ---- GPU unpack check ----------------------------------------------------------------------------
    if not a.no_gpu_check:
        try:
            g = gpu_check(C, block, recs)
        except Exception as e:
            g = {"error": f"{type(e).__name__}: {e}"}
        results["gpu_check"] = g
        P(f"\n[7] GPU unpack check: {g}")

    # ---- summary ---------------------------------------------------------------------------------------
    b = best[0]
    per_asset_mib = b["size_mb"] * a.views_per_asset / n
    summary = {
        "best_config": b["cfg"], "size_mib_per_asset": per_asset_mib,
        "cache_gib_at_target": per_asset_mib * a.assets_target / 1024,
        "raw_gib_at_target": raw_mb * a.views_per_asset / n * a.assets_target / 1024,
        "decode_cpu_ms_per_asset_1thread": b["dec_cpu_ms"] * a.views_per_asset / n,
        "decode_cpu_s_per_pass_1thread": b["dec_cpu_ms"] / 1000 * scale,
        "png_cpu_s_per_pass": png["cpu_s_per_pass_at_target"],
        "gil_ratio": ratio, "mmap_ok": C.LAST_OPEN["mmap"],
    }
    results["summary"] = summary
    P("\n[summary] paste this block back:")
    P(json.dumps(summary, indent=1))
    out = work / "bench_cache_results.json"
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    P(f"[summary] full results -> {out}")
    if trial_path.exists() and not a.keep:
        trial_path.unlink()


if __name__ == "__main__":
    main()
