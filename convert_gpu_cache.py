#!/usr/bin/env python3
r"""
convert_gpu_cache.py
====================
Converts the PNG/npy renders into the GPU-decoded cache used by `--data_mode gpuzstd` (see gzc_format.py): one
<asset>.gzc file per asset, holding independent zstd frames for every channel plane of every kept view.

It reuses Asset (calibration, R, kept views) and decode_view from train_neural_impostor.py, so the cached data is exactly
what the trainer decodes from the PNGs today (rgb, normals, exact-EDT pad, fp16 depth/R). Every asset is self-checked:
  * pack -> unpack round trip of the byte planes is compared with decode_view (rgb, nrm, pad, depth bits, mask)
  * the written file is re-opened and two random views are decompressed from their file offsets and compared

Run it on Windows (no copying of the renders needed) or in WSL. It only needs numpy, scipy, pillow, torch (the same
environment as training on Windows) plus `pip install zstandard`; it does NOT need a GPU or nvCOMP.

  Windows (PowerShell, from D:\project, with the venv you trained with):
    python convert_gpu_cache.py --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache

  Then train in WSL, reading the cache straight from the Windows drive (one sequential read at start-up):
    --cache_dir /mnt/d/project/gpu_cache      (optionally cp -r it to ext4 first; a few GB at most)
  and copy the small calibration folder once so training uses the same R the cache was baked with:
    cp -r /mnt/d/project/runs/impostor/calib_cache <your WSL out_dir>/

Re-run it only for new or changed assets or a changed calibration (--only_missing skips the rest).
Use the same --data_root / --out_dir flavour as training: R comes from <out_dir>/calib_cache, so the baked depth/R matches.
Workers run at low priority (below-normal on Windows) and single-threaded; --workers 4 is a good default on a laptop.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", default=r"D:\project\renders")
    p.add_argument("--out_dir", default=r"D:\project\runs\impostor", help="holds calib_cache/ (same as training)")
    p.add_argument("--cache_dir", required=True, help="output folder for the .gzc files (use a WSL ext4 path)")
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--level", type=int, default=3, help="zstd level (compression only; decoding speed barely changes)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--nice", type=int, default=10)
    p.add_argument("--only_missing", action="store_true", help="skip assets whose .gzc is up to date")
    p.add_argument("--no_filter", action="store_true", help="also convert assets the validator flags")
    p.add_argument("--fov_deg", type=float, default=None)
    p.add_argument("--recalibrate", action="store_true")
    p.add_argument("--pose_resid_max", type=float, default=0.05)
    p.add_argument("--reproj_err_max", type=float, default=0.05)
    p.add_argument("--min_views", type=int, default=20)
    return p.parse_args()


def _init_worker(nice):
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass
    if nice and hasattr(os, "nice"):
        try:
            os.nice(nice)
        except Exception:
            pass
    elif nice and os.name == "nt":                  # BELOW_NORMAL_PRIORITY_CLASS: keep the laptop usable and cooler
        try:
            import ctypes
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
        except Exception:
            pass


def convert_one(job):
    """Top-level (picklable) worker: one asset -> one .gzc file, self-checked."""
    asset_dir, name, vids, res, R, out_path, level, fp = job
    sys.path.insert(0, str(HERE))
    sys.modules.setdefault("training_controller", None)      # never talk to the controller from a converter process
    import train_neural_impostor as T
    import impostor_cache as C
    import gzc_format as GF
    import zstandard

    t0 = time.time()
    recs = [T.decode_view(asset_dir, int(v), res, R) for v in vids]
    block = C.pack_views(recs)
    # 1. byte-plane packing must reproduce decode_view exactly
    U = C.unpack_numpy(block)
    for k in ("rgb", "pad", "nrm", "depth", "mask"):
        if not np.array_equal(U[k], np.stack([r[k] for r in recs])):
            raise RuntimeError(f"{name}: pack/unpack mismatch in '{k}'")
    # 2. compress + write
    frames = GF.compress_block(block, level)
    GF.write_asset_file(out_path, name, res, R, vids, frames, level, fp)
    # 3. re-open the written file and decompress two views from their offsets
    h, ds = GF.read_header(out_path)
    dctx = zstandard.ZstdDecompressor()
    rng = np.random.default_rng(0)
    for v in rng.choice(len(vids), size=min(2, len(vids)), replace=False):
        for c in range(GF.N_CH):
            raw = dctx.decompress(GF.read_frame(out_path, h, ds, int(v), c))
            if raw != np.ascontiguousarray(block[v, c]).tobytes():
                raise RuntimeError(f"{name}: file read-back mismatch at view {v}, plane {c}")
    return dict(name=name, views=len(vids), bytes=os.path.getsize(out_path), raw=block.nbytes, secs=time.time() - t0)


def main():
    a = parse_args()
    sys.path.insert(0, str(HERE))
    sys.modules.setdefault("training_controller", None)      # the converter must not touch the training controller
    import train_neural_impostor as T
    import gzc_format as GF

    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")                       # inherited by the spawned workers
    cfg = SimpleNamespace(data_root=T.norm_path(a.data_root), out_dir=T.norm_path(a.out_dir), resolution=a.resolution,
                          fov_deg=a.fov_deg, recalibrate=a.recalibrate, min_views=a.min_views,
                          pose_resid_max=a.pose_resid_max, reproj_err_max=a.reproj_err_max)
    cache = Path(T.norm_path(a.cache_dir))
    cache.mkdir(parents=True, exist_ok=True)
    assets = T.build_assets(cfg)
    usable = assets if a.no_filter else [x for x in assets if x.ok]
    if len(usable) < len(assets):
        print(f"[convert] skipping {len(assets) - len(usable)} flagged assets (--no_filter converts them anyway)")

    jobs, skipped = [], 0
    for asset in usable:
        kept = np.flatnonzero(asset.keep)
        vids = [int(v) for v in asset.ids[kept]]
        out_path = cache / f"{asset.name}.gzc"
        fp = GF.fingerprint(asset.dir)
        if a.only_missing and out_path.exists():
            try:
                h, _ = GF.read_header(out_path)
                if GF.header_problem(h, a.resolution, asset.R, vids) is None and h.get("fingerprint") == fp:
                    skipped += 1
                    continue
            except Exception:
                pass
        jobs.append((str(asset.dir), asset.name, vids, a.resolution, float(asset.R), str(out_path), a.level, fp))
    print(f"[convert] {len(jobs)} assets to convert ({skipped} up to date), {a.workers} workers at nice {a.nice} -> {cache}")

    t0, done, tot_bytes, tot_raw, failed = time.time(), 0, 0, 0, []
    if jobs:
        with ProcessPoolExecutor(max_workers=max(1, a.workers), mp_context=mp.get_context("spawn"),
                                 initializer=_init_worker, initargs=(a.nice,)) as pool:
            futs = {pool.submit(convert_one, j): j[1] for j in jobs}
            for f in as_completed(futs):
                name = futs[f]
                try:
                    r = f.result()
                except Exception as e:
                    failed.append(name)
                    print(f"[convert] FAILED {name}: {type(e).__name__}: {e}")
                    continue
                done += 1
                tot_bytes += r["bytes"]
                tot_raw += r["raw"]
                print(f"[convert] {done:3d}/{len(jobs)} {r['name']:10s} {r['views']:3d} views  "
                      f"{r['bytes'] / 2 ** 20:6.2f} MiB ({r['raw'] / r['bytes']:.1f}x)  {r['secs']:.1f}s")
    if done:
        per = tot_bytes / done / 2 ** 20
        print(f"[convert] done: {done} assets, {tot_bytes / 2 ** 20:.1f} MiB on disk, {per:.2f} MiB per asset on average, "
              f"{time.time() - t0:.0f}s. At 500 assets the cache would be about {per * 500 / 1024:.2f} GiB.")
    if failed:
        print(f"[convert] {len(failed)} assets failed: {failed}")
        sys.exit(1)
    print(f"[convert] next: train with --data_mode gpuzstd --cache_dir <this folder as seen from where you train>; "
          f"make sure the training out_dir has the same calib_cache as {Path(cfg.out_dir) / 'calib_cache'}")


if __name__ == "__main__":
    main()
