"""
bench_gpu_decode.py
===================
Feasibility test for "option B": keep the whole compressed dataset on the GPU (or in pinned RAM) and let the GPU
decode only the views each training step needs, with nvCOMP.

It answers four questions on ONE real asset:
  1. Does nvCOMP's Python API work here (WSL2 + your RTX GPU), and which API variant (lists vs BatchArray)?
  2. Is the GPU output bit-exact against the original packed block?
  3. How long does it take to decode a training batch (default 32 views = 8 targets x (3 sources + 1 target)) and a
     whole asset, in wall time and in CPU time (the thing we are trying to remove)?
  4. How big is the compressed data for 500 assets with independent per-plane / per-view frames?

Setup (WSL2, in the training environment). Do NOT add these to requirements.txt until this test passes:
    pip install zstandard nvidia-nvcomp-cu12

Run:
    python bench_gpu_decode.py --asset_dir /mnt/d/project/assets2/asset1 --work_dir ~/data/impostor_cache_bench

Options worth knowing:
    --units plane,view      independent frames per channel plane (64 KiB) and/or per view (704 KiB)
    --levels 1,3,5          zstd levels (frames are compressed on the CPU once, decoded on the GPU)
    --algos zstd,lz4,ans    nvCOMP-native codecs (compressed by nvCOMP on the GPU) are best-effort and whole-asset only
    --align 64              byte alignment of every frame inside the device buffer (try 256 if nvCOMP complains)
    --rebuild               rebuild the packed block from the PNGs instead of reusing <work_dir>/asset_block.npy

Everything is written to <work_dir>/bench_gpu_decode_results.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
NV_INFO = {}
_STRAT = {"i": None}


def P(*a):
    print(*a, flush=True)


def med(x):
    return statistics.median(x) if x else float("nan")


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--asset_dir", required=True)
    p.add_argument("--work_dir", default="~/data/impostor_cache_bench")
    p.add_argument("--calib_cache", default=None)
    p.add_argument("--train_script_dir", default=None)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--max_views", type=int, default=0)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--units", default="plane,view")
    p.add_argument("--levels", default="3")
    p.add_argument("--algos", default="zstd")
    p.add_argument("--batch_views", type=int, default=32)
    p.add_argument("--iters", type=int, default=30)
    p.add_argument("--align", type=int, default=64)
    p.add_argument("--assets_target", type=int, default=500)
    p.add_argument("--views_per_asset", type=int, default=120)
    return p.parse_args()


# ----------------------------------------------------------------------------- data
def load_block(a, work, T, C):
    path = work / "asset_block.npy"
    if path.exists() and not a.rebuild:
        block = np.load(path)
        P(f"[block] loaded {path} shape={tuple(block.shape)}")
        return block
    cfg = SimpleNamespace(resolution=a.resolution, fov_deg=None, recalibrate=False, min_views=20,
                          pose_resid_max=0.05, reproj_err_max=0.05)
    calib = Path(os.path.expanduser(a.calib_cache)) if a.calib_cache else work / "calib_cache"
    asset = T.Asset(T.norm_path(a.asset_dir), cfg, calib)
    kept = np.flatnonzero(asset.keep)
    if a.max_views and a.max_views < len(kept):
        kept = kept[np.linspace(0, len(kept) - 1, a.max_views).astype(int)]
    recs = [T.decode_view(asset.dir, int(asset.ids[i]), a.resolution, asset.R) for i in kept]
    block = C.pack_views(recs)
    np.save(path, block)
    P(f"[block] built from PNGs and saved to {path} shape={tuple(block.shape)} (R={asset.R:.4f})")
    return block


def units_of(block, unit):
    n, ch, H, W = block.shape
    if unit == "plane":
        return block.reshape(n * ch, H * W), ch          # unit index = view * ch + channel
    if unit == "view":
        return block.reshape(n, ch * H * W), 1
    raise ValueError(unit)


def unit_ids(views, per_view):
    return [int(v) * per_view + k for v in views for k in range(per_view)]


def pack_frames(frames, align):
    offs, pos = [], 0
    for f in frames:
        offs.append(pos)
        pos += (len(f) + align - 1) // align * align
    buf = np.zeros(pos, np.uint8)
    for o, f in zip(offs, frames):
        buf[o:o + len(f)] = np.frombuffer(f, np.uint8)
    return buf, offs, [len(f) for f in frames]


# ----------------------------------------------------------------------------- nvCOMP glue (API differs between 5.x and 6.x)
def make_codec(nvcomp, algo, raw, stream):
    last = None
    base = {"algorithm": algo}
    if raw and hasattr(nvcomp, "BitstreamKind"):
        base["bitstream_kind"] = nvcomp.BitstreamKind.RAW
    for extra in ({"cuda_stream": stream}, {}):
        try:
            return nvcomp.Codec(**base, **extra)
        except Exception as e:
            last = e
    try:
        return nvcomp.Codec(algorithm=algo)
    except Exception as e:
        raise RuntimeError(f"cannot create nvcomp.Codec({algo}): {type(e).__name__}: {e} / {last}") from e


def make_batch(nvcomp, buf_t, offs, sizes):
    """Batch of device arrays that point into one contiguous device buffer."""
    offs, sizes = [int(o) for o in offs], [int(s) for s in sizes]

    def s_contig_lists():
        return nvcomp.as_arrays(buf_t, offs, sizes)

    def s_contig_np():
        return nvcomp.as_arrays(buf_t, np.asarray(offs, np.uint64), np.asarray(sizes, np.uint64))

    def s_list_as_arrays():
        return nvcomp.as_arrays([nvcomp.as_array(buf_t[o:o + s]) for o, s in zip(offs, sizes)])

    def s_plain_list():
        return [nvcomp.as_array(buf_t[o:o + s]) for o, s in zip(offs, sizes)]

    strategies = [s_contig_lists, s_contig_np, s_list_as_arrays, s_plain_list]
    if _STRAT["i"] is not None:
        return strategies[_STRAT["i"]]()
    errs = []
    for i, s in enumerate(strategies):
        try:
            b = s()
            _STRAT["i"] = i
            NV_INFO["batch_api"] = s.__name__
            return b
        except Exception as e:
            errs.append(f"{s.__name__}: {type(e).__name__}: {str(e)[:90]}")
    raise RuntimeError("no working batch construction: " + " | ".join(errs))


def elems(out):
    try:
        return [out[i] for i in range(len(out))]
    except Exception:
        return list(out)


def to_torch(x, torch):
    try:
        return torch.as_tensor(x, device="cuda")                 # zero-copy through __cuda_array_interface__
    except Exception:
        return torch.from_numpy(np.asarray(x.cpu())).to("cuda")


def run_batch(nvcomp, codec, buf_t, offs, sizes, ids, shape, torch, C, unpack=True):
    c0, t0 = time.process_time(), time.perf_counter()
    batch = make_batch(nvcomp, buf_t, [offs[i] for i in ids], [sizes[i] for i in ids])
    t1 = time.perf_counter()
    out = codec.decode(batch)
    torch.cuda.synchronize()
    t2 = time.perf_counter()
    rows = [to_torch(e, torch) for e in elems(out)]
    dec = torch.stack([r.reshape(-1) for r in rows]).reshape(shape)
    if unpack:
        _ = C.unpack_torch(dec)
    torch.cuda.synchronize()
    t3, c1 = time.perf_counter(), time.process_time()
    return dict(build=t1 - t0, decode=t2 - t1, assemble=t3 - t2, wall=t3 - t0, cpu=c1 - c0), dec


# ----------------------------------------------------------------------------- main
def main():
    a = parse_args()
    sys.path.insert(0, str(HERE))
    if a.train_script_dir:
        sys.path.insert(0, a.train_script_dir)
    import torch
    import impostor_cache as C
    try:
        import zstandard
    except ImportError:
        sys.exit("zstandard is missing: pip install zstandard")
    try:
        from nvidia import nvcomp
    except Exception as e:
        sys.exit(f"nvCOMP Python module is not importable ({type(e).__name__}: {e}).\n"
                 f"Try: pip install nvidia-nvcomp-cu12   (CUDA 12 build)")
    if not torch.cuda.is_available():
        sys.exit("CUDA is not available to torch")
    dev_name = torch.cuda.get_device_name(0)
    work = Path(os.path.expanduser(a.work_dir))
    work.mkdir(parents=True, exist_ok=True)
    env = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": dev_name,
           "nvcomp": getattr(nvcomp, "__version__", "?"), "zstandard": zstandard.__version__,
           "nvcomp_has": [n for n in ("Codec", "as_array", "as_arrays", "BatchArray", "BitstreamKind") if hasattr(nvcomp, n)]}
    P(f"[env] {env}")

    import train_neural_impostor as T
    block = load_block(a, work, T, C)
    n, ch, H, W = block.shape
    scale = a.assets_target * a.views_per_asset / n
    ref_t = torch.from_numpy(block).to("cuda")
    stream = torch.cuda.current_stream().cuda_stream
    rng = np.random.default_rng(0)
    rows_out = []
    results = {"env": env, "rows": rows_out}

    P(f"\n    raw block {tuple(block.shape)} = {block.nbytes / 2 ** 20:.1f} MiB; batch = {a.batch_views} random views; "
      f"cache GiB and ms are for {a.assets_target} assets x {a.views_per_asset} views")
    P(f"    {'algo':8s} {'unit':5s} {'lvl':>3s} {'size MiB':>9s} {'ratio':>6s} {'cache GiB':>9s} | {'batch ms':>8s} "
      f"{'build':>6s} {'decode':>7s} {'assem':>6s} {'cpu ms':>7s} | {'asset ms':>8s} {'cpu ms':>7s} | {'cpu zstd':>8s} exact")

    # ---- zstd frames compressed on the CPU, decoded by nvCOMP -------------------------------------------
    algos = [x.strip().lower() for x in a.algos.split(",") if x.strip()]
    for unit in [u.strip() for u in a.units.split(",") if u.strip()]:
        units, per_view = units_of(block, unit)
        units_t = torch.from_numpy(np.ascontiguousarray(units)).to("cuda")
        U, L = units.shape
        if "zstd" in algos:
            for level in [int(x) for x in a.levels.split(",")]:
                row = dict(algo="zstd", unit=unit, level=level)
                try:
                    cctx = zstandard.ZstdCompressor(level=level, write_content_size=True, write_checksum=False)
                    frames = [cctx.compress(units[i].tobytes()) for i in range(U)]
                    total = sum(len(f) for f in frames)
                    buf, offs, sizes = pack_frames(frames, a.align)
                    buf_t = torch.from_numpy(buf).to("cuda")
                    codec = make_codec(nvcomp, "Zstd", True, stream)

                    # CPU reference: how much would decoding these frames on one CPU core cost?
                    dctx = zstandard.ZstdDecompressor()
                    c0, t0 = time.process_time(), time.perf_counter()
                    _ = [dctx.decompress(f) for f in frames]
                    cpu_ref_ms = 1000 * (time.process_time() - c0)

                    # whole asset
                    all_ids = list(range(U))
                    shape_all = (n, ch, H, W)
                    for _ in range(3):
                        run_batch(nvcomp, codec, buf_t, offs, sizes, all_ids, shape_all, torch, C)
                    ar = [run_batch(nvcomp, codec, buf_t, offs, sizes, all_ids, shape_all, torch, C)[0] for _ in range(max(5, a.iters // 5))]
                    _, dec_all = run_batch(nvcomp, codec, buf_t, offs, sizes, all_ids, shape_all, torch, C, unpack=False)
                    exact_all = bool(torch.equal(dec_all, ref_t))

                    # random training-batch-sized subsets
                    bv = min(a.batch_views, n)
                    br, exact_sub = [], True
                    for it in range(a.iters + 3):
                        views = rng.choice(n, size=bv, replace=False)
                        t, dec = run_batch(nvcomp, codec, buf_t, offs, sizes, unit_ids(views, per_view), (bv, ch, H, W), torch, C)
                        if it == 0:
                            exact_sub = bool(torch.equal(dec, ref_t[torch.as_tensor(views, device="cuda")]))
                        if it >= 3:
                            br.append(t)
                    row.update(
                        size_mib=total / 2 ** 20, ratio=block.nbytes / total,
                        cache_gib_target=total / n * a.views_per_asset * a.assets_target / 2 ** 30,
                        batch_ms=1000 * med([t["wall"] for t in br]), batch_build_ms=1000 * med([t["build"] for t in br]),
                        batch_decode_ms=1000 * med([t["decode"] for t in br]), batch_assemble_ms=1000 * med([t["assemble"] for t in br]),
                        batch_cpu_ms=1000 * med([t["cpu"] for t in br]),
                        asset_ms=1000 * med([t["wall"] for t in ar]), asset_cpu_ms=1000 * med([t["cpu"] for t in ar]),
                        cpu_zstd_asset_ms=cpu_ref_ms, exact=exact_all and exact_sub,
                        device_buffer_mib=buf.nbytes / 2 ** 20)
                    P(f"    {'zstd':8s} {unit:5s} {level:3d} {row['size_mib']:9.1f} {row['ratio']:6.1f} {row['cache_gib_target']:9.2f} | "
                      f"{row['batch_ms']:8.1f} {row['batch_build_ms']:6.1f} {row['batch_decode_ms']:7.1f} {row['batch_assemble_ms']:6.1f} "
                      f"{row['batch_cpu_ms']:7.1f} | {row['asset_ms']:8.0f} {row['asset_cpu_ms']:7.0f} | {cpu_ref_ms:8.0f} {row['exact']}")
                except Exception as e:
                    row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                    P(f"    {'zstd':8s} {unit:5s} {level:3d} FAILED: {row['error']}")
                rows_out.append(row)

        # ---- nvCOMP-native codecs (compressed on the GPU), whole-asset decode only -----------------------
        for algo in [x for x in algos if x != "zstd"]:
            row = dict(algo=algo, unit=unit, level=None)
            try:
                codec = make_codec(nvcomp, {"lz4": "LZ4", "ans": "ANS", "gdeflate": "GDeflate", "bitcomp": "Bitcomp",
                                            "snappy": "Snappy", "cascaded": "Cascaded"}.get(algo, algo), False, stream)
                flat = units_t.reshape(-1)
                src = make_batch(nvcomp, flat, [i * L for i in range(U)], [L] * U)
                enc = codec.encode(src)
                total = sum(int(e.buffer_size) for e in elems(enc))
                for _ in range(3):
                    codec.decode(enc)
                torch.cuda.synchronize()
                walls, cpus = [], []
                for _ in range(max(5, a.iters // 5)):
                    c0, t0 = time.process_time(), time.perf_counter()
                    out = codec.decode(enc)
                    torch.cuda.synchronize()
                    walls.append(time.perf_counter() - t0)
                    cpus.append(time.process_time() - c0)
                rows = [to_torch(e, torch).reshape(-1) for e in elems(out)]
                exact = bool(torch.equal(torch.stack(rows).reshape(n, ch, H, W), ref_t))
                row.update(size_mib=total / 2 ** 20, ratio=block.nbytes / total,
                           cache_gib_target=total / n * a.views_per_asset * a.assets_target / 2 ** 30,
                           asset_ms=1000 * med(walls), asset_cpu_ms=1000 * med(cpus), exact=exact)
                P(f"    {algo:8s} {unit:5s} {'-':>3s} {row['size_mib']:9.1f} {row['ratio']:6.1f} {row['cache_gib_target']:9.2f} | "
                  f"{'n/a':>8s} {'':>6s} {'':>7s} {'':>6s} {'':>7s} | {row['asset_ms']:8.0f} {row['asset_cpu_ms']:7.0f} | {'':>8s} {exact}")
            except Exception as e:
                row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
                P(f"    {algo:8s} {unit:5s} FAILED: {row['error']}")
            rows_out.append(row)
        del units_t

    results["nv_info"] = dict(NV_INFO)
    results["gpu_peak_mib"] = torch.cuda.max_memory_allocated() / 2 ** 20
    P(f"\n[nvcomp] batch API that worked: {NV_INFO.get('batch_api')}  |  torch peak GPU memory in this test: "
      f"{results['gpu_peak_mib']:.0f} MiB")
    good = [r for r in rows_out if r.get("exact") and "batch_ms" in r]
    if good:
        b = min(good, key=lambda r: r["batch_ms"])
        P(f"[summary] fastest exact batch decode: zstd/{b['unit']}/lvl{b['level']}: {b['batch_ms']:.1f} ms wall, "
          f"{b['batch_cpu_ms']:.1f} ms CPU per {a.batch_views}-view batch; cache {b['cache_gib_target']:.2f} GiB at {a.assets_target} assets")
    else:
        P("[summary] no exact zstd result: see the FAILED lines above (and nv_info) and send them back")
    out = work / "bench_gpu_decode_results.json"
    out.write_text(json.dumps(results, indent=1, default=str), encoding="utf-8")
    P(f"[summary] full results -> {out}")


if __name__ == "__main__":
    main()
