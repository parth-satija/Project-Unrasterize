"""
gpu_zstd_data.py
================
GPU-decoded training data ("option B" in the design discussion).

The whole training set sits in VRAM as independent zstd frames (see gzc_format.py). Every training step samples
targets on the CPU (numpy), looks up the frames it needs, decodes them with nvCOMP in one batch, and rebuilds the same
batch dict that Chunk.batch() returns. The training loop therefore does not change, and batches are drawn uniformly
from ALL assets instead of from the ~16 assets of the active chunk.

Per step only the planes that are used are decoded:
    sources: pad rgb (3) + normals (3) + depth low/high bytes (2)      -> pad, nrm, depth, mask
    targets: rgb (3) + normals (3) + depth low/high bytes (2)          -> rgb, nrm, depth, mask
The mask is derived as depth > 0, exactly like decode_view().

Needs:  pip install zstandard nvidia-nvcomp-cu12   (zstandard is only used for the start-up self-test)
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

import gzc_format as GF

N_CH = GF.N_CH
SRC_PLANES = [6, 7, 8, 3, 4, 5, 9, 10]
TGT_PLANES = [0, 1, 2, 3, 4, 5, 9, 10]
_STRAT = {"i": None}


# ----------------------------------------------------------------------------- nvCOMP glue (5.x lists / 6.x BatchArray)
def _import_nvcomp():
    errs = []
    for how in ("from nvidia import nvcomp", "import nvcomp"):
        try:
            if how.startswith("from"):
                from nvidia import nvcomp
            else:
                import nvcomp
        except Exception as e:
            errs.append(f"{how}: {type(e).__name__}: {e}")
            continue
        if hasattr(nvcomp, "Codec"):
            return nvcomp
        errs.append(f"{how}: found module file={getattr(nvcomp, '__file__', None)!r} "
                    f"path={list(getattr(nvcomp, '__path__', []))} but it has no 'Codec'; "
                    f"its names: {[n for n in dir(nvcomp) if not n.startswith('_')][:12]}")
    import sys
    raise RuntimeError(
        "the nvCOMP Python bindings are not usable (interpreter: %s):\n  " % sys.executable + "\n  ".join(errs) +
        "\n  'cannot import name nvcomp from nvidia' means the package is not installed for THIS interpreter; a module with "
        "file=None is an empty leftover folder from a broken install. Fix: `python -m pip uninstall -y nvidia-nvcomp-cu12 "
        "nvidia-libnvcomp-cu12`, delete site-packages/nvidia/nvcomp if it remains, then "
        "`python -m pip install --no-cache-dir nvidia-nvcomp-cu12==6.0.0.12` (the version has 4 numbers). "
        "Or train with --data_mode gpu.")


def _make_codec(nvcomp, stream):
    """Zstd codec for standard (RAW) zstd frames. Returns (codec, bound_to_torch_stream)."""
    base = {"algorithm": "Zstd"}
    if hasattr(nvcomp, "BitstreamKind"):
        base["bitstream_kind"] = nvcomp.BitstreamKind.RAW
    try:
        return nvcomp.Codec(**base, cuda_stream=stream), True
    except Exception:
        return nvcomp.Codec(**base), False


def _make_batch(nvcomp, buf_t, offs, sizes):
    """Device arrays that point into the one big compressed device buffer."""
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
            return b
        except Exception as e:
            errs.append(f"{s.__name__}: {type(e).__name__}: {str(e)[:90]}")
    raise RuntimeError("no working nvCOMP batch construction: " + " | ".join(errs))


def _elems(out):
    try:
        return [out[i] for i in range(len(out))]
    except Exception:
        return list(out)


def _to_torch(x, device):
    try:
        return torch.as_tensor(x, device=device)            # zero-copy through __cuda_array_interface__
    except Exception:
        return torch.from_numpy(np.asarray(x.cpu())).to(device)


def _split(x):
    """uint8 [n, 8, H, W] (3 image planes, 3 normal planes, depth lo/hi) -> image, normals, depth fp16, mask uint8."""
    depth = torch.stack([x[:, 6], x[:, 7]], -1).contiguous().view(torch.float16)[..., 0].contiguous()
    return x[:, 0:3].contiguous(), x[:, 3:6].contiguous(), depth, (depth > 0).to(torch.uint8)


# ----------------------------------------------------------------------------- the store
class GpuZstdStore:
    def __init__(self, plans, cfg, device, cache_dir):
        t0 = time.time()
        self.device, self.H, self.cfg = device, int(cfg.resolution), cfg
        cache = Path(cache_dir)

        # 1. headers + consistency with the current calibration -------------------------------------------------
        heads, problems = [], []
        for p in plans:
            path = cache / f"{p.asset.name}.gzc"
            try:
                h, ds = GF.read_header(path)
            except Exception as e:
                problems.append(f"{p.asset.name}: cannot read {path} ({type(e).__name__}: {e})")
                continue
            bad = GF.header_problem(h, self.H, p.asset.R, p.asset.ids[p.kept])
            if bad:
                problems.append(f"{p.asset.name}: {bad}")
            elif h["n"] != p.n:
                problems.append(f"{p.asset.name}: {h['n']} cached views but {p.n} kept")
            heads.append((path, h, ds))
        if problems:
            more = f"\n  ... and {len(problems) - 12} more" if len(problems) > 12 else ""
            raise RuntimeError("GPU cache is missing or stale, run convert_gpu_cache.py (it only redoes what changed):\n  "
                               + "\n  ".join(problems[:12]) + more)
        total = sum(h["data_len"] for _, h, _ in heads)
        budget = int(cfg.gpu_budget_gb * 2 ** 30)
        if total > budget:
            raise RuntimeError(f"the compressed training set is {total / 2 ** 30:.2f} GiB, above --gpu_budget_gb "
                               f"{cfg.gpu_budget_gb} (raise it, or use --data_mode gpu)")

        # 2. upload the compressed frames + build the lookup tables -----------------------------------------------
        nv = sum(p.n for p in plans)
        self.off_tab = np.zeros((nv, N_CH), np.int64)
        self.size_tab = np.zeros((nv, N_CH), np.int64)
        self.buf = torch.empty(total, dtype=torch.uint8, device=device)
        base = view0 = 0
        tgt, src, bary, valid, nc, hh = [], [], [], [], [], []
        for p, (path, h, ds) in zip(plans, heads):
            dl = h["data_len"]
            arr = np.fromfile(path, dtype=np.uint8, count=dl, offset=ds)
            if arr.size != dl:
                raise RuntimeError(f"{path}: file is truncated ({arr.size} of {dl} data bytes)")
            self.buf[base:base + dl].copy_(torch.from_numpy(arr))
            self.off_tab[view0:view0 + p.n] = base + np.asarray(h["offsets"], np.int64)
            self.size_tab[view0:view0 + p.n] = np.asarray(h["sizes"], np.int64)
            ts = np.arange(p.n)
            tgt.append(view0 + ts)
            src.append(view0 + p.src[ts])
            bary.append(p.bary[ts])
            valid.append(p.valid[ts])
            nc.append(np.full(len(ts), p.nrm_cam))
            hh.append(np.full(len(ts), p.half_ext))
            base += dl
            view0 += p.n
        cat = lambda xs, dt: torch.from_numpy(np.concatenate(xs)).to(device=device, dtype=dt)
        self.pos = cat([p.pos for p in plans], torch.float32)
        self.rot = cat([p.rot for p in plans], torch.float32)
        self.bary, self.valid, self.nrm_cam = cat(bary, torch.float32), cat(valid, torch.bool), cat(nc, torch.bool)
        self.h = cat(hh, torch.float32)                  # per-sample tight crop half-extent (tangent units)
        self.tgt_np, self.src_np = np.concatenate(tgt), np.concatenate(src)
        self.n_samples, self.nbytes = len(self.tgt_np), total
        self.rng = np.random.default_rng(int(cfg.seed))
        self._perm, self._ptr = self.rng.permutation(self.n_samples), 0

        # 3. nvCOMP + a bit-exactness self-test against the CPU zstd decoder -------------------------------------
        self.nv = _import_nvcomp()
        self.codec, self.bound = _make_codec(self.nv, torch.cuda.current_stream().cuda_stream)
        self._self_test()
        print(f"[data] gpuzstd: {len(plans)} assets, {nv} views, {total / 2 ** 30:.2f} GiB compressed resident in VRAM "
              f"(nvCOMP {getattr(self.nv, '__version__', '?')}, stream-bound={self.bound}), "
              f"{self.n_samples} samples sampled uniformly, ready in {time.time() - t0:.1f}s")

    # ------------------------------------------------------------------------- decoding
    def _decode_frames(self, offs, sizes):
        batch = _make_batch(self.nv, self.buf, offs, sizes)
        out = self.codec.decode(batch)
        if not self.bound:
            torch.cuda.synchronize()               # the codec ran on a stream torch does not know about
        rows = [_to_torch(e, self.device).reshape(-1) for e in _elems(out)]
        return torch.stack(rows)                   # [frames, H*W] (copy, so nvCOMP can free its own output)

    def _self_test(self):
        try:
            import zstandard
        except ImportError as e:
            raise RuntimeError("zstandard is missing: pip install zstandard") from e
        planes = list(range(N_CH))
        offs, sizes = self.off_tab[0, planes], self.size_tab[0, planes]
        x = self._decode_frames(offs, sizes).cpu().numpy()
        dctx = zstandard.ZstdDecompressor()
        for j in planes:
            raw = self.buf[int(offs[j]):int(offs[j]) + int(sizes[j])].cpu().numpy().tobytes()
            if not np.array_equal(np.frombuffer(dctx.decompress(raw), np.uint8), x[j]):
                raise RuntimeError(f"nvCOMP self-test failed: plane {j} of the first view differs from the CPU decode")

    # ------------------------------------------------------------------------- sampling
    def _sample_ids(self, B):
        if B > self.n_samples:
            return self.rng.integers(0, self.n_samples, B)
        if self._ptr + B > self.n_samples:
            self._perm, self._ptr = self.rng.permutation(self.n_samples), 0
        ids = self._perm[self._ptr:self._ptr + B]
        self._ptr += B
        return ids

    def batch(self, B, K):
        ids = self._sample_ids(B)
        t_np, s_np = self.tgt_np[ids], self.src_np[ids][:, :K]
        s_flat = s_np.reshape(-1)
        offs = np.concatenate([self.off_tab[s_flat][:, SRC_PLANES].reshape(-1), self.off_tab[t_np][:, TGT_PLANES].reshape(-1)])
        sizes = np.concatenate([self.size_tab[s_flat][:, SRC_PLANES].reshape(-1), self.size_tab[t_np][:, TGT_PLANES].reshape(-1)])
        H = self.H
        x = self._decode_frames(offs, sizes).reshape(-1, 8, H, H)
        xs, xt = x[:B * K], x[B * K:]
        s_img, s_nrm, s_dep, s_msk = _split(xs)
        t_img, t_nrm, t_dep, t_msk = _split(xt)
        # one small host-to-device copy for all the indices
        idx = torch.from_numpy(np.concatenate([ids, t_np, s_flat])).to(self.device)
        ids_g, t_g, s_g = idx[:B], idx[B:2 * B], idx[2 * B:].view(B, K)
        v5 = lambda t: t.view(B, K, *t.shape[1:])
        return dict(
            src_rgb=v5(s_img), src_nrm=v5(s_nrm), src_depth=v5(s_dep), src_mask=v5(s_msk),
            src_pos=self.pos[s_g], src_rot=self.rot[s_g], src_bary=self.bary[ids_g][:, :K], src_valid=self.valid[ids_g][:, :K],
            tgt_rgb=t_img, tgt_nrm=t_nrm, tgt_depth=t_dep, tgt_mask=t_msk, tgt_pos=self.pos[t_g], tgt_rot=self.rot[t_g],
            nrm_cam=self.nrm_cam[ids_g], tgt_h=self.h[ids_g])
