"""
impostor_cache.py
=================
Layout + helpers for the one-file-per-asset Blosc2 cache used by train_neural_impostor.py.

One asset = one uint8 .b2nd array of shape [views, 11, H, W]. Channel planes:

    0-2   rgb            (uint8, as decode_view["rgb"])
    3-5   normals        (uint8, (n+1)/2 * 255, as decode_view["nrm"])
    6-8   pad            (uint8, rgb with the background replaced by the nearest foreground colour, exact EDT)
    9     depth low byte   fp16 of (depth / R), little-endian, split into two byte planes
    10    depth high byte  (a manual byte-shuffle: the high plane is smooth and compresses well)

The mask is not stored: mask = (depth > 0), exactly what decode_view produces.

This module has no torch dependency except unpack_torch(), which imports torch lazily.
Only numpy and blosc2 (pip install blosc2==4.14.1, Python >= 3.11) are needed for the rest.
"""
from __future__ import annotations

import json
import sys

import numpy as np

CACHE_VERSION = 1
N_CH = 11
CH_RGB, CH_NRM, CH_PAD = slice(0, 3), slice(3, 6), slice(6, 9)
CH_DLO, CH_DHI = 9, 10
GROUPS = {"rgb": [0, 1, 2], "nrm": [3, 4, 5], "pad": [6, 7, 8], "depth_lo": [9], "depth_hi": [10]}

LAST_OPEN = {"mmap": None}      # set by open_array(): did mmap_mode="r" work?


def _need_little_endian():
    if sys.byteorder != "little":
        raise RuntimeError("the depth byte planes assume a little-endian machine")


# ----------------------------------------------------------------------------- pack / unpack
def pack_views(recs):
    """list of decode_view() dicts -> uint8 block [n, 11, H, W]."""
    _need_little_endian()
    n = len(recs)
    H, W = recs[0]["depth"].shape
    block = np.empty((n, N_CH, H, W), np.uint8)
    for i, r in enumerate(recs):
        block[i, CH_RGB] = r["rgb"]
        block[i, CH_NRM] = r["nrm"]
        block[i, CH_PAD] = r["pad"]
        b = np.ascontiguousarray(r["depth"], dtype=np.float16).view(np.uint8).reshape(H, W, 2)
        block[i, CH_DLO] = b[..., 0]
        block[i, CH_DHI] = b[..., 1]
    return block


def unpack_numpy(block):
    """uint8 block -> dict in the formats Chunk expects (rgb/pad/nrm uint8 [n,3,H,W], depth fp16, mask uint8)."""
    _need_little_endian()
    depth = np.ascontiguousarray(np.stack([block[:, CH_DLO], block[:, CH_DHI]], -1)).view(np.float16)[..., 0]
    return dict(rgb=block[:, CH_RGB], nrm=block[:, CH_NRM], pad=block[:, CH_PAD],
                depth=np.ascontiguousarray(depth), mask=(depth > 0).astype(np.uint8))


def unpack_torch(block):
    """uint8 tensor [n,11,H,W] (any device) -> same dict as unpack_numpy, as tensors on that device."""
    import torch
    depth = torch.stack([block[:, CH_DLO], block[:, CH_DHI]], -1).contiguous().view(torch.float16)[..., 0]
    return dict(rgb=block[:, CH_RGB].contiguous(), nrm=block[:, CH_NRM].contiguous(),
                pad=block[:, CH_PAD].contiguous(), depth=depth.contiguous(),
                mask=(depth > 0).to(torch.uint8))


# ----------------------------------------------------------------------------- blosc2 helpers
def blocks_for(spec, ch, H, W):
    """Named block shapes: auto (let Blosc2 choose), plane (one channel plane), view (all channels of one view)."""
    if spec == "auto":
        return None
    if spec == "plane":
        return (1, 1, H, W)
    if spec == "view":
        return (1, ch, H, W)
    raise ValueError(f"unknown blocks spec {spec!r}")


def make_cparams(codec, clevel, filt, nthreads):
    """codec: LZ4 | LZ4HC | ZSTD | BLOSCLZ ; filt: NOFILTER | SHUFFLE | BITSHUFFLE.
    (SHUFFLE does nothing for uint8, whose typesize is 1; the depth byte planes are our manual shuffle.)"""
    import blosc2
    return {"codec": getattr(blosc2.Codec, codec), "clevel": int(clevel),
            "filters": [blosc2.Filter.NOFILTER] * 5 + [getattr(blosc2.Filter, filt)],
            "filters_meta": [0] * 6, "nthreads": int(nthreads)}


def write_array(path, block, chunks, blocks, cparams):
    import blosc2
    kw = dict(urlpath=str(path), mode="w", cparams=cparams, chunks=tuple(chunks))
    if blocks is not None:
        kw["blocks"] = tuple(blocks)
    return blosc2.asarray(block, **kw)


def open_array(path, nthreads=1, mmap=True):
    """Open read-only. Tries mmap_mode="r"; falls back to a normal open (LAST_OPEN["mmap"] says which)."""
    import blosc2
    try:
        blosc2.set_nthreads(int(nthreads))
    except Exception:
        pass
    if mmap:
        try:
            arr = blosc2.open(str(path), mode="r", mmap_mode="r", dparams={"nthreads": int(nthreads)})
            LAST_OPEN["mmap"] = True
            return arr
        except Exception:
            pass
    LAST_OPEN["mmap"] = False
    try:
        return blosc2.open(str(path), mode="r", dparams={"nthreads": int(nthreads)})
    except Exception:
        return blosc2.open(str(path), mode="r")


def read_all(path, nthreads=1):
    return open_array(path, nthreads)[:]


def write_meta(arr, meta):
    """Stored as one JSON string in the array's variable-length metadata (vlmeta)."""
    arr.schunk.vlmeta["impostor_cache"] = json.dumps(meta, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def read_meta(arr):
    return json.loads(arr.schunk.vlmeta["impostor_cache"])
