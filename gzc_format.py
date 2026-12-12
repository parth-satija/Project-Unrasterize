"""
gzc_format.py
=============
On-disk container (.gzc) of the GPU-decoded cache, one file per asset. No torch needed (numpy + zstandard only).

    bytes 0-3    b"GZC1"
    bytes 4-7    header length H (uint32, little endian)
    bytes 8..    header, UTF-8 JSON (see write_asset_file), then zero padding up to a multiple of ALIGN
    data region  independent zstd frames, one per (view, channel plane), each starting at a multiple of ALIGN.
                 header["offsets"][view][plane] / ["sizes"][view][plane] are relative to the data region.

Channel planes of a view (uint8, H x W each):  0-2 rgb, 3-5 normals, 6-8 pad, 9 depth low byte, 10 depth high byte
(depth = fp16 of depth/R, little endian). The mask is not stored: mask = (depth > 0). See impostor_cache.py.

Every frame is a standard zstd frame that records its content size, so nvCOMP can decode it as a RAW zstd stream.
"""
from __future__ import annotations

import json
import os
import struct

import numpy as np

MAGIC = b"GZC1"
VERSION = 1
ALIGN = 64
N_CH = 11


def fingerprint(d):
    """[count, total bytes, newest mtime_ns] of the view_* files of an asset folder (cheap staleness check)."""
    n = tot = newest = 0
    with os.scandir(d) as it:
        for e in it:
            if e.name.startswith("view_"):
                st = e.stat()
                n += 1
                tot += st.st_size
                newest = max(newest, st.st_mtime_ns)
    return [n, tot, newest]


def compress_block(block, level=3):
    """uint8 block [n, 11, H, W] -> frames[view][plane] (zstd bytes), compressed on the CPU."""
    import zstandard
    cctx = zstandard.ZstdCompressor(level=level, write_content_size=True, write_checksum=False)
    n, ch = block.shape[:2]
    return [[cctx.compress(np.ascontiguousarray(block[i, c]).tobytes()) for c in range(ch)] for i in range(n)]


def write_asset_file(path, name, res, R, view_ids, frames, level, fp, ch=N_CH, extra=None):
    offsets, sizes, pos = [], [], 0
    for per_view in frames:
        o, s = [], []
        for f in per_view:
            o.append(pos)
            s.append(len(f))
            pos += (len(f) + ALIGN - 1) // ALIGN * ALIGN
        offsets.append(o)
        sizes.append(s)
    header = dict(version=VERSION, asset=name, res=int(res), R=float(R), n=len(view_ids), ch=int(ch), align=ALIGN,
                  level=int(level), view_ids=[int(v) for v in view_ids], offsets=offsets, sizes=sizes,
                  data_len=pos, fingerprint=fp)
    header.update(extra or {})          # e.g. kind="hr_depth" (hr.gzc, 2 planes): header_problem() rejects it as a training cache (ch != 11)
    hb = json.dumps(header).encode("utf-8")
    data_start = (8 + len(hb) + ALIGN - 1) // ALIGN * ALIGN
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<I", len(hb)))
        f.write(hb)
        f.write(b"\0" * (data_start - 8 - len(hb)))
        for per_view in frames:
            for fb in per_view:
                f.write(fb)
                f.write(b"\0" * ((-len(fb)) % ALIGN))
    os.replace(tmp, path)                      # atomic: readers never see a half-written file
    return header


def read_header(path):
    """-> (header dict, data_start). Raises if the file is not a valid .gzc."""
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError("not a .gzc file")
        (hl,) = struct.unpack("<I", f.read(4))
        h = json.loads(f.read(hl).decode("utf-8"))
    return h, (8 + hl + ALIGN - 1) // ALIGN * ALIGN


def read_frame(path, header, data_start, view, plane):
    with open(path, "rb") as f:
        f.seek(data_start + header["offsets"][view][plane])
        return f.read(header["sizes"][view][plane])


def header_problem(h, res, R, view_ids):
    """None if the cache file matches the current calibration, else a human-readable reason."""
    if h.get("version") != VERSION:
        return f"format version {h.get('version')} (expected {VERSION})"
    if h["res"] != res or h["ch"] != N_CH:
        return f"resolution/channels {h['res']}/{h['ch']} (expected {res}/{N_CH})"
    if abs(h["R"] - R) > 1e-6 * max(1.0, abs(R)):
        return f"baked R={h['R']:.6f} but the asset is calibrated to R={R:.6f}"
    if h["view_ids"] != [int(v) for v in view_ids]:
        return "kept view ids differ from the current asset"
    return None
