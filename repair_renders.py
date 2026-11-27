#!/usr/bin/env python3
r"""
repair_renders.py
=================
Converts renders made by the OLD blender_render_asset.py into the format the
fixed renderer writes, in place, without Blender (the GLBs are not kept, so
re-rendering is not an option).

The old renders had two defects (both fixed in blender_render_asset.py):
  1. every pass (rgb, normal, depth, mask) was flipped vertically, so the images no longer matched the camera pose
     -> convert_gpu_cache flagged "high reprojection error";
  2. the EEVEE depth background is ~1000.55, not 1e10, so the depth-derived mask was all-foreground
     -> "foreground fraction 1.000", R pinned at 1080.

Per asset this script
  * flips rgb / normal / depth / mask back (lossless: PNG rows, npy rows),
  * rewrites every background depth pixel to 1e10 (foreground = 0 < depth < --fg_depth_max, default 3.75 =
    2.5 camera distance + 1.25 * unit radius, exactly the renderer's rule) and rebuilds the mask from it,
  * copies pose.json unchanged (its seven points already used the top-left convention),
  * writes _render_format.json so the asset is never repaired twice (a second flip would break it again),
  * deletes the asset's stale calib_cache/<asset>.json (and its old <asset>.gzc), so the converter recalibrates.

Assets already in the new format (background depth 1e10, e.g. renders from the fixed script) are skipped.
Each asset is built in a side folder and swapped in with two renames, so an interrupted run leaves either the old
or the new asset, never a half-flipped one (the next run also cleans up after a crash).

    python repair_renders.py --dry_run          # list what would be done
    python repair_renders.py                    # repair everything that needs it
    python repair_renders.py --only asset1 asset2 --keep_backup

Then:  python convert_gpu_cache.py --data_root D:\project\assets2 --out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache
Needs only numpy and pillow.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

BG_DEPTH_VALUE = 1e10
MARKER = "_render_format.json"
FORMAT_VERSION = 2
TMP, BAK = ".tmp_repair_", ".bak_repair_"


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_root", default=r"D:\project\assets2")
    p.add_argument("--calib_dir", default=r"D:\project\runs\impostor\calib_cache",
                   help="stale <asset>.json files of repaired assets are deleted here ('' = leave them)")
    p.add_argument("--cache_dir", default=r"D:\project\gpu_cache",
                   help="stale <asset>.gzc files of repaired assets are deleted here ('' = leave them)")
    p.add_argument("--fg_depth_max", type=float, default=3.75,
                   help="camera_distance + 1.25 * radius of the renderer (2.5 + 1.25)")
    p.add_argument("--only", nargs="+", default=None, help="repair just these asset folders")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--keep_backup", action="store_true", help="keep the old asset as .bak_repair_<asset>")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def view_stems(d: Path):
    return sorted(p.name[:-len("_pose.json")] for p in d.glob("view_*_pose.json"))


def classify(d: Path) -> str:
    """'done' (marker), 'new' (background depth already 1e10), 'old', or 'unknown'."""
    if (d / MARKER).exists():
        return "done"
    stems = view_stems(d)
    if not stems:
        return "unknown"
    sample = {stems[0], stems[len(stems) // 2], stems[-1]}
    mx = 0.0
    for s in sample:
        f = d / f"{s}_depth.npy"
        if not f.exists():
            return "unknown"
        dep = np.load(f)
        dep = dep[np.isfinite(dep)]
        mx = max(mx, float(dep.max()) if dep.size else 0.0)
    if mx >= 1e8:
        return "new"
    return "old" if mx > 10.0 else "unknown"      # old EEVEE background is ~1000; an old asset always shows some


def repair_view(src: Path, dst: Path, stem: str, fg_depth_max: float) -> float:
    dep = np.flipud(np.load(src / f"{stem}_depth.npy").astype(np.float32))
    with np.errstate(invalid="ignore"):
        fg = np.isfinite(dep) & (dep > 0.0) & (dep < fg_depth_max)
    dep = np.where(fg, dep, np.float32(BG_DEPTH_VALUE)).astype(np.float32)
    np.save(dst / f"{stem}_depth.npy", dep)
    Image.fromarray(fg.astype(np.uint8) * 255, mode="L").save(dst / f"{stem}_mask.png")
    for kind in ("rgb", "normal"):
        with Image.open(src / f"{stem}_{kind}.png") as im:
            ImageOps.flip(im.convert("RGB")).save(dst / f"{stem}_{kind}.png")
    shutil.copy2(src / f"{stem}_pose.json", dst / f"{stem}_pose.json")
    return float(fg.mean())


def repair_asset(job):
    src, fg_depth_max, keep_backup = Path(job[0]), job[1], job[2]
    name, parent = src.name, src.parent
    tmp, bak = parent / f"{TMP}{name}", parent / f"{BAK}{name}"
    t0 = time.time()
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    stems = view_stems(src)
    fracs = [repair_view(src, tmp, s, fg_depth_max) for s in stems]
    known = {f"{s}_{k}" for s in stems for k in ("rgb.png", "normal.png", "depth.npy", "mask.png", "pose.json")}
    for p in src.iterdir():                                   # anything else in the folder is carried over
        if p.is_file() and p.name not in known and p.name != MARKER:
            shutil.copy2(p, tmp / p.name)
    (tmp / MARKER).write_text(json.dumps({"format_version": FORMAT_VERSION, "views": len(stems),
                                          "fg_depth_max": fg_depth_max, "repaired_by": "repair_renders.py"}))
    os.replace(src, bak)                                      # swap: old -> .bak, new -> asset
    try:
        os.replace(tmp, src)
    except Exception:
        os.replace(bak, src)                                  # put the original back
        raise
    if not keep_backup:
        shutil.rmtree(bak, ignore_errors=True)
    return dict(name=name, views=len(stems), fg_mean=float(np.mean(fracs)), fg_min=float(np.min(fracs)),
                fg_max=float(np.max(fracs)), secs=time.time() - t0)


def recover(root: Path):
    """Clean up after an interrupted run."""
    for bak in sorted(root.glob(f"{BAK}*")):
        name, tmp = bak.name[len(BAK):], root / f"{TMP}{bak.name[len(BAK):]}"
        if (root / name).exists():
            continue                                          # swap finished; keep_backup leftovers are fine
        if (tmp / MARKER).exists():                           # crashed between the two renames: finish the swap
            os.replace(tmp, root / name)
            shutil.rmtree(bak, ignore_errors=True)
        else:
            os.replace(bak, root / name)
        print(f"[repair] recovered {name} after an interrupted run")
    for tmp in root.glob(f"{TMP}*"):
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    a = parse_args()
    root = Path(a.data_root)
    recover(root)
    names = a.only or sorted((p.name for p in root.iterdir() if p.is_dir() and re.fullmatch(r"asset\d+", p.name)),
                             key=lambda n: int(n[5:]))
    todo, counts = [], {}
    for n in names:
        d = root / n
        state = classify(d) if d.is_dir() else "unknown"
        counts[state] = counts.get(state, 0) + 1
        if state == "old":
            todo.append(d)
        elif state == "unknown":
            print(f"[repair] {n}: cannot tell the format (missing files or no background); left alone")
    print(f"[repair] {len(names)} assets: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    if a.dry_run or not todo:
        print(f"[repair] {'dry run: would repair' if a.dry_run else 'nothing to repair:'} {[d.name for d in todo]}")
        return
    ok, failed, t0 = [], [], time.time()
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as pool:
        futs = {pool.submit(repair_asset, (str(d), a.fg_depth_max, a.keep_backup)): d.name for d in todo}
        for f in as_completed(futs):
            n = futs[f]
            try:
                r = f.result()
            except Exception as e:
                failed.append(n)
                print(f"[repair] FAILED {n}: {type(e).__name__}: {e}")
                continue
            ok.append(n)
            warn = "" if 0.002 < r["fg_mean"] < 0.8 else "   <-- unusual foreground fraction"
            print(f"[repair] {len(ok):3d}/{len(todo)} {n:9s} {r['views']} views  foreground "
                  f"{r['fg_mean']:.3f} (min {r['fg_min']:.3f}, max {r['fg_max']:.3f})  {r['secs']:.1f}s{warn}")
    for n in ok:                                              # stale derived data of repaired assets
        for base, ext in ((a.calib_dir, ".json"), (a.cache_dir, ".gzc")):
            if base and (Path(base) / f"{n}{ext}").exists():
                (Path(base) / f"{n}{ext}").unlink()
    print(f"[repair] done: {len(ok)} repaired, {len(failed)} failed, {time.time() - t0:.0f}s. "
          f"Stale calib_cache/gzc entries of the repaired assets were removed.")
    if failed:
        print(f"[repair] failed: {failed} (originals untouched; see messages above)")
        raise SystemExit(1)
    print(r"[repair] next: python convert_gpu_cache.py --data_root D:\project\assets2 "
          r"--out_dir D:\project\runs\impostor --cache_dir D:\project\gpu_cache")


if __name__ == "__main__":
    main()
