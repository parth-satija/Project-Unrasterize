"""
regate_curves.py
================
Re-judge existing assets with the current alignment gate (curve_export.GATE, gate_version 2) WITHOUT re-rendering.

It reads what the render already wrote: curves.npz, the pose files and hr.gzc (1024 px depth + mask). For every view it
  * re-tests the visibility of the stored contour segments (tolerance vis_tol * contour_tol_mult) and of the static segments,
  * rewrites curves.npz with the filtered contours and the new static visibility (the original is kept as curves.v1.npz),
  * recomputes the gate and rewrites curves_report.json (the original is kept as curves_report.v1.json).

Limits (say so in any write-up): hr.gzc has no normals, so the crease test cannot be recomputed. The crease verdict of the
original report is carried over unchanged, and the new contour evidence uses mask + depth edges only (a re-render adds normals).
Assets without hr.gzc cannot be re-gated (re-render them, or leave them excluded).

  python regate_curves.py --data_root assets3                    # all assets
  python regate_curves.py --data_root assets3 --assets asset14 asset16 --workers 4
  python regate_curves.py --data_root assets3 --dry_run          # print the new verdicts, write nothing
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import curve_export as CE
import gzc_format as GF


def _hr_depth_reader(path):
    import zstandard
    h, ds = GF.read_header(path)
    data = np.fromfile(path, dtype=np.uint8, count=h["data_len"], offset=ds)
    res = int(h["res"])
    row = {int(v): i for i, v in enumerate(h["view_ids"])}

    def read(vid):
        i = row[int(vid)]
        dctx = zstandard.ZstdDecompressor()                # not thread-safe: HrMaskStore calls read() from a thread pool
        planes = [np.frombuffer(dctx.decompress(bytes(data[h["offsets"][i][c]:h["offsets"][i][c] + h["sizes"][i][c]]),
                                                max_output_size=res * res), np.uint8).reshape(res, res) for c in (0, 1)]
        return np.ascontiguousarray(np.stack(planes, -1)).view("<f2")[..., 0].astype(np.float32)    # depth / R, 0 = background

    return read, res, row


def regate_asset(adir, dry_run=False):
    adir = Path(adir)
    if not (adir / "curves.npz").exists():
        return adir.name, None, "no curves.npz"
    if not (adir / "hr.gzc").exists():
        return adir.name, None, "no hr.gzc (cannot re-gate without the 1024 px depth)"
    src = adir / ("curves.v1.npz" if (adir / "curves.v1.npz").exists() else "curves.npz")    # always start from the ORIGINAL export
    d = CE.read_curves(src)
    meta = d["meta"]
    old_rep = {}
    for name in ("curves_report.v1.json", "curves_report.json"):
        if (adir / name).exists():
            old_rep = json.loads((adir / name).read_text(encoding="utf-8"))
            break
    p = dict(CE.DEFAULTS, **{k: v for k, v in meta.get("params", {}).items() if k in CE.DEFAULTS})
    p["contour_tol_mult"] = CE.DEFAULTS["contour_tol_mult"]
    read, res, _ = _hr_depth_reader(adir / "hr.gzc")
    fov = float(meta["fov"])
    win = max(1, int(round(res / 512.0)))
    acc = CE.GateAccumulator(res)
    off, ct_views, st_vis = d["ct_off"], [], []
    for r, vid in enumerate(d["view_ids"]):
        pose = json.loads((adir / f"view_{int(vid):02d}_pose.json").read_text())["vec"]
        pos, fwd = np.asarray(pose[7:10], float), np.asarray(pose[4:7], float)
        cam = CE.Camera(pos, CE.camera_axes(fwd[None])[0], CE.focal_px(res, fov), res)
        dep = read(vid)
        mask = dep > 0
        z = CE.prepare_depth(dep, mask)
        a, b = int(off[r]), int(off[r + 1])
        ctrl = d["ct_ctrl"][a:b].astype(np.float64)
        v = CE.segment_visibility(ctrl, cam, z, res, p["contour_tol_mult"] * p["vis_tol"], p["n_vis"], win)
        keep = v >= 0.5
        ct = dict(ctrl=ctrl[keep].astype(np.float32), curve=d["ct_curve"][a:b][keep], seg=d["ct_seg"][a:b][keep], vis=v[keep])
        vst = CE.segment_visibility(d["st_ctrl"], cam, z, res, p["vis_tol"], p["n_vis"], win)
        ct_views.append(ct)
        st_vis.append(np.round(vst * 255).astype(np.uint8))
        acc.add_view(cam, mask, z, None, ct["ctrl"], d["st_ctrl"], d["st_type"], vst)
    rep = acc.summary()
    # crease verdict cannot be recomputed without hi-res normals: carry over the original measurement
    rep["flags"] = [x for x in rep["flags"] if not x.startswith("crease F2")]
    for k in ("crease_f2", "crease_median_px", "n_crease_samples"):
        if k in old_rep:
            rep[k] = old_rep[k]
    rep["flags"] += [x for x in old_rep.get("flags", []) if x.startswith("crease F2")]
    rep["ok"] = not rep["flags"]
    static = dict(ctrl=d["st_ctrl"], type=d["st_type"], curve=d["st_curve"], seg=d["st_seg"], flags=d["st_flags"])
    n_ct = [len(c["ctrl"]) for c in ct_views]
    rep.update(version=CE.VERSION, regated=True, crease_carried_over=True, n_static_segments=int(len(d["st_ctrl"])),
               n_static_curves=int(len(set(d["st_curve"].tolist()))), contour_segments_per_view_mean=float(np.mean(n_ct)) if n_ct else 0.0,
               params=p, was_ok=old_rep.get("ok"))
    if not dry_run:
        for name, bak in (("curves.npz", "curves.v1.npz"), ("curves_report.json", "curves_report.v1.json")):
            if (adir / name).exists() and not (adir / bak).exists():
                shutil.copy2(adir / name, adir / bak)
        meta = dict(meta, params=p, gate=rep)
        CE.write_curves(adir / "curves.npz", meta, [int(x) for x in d["view_ids"]], static, st_vis, ct_views)
        (adir / "curves_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return adir.name, rep, ""


def _line(r):
    if not r[1]:
        return f"skipped: {r[2]}"
    x = r[1]
    s = f"{'PASS' if x['ok'] else 'FAIL'} {x['flags']}"
    if not x["ok"]:      # where does the outline miss? offset (4 px / 8 px recover it) or missing curves (they do not)
        s += (f"\n{'':11s}outline recall 2/4/8 px {x['outline_recall_2px']:.2f}/{x['outline_recall_4px']:.2f}/{x['outline_recall_8px']:.2f}"
              f", median {x['outline_median_px']:.2f} px | contour median {x['contour_median_px']:.2f} px, F2 {x['contour_f2']:.2f}")
    return s


def _job(a):
    try:
        return regate_asset(*a)
    except Exception as e:           # one bad asset must not stop the batch
        return Path(a[0]).name, None, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--assets", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    root = Path(a.data_root)
    dirs = [p for p in sorted(root.iterdir(), key=lambda p: (len(p.name), p.name)) if p.is_dir() and (a.assets is None or p.name in a.assets)]
    jobs = [(p, a.dry_run) for p in dirs]
    print(f"[regate] {len(jobs)} assets, {a.workers} worker(s); an asset takes roughly a minute, results print as they finish", flush=True)
    results = []
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            futs = [ex.submit(_job, j) for j in jobs]
            for k, fu in enumerate(as_completed(futs), 1):
                r = fu.result()
                results.append(r)
                print(f"[{k}/{len(jobs)}] {r[0]:10s} " + _line(r), flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            print(f"[{k}/{len(jobs)}] {Path(j[0]).name} ...", flush=True)
            r = _job(j)
            results.append(r)
            print(f"{r[0]:10s} " + _line(r), flush=True)
    done = [r for r in results if r[1]]
    print(f"\n{sum(r[1]['ok'] for r in done)}/{len(done)} re-gated assets pass; {len(results) - len(done)} skipped"
          + ("  (dry run: nothing written)" if a.dry_run else ""))


if __name__ == "__main__":
    sys.exit(main())
