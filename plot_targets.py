"""
plot_targets.py
===============
Look at the Fu7 targets before training: draws the curves of one asset over a run of NEIGHBOURING views (greedy nearest-neighbour path
over the camera directions, so consecutive tiles are a smooth orbit) as a contact sheet PNG plus an animated GIF, so smoothness and
temporal stability can be judged by eye. Optionally draws the old targets (curves.npz) next to the new ones for comparison.

Colours:  white = silhouette (type 0 in curves2.npz)   orange = interior contour (type 3; also ALL contours of the old curves.npz)
          cyan = crease   magenta = material boundary (static curves, only where visible in that view)
          dim grey = boundary of the 1024 px mask (--mask), to check that the white loops sit on the outline

  python plot_targets.py --data_root assets3 --asset asset14
  python plot_targets.py --data_root assets3 --asset asset14 --compare curves.npz --n 12 --mask --out plots
Output: <out>/<asset>_<file>.png and .gif  (needs only numpy + Pillow; --mask also needs zstandard).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import curve_export as CE

COL = {0: (255, 255, 255), 3: (255, 170, 40), 9: (255, 170, 40), 1: (60, 200, 255), 2: (255, 80, 200)}
ORDER = {1: 0, 2: 0, 9: 1, 3: 1, 0: 2}                  # draw static first, silhouette last (on top)


def bez_pts(ctrl, n=24):
    t = np.linspace(0, 1, n)
    s = 1 - t
    w = np.stack([s ** 3, 3 * s * s * t, 3 * s * t * t, t ** 3], 1)
    return np.einsum("nk,skc->snc", w, np.asarray(ctrl, np.float64))


def view_camera(adir, vid, fov, res):
    pose = json.loads((adir / f"view_{int(vid):02d}_pose.json").read_text())["vec"]
    pos, fwd = np.asarray(pose[7:10], float), np.asarray(pose[4:7], float)
    return CE.Camera(pos, CE.camera_axes(fwd[None])[0], CE.focal_px(res, fov), res), pos


def draw_view(d, r, cam, res, mask=None, label=""):
    img = Image.new("RGB", (res, res), (14, 17, 22))
    if mask is not None:
        m = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize((res, res), Image.NEAREST)) > 0
        edge = m & ~(np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1))
        a = np.asarray(img).copy()
        a[edge] = (70, 76, 84)
        img = Image.fromarray(a)
    dr = ImageDraw.Draw(img)
    a, b = int(d["ct_off"][r]), int(d["ct_off"][r + 1])
    ctrl = [d["ct_ctrl"][a:b]]
    typ = [d["ct_type"][a:b] if "ct_type" in d else np.full(b - a, 9)]
    m = d["st_vis"][r] >= 128
    ctrl.append(d["st_ctrl"][m])
    typ.append(d["st_type"][m])
    ctrl, typ = np.concatenate(ctrl), np.concatenate(typ).astype(int)
    if len(ctrl):
        P = bez_pts(ctrl)
        u, v, dep = cam.project(P.reshape(-1, 3), res)
        u, v, dep = (x.reshape(P.shape[:2]) for x in (u, v, dep))
        for i in sorted(range(len(P)), key=lambda i: ORDER.get(int(typ[i]), 1)):
            if (dep[i] > 1e-3).all():
                dr.line(list(zip(u[i].tolist(), v[i].tolist())), fill=COL.get(int(typ[i]), (200, 200, 200)), width=2)
    dr.text((6, 6), label, fill=(190, 190, 190))
    return img


def sheet(tiles, cols, title):
    res = tiles[0].width
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * res, rows * res + 22), (14, 17, 22))
    ImageDraw.Draw(out).text((6, 5), title, fill=(255, 255, 255))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * res, 22 + (i // cols) * res))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--asset", required=True)
    ap.add_argument("--file", default="curves2.npz")
    ap.add_argument("--compare", default=None, help="a second file to draw below, e.g. curves.npz (old targets)")
    ap.add_argument("--n", type=int, default=10, help="number of neighbouring views")
    ap.add_argument("--start", type=int, default=None, help="first view id (default: the first stored view)")
    ap.add_argument("--res", type=int, default=480, help="tile size in px")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--mask", action="store_true", help="draw the 1024 px mask boundary (needs hr.gzc and zstandard)")
    ap.add_argument("--out", default="plots")
    a = ap.parse_args()
    adir = Path(a.data_root) / a.asset
    files = [a.file] + ([a.compare] if a.compare else [])
    data = [CE.read_curves(adir / f) for f in files]
    d0 = data[0]
    ids = [int(v) for v in d0["view_ids"]]
    fov = float(d0["meta"]["fov"])
    cams = {v: view_camera(adir, v, fov, a.res) for v in ids}
    dirs = {v: cams[v][1] / np.linalg.norm(cams[v][1]) for v in ids}
    cur = a.start if a.start in dirs else ids[0]
    path, left = [cur], set(ids) - {cur}
    while len(path) < min(a.n, len(ids)):            # greedy nearest-neighbour walk over the camera sphere
        nxt = max(left, key=lambda v: float(dirs[v] @ dirs[path[-1]]))
        path.append(nxt)
        left.discard(nxt)
    read = None
    if a.mask:
        from regate_curves import _hr_depth_reader
        read, hres, _ = _hr_depth_reader(adir / "hr.gzc")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_file = [], []
    for f, d in zip(files, data):
        row = {int(v): i for i, v in enumerate(d["view_ids"])}
        tiles = []
        for v in path:
            mask = (read(v) > 0) if read is not None else None
            tiles.append(draw_view(d, row[v], cams[v][0], a.res, mask, f"{a.asset} view {v}  [{f}]"))
        per_file.append(tiles)
        rows.append(sheet(tiles, a.cols, f"{a.asset}: {f}   white=silhouette orange=interior cyan=crease magenta=material"))
    sheet_img = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        sheet_img.paste(r, (0, y))
        y += r.height
    png = out / f"{a.asset}_{Path(a.file).stem}{'_vs_' + Path(a.compare).stem if a.compare else ''}.png"
    sheet_img.save(png)
    frames = []
    for k in range(len(path)):
        fr = Image.new("RGB", (a.res * len(files), a.res))
        for j, tiles in enumerate(per_file):
            fr.paste(tiles[k], (j * a.res, 0))
        frames.append(fr)
    gif = png.with_suffix(".gif")
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=300, loop=0)
    print(f"[plot] views {path}\n[plot] wrote {png}\n[plot] wrote {gif} (flip through it: curves that jump or flicker between neighbouring views are the temporal problem)")


if __name__ == "__main__":
    main()
