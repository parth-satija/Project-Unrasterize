"""Turns <dir>/raw.bin from the GUI benchmark into sheets, videos, model comparisons and report.html."""
import html, json, os, shutil, struct, subprocess, sys
from pathlib import Path


def main():
    import numpy as np
    from PIL import Image, ImageDraw

    out = Path(sys.argv[1]).resolve()

    def read_records(path):
        """(header, planes) per view. Image models: 16 planes res x res. Curve models: [4, size, size, 3] = model, original, compare, error."""
        with open(path, "rb") as f:
            while n := f.read(4):
                h = json.loads(f.read(struct.unpack("<I", n)[0]))
                if h.get("kind") == "curves":
                    s = h["size"]
                    yield h, np.frombuffer(f.read(12 * s * s), np.uint8).reshape(4, s, s, 3)
                else:
                    r = h["res"]
                    yield h, np.frombuffer(f.read(16 * r * r), np.uint8).reshape(16, r, r)

    records = {}  # (res, asset) -> [(view, split, planes)]
    f1 = {}  # (res, asset, view) -> line F1 of a curve model
    raw = out / "raw.bin"
    if raw.exists():
        for h, data in read_records(raw):
            records.setdefault((h["res"], h["asset"]), []).append((h["view"], h["split"], data))
            f1[(h["res"], h["asset"], h["view"])] = h.get("f1", 0.0)

    def rgb(p):
        return p.transpose(1, 2, 0)

    def gray(p):
        return np.repeat(p[..., None], 3, 2)

    def heat(e):  # 0 black -> red -> yellow -> white
        return (np.clip(np.stack([e * 3, e * 3 - 1, e * 3 - 2], -1), 0, 1) * 255).astype(np.uint8)

    def panels(d):
        gt, pr = d[0:3].astype(float), d[3:6].astype(float)
        fg = d[14] > 127
        ng, np_ = (d[i:i + 3].astype(float) / 127.5 - 1 for i in (6, 9))
        cos = (ng * np_).sum(0) / np.maximum(np.linalg.norm(ng, axis=0) * np.linalg.norm(np_, axis=0), 1e-6)
        ang = np.degrees(np.arccos(np.clip(cos, -1, 1))) * fg
        dz = np.abs(d[12].astype(float) - d[13]) / 254 * (fg & (d[13] > 0))
        return [
            ("colour (error x4)", rgb(d[0:3]), rgb(d[3:6]), heat(np.abs(gt - pr).mean(0) / 255 * 4)),
            ("normals (0-45 deg)", rgb(d[6:9]) * fg[..., None], rgb(d[9:12]) * (d[15] > 127)[..., None], heat(ang / 45)),
            ("depth (0-25% of range)", gray(d[12]), gray(d[13]), heat(dz * 4)),
            ("alpha (error x2)", gray(d[14]), gray(d[15]), heat(np.abs(d[14].astype(float) - d[15]) / 255 * 2)),
        ]

    def sheet(rows, heads):
        size = max(rows[0][1].shape[0], 256)
        img = Image.new("RGB", (size * len(heads), (size + 16) * len(rows) + 16), (24, 24, 24))
        draw = ImageDraw.Draw(img)
        for x, t in enumerate(heads):
            draw.text((x * size + 4, 2), t, fill="white")
        for y, (label, *cells) in enumerate(rows):
            top = 16 + y * (size + 16)
            draw.text((4, top + 2), label, fill="white")
            for x, c in enumerate(cells):
                img.paste(Image.fromarray(c.astype(np.uint8)).resize((size, size), Image.NEAREST), (x * size, top + 16))
        return img

    ffmpeg = shutil.which("ffmpeg")

    def video(frames, name):
        folder = out / "videos" / name
        folder.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(frames):
            im.crop((0, 0, im.width // 2 * 2, im.height // 2 * 2)).save(folder / f"{i:04}.png")
        if ffmpeg:
            mp4 = folder.with_suffix(".mp4")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", "12", "-i", str(folder / "%04d.png"),
                            "-pix_fmt", "yuv420p", str(mp4)], check=True)
            shutil.rmtree(folder)  # the frames are only needed to encode
            return mp4
        return folder / "0000.png"

    body = []
    link = lambda p: html.escape(os.path.relpath(p, out).replace("\\", "/"))
    heads = ["ground truth", "model", "error"]
    (out / "sheets").mkdir(exist_ok=True)
    (out / "compare").mkdir(exist_ok=True)
    # compare with the newest export of each *other* model, never with older checkpoints of the same one
    def model_of(folder):
        for s in folder.glob("*_summary.txt"):
            first = s.read_text(errors="replace").split("\n")[0].split(" | ")[0]
            return first.removeprefix("Checkpoint: ").replace("\\", "/").rsplit("/", 1)[0]
        return folder.name

    latest = {}
    for p in sorted((p for p in out.parent.iterdir() if p != out and (p / "raw.bin").exists()),
                    key=lambda p: (p / "raw.bin").stat().st_mtime):
        latest[model_of(p)] = p
    latest.pop(model_of(out), None)
    others = list(latest.values())

    top = {}  # images and videos only at each asset's highest resolution (metrics still cover all)
    for res, asset in records:
        top[asset] = max(res, top.get(asset, 0))

    for (res, asset), views in sorted(records.items()):
        if res != top[asset]:
            continue
        tag = f"{asset}_{res}".replace("/", "_").replace("\\", "_")
        body.append(f"<h2>{html.escape(asset)} at {res}px ({views[0][1]})</h2>")
        curves = views[0][2].ndim == 4
        if curves:
            # canvases are already drawn by the engine: original | model | compare | error
            def show(d):
                return sheet([("outline", d[1], d[0], d[2], d[3])], ["original", "model", "compare", "error"])
            order = np.argsort([-f1[(res, asset, v)] for v, _, _ in views])
        else:
            def show(d):
                return sheet(panels(d), heads)
            order = np.argsort([np.abs(d[0:3].astype(float) - d[3:6]).mean() for _, _, d in views])
        picks = {"best": order[0], "median": order[len(order) // 2], "worst": order[-1]}
        for name, i in picks.items():
            p = out / "sheets" / f"{tag}_{name}.png"
            show(views[i][2]).save(p)
            body.append(f"<h4>{name} (view {views[i][0]})</h4><img src='{link(p)}'>")
        mp4 = video((show(d) for _, _, d in views), tag)
        body.append(f"<p><a href='{link(mp4)}'>video across all views</a></p>")

        # compare with every earlier export that benchmarked the same asset and resolution
        for other in others:
            # only records of the same kind and size can sit in one sheet
            theirs = {h["view"]: d for h, d in read_records(other / "raw.bin")
                      if (h["res"], h["asset"]) == (res, asset) and d.shape == views[0][2].shape}
            shared = [(v, d) for v, _, d in views if v in theirs]
            if not shared:
                continue

            def versus(d, e):
                if curves:
                    return sheet([("outline", d[1], d[0], e[0], d[3], e[3])], ["original", out.name, other.name, "error: this", "error: other"])
                rows = [(a[0], a[1], a[2], b[2], a[3], b[3]) for a, b in zip(panels(d), panels(e))]
                return sheet(rows, ["ground truth", out.name, other.name, "error: this", "error: other"])

            p = out / "compare" / f"{tag}_vs_{other.name}.png"
            versus(shared[len(shared) // 2][1], theirs[shared[len(shared) // 2][0]]).save(p)
            mp4 = video((versus(d, theirs[v]) for v, d in shared), f"{tag}_vs_{other.name}")
            body.append(f"<h4>vs {html.escape(other.name)}</h4><img src='{link(p)}'><p><a href='{link(mp4)}'>comparison video</a></p>")

    scene_html = ""
    if (out / "scene.csv").exists():
        lines = [l.split(",") for l in (out / "scene.csv").read_text().splitlines()]
        head, rows = lines[0], lines[1:]
        best = {}
        for r in rows:
            if float(r[6]) <= float(r[8]):
                best[r[1]] = max(int(r[4]), best.get(r[1], 0))
        scene_html = "<h2>Scene mode</h2><p>Most objects drawn with p95 under 16.7 ms while every sprite is re-rendered: "
        scene_html += ", ".join(f"{b}: {best.get(b, 0)}" for b in dict.fromkeys(r[1] for r in rows)) + "</p><table border=1 cellpadding=4>"
        scene_html += "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in [head] + rows) + "</table>"
        frames = []
        for r in rows:
            p = out / "scene" / f"{int(r[0]):03}.ppm"
            if p.exists():
                im = Image.open(p).convert("RGB")
                ImageDraw.Draw(im).text((10, 10), f"{r[1]}: {r[4]} drawn, p95 {r[6]} ms", fill="white")
                frames += [im] * 12  # one second per load level
                p.unlink()
        if frames:
            scene_html += f"<p><a href='{link(video(frames, 'scene_load'))}'>scene load video</a></p>"

    summaries = "".join(f"<pre>{html.escape(p.read_text(errors='replace'))}</pre>" for p in out.glob("*_summary.txt"))
    note = "" if ffmpeg else "<p>ffmpeg not found: videos were left as PNG frames.</p>"
    report = out / "report.html"
    report.write_text("<meta charset='utf-8'><style>body{background:#111;color:#eee;font-family:sans-serif}img{max-width:100%}</style>"
                      f"<h1>{html.escape(out.name)}</h1><p>One held-out and one trained asset only.</p>{note}{summaries}{scene_html}{''.join(body)}", encoding="utf-8")
    # timestamp for the docs site (scripts/benchmarks.mjs picks the newest run from it)
    from datetime import datetime, timezone
    (out / "run.json").write_text(json.dumps({"finished": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}), encoding="utf-8")
    if hasattr(os, "startfile"):
        os.startfile(report)
    print(json.dumps({"ok": True}))


try:
    main()
except Exception as e:
    print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}))
