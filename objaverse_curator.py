"""
objaverse_curator.py -- review Objaverse-XL GLBs one by one, render the ones you approve.

Flow
----
1. A background prefetcher streams GLBs from Objaverse-XL straight into RAM
   (HTTP -> bytes; nothing is written to disk) and builds a small preview mesh.
2. The GUI shows one model at a time in an orbitable 3D viewport.
       Approve  (A / Right arrow) -> kept in memory as the "last approved" asset. It is
                                     only handed to blender_render_asset.py (and rendered
                                     into assets2/asset<N>/, N = next free number) once
                                     you have decided on the NEXT asset.
       Reject   (R / Left arrow)  -> dropped from memory, next model is shown
       Undo     (U / Backspace)   -> reject the last approved asset, as long as it hasn't
                                     been sent to the renderer yet
3. Only the Blender script's outputs are kept in assets2/. GLBs are never saved.
   (Blender's importer needs a real file path, so an approved GLB is placed in a
   throw-away system temp folder for the duration of its render and deleted right
   after, success or failure.)
4. No object is shown twice: candidates are de-duplicated by file URL and sha256,
   and the downloaded bytes are hashed again to catch identical files under
   different URLs. The "already shown" list is persisted in assets2/_manifest.json
   (hashes/URLs only, no model data) so it also holds across launches.
   Use --no-persist to only dedupe within one session.

Install
-------
    pip install objaverse trimesh pyqtgraph PyQt6 PyOpenGL numpy pandas pyarrow requests pillow

Run
---
    python objaverse_curator.py
    python objaverse_curator.py --blender D:\\3D\\blender.exe --n-views 120 --resolution 256

Sources: only GLB files that can be fetched directly are offered -- GitHub-hosted
GLBs and Smithsonian GLBs (Sketchfab / Thingiverse entries aren't downloadable
this way, so they're excluded by default).

Colour filter: models whose surface is mostly white/grey/black are skipped automatically
(--min-color, default 0.30 = at least 30% of the surface area must be clearly coloured;
--min-color 0 turns it off).

Dataset: --dataset xl (default) draws from Objaverse-XL. --dataset pp draws from
Objaverse++, the quality-annotated version of Objaverse v1: the annotation file
(~240 MB, cached once in ~/.objaverse/objaverse_pp) is filtered by quality score
(--pp-min-score, default 2 = high) and by the single-colour / scene / multi-object
flags (--pp-keep-flagged keeps them), then the GLBs are streamed from allenai/objaverse.
Optionally set HF_TOKEN to avoid Hugging Face rate limits.
"""

from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import io
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = PROJECT_DIR / "assets2"
RENDER_SCRIPT = PROJECT_DIR / "blender_render_asset.py"
MANIFEST_NAME = "_manifest.json"
TMP_PREFIX = ".tmp_render_"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Asset:
    file_id: str          # Objaverse-XL fileIdentifier (URL)
    sha256_ann: str       # sha256 from the annotations ("" if missing)
    digest: str           # sha256 of the bytes actually downloaded
    source: str
    glb: bytes            # the raw GLB -- lives in RAM only
    verts: np.ndarray     # (N, 3) float32, centred, unit radius, Z-up for the viewer
    faces: np.ndarray     # (M, 3) uint32
    colors: np.ndarray    # (N, 4) float32 in [0, 1]
    colorfulness: float = 0.0   # share of surface area that is colourful (0..1)

    @property
    def n_faces(self) -> int:
        return int(len(self.faces))

    @property
    def size_mb(self) -> float:
        return len(self.glb) / 1e6

    def free(self) -> None:
        """Drop every large buffer so the memory can be reclaimed."""
        self.glb = b""
        self.verts = np.empty((0, 3), np.float32)
        self.faces = np.empty((0, 3), np.uint32)
        self.colors = np.empty((0, 4), np.float32)


# ---------------------------------------------------------------------------
# "Never show an object twice" bookkeeping
# ---------------------------------------------------------------------------

class SeenStore:
    def __init__(self, out_dir: Path, persist: bool):
        self.path = out_dir / MANIFEST_NAME
        self.persist = persist
        self.lock = threading.Lock()
        self.shown: set[str] = set()      # persisted: URLs + hashes already shown to the user
        self.claimed: set[str] = set()    # this session only: content hashes already downloaded
        self.approved: dict[str, dict] = {}
        if persist and self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                self.shown = set(data.get("shown", []))
                self.approved = dict(data.get("approved", {}))
            except Exception as exc:  # corrupt manifest -> start clean, but keep a backup
                print(f"[curator] could not read {self.path.name} ({exc}); backing it up")
                shutil.copy2(self.path, self.path.with_suffix(".json.bak"))

    def is_known(self, *keys: str) -> bool:
        keys = [k for k in keys if k]
        with self.lock:
            return any(k in self.shown or k in self.claimed for k in keys)

    def claim(self, key: str) -> bool:
        """Atomically reserve a content hash. False if it was already seen/claimed."""
        with self.lock:
            if key in self.shown or key in self.claimed:
                return False
            self.claimed.add(key)
            return True

    def mark_shown(self, *keys: str) -> None:
        with self.lock:
            for k in keys:
                if k:
                    self.shown.add(k)
                    self.claimed.add(k)
            self._save()

    def record_approved(self, name: str, file_id: str, sha: str) -> None:
        with self.lock:
            self.approved[name] = {"fileIdentifier": file_id, "sha256": sha}
            self._save()

    def _save(self) -> None:
        if not self.persist:
            return
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"shown": sorted(self.shown), "approved": self.approved}),
                       encoding="utf-8")
        os.replace(tmp, self.path)


# ---------------------------------------------------------------------------
# Download (in memory) + preview-mesh construction
# ---------------------------------------------------------------------------

_GITHUB_BLOB = re.compile(r"https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$")


def to_download_url(file_id: str) -> str:
    m = _GITHUB_BLOB.match(file_id)
    if m:
        owner, repo, ref, path = m.groups()
        return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{quote(path, safe='/%')}"
    return file_id


def download_glb(session, url: str, max_bytes: int, headers=None):
    """Fetch a GLB into RAM. Returns bytes, or None if unavailable/too big/not a GLB."""
    import requests
    try:
        with session.get(url, headers=headers, stream=True, timeout=(10, 30)) as r:
            if r.status_code != 200:
                return None
            cl = r.headers.get("Content-Length")
            if cl and cl.isdigit() and int(cl) > max_bytes:
                return None
            buf = bytearray()
            for chunk in r.iter_content(1 << 16):
                buf.extend(chunk)
                if len(buf) > max_bytes:
                    return None
    except requests.RequestException:
        return None
    data = bytes(buf)
    # Git-LFS pointer files / HTML error pages don't start with the GLB magic.
    return data if data[:4] == b"glTF" else None


def _vertex_colors(mesh) -> np.ndarray:
    n = len(mesh.vertices)
    try:
        vis = mesh.visual
        if hasattr(vis, "to_color"):      # texture visuals -> per-vertex colours
            vis = vis.to_color()
        c = np.asarray(vis.vertex_colors, dtype=np.float32)
        if c.shape == (n, 4):
            return c / 255.0
    except Exception:
        pass
    return np.tile(np.array([0.72, 0.72, 0.78, 1.0], np.float32), (n, 1))


SAT_MIN = 0.25   # a surface counts as "colourful" above this HSV saturation...
VAL_MIN = 0.20   # ...and above this brightness (near-black isn't colourful)


def _colorful_mask(rgb: np.ndarray) -> np.ndarray:
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (sat > SAT_MIN) & (mx > VAL_MIN)


def _texture_colorfulness(mesh):
    """Share of opaque base-colour texels that are colourful, or None if untextured."""
    mat = getattr(mesh.visual, "material", None)
    img = getattr(mat, "baseColorTexture", None)
    if img is None:
        img = getattr(mat, "image", None)
    if img is None:
        return None
    try:
        arr = np.asarray(img.convert("RGBA").resize((64, 64)), dtype=np.float32) / 255.0
    except Exception:
        return None
    rgb = arr[..., :3]
    factor = getattr(mat, "baseColorFactor", None)
    if factor is not None:
        f = np.asarray(factor, np.float32)[:3]
        rgb = rgb * (f / 255.0 if f.max() > 1.0 else f)
    opaque = arr[..., 3] > 0.5
    if not opaque.any():
        return None
    return float(_colorful_mask(rgb)[opaque].mean())


def _mesh_colorfulness(mesh, vcolors: np.ndarray):
    """(surface area, fraction of that area that is colourful) for one mesh."""
    face_rgb = vcolors[np.asarray(mesh.faces)][:, :, :3].mean(axis=1)
    area = np.asarray(mesh.area_faces)
    total = float(area.sum())
    frac = float(area[_colorful_mask(face_rgb)].sum() / total) if total > 0 else 0.0
    tex = _texture_colorfulness(mesh)
    if tex is not None:                  # be lenient: take the better of the two estimates
        frac = max(frac, tex)
    return total, frac


def build_preview(glb: bytes, max_faces: int, min_color: float = 0.0):
    """GLB bytes -> (verts, faces, colors, colorfulness) for the viewer, or None.

    Returns None for empty/huge meshes and for meshes whose colourful surface share
    is below `min_color` (mostly white / grey / black models)."""
    import trimesh

    scene = trimesh.load(io.BytesIO(glb), file_type="glb", force="scene")
    total = sum(len(g.faces) for g in scene.geometry.values() if hasattr(g, "faces"))
    if total == 0 or total > max_faces:
        return None

    verts_l, faces_l, cols_l, offset = [], [], [], 0
    areas, fracs = [], []
    for m in scene.dump():  # list of meshes with scene-graph transforms applied
        if not hasattr(m, "faces") or len(m.faces) == 0:
            continue
        vc = _vertex_colors(m)
        area, frac = _mesh_colorfulness(m, vc)
        areas.append(area)
        fracs.append(frac)
        verts_l.append(np.asarray(m.vertices, np.float32))
        faces_l.append(np.asarray(m.faces, np.uint32) + offset)
        cols_l.append(vc)
        offset += len(m.vertices)
    if not verts_l:
        return None
    colorfulness = float(np.dot(areas, fracs) / sum(areas)) if sum(areas) > 0 else 0.0
    if colorfulness < min_color:
        return None

    verts = np.concatenate(verts_l)
    faces = np.concatenate(faces_l)
    colors = np.concatenate(cols_l)
    if not np.isfinite(verts).all():
        return None

    center = (verts.min(0) + verts.max(0)) / 2.0
    verts = verts - center
    radius = float(np.linalg.norm(verts, axis=1).max())
    if radius < 1e-9:
        return None
    verts = verts / radius
    # glTF is Y-up, the viewer is Z-up: rotate +90 deg about X (a proper rotation,
    # so triangle winding is preserved): (x, y, z) -> (x, -z, y)
    verts = np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], axis=1).astype(np.float32)
    return verts, faces, colors, colorfulness


# ---------------------------------------------------------------------------
# Prefetcher: Objaverse-XL annotations -> unique candidates -> in-RAM assets
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Objaverse++ candidates (--dataset pp)
# Objaverse++ is a quality-annotation layer over Objaverse v1: the annotation file
# says which objects are good, the GLBs themselves are hosted in allenai/objaverse.
# ---------------------------------------------------------------------------

HF_PP_URL = "https://huggingface.co/datasets/cindyxl/ObjaversePlusPlus/resolve/main/annotated_800k.json"
HF_PATHS_URL = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/object-paths.json.gz"
HF_GLB_BASE = "https://huggingface.co/datasets/allenai/objaverse/resolve/main/"
PP_FLAG_COLUMNS = ("is_single_color", "is_scene", "is_multi_object")


def _hf_headers(url: str):
    """Optional HF token (env HF_TOKEN) -- only ever sent to huggingface.co."""
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok and url.startswith("https://huggingface.co/") else None


def _cached_download(url: str, dest: Path, what: str) -> Path:
    import requests
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"[curator] downloading {what} (one time) -> {dest}")
    with requests.get(url, headers=_hf_headers(url), stream=True, timeout=(10, 60)) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _pp_to_frame(data, pd):
    """annotated_800k.json -> DataFrame with a UID column (accepts the common JSON layouts)."""
    if isinstance(data, dict) and "UID" not in data:
        first = next(iter(data.values()), None)
        if isinstance(first, dict):                       # {uid: {score:..., ...}}
            df = pd.DataFrame.from_dict(data, orient="index")
            if "UID" not in df.columns:
                df.insert(0, "UID", df.index.astype(str))
            return df.reset_index(drop=True)
    df = pd.DataFrame(data)                               # list of records / dict of columns
    if "UID" not in df.columns:
        raise ValueError(f"Objaverse++ annotations have no UID column (found: {list(df.columns)})")
    return df


def load_candidates_pp(a):
    """Objaverse++ candidates as a (fileIdentifier, source, sha256) frame, shuffled."""
    import gzip
    import pandas as pd

    cache = Path(os.path.expanduser(a.annotations_dir)) / "objaverse_pp"
    ann_path = _cached_download(HF_PP_URL, cache / "annotated_800k.json",
                                "Objaverse++ annotations (~240 MB)")
    paths_path = _cached_download(HF_PATHS_URL, cache / "object-paths.json.gz",
                                  "Objaverse object paths")
    with gzip.open(paths_path, "rb") as f:
        paths = json.load(f)                              # uid -> "glbs/000-036/<uid>.glb"
    with open(ann_path, "r", encoding="utf-8") as f:
        df = _pp_to_frame(json.load(f), pd)
    n_all = len(df)

    keep = pd.Series(True, index=df.index)
    if "score" in df.columns:                             # 0 low, 1 medium, 2 high, 3 superior
        keep &= pd.to_numeric(df["score"], errors="coerce") >= a.pp_min_score
    if not a.pp_keep_flagged:
        for col in PP_FLAG_COLUMNS:
            if col in df.columns:
                keep &= ~df[col].astype(str).str.lower().eq("true")
    df = df[keep]
    df = df[df["UID"].astype(str).isin(paths)]
    uid = df["UID"].astype(str)
    out = pd.DataFrame({
        "fileIdentifier": HF_GLB_BASE + uid.map(paths),
        "source": "objaverse++",
        "sha256": None,                                   # PP has no hashes; bytes are hashed on download
    })
    out = out.drop_duplicates("fileIdentifier").sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
    print(f"[curator] Objaverse++: {len(out):,} of {n_all:,} annotated objects pass the filters "
          f"(score >= {a.pp_min_score}{'' if a.pp_keep_flagged else ', no single-colour/scene/multi-object'})")
    return out


class Prefetcher:
    def __init__(self, args, seen: SeenStore):
        self.args = args
        self.seen = seen
        self.q: "queue.Queue[Asset]" = queue.Queue()
        self.slots = threading.BoundedSemaphore(args.prefetch)  # caps assets held ahead of the viewer
        self.stop = threading.Event()
        self.phase = "annotations"   # annotations | fetching | done | error
        self.error = ""
        self.tried = 0
        self.skipped = 0
        self._it = None
        self._it_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._alive = 0
        self._alive_lock = threading.Lock()

    def start(self) -> None:
        t = threading.Thread(target=self._boot, daemon=True)
        t.start()

    def get(self):
        try:
            asset = self.q.get_nowait()
        except queue.Empty:
            return None
        self.slots.release()
        return asset

    def buffered(self) -> int:
        return self.q.qsize()

    def status_text(self) -> str:
        if self.phase == "error":
            return f"ERROR: {self.error}"
        if self.phase == "annotations":
            return "Loading dataset annotations (first run downloads them)..."
        if self.phase == "done" and self.q.empty():
            return "No more unseen assets available."
        return f"Fetching next asset... (tried {self.tried}, skipped {self.skipped})"

    # -- internals ----------------------------------------------------------

    def _boot(self) -> None:
        try:
            df = self._load_candidates()
        except Exception as exc:
            traceback.print_exc()
            self.error = f"{type(exc).__name__}: {exc}"
            self.phase = "error"
            return
        self._it = df.itertuples(index=False, name=None)  # (fileIdentifier, source, sha256)
        self.phase = "fetching"
        for _ in range(self.args.workers):
            t = threading.Thread(target=self._worker, daemon=True)
            with self._alive_lock:
                self._alive += 1
            t.start()
            self._threads.append(t)

    def _load_candidates(self):
        if self.args.dataset == "pp":
            return load_candidates_pp(self.args)

        import objaverse.xl as oxl

        a = self.args
        df = oxl.get_annotations(download_dir=os.path.expanduser(a.annotations_dir))
        df = df[(df["fileType"].astype(str).str.lower() == "glb") & df["source"].isin(a.sources)]
        df = df[["fileIdentifier", "source", "sha256"]]
        df = df.drop_duplicates("fileIdentifier")
        df = df[~(df["sha256"].notna() & df.duplicated("sha256"))]   # keep NaN hashes
        df = df.sample(frac=1.0, random_state=a.seed).reset_index(drop=True)
        gc.collect()
        print(f"[curator] {len(df):,} unique candidate GLBs from {a.sources}")
        return df

    def _next_candidate(self):
        with self._it_lock:
            return next(self._it, None)

    def _worker(self) -> None:
        import requests
        session = requests.Session()
        session.headers["User-Agent"] = "objaverse-curator/1.0"
        try:
            while not self.stop.is_set():
                # Hold a buffer slot while we work on one asset.
                if not self.slots.acquire(timeout=0.5):
                    continue
                asset = None
                while asset is None and not self.stop.is_set():
                    cand = self._next_candidate()
                    if cand is None:
                        break
                    asset = self._try_candidate(session, *cand)
                if asset is None:
                    self.slots.release()
                    if not self.stop.is_set():
                        return          # candidates exhausted
                    continue
                self.q.put(asset)
        finally:
            with self._alive_lock:
                self._alive -= 1
                if self._alive == 0 and self.phase == "fetching":
                    self.phase = "done"

    def _try_candidate(self, session, file_id, source, sha):
        sha = sha if isinstance(sha, str) else ""
        self.tried += 1
        if self.seen.is_known(file_id, sha):
            self.skipped += 1
            return None
        url = to_download_url(file_id)
        glb = download_glb(session, url, int(self.args.max_mb * 1e6), _hf_headers(url))
        if glb is None:
            self.skipped += 1
            return None
        digest = hashlib.sha256(glb).hexdigest()
        if not self.seen.claim(digest):        # same bytes under another URL
            self.skipped += 1
            return None
        try:
            preview = build_preview(glb, self.args.max_faces, self.args.min_color)
        except Exception:
            preview = None
        if preview is None:
            self.skipped += 1
            return None
        verts, faces, colors, colorfulness = preview
        return Asset(file_id, sha, digest, source, glb, verts, faces, colors, colorfulness)


# ---------------------------------------------------------------------------
# Render manager: one Blender job at a time, GLB only ever touches a temp dir
# ---------------------------------------------------------------------------

def next_asset_index(out_dir: Path) -> int:
    nums = []
    for p in out_dir.iterdir():
        m = re.fullmatch(r"asset(\d+)", p.name)
        if m and p.is_dir():
            nums.append(int(m.group(1)))
    return max(nums, default=0) + 1


class RenderManager(threading.Thread):
    def __init__(self, args, blender: str, out_dir: Path, seen: SeenStore):
        super().__init__(daemon=True)
        self.args, self.blender, self.out_dir, self.seen = args, blender, out_dir, seen
        self.jobs: "queue.Queue[Asset | None]" = queue.Queue()
        self.lock = threading.Lock()
        self._pending = 0
        self.current_name = ""
        self.done = 0
        self.failed = 0
        self.cancelled = False
        self.proc: subprocess.Popen | None = None

    def submit(self, asset: Asset) -> None:
        with self.lock:
            self._pending += 1
        self.jobs.put(asset)

    def pending(self) -> int:
        with self.lock:
            return self._pending

    def status_text(self) -> str:
        with self.lock:
            pend, cur = self._pending, self.current_name
        head = f"rendering {cur} ({pend - 1} queued)" if cur else "render idle"
        return f"{head} | done {self.done}, failed {self.failed}"

    def cancel_all(self) -> None:
        self.cancelled = True
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()

    def run(self) -> None:
        while True:
            asset = self.jobs.get()
            if asset is None:
                return
            try:
                if not self.cancelled:
                    self._render(asset)
            except Exception:
                traceback.print_exc()
                self.failed += 1
            finally:
                asset.free()
                with self.lock:
                    self._pending -= 1
                    self.current_name = ""

    def _render(self, asset: Asset) -> None:
        n = next_asset_index(self.out_dir)
        name = f"asset{n}"
        with self.lock:
            self.current_name = name
        final = self.out_dir / name
        work = self.out_dir / f"{TMP_PREFIX}{name}"
        shutil.rmtree(work, ignore_errors=True)
        tail = collections.deque(maxlen=40)

        # Blender's glTF importer needs a path -> temp folder, wiped right after.
        with tempfile.TemporaryDirectory(prefix="objxl_") as td:
            glb_path = Path(td) / "asset.glb"
            glb_path.write_bytes(asset.glb)
            cmd = [
                self.blender, "--background", "--python", str(RENDER_SCRIPT), "--",
                "--mesh", str(glb_path), "--out_dir", str(work),
                "--n_views", str(self.args.n_views),
                "--resolution", str(self.args.resolution),
                "--engine", self.args.engine,
            ]
            if getattr(self.args, "curves", False):
                cmd += ["--curves", "--hires_res", str(max(0, int(getattr(self.args, "hires_res", 0))))]
                if int(getattr(self.args, "hires_res", 0)) > 0:
                    cmd += ["--hires_gzc"]          # one hr.gzc per asset, built in RAM (needs zstandard in Blender's Python)
            print(f"[curator] rendering {name} ...")
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                         text=True, errors="replace")
            for line in self.proc.stdout:
                line = line.rstrip()
                tail.append(line)
                if line.startswith("[blender_render_asset]") and "debug" not in line:
                    print("   ", line)
            rc = self.proc.wait()
            self.proc = None

        n_poses = len(list(work.glob("view_*_pose.json"))) if work.exists() else 0
        if rc == 0 and n_poses == self.args.n_views:
            os.replace(work, final)
            self.seen.record_approved(name, asset.file_id, asset.digest)
            self.done += 1
            print(f"[curator] {name} done -> {final}")
            if getattr(self.args, "curves", False):
                try:
                    rep = json.loads((final / "curves_report.json").read_text(encoding="utf-8"))
                    if rep.get("ok"):
                        print(f"[curator] {name} curves: gate PASS ({rep.get('n_static_segments', 0)} static segments)")
                    else:
                        why = rep.get("error", "").strip().splitlines()[-1:] or rep.get("flags", [])
                        print(f"[curator] {name} curves: gate FAIL, the trainer will exclude it from Fu7Functest: {why}")
                except Exception as exc:
                    print(f"[curator] {name} curves: no report ({exc}); render kept")
        else:
            shutil.rmtree(work, ignore_errors=True)
            self.failed += 1
            print(f"[curator] {name} FAILED (exit {rc}, {n_poses}/{self.args.n_views} views). "
                  f"Last Blender output:\n  " + "\n  ".join(tail))


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

def run_gui(args, seen: SeenStore, prefetch: Prefetcher, renderer: RenderManager) -> int:
    from PyQt6 import QtCore, QtGui, QtWidgets          # import Qt before pyqtgraph
    import pyqtgraph as pg
    import pyqtgraph.opengl as gl

    class Window(QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle("Objaverse-XL curator")
            self.resize(1000, 820)
            self.current: Asset | None = None
            self.held: Asset | None = None   # last approved asset, not yet sent to the renderer
            self.item = None
            self.n_ok = 0
            self.n_no = 0
            self.waiting_to_quit = False
            self.force_close = False

            self.info = QtWidgets.QLabel("Loading...")
            self.info.setWordWrap(True)
            self.view = gl.GLViewWidget()
            self.view.setBackgroundColor((24, 24, 30))
            self.reset_camera()

            self.btn_no = QtWidgets.QPushButton("Reject  (R / \u2190)")
            self.btn_ok = QtWidgets.QPushButton("Approve  (A / \u2192)")
            self.btn_undo = QtWidgets.QPushButton("Undo last approve  (U)")
            for b, color in ((self.btn_no, "#b3402f"), (self.btn_ok, "#2f8f4e"),
                             (self.btn_undo, "#8a6d1f")):
                b.setMinimumHeight(48)
                b.setStyleSheet(f"QPushButton {{ background:{color}; color:white; font-size:16px;"
                                f" border-radius:6px; }} QPushButton:disabled {{ background:#555; }}")
            self.btn_no.clicked.connect(self.reject)
            self.btn_ok.clicked.connect(self.approve)
            self.btn_undo.clicked.connect(self.undo_last)
            self.status = QtWidgets.QLabel("")
            self.status.setStyleSheet("color:#888;")

            row = QtWidgets.QHBoxLayout()
            row.addWidget(self.btn_no)
            row.addWidget(self.btn_undo)
            row.addWidget(self.btn_ok)
            lay = QtWidgets.QVBoxLayout()
            lay.addWidget(self.info)
            lay.addWidget(self.view, 1)
            lay.addLayout(row)
            lay.addWidget(self.status)
            root = QtWidgets.QWidget()
            root.setLayout(lay)
            self.setCentralWidget(root)

            for keys, fn in ((("A", "Right"), self.approve), (("R", "Left"), self.reject),
                             (("U", "Backspace"), self.undo_last)):
                for k in keys:
                    sc = QtGui.QShortcut(QtGui.QKeySequence(k), self)
                    sc.activated.connect(fn)

            self.set_buttons(False)
            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self.tick)
            self.timer.start(120)

        # -- viewport -------------------------------------------------------
        def reset_camera(self):
            self.view.opts["center"] = pg.Vector(0, 0, 0)
            self.view.setCameraPosition(distance=3.2, elevation=20, azimuth=45)

        def clear_view(self):
            if self.item is not None:
                self.view.removeItem(self.item)
                self.item = None

        def show_asset(self, asset: Asset):
            self.clear_view()
            md = gl.MeshData(vertexes=asset.verts, faces=asset.faces.astype(np.int64),
                             vertexColors=asset.colors)
            self.item = gl.GLMeshItem(meshdata=md, smooth=False, shader="shaded",
                                      drawEdges=False, glOptions="opaque")
            self.view.addItem(self.item)
            self.reset_camera()
            self.current = asset
            seen.mark_shown(asset.digest, asset.sha256_ann, asset.file_id)   # never shown again
            name = asset.file_id.rsplit("/", 1)[-1]
            self.info.setText(f"<b>{name}</b> &nbsp; [{asset.source}] &nbsp; "
                              f"{asset.n_faces:,} faces, {asset.size_mb:.1f} MB, "
                              f"{asset.colorfulness:.0%} colourful<br>"
                              f"<span style='color:#888'>{asset.file_id}</span>")
            self.set_buttons(True)

        def set_buttons(self, on: bool):
            self.btn_ok.setEnabled(on)
            self.btn_no.setEnabled(on)
            self.refresh_undo()

        # -- decisions ------------------------------------------------------
        def approve(self):
            if self.current is None or self.waiting_to_quit:
                return
            asset, self.current = self.current, None
            self.clear_view()
            self.flush_held()               # previous approval is now final -> send it to the renderer
            self.held = asset               # this one waits until the next asset is decided
            self.set_buttons(False)
            self.n_ok += 1
            self.info.setText("Loading next asset...")

        def reject(self):
            if self.current is None or self.waiting_to_quit:
                return
            asset, self.current = self.current, None
            self.clear_view()
            self.flush_held()               # previous approval is now final -> send it to the renderer
            self.set_buttons(False)
            self.n_no += 1
            asset.free()                    # erased from memory
            del asset
            gc.collect()
            self.info.setText("Loading next asset...")

        def flush_held(self):
            if self.held is not None:
                asset, self.held = self.held, None
                renderer.submit(asset)      # renderer owns it now (and frees it afterwards)

        def refresh_undo(self):
            self.btn_undo.setEnabled(self.held is not None and not self.waiting_to_quit)

        def undo_last(self):
            """Reject the last approved asset (only possible before it reaches the renderer)."""
            if self.held is None or self.waiting_to_quit:
                return
            asset, self.held = self.held, None
            asset.free()                    # erased from memory, never rendered
            del asset
            gc.collect()
            self.n_ok -= 1
            self.n_no += 1
            self.refresh_undo()

        # -- main loop ------------------------------------------------------
        def tick(self):
            if self.waiting_to_quit and renderer.pending() == 0:
                self.force_close = True
                self.close()
                return
            if self.current is None and not self.waiting_to_quit:
                nxt = prefetch.get()
                if nxt is not None:
                    self.show_asset(nxt)
            # Nothing left to review -> the held approval can't be followed by another
            # asset, so send it now.
            if (self.current is None and self.held is not None and prefetch.buffered() == 0
                    and prefetch.phase in ("done", "error")):
                self.flush_held()
                self.refresh_undo()
            parts = []
            if self.current is None and not self.waiting_to_quit:
                parts.append(prefetch.status_text())
            parts.append(f"approved {self.n_ok} | rejected {self.n_no}"
                         + (" | last approve on hold (U = undo)" if self.held is not None else ""))
            parts.append(f"buffered {prefetch.buffered()}")
            parts.append(renderer.status_text())
            self.status.setText("   \u2022   ".join(parts))

        def closeEvent(self, ev):
            if self.force_close:
                prefetch.stop.set()
                ev.accept()
                return
            pending = renderer.pending() + (1 if self.held is not None else 0)
            if pending == 0:
                prefetch.stop.set()
                ev.accept()
                return
            box = QtWidgets.QMessageBox(self)
            box.setWindowTitle("Renders in progress")
            box.setText(f"{pending} approved asset(s) are still waiting or rendering.")
            wait = box.addButton("Finish renders, then quit", QtWidgets.QMessageBox.ButtonRole.AcceptRole)
            drop = box.addButton("Discard & quit now", QtWidgets.QMessageBox.ButtonRole.DestructiveRole)
            box.addButton("Keep reviewing", QtWidgets.QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked is wait:
                self.flush_held()           # quitting makes the last approval final
                self.waiting_to_quit = True
                self.set_buttons(False)
                self.clear_view()
                self.info.setText("Finishing renders, the window will close when they're done...")
                ev.ignore()
            elif clicked is drop:
                if self.held is not None:
                    self.held.free()
                    self.held = None
                renderer.cancel_all()
                prefetch.stop.set()
                ev.accept()
            else:
                ev.ignore()

    app = QtWidgets.QApplication(sys.argv)
    win = Window()
    win.show()
    return app.exec()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def find_blender(cli_value):
    for cand in (cli_value, os.environ.get("BLENDER_EXE"), r"D:\3D\blender.exe",
                 shutil.which("blender")):
        if cand and Path(cand).exists():
            return str(cand)
    raise SystemExit("Blender not found. Pass --blender <path to blender.exe> "
                     "or set the BLENDER_EXE environment variable.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                   help="Where renders go (created on first launch). Default: ./assets2")
    p.add_argument("--blender", default=None, help="Path to blender.exe (default: BLENDER_EXE, D:\\3D\\blender.exe, PATH)")
    p.add_argument("--dataset", choices=["xl", "pp"], default="xl",
                   help="Where to draw GLBs from: xl = Objaverse-XL (default), "
                        "pp = Objaverse++ (quality-filtered Objaverse v1)")
    p.add_argument("--pp-min-score", type=int, default=2, choices=[0, 1, 2, 3],
                   help="[pp] minimum quality score: 0 low, 1 medium, 2 high, 3 superior")
    p.add_argument("--pp-keep-flagged", action="store_true",
                   help="[pp] don't drop objects flagged single-colour / scene / multi-object")
    p.add_argument("--sources", nargs="+", default=["github", "smithsonian"],
                   help="[xl] Objaverse-XL sources to draw GLBs from")
    p.add_argument("--n-views", type=int, default=120)
    p.add_argument("--resolution", type=int, default=256)
    p.add_argument("--engine", choices=["eevee", "cycles"], default="eevee")
    p.add_argument("--curves", action=argparse.BooleanOptionalAction, default=True,
                   help="Also export the Fu7Functest / Co6Funcnet data (curves.npz, curves_report.json) with every render "
                        "(needs curve_export.py next to blender_render_asset.py). --no-curves restores the old output.")
    p.add_argument("--hires-res", type=int, default=1024,
                   help="With --curves: second pass per view at this resolution (view_XX_hr.npz, used for curve visibility and "
                        "the alignment gate; also the 1024 px mask/depth pack of M4/M5). 0 = off. Roughly doubles the render time.")
    p.add_argument("--prefetch", type=int, default=3, help="Assets kept ready in RAM ahead of the viewer")
    p.add_argument("--workers", type=int, default=4, help="Parallel download threads")
    p.add_argument("--max-mb", type=float, default=50.0, help="Skip GLBs larger than this")
    p.add_argument("--max-faces", type=int, default=400_000, help="Skip meshes with more faces than this")
    p.add_argument("--min-color", type=float, default=0.30,
                   help="Skip models where less than this share (0-1) of the surface is colourful, "
                        "i.e. mostly white/grey/black ones. 0 disables the filter.")
    p.add_argument("--seed", type=int, default=None, help="Shuffle seed (default: random each launch)")
    p.add_argument("--annotations-dir", default="~/.objaverse", help="Cache folder for the annotation table")
    p.add_argument("--no-persist", action="store_true", help="Don't remember shown objects across launches")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not RENDER_SCRIPT.exists():
        raise SystemExit(f"Missing {RENDER_SCRIPT}")
    blender = find_blender(args.blender)

    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)       # assets2 is created on first launch
    for leftover in out_dir.glob(f"{TMP_PREFIX}*"):  # partial renders from a crashed run
        shutil.rmtree(leftover, ignore_errors=True)

    seen = SeenStore(out_dir, persist=not args.no_persist)
    prefetch = Prefetcher(args, seen)
    renderer = RenderManager(args, blender, out_dir, seen)
    prefetch.start()
    renderer.start()
    print(f"[curator] blender: {blender}\n[curator] output: {out_dir} "
          f"(next asset: asset{next_asset_index(out_dir)})")
    return run_gui(args, seen, prefetch, renderer)


if __name__ == "__main__":
    sys.exit(main())
