//! Fu7Functest on the GPU: the curve-only pilot of Co6Funcnet (`train_fu7functest.py`).
//!
//! The model does not draw pixels. Its input is a fixed-size set of POINTS sampled along the visible curves of the K source views
//! (+ optionally the static 3D skeleton of the asset). Per frame:
//!
//!   1. the shared warp stages run as for every other model (clear, splat, close holes, min over K) and leave the warped TARGET depth `d0`;
//!   2. `k_fu7_features` projects every curve point through the target camera, looks it up in `d0` (visibility test) and builds the
//!      23 features of one point, exactly like `build_inputs` in the training script;
//!   3. the TensorRT engine (point MLP + coarse-grid conv context + head) returns per point a gate residual `dl` and a 2D offset `off`;
//!   4. `k_fu7_draw` keeps the points whose gate is positive, moves them by the offset and draws them as anti-aliased curve segments on a
//!      dark canvas: contours white, creases orange, material boundaries cyan. Together they outline the object's silhouette and edges.
//!
//! Fu8Curves (`train_fu8curves.py`, arch "fu8") runs through the same module: same input features, same point head (it keeps the static
//! creases and material boundaries as gated points), plus four more engine outputs, the curve SLOTS of a set decoder: `ps` / `ys` (closed
//! silhouette loops, type 0) and `pi` / `yi` (open interior curves, type 3), each a presence logit and `samples` points of the slot's B-spline
//! (the network evaluates the spline basis). `k_fu8_curve_draw` draws the slots whose presence logit is positive; `k_fu7_draw` then leaves the
//! contour / interior points alone (`cm` = 1). Everything else (point files, features, display modes) is shared with Fu7Functest.
//!
//! The per-asset point sets are NOT computed here: `tools/export_fu7.py` bakes them (same resampling as training) into
//! `<engine folder>/fu7_points/<asset>.fu7pts`, and this module uploads one file per asset into buffers that are allocated once, so an
//! asset switch never invalidates the CUDA graph.
//!
//! File format `.fu7pts` (little endian): "FU7P", u32 version (1), u32 n_views, u32 pts, u32 skel_pts, i32 view_ids[n_views], then
//! pos f32[n,P,3], tan f32[n,P,3], typ u8[n,P], vis u8[n,P], corner u8[n,P], valid u8[n,P], cid i32[n,P],
//! sk_pos f32[Psk,3], sk_tan f32[Psk,3], sk_typ u8[Psk], sk_valid u8[Psk], sk_cid i32[Psk]. Views are in the order of the `.gzc` cache.
use super::{cfg1d, dp};
use crate::trt::Engine;
use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{result, sys, CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg};
use serde::Deserialize;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// features per point (see `build_inputs` in train_fu7functest.py): 4 curve types (contour, crease, material, interior) since 24 features
pub const F_IN: usize = 24;
const MAGIC: &[u8; 4] = b"FU7P";
/// canvas colour 0x00RRGGBB (the top byte is the draw priority while a frame is being drawn)
const BG: u32 = 0x0010_1418;

/// The `fu7` section of `<engine>.meta.json`, written by tools/export_fu7.py.
#[derive(Deserialize, Clone, Debug)]
pub struct Fu7Meta {
    /// folder with the baked `.fu7pts` files, relative to the engine's folder
    pub points_dir: String,
    /// points sampled per source view / skeleton, and the strides the network sees them with
    pub pts: usize,
    pub src_stride: usize,
    pub skel_pts: usize,
    pub skel_stride: usize,
    /// "A" (per-view curves only) or "B" (+ the static 3D skeleton as one more source)
    pub variant: String,
    #[serde(default)]
    pub grid: usize,
    #[serde(default)]
    pub max_off: f64,
    /// points per frame the engine was exported for: K * per_view() [+ n_skel()]
    pub n_points: usize,
    /// Fu8Curves only: silhouette slots (closed loops), interior slots (open curves) and samples drawn along every slot
    #[serde(default)]
    pub n_sil: usize,
    #[serde(default)]
    pub n_int: usize,
    #[serde(default)]
    pub samples: usize,
}

impl Fu7Meta {
    /// points per source view that reach the network
    pub fn per_view(&self) -> usize {
        (self.pts + self.src_stride - 1) / self.src_stride
    }
    /// skeleton points that reach the network (0 for variant A)
    pub fn n_skel(&self) -> usize {
        if self.variant == "B" { (self.skel_pts + self.skel_stride - 1) / self.skel_stride } else { 0 }
    }
}

/// One asset's baked curve points, parsed and checked, waiting to be uploaded.
pub struct Fu7Points {
    n: usize,
    pos: Vec<f32>,
    tg: Vec<f32>,
    typ: Vec<u8>,
    vis: Vec<u8>,
    cor: Vec<u8>,
    val: Vec<u8>,
    cid: Vec<i32>,
    sk_pos: Vec<f32>,
    sk_tg: Vec<f32>,
    sk_typ: Vec<u8>,
    sk_val: Vec<u8>,
    sk_cid: Vec<i32>,
}

struct Rd<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.o.checked_add(n).filter(|e| *e <= self.b.len()).ok_or_else(|| anyhow!("the file is truncated"))?;
        let s = &self.b[self.o..end];
        self.o = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>> {
        Ok(self.take(n * 4)?.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn i32s(&mut self, n: usize) -> Result<Vec<i32>> {
        Ok(self.take(n * 4)?.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn u8s(&mut self, n: usize) -> Result<Vec<u8>> {
        Ok(self.take(n)?.to_vec())
    }
}

struct Ptrs {
    pos: u64, tg: u64, typ: u64, vis: u64, cor: u64, val: u64, cid: u64,
    sk_pos: u64, sk_tg: u64, sk_typ: u64, sk_val: u64, sk_cid: u64,
    x: u64, xy16: u64, valid16: u64, xy32: u64, flags: u64, cidn: u64, dl: u64, off: u64,
    gt_xy: u64, gt_flags: u64, gt_cid: u64,
    /// Fu8Curves slot outputs (presence logits and samples) of the silhouette and the interior family
    c_ps: u64, c_ys: u64, c_pi: u64, c_yi: u64,
}

#[allow(dead_code)] // the slices keep the device buffers alive; kernels use the cached raw pointers
pub struct Fu7Gpu {
    meta: Fu7Meta,
    k: usize,
    ps: usize,
    qs: usize,
    n: usize,
    f_feat: CudaFunction,
    f_draw: CudaFunction,
    f_fin: CudaFunction,
    f_fill: CudaFunction,
    f_gt_prep: CudaFunction,
    f_gt_draw: CudaFunction,
    f_curve: CudaFunction,
    /// 1 = Fu8Curves (curve slots; contour / interior points are not drawn from the point head), 0 = Fu7Functest
    cm: i32,
    names: HashSet<String>,
    dir: PathBuf,
    /// the host copy of the asset that was uploaded last (kept alive until its async copies are done)
    cur: Option<Fu7Points>,
    pos: CudaSlice<f32>, tg: CudaSlice<f32>, typ: CudaSlice<u8>, vis: CudaSlice<u8>, cor: CudaSlice<u8>, val: CudaSlice<u8>, cid: CudaSlice<i32>,
    sk_pos: CudaSlice<f32>, sk_tg: CudaSlice<f32>, sk_typ: CudaSlice<u8>, sk_val: CudaSlice<u8>, sk_cid: CudaSlice<i32>,
    x: CudaSlice<u16>, xy16: CudaSlice<u16>, valid16: CudaSlice<u16>, xy32: CudaSlice<f32>, flags: CudaSlice<u32>, cidn: CudaSlice<i32>,
    dl: CudaSlice<u16>, off: CudaSlice<u16>,
    /// the snapped view's own visible curves in the target frame (the "original" of the compare / error views)
    gt_xy: CudaSlice<f32>, gt_flags: CudaSlice<u32>, gt_cid: CudaSlice<i32>,
    /// Fu8Curves slot outputs (1 element each for Fu7Functest)
    cps: CudaSlice<u16>, cys: CudaSlice<u16>, cpi: CudaSlice<u16>, cyi: CudaSlice<u16>,
    p: Ptrs,
}

fn scan(dir: &Path) -> HashSet<String> {
    let mut s = HashSet::new();
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().map_or(false, |x| x == "fu7pts") {
                if let Some(stem) = p.file_stem() {
                    s.insert(stem.to_string_lossy().into_owned());
                }
            }
        }
    }
    s
}

impl Fu7Gpu {
    /// `k` source views per frame, `max_views` = views of the largest asset (the buffers are sized once), `dir` = folder of the `.fu7pts` files.
    /// `curves` = Fu8Curves (the engine also returns the curve slots described in the module comment).
    pub fn new(st: &Arc<CudaStream>, module: &Arc<CudaModule>, meta: &Fu7Meta, k: usize, max_views: usize, dir: &Path, curves: bool) -> Result<Self> {
        if meta.pts == 0 || meta.src_stride == 0 || meta.skel_stride == 0 {
            bail!("the fu7 section of the meta file has a zero point count or stride; re-export the checkpoint");
        }
        if curves && (meta.n_sil == 0 || meta.n_int == 0 || meta.samples < 2) {
            bail!("the meta file says arch 'fu8' but its fu7 section has n_sil={} n_int={} samples={}; re-export the checkpoint with tools/export_fu8.py", meta.n_sil, meta.n_int, meta.samples);
        }
        let (ps, qs) = (meta.per_view(), meta.n_skel());
        let n = k * ps + qs;
        if n != meta.n_points {
            bail!("the meta file says the network takes {} points but pts={} stride={} K={k} variant {} gives {n}; re-export the checkpoint",
                  meta.n_points, meta.pts, meta.src_stride, meta.variant);
        }
        let f = |name: &str| module.load_function(name).map_err(|e| anyhow!("kernel {name}: {e:?}"));
        let (f_feat, f_draw, f_fin, f_fill) = (f("k_fu7_features")?, f("k_fu7_draw")?, f("k_fu7_finish")?, f("k_fill_u32")?);
        let (f_gt_prep, f_gt_draw) = (f("k_fu7_gt_prep")?, f("k_fu7_gt_draw")?);
        let f_curve = f("k_fu8_curve_draw")?;
        let names = scan(dir);
        if names.is_empty() {
            bail!("no .fu7pts files in {} (tools/export_fu7.py bakes them next to the ONNX file; re-export the checkpoint)", dir.display());
        }
        let cap = max_views.max(1) * meta.pts;
        let psk = meta.skel_pts.max(1);
        let pos = st.alloc_zeros::<f32>(cap * 3)?;
        let tg = st.alloc_zeros::<f32>(cap * 3)?;
        let typ = st.alloc_zeros::<u8>(cap)?;
        let vis = st.alloc_zeros::<u8>(cap)?;
        let cor = st.alloc_zeros::<u8>(cap)?;
        let val = st.alloc_zeros::<u8>(cap)?;
        let cid = st.alloc_zeros::<i32>(cap)?;
        let sk_pos = st.alloc_zeros::<f32>(psk * 3)?;
        let sk_tg = st.alloc_zeros::<f32>(psk * 3)?;
        let sk_typ = st.alloc_zeros::<u8>(psk)?;
        let sk_val = st.alloc_zeros::<u8>(psk)?;
        let sk_cid = st.alloc_zeros::<i32>(psk)?;
        let x = st.alloc_zeros::<u16>(n * F_IN)?;
        let xy16 = st.alloc_zeros::<u16>(n * 2)?;
        let valid16 = st.alloc_zeros::<u16>(n)?;
        let xy32 = st.alloc_zeros::<f32>(n * 2)?;
        let flags = st.alloc_zeros::<u32>(n)?;
        let cidn = st.alloc_zeros::<i32>(n)?;
        let dl = st.alloc_zeros::<u16>(n)?;
        let off = st.alloc_zeros::<u16>(n * 2)?;
        let gt_xy = st.alloc_zeros::<f32>(meta.pts * 2)?;
        let gt_flags = st.alloc_zeros::<u32>(meta.pts)?;
        let gt_cid = st.alloc_zeros::<i32>(meta.pts)?;
        let (js, ji, tn) = if curves { (meta.n_sil, meta.n_int, meta.samples) } else { (0, 0, 0) };
        let cps = st.alloc_zeros::<u16>(js.max(1))?;
        let cys = st.alloc_zeros::<u16>((js * tn * 3).max(1))?;
        let cpi = st.alloc_zeros::<u16>(ji.max(1))?;
        let cyi = st.alloc_zeros::<u16>((ji * tn * 3).max(1))?;
        let p = Ptrs {
            pos: dp(&pos, st), tg: dp(&tg, st), typ: dp(&typ, st), vis: dp(&vis, st), cor: dp(&cor, st), val: dp(&val, st), cid: dp(&cid, st),
            sk_pos: dp(&sk_pos, st), sk_tg: dp(&sk_tg, st), sk_typ: dp(&sk_typ, st), sk_val: dp(&sk_val, st), sk_cid: dp(&sk_cid, st),
            x: dp(&x, st), xy16: dp(&xy16, st), valid16: dp(&valid16, st), xy32: dp(&xy32, st), flags: dp(&flags, st), cidn: dp(&cidn, st),
            dl: dp(&dl, st), off: dp(&off, st),
            gt_xy: dp(&gt_xy, st), gt_flags: dp(&gt_flags, st), gt_cid: dp(&gt_cid, st),
            c_ps: dp(&cps, st), c_ys: dp(&cys, st), c_pi: dp(&cpi, st), c_yi: dp(&cyi, st),
        };
        if curves {
            println!("[fu8] Fu8Curves variant {}: {n} points per frame ({k} x {ps}{}), {js} silhouette + {ji} interior curve slots x {tn} samples, baked curve points for {} assets in {}",
                     meta.variant, if qs > 0 { format!(" + {qs} skeleton") } else { String::new() }, names.len(), dir.display());
        } else {
            println!("[fu7] Fu7Functest variant {}: {n} points per frame ({k} x {ps}{}), baked curve points for {} assets in {}",
                     meta.variant, if qs > 0 { format!(" + {qs} skeleton") } else { String::new() }, names.len(), dir.display());
        }
        Ok(Self {
            meta: meta.clone(), k, ps, qs, n, f_feat, f_draw, f_fin, f_fill, f_gt_prep, f_gt_draw, f_curve, cm: curves as i32, names, dir: dir.to_path_buf(), cur: None,
            pos, tg, typ, vis, cor, val, cid, sk_pos, sk_tg, sk_typ, sk_val, sk_cid,
            x, xy16, valid16, xy32, flags, cidn, dl, off, gt_xy, gt_flags, gt_cid, cps, cys, cpi, cyi, p,
        })
    }

    /// points per frame the network takes
    pub fn n_points(&self) -> usize {
        self.n
    }

    /// Is there a baked point set for this asset? (Assets whose curves failed the alignment gate have none; they cannot be shown.)
    pub fn has_points(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    /// Reads and checks `<dir>/<name>.fu7pts` against the asset's views. No GPU work, so a failure leaves the previous asset intact.
    pub fn read_points(&self, name: &str, view_ids: &[i64], max_views: usize) -> Result<Fu7Points> {
        let path = self.dir.join(format!("{name}.fu7pts"));
        let bytes = std::fs::read(&path).with_context(|| {
            format!("no baked curve points for asset {name} ({}): Fu7Functest only knows assets whose curves passed the alignment gate; re-export to bake them", path.display())
        })?;
        let mut r = Rd { b: &bytes, o: 0 };
        if r.take(4)? != MAGIC {
            bail!("{}: not a .fu7pts file", path.display());
        }
        let version = r.u32()?;
        if version != 1 {
            bail!("{}: format version {version}, this build reads version 1", path.display());
        }
        let (n, pts, psk) = (r.u32()? as usize, r.u32()? as usize, r.u32()? as usize);
        if pts != self.meta.pts || psk != self.meta.skel_pts {
            bail!("{}: baked with pts={pts} skel_pts={psk} but the engine was exported for pts={} skel_pts={}; re-export", path.display(), self.meta.pts, self.meta.skel_pts);
        }
        if n != view_ids.len() {
            bail!("{}: {n} views but the asset has {} (the .gzc cache and the baked curves disagree; re-export or rebuild the cache)", path.display(), view_ids.len());
        }
        if n > max_views {
            bail!("{}: {n} views exceed the {max_views} the buffers were sized for", path.display());
        }
        let ids = r.i32s(n)?;
        if let Some(i) = ids.iter().zip(view_ids).position(|(a, b)| *a as i64 != *b) {
            bail!("{}: view {i} is dataset view {} here but {} in the .gzc cache (different calibration filter?); re-export", path.display(), ids[i], view_ids[i]);
        }
        let np = n * pts;
        Ok(Fu7Points {
            n,
            pos: r.f32s(np * 3)?,
            tg: r.f32s(np * 3)?,
            typ: r.u8s(np)?,
            vis: r.u8s(np)?,
            cor: r.u8s(np)?,
            val: r.u8s(np)?,
            cid: r.i32s(np)?,
            sk_pos: r.f32s(psk * 3)?,
            sk_tg: r.f32s(psk * 3)?,
            sk_typ: r.u8s(psk)?,
            sk_val: r.u8s(psk)?,
            sk_cid: r.i32s(psk)?,
        })
    }

    /// Queues the upload of a parsed point set. The caller synchronises the stream afterwards (`Pipeline::load_asset` does).
    pub fn upload(&mut self, pts: Fu7Points, cu: sys::CUstream) -> Result<()> {
        let _ = pts.n;
        unsafe {
            result::memcpy_htod_async(self.p.pos, &pts.pos, cu)?;
            result::memcpy_htod_async(self.p.tg, &pts.tg, cu)?;
            result::memcpy_htod_async(self.p.typ, &pts.typ, cu)?;
            result::memcpy_htod_async(self.p.vis, &pts.vis, cu)?;
            result::memcpy_htod_async(self.p.cor, &pts.cor, cu)?;
            result::memcpy_htod_async(self.p.val, &pts.val, cu)?;
            result::memcpy_htod_async(self.p.cid, &pts.cid, cu)?;
            result::memcpy_htod_async(self.p.sk_pos, &pts.sk_pos, cu)?;
            result::memcpy_htod_async(self.p.sk_tg, &pts.sk_tg, cu)?;
            result::memcpy_htod_async(self.p.sk_typ, &pts.sk_typ, cu)?;
            result::memcpy_htod_async(self.p.sk_val, &pts.sk_val, cu)?;
            result::memcpy_htod_async(self.p.sk_cid, &pts.sk_cid, cu)?;
        }
        self.cur = Some(pts);
        Ok(())
    }

    /// Checks the engine's tensors against what this model needs and binds the shared buffers.
    pub fn check_and_bind(&self, e: &Engine, path: &Path) -> Result<()> {
        let n = self.n as i64;
        let want = |name: &str, dims: &[i64]| -> Result<()> {
            let d = e.find(name)?;
            if d.dims != dims || d.dtype != 1 {
                bail!("engine {} tensor '{name}' is {:?} dtype {} but Fu7Functest needs {:?} fp16 for {} points; re-export it", path.display(), d.dims, d.dtype, dims, self.n);
            }
            Ok(())
        };
        want("x", &[1, n, F_IN as i64])?;
        want("xy", &[1, n, 2])?;
        want("valid", &[1, n])?;
        want("dl", &[1, n])?;
        want("off", &[1, n, 2])?;
        for (name, ptr) in [("x", self.p.x), ("xy", self.p.xy16), ("valid", self.p.valid16), ("dl", self.p.dl), ("off", self.p.off)] {
            e.set_addr(name, ptr)?;
        }
        if self.cm != 0 {
            // Fu8Curves: the slot outputs of the set decoder
            let (js, ji, tn) = (self.meta.n_sil as i64, self.meta.n_int as i64, self.meta.samples as i64);
            want("ps", &[1, js])?;
            want("ys", &[1, js, tn, 3])?;
            want("pi", &[1, ji])?;
            want("yi", &[1, ji, tn, 3])?;
            for (name, ptr) in [("ps", self.p.c_ps), ("ys", self.p.c_ys), ("pi", self.p.c_pi), ("yi", self.p.c_yi)] {
                e.set_addr(name, ptr)?;
            }
        }
        Ok(())
    }

    /// Stage 1 (before the network): project the curve points through the target camera, test their visibility against the warped depth
    /// `d0` (w x w, 0 = hole) and write the network inputs plus the per-point state the draw kernel needs.
    pub fn features(&self, st: &Arc<CudaStream>, params: u64, vpos: u64, vrot: u64, d0: u64, w: usize, h_full: f32, vis_tol: f32) -> Result<()> {
        let (k, pp, s, ps, qs, qq, wi) = (self.k as i32, self.meta.pts as i32, self.meta.src_stride as i32, self.ps as i32, self.qs as i32, self.meta.skel_stride as i32, w as i32);
        let p = &self.p;
        let mut b = st.launch_builder(&self.f_feat);
        b.arg(&params).arg(&vpos).arg(&vrot)
            .arg(&p.pos).arg(&p.tg).arg(&p.typ).arg(&p.vis).arg(&p.cor).arg(&p.val).arg(&p.cid)
            .arg(&p.sk_pos).arg(&p.sk_tg).arg(&p.sk_typ).arg(&p.sk_val).arg(&p.sk_cid)
            .arg(&d0)
            .arg(&p.x).arg(&p.xy16).arg(&p.valid16).arg(&p.xy32).arg(&p.flags).arg(&p.cidn)
            .arg(&k).arg(&pp).arg(&s).arg(&ps).arg(&qs).arg(&qq).arg(&wi).arg(&h_full).arg(&vis_tol);
        unsafe { b.launch(cfg1d(self.n, 1))? };
        Ok(())
    }

    /// Stage 3 (after the network): draw the kept curve points into the display buffer `disp` (tile x tile pixels, 0x00RRGGBB).
    pub fn draw(&self, st: &Arc<CudaStream>, params: u64, disp: u64, tile: usize, h_full: f32) -> Result<()> {
        let (t, npx, n) = (tile as i32, (tile * tile) as i32, self.n as i32);
        let bg = BG;
        let cm = self.cm;
        let lw = (tile as f32 / 640.0).max(1.1);
        let p = &self.p;
        {
            let mut b = st.launch_builder(&self.f_fill);
            b.arg(&disp).arg(&bg).arg(&npx);
            unsafe { b.launch(cfg1d(tile * tile, 1))? };
        }
        {
            // the snapped view's own visible curves, projected into the target frame (only used by the compare / error views)
            let (pp, hf) = (self.meta.pts as i32, h_full);
            let mut b = st.launch_builder(&self.f_gt_prep);
            b.arg(&params).arg(&p.pos).arg(&p.typ).arg(&p.vis).arg(&p.val).arg(&p.cid).arg(&p.gt_xy).arg(&p.gt_flags).arg(&p.gt_cid).arg(&pp).arg(&hf);
            unsafe { b.launch(cfg1d(self.meta.pts, 1))? };
        }
        {
            let pp = self.meta.pts as i32;
            let mut b = st.launch_builder(&self.f_draw);
            b.arg(&params).arg(&p.xy32).arg(&p.flags).arg(&p.cidn).arg(&p.dl).arg(&p.off).arg(&disp).arg(&n).arg(&t).arg(&lw)
                .arg(&p.gt_xy).arg(&p.gt_flags).arg(&pp).arg(&cm);
            unsafe { b.launch(cfg1d(self.n, 1))? };
        }
        if cm != 0 {
            // Fu8Curves: the predicted contour loops (closed, type 0) and interior curves (open, type 3), one thread per slot sample
            let (pp, tn) = (self.meta.pts as i32, self.meta.samples as i32);
            for (cnt, pres, ys, ty, closed) in [(self.meta.n_sil, p.c_ps, p.c_ys, 0i32, 1i32), (self.meta.n_int, p.c_pi, p.c_yi, 3i32, 0i32)] {
                let j = cnt as i32;
                let mut b = st.launch_builder(&self.f_curve);
                b.arg(&params).arg(&pres).arg(&ys).arg(&j).arg(&tn).arg(&ty).arg(&closed).arg(&disp).arg(&t).arg(&lw)
                    .arg(&p.gt_xy).arg(&p.gt_flags).arg(&pp);
                unsafe { b.launch(cfg1d(cnt * self.meta.samples, 1))? };
            }
        }
        {
            let pp = self.meta.pts as i32;
            let (js, ji, tn) = (self.meta.n_sil as i32, self.meta.n_int as i32, self.meta.samples as i32);
            let mut b = st.launch_builder(&self.f_gt_draw);
            b.arg(&params).arg(&p.gt_xy).arg(&p.gt_flags).arg(&p.gt_cid).arg(&p.xy32).arg(&p.flags).arg(&p.dl).arg(&p.off).arg(&disp)
                .arg(&pp).arg(&n).arg(&t).arg(&lw)
                .arg(&cm).arg(&p.c_ps).arg(&p.c_ys).arg(&js).arg(&p.c_pi).arg(&p.c_yi).arg(&ji).arg(&tn);
            unsafe { b.launch(cfg1d(self.meta.pts, 1))? };
        }
        {
            let mut b = st.launch_builder(&self.f_fin);
            b.arg(&disp).arg(&npx);
            unsafe { b.launch(cfg1d(tile * tile, 1))? };
        }
        Ok(())
    }
}
