//! GPU pipeline: asset store in VRAM, warp kernels, TensorRT network, compose kernel, CUDA graph, pinned read-back.
//!
//! One frame = [clear z-buffer, splat x K, close holes (n passes), close+min, warp/feature gather, TensorRT, compose].
//! All of it is captured in ONE CUDA graph; per frame the CPU only uploads 160 bytes of parameters, launches the graph and
//! queues the device-to-host copy of the finished image. All device buffers are allocated once (sized for the largest asset
//! and the largest target resolution), so an asset switch never invalidates the graph.
//!
//! Source views are always the full frame at `src_res`. The TARGET camera has its own resolution (`res`; one TensorRT engine
//! per resolution, or ONE dynamic-shape engine for all of them: `Meta::dynamic`) and, per frame, its own field of view
//! (`FrameParams::ht`): the
//! classic same-camera case is res == src_res and ht == h_full; `--multires` checkpoints run tight crops at any resolution.
//! Switching resolution only re-binds the engine and re-captures the graph; the buffers are shared.
use crate::asset::{HostAsset, NCH};
use crate::geom::Selection;
use crate::trt::Engine;
use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{result, sys, CudaContext, CudaEvent, CudaFunction, CudaGraph, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use serde::Deserialize;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

pub mod fu7;
pub mod fu9;
pub mod scene_gpu;
pub mod sharpen;
pub mod sr_backend;

pub const NPARAMS: usize = 40;
// the scene layout header generated from scene_layout.rs, then the kernels
const KERNELS: &str = concat!(include_str!(concat!(env!("OUT_DIR"), "/scene_layout.h")), include_str!("kernels.cu"));
/// Largest output image (3x2 tiles of up to 1024^2 pixels).
pub const MAX_TILE_PX: usize = 3 * 2 * 1024 * 1024;
/// Upper bound for hole-closing passes (tight crops of small objects need more than the classic 2).
pub const MAX_HOLE_ITERS: usize = 16;

/// <engine>.meta.json written next to the ONNX by tools/export_onnx.py
#[derive(Deserialize, Clone, Debug)]
pub struct Meta {
    /// target (network) resolution of THIS engine
    pub res: usize,
    /// resolution of the source views / baked assets (0 in older files = same as `res`)
    #[serde(default)]
    pub src_res: usize,
    pub fov_rad: f64,
    pub vis_tol: f64,
    pub k: usize,
    pub bg: [f64; 3],
    /// model family: "impostor" (ImpostorNet), "texgeo" (texture + geometry decoders) or "signature" (Model 3: decode-only, no warp,
    /// inputs = baked asset signature + 16-d viewpoint). Older files: impostor.
    #[serde(default = "default_arch")]
    pub arch: String,
    /// the engine has a 4th output `depth` (texgeo); without it the viewer shows the warp's depth instead
    #[serde(default)]
    pub has_depth: bool,
    #[serde(default)]
    pub signature_dim: usize,
    #[serde(default)]
    pub multires: bool,
    #[serde(default)]
    pub res_set: Vec<usize>,
    #[serde(default)]
    pub split: HashMap<String, String>,
    #[serde(default)]
    pub ckpt: String,
    #[serde(default)]
    pub weights: String,
    #[serde(default)]
    pub precision: String,
    #[serde(default)]
    pub step: Option<i64>,
    #[serde(default)]
    pub best_val_psnr: Option<f64>,
    /// ONE engine serves every target resolution from `res_min` to `res_max` (multiples of 8): built from a --dynamic ONNX.
    /// `res` is then the size it was traced at (= `res_max`).
    #[serde(default)]
    pub dynamic: bool,
    #[serde(default)]
    pub res_min: usize,
    #[serde(default)]
    pub res_max: usize,
    /// Fu7Functest / Fu8Curves (arch "fu7" / "fu8", curve points instead of pixels): how its baked curve points are laid out and what the network takes
    /// (Fu8Curves adds the curve-slot sizes `n_sil`, `n_int`, `samples`; both models share this section)
    #[serde(default)]
    pub fu7: Option<fu7::Fu7Meta>,
    /// Fu9 silmask (arch "fu9"): the step 1 baseline settings the input channels are built with
    #[serde(default)]
    pub fu9: Option<fu9::Fu9Meta>,
}

fn default_arch() -> String {
    "impostor".into()
}

impl Meta {
    pub fn path_for(engine: &Path) -> PathBuf {
        engine.with_extension("meta.json")
    }
    pub fn arch_label(&self) -> &'static str {
        match self.arch.as_str() {
            "texgeo" => "Texture + Geometry",
            "signature" => "Asset Signature",
            "fu7" => "Fu7Functest (curves)",
            "fu8" => "Fu8Curves (curves)",
            "fu9" => "Fu9 Silmask (outline)",
            _ => "Impostor U-Net",
        }
    }
    /// Model 3: the engine decodes (signature, viewpoint) -> G-buffer. No source views, no warp, no multires; one fixed resolution.
    pub fn is_signature(&self) -> bool {
        self.arch == "signature"
    }
    /// Fu7Functest / Fu8Curves: the network takes curve points (projected through the target camera, visibility-tested against the warped depth) and
    /// returns a keep/drop gate and an offset per point (Fu8Curves also curve slots); the viewer draws the kept curves as an outline / silhouette.
    /// No colours, no normals. Both share the point files, the feature kernel, the display modes and the session / GUI behaviour.
    pub fn is_fu7(&self) -> bool {
        self.arch == "fu7" || self.arch == "fu8" || self.is_fu9()
    }
    /// Fu9 silmask: an image network that only outputs the silhouette. It counts as `is_fu7()` ("draws outlines, no colours") for the
    /// viewer, session and GUI, but has no point files; the pipeline runs it through `fu9::Fu9Gpu`.
    pub fn is_fu9(&self) -> bool {
        self.arch == "fu9"
    }
    /// Fu8Curves: Fu7Functest's outputs plus B-spline curve slots for the contours (closed loops) and the interior curves
    pub fn is_fu8(&self) -> bool {
        self.arch == "fu8"
    }
    /// <engine>.signatures.json: the baked per-asset signatures of a signature model (written next to the engine's ONNX by export_onnx.py)
    pub fn signatures_path(engine: &Path) -> PathBuf {
        engine.with_extension("signatures.json")
    }
    pub fn load(engine: &Path) -> Result<Self> {
        let p = Self::path_for(engine);
        let b = std::fs::read(&p).with_context(|| format!("missing {} (written by tools/export_onnx.py; keep it next to the engine)", p.display()))?;
        Ok(serde_json::from_slice(&b)?)
    }
    pub fn src_res(&self) -> usize {
        if self.src_res == 0 { self.res } else { self.src_res }
    }
    /// (resolution, engine file) pairs this engine file serves. The first entry is `res`; a dynamic engine serves every
    /// multiple of 8 between `res_min` and `res_max`, all through the same file (it is loaded once and shared).
    pub fn expand(&self, engine: &Path) -> Vec<(usize, PathBuf)> {
        let mut v = vec![(self.res, engine.to_path_buf())];
        if self.dynamic {
            let hi = if self.res_max == 0 { self.res } else { self.res_max };
            let mut r = (self.res_min.max(16) + 7) / 8 * 8;
            while r <= hi {
                if r != self.res {
                    v.push((r, engine.to_path_buf()));
                }
                r += 8;
            }
        }
        v
    }
    /// tan(fov/2): half-extent of the full source frame in tangent units
    pub fn h_full(&self) -> f64 {
        (self.fov_rad / 2.0).tan()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DispCfg {
    pub cols: u32,
    pub rows: u32,
    pub tile: u32,
    pub smooth: bool,
}
impl DispCfg {
    pub fn size(&self) -> (u32, u32) {
        (self.cols * self.tile, self.rows * self.tile)
    }
    /// Largest tile edge that fits the output buffer for this panel layout.
    pub fn max_tile(cols: u32, rows: u32) -> u32 {
        (((MAX_TILE_PX / (cols * rows).max(1) as usize) as f64).sqrt() as u32).min(1536)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameParams {
    pub tpos: [f32; 3],
    pub trot: [f32; 9],
    pub sel: Selection,
    pub view_t: i32,
    pub chan: i32,
    pub src: i32,
    /// target camera half-extent in tangent units (tan(fov/2) = the full source frame)
    pub ht: f32,
    /// ht / h_full: central fraction of the full source frame the target camera spans
    pub rel: f32,
}
impl FrameParams {
    pub fn to_array(&self) -> [f32; NPARAMS] {
        let mut p = [0f32; NPARAMS];
        p[0..3].copy_from_slice(&self.tpos);
        p[3..12].copy_from_slice(&self.trot);
        for k in 0..6 {
            p[12 + k] = self.sel.idx[k] as f32;
            p[18 + k] = self.sel.bary[k];
            p[24 + k] = if self.sel.valid[k] { 1.0 } else { 0.0 };
        }
        p[30] = self.view_t as f32;
        p[31] = self.chan as f32;
        p[32] = self.src as f32;
        p[33] = self.ht;
        p[34] = self.rel;
        p
    }
}

/// Page-locked host memory (plain, NOT write-combined: the CPU reads the frames back from it).
struct Pinned<T> {
    ptr: *mut T,
    len: usize,
}
impl<T> Pinned<T> {
    fn new(len: usize) -> Result<Self> {
        let p = unsafe { result::malloc_host(len * std::mem::size_of::<T>(), 0)? };
        Ok(Self { ptr: p as *mut T, len })
    }
    fn as_slice(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    fn as_mut_slice(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}
impl<T> Drop for Pinned<T> {
    fn drop(&mut self) {
        unsafe {
            let _ = result::free_host(self.ptr as *mut c_void);
        }
    }
}

struct Slot {
    params: Pinned<f32>,
    out: Pinned<u32>,
    ev_start: CudaEvent,
    ev_end: CudaEvent,
    ev_done: CudaEvent,
}

struct Ptrs {
    raw: u64, nrm16: u64, depth16: u64, vpos: u64, vrot: u64, params: u64,
    zbuf: u64, zbuf2: u64, d0: u64, feats: u64, glob: u64, wrgb: u64, wnrm: u64, vv: u64,
    o_rgb: u64, o_nrm: u64, o_alpha: u64, o_depth: u64, disp: u64,
    /// signature model: the current asset's signature [sig_dim] fp16 and the 16-d viewpoint vector fp16 (engine inputs)
    sig: u64, view: u64,
}

fn dp<T>(s: &CudaSlice<T>, st: &CudaStream) -> u64 {
    let (p, _g) = s.device_ptr(st);
    p
}

fn cfg1d(n: usize, y: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (((n + 255) / 256) as u32, y as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 }
}

/// One TensorRT engine for one target resolution; loaded on first use. A dynamic engine is shared by all its slots (same file).
struct EngineSlot {
    path: PathBuf,
    eng: Option<Rc<Engine>>,
}

/// `have` = tensor dims of the engine (-1 = dynamic), `want` = what the runner needs
fn dims_match(have: &[i64], want: &[i64]) -> bool {
    have.len() == want.len() && have.iter().zip(want).all(|(h, w)| *h == -1 || h == w)
}

/// <engine>.signatures.json of a signature model: one baked signature per asset (see tools/export_onnx.py)
#[derive(Deserialize)]
struct SigFile {
    dim: usize,
    #[serde(default)]
    signatures: HashMap<String, Vec<f32>>,
}

/// asset name -> signature as fp16 bits (the engine's input type). `want_dim` = the dimension the engine was exported for (0 = unknown).
fn load_signatures(path: &Path, want_dim: usize) -> Result<HashMap<String, Vec<u16>>> {
    let b = std::fs::read(path).with_context(|| {
        format!("missing {} (written by tools/export_onnx.py next to the engine: it holds the baked per-asset signatures the signature model decodes from)", path.display())
    })?;
    let f: SigFile = serde_json::from_slice(&b).with_context(|| format!("cannot parse {}", path.display()))?;
    if want_dim != 0 && f.dim != want_dim {
        bail!("{} holds {}-dimensional signatures but the engine expects {want_dim}; re-export the model", path.display(), f.dim);
    }
    let mut out = HashMap::with_capacity(f.signatures.len());
    for (name, v) in f.signatures {
        if v.len() != f.dim {
            bail!("{}: the signature of {name} has {} values, expected {}", path.display(), v.len(), f.dim);
        }
        let bits: Vec<u16> = v.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
        if bits.iter().any(|&h| h & 0x7C00 == 0x7C00) {
            bail!("{}: the signature of {name} contains NaN / inf or does not fit in fp16", path.display());
        }
        out.insert(name, bits);
    }
    if out.is_empty() {
        bail!("{} holds no signatures", path.display());
    }
    Ok(out)
}

#[allow(dead_code)] // device buffers are held only to keep them alive; kernels use the cached raw pointers
pub struct Pipeline {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    /// current target (network) resolution
    pub res: usize,
    /// resolution of the source views / assets
    pub src_res: usize,
    pub k: usize,
    vis_tol: f32,
    /// source focal length in pixels: (src_res / 2) / tan(fov / 2)
    focal_s: f32,
    h_full: f32,
    bg: [f32; 3],
    f_prep: CudaFunction,
    f_fill: CudaFunction,
    f_splat: CudaFunction,
    f_close: CudaFunction,
    f_closemin: CudaFunction,
    f_warp: CudaFunction,
    f_compose: CudaFunction,
    f_d0half: CudaFunction,
    f_viewvec: CudaFunction,
    /// Model 3: no warp, the network decodes (signature, viewpoint)
    sig_mode: bool,
    sig_dim: usize,
    /// asset name -> baked signature (fp16 bits), loaded from <engine>.signatures.json
    sigs: HashMap<String, Vec<u16>>,
    /// Fu7Functest: curve-point buffers, feature / draw kernels (None for every other model)
    fu7: Option<fu7::Fu7Gpu>,
    /// Fu9 silmask: input / logit buffers and kernels (None for every other model)
    fu9: Option<fu9::Fu9Gpu>,
    /// Co1 + Fu9 sharpening (None until `enable_sharpen`); `sharp_on` switches it for the frame / benchmark without unloading Fu9
    sharp: Option<sharpen::Sharpen>,
    sharp_on: bool,
    module: Arc<cudarc::driver::CudaModule>,
    engines: HashMap<usize, EngineSlot>,
    hole_iters: usize,
    finalized: bool,
    /// (min, max) when one dynamic engine serves every target resolution
    dyn_range: Option<(usize, usize)>,
    /// scene mode re-bound the dynamic engine's shapes: the orbit viewer's CUDA graph must be captured again before its next replay
    graph_stale: bool,
    // device buffers (kept alive here; raw pointers cached in `p`); target-side ones are sized for src_res
    raw: CudaSlice<u8>,
    nrm16: CudaSlice<u16>,
    depth16: CudaSlice<u16>,
    vpos: CudaSlice<f32>,
    vrot: CudaSlice<f32>,
    params: CudaSlice<f32>,
    zbuf: CudaSlice<u32>,
    zbuf2: CudaSlice<u32>,
    d0: CudaSlice<f32>,
    feats: CudaSlice<u16>,
    glob: CudaSlice<u16>,
    wrgb: CudaSlice<u16>,
    wnrm: CudaSlice<u16>,
    vv: CudaSlice<u16>,
    sig: CudaSlice<u16>,
    view: CudaSlice<u16>,
    o_rgb: CudaSlice<u16>,
    o_nrm: CudaSlice<u16>,
    o_alpha: CudaSlice<u16>,
    o_depth: CudaSlice<u16>,
    disp: CudaSlice<u32>,
    p: Ptrs,
    max_views: usize,
    pub n_views: usize,
    pub disp_cfg: DispCfg,
    max_disp_px: usize,
    use_graph: bool,
    graph: Option<CudaGraph>,
    slots: Vec<Slot>,
    /// scene mode (first-person world of placed assets): resident assets, scene buffers, kernels
    scene: scene_gpu::SceneGpu,
}

pub struct FrameOut<'a> {
    pub pixels: &'a [u32],
    pub gpu_ms: f32,
}

fn compile(ctx: &Arc<CudaContext>) -> Result<Arc<cudarc::driver::CudaModule>> {
    compile_source(ctx, KERNELS, "kernels.cu")
}

/// NVRTC-compiles `source` for this GPU (its own architecture first, then the newest ones that are known to work) and loads it.
/// `what` names the source in the error (`kernels.cu`, `custom kernel "tint"`).
fn compile_source(ctx: &Arc<CudaContext>, source: &str, what: &str) -> Result<Arc<cudarc::driver::CudaModule>> {
    let (maj, min) = ctx.compute_capability()?;
    let mut tried = Vec::new();
    for cand in [format!("compute_{maj}{min}"), "compute_90".to_string(), "compute_80".to_string()] {
        let arch: &'static str = Box::leak(cand.clone().into_boxed_str());
        match compile_ptx_with_opts(source, CompileOptions { arch: Some(arch), ..Default::default() }) {
            Ok(ptx) => return Ok(ctx.load_module(ptx)?),
            Err(e) => tried.push(format!("{cand}: {e:?}")),
        }
    }
    bail!("NVRTC failed to compile {what}:\n{}", tried.join("\n"))
}

impl Pipeline {
    /// `engines`: (target resolution, engine file) for every resolution that may be used; they are loaded lazily, only
    /// `initial_res` immediately. Every engine must belong to the same checkpoint (same K, source resolution, camera).
    pub fn new(meta: &Meta, engines: &[(usize, PathBuf)], initial_res: usize, max_views: usize, use_graph: bool) -> Result<Self> {
        let src_res = meta.src_res();
        let k = meta.k;
        if !engines.iter().any(|(r, _)| *r == initial_res) {
            bail!("no engine for the initial target resolution {initial_res}px");
        }
        if let Some((r, _)) = engines.iter().find(|(r, _)| *r > src_res || *r == 0) {
            bail!("engine resolution {r}px is larger than the source resolution {src_res}px");
        }
        let sig_mode = meta.is_signature();
        let (sigs, sig_dim) = if sig_mode {
            if let Some((r, _)) = engines.iter().find(|(r, _)| *r != src_res) {
                bail!("the signature model decodes at {src_res}px only (fixed output resolution); got an engine for {r}px");
            }
            let sp = Meta::signatures_path(&engines[0].1);
            let sigs = load_signatures(&sp, meta.signature_dim)?;
            let dim = sigs.values().next().map_or(0, |v| v.len());
            println!("[signatures] {} baked asset signatures x {dim} from {}", sigs.len(), sp.display());
            (sigs, dim)
        } else {
            (HashMap::new(), 0)
        };
        let ctx = CudaContext::new(0).map_err(|e| anyhow!("cannot init CUDA: {e:?}"))?;
        // Single-stream program: skip cudarc's cross-stream event bookkeeping (also required for graph capture).
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let (maj, min) = ctx.compute_capability()?;
        println!("[gpu] {} (sm_{maj}{min}, {:.1} GiB)", ctx.name()?, ctx.total_mem()? as f64 / 1073741824.0);

        let module = compile(&ctx)?;
        let f = |n: &str| module.load_function(n).map_err(|e| anyhow!("kernel {n}: {e:?}"));
        let (f_prep, f_fill, f_splat, f_close, f_closemin, f_warp, f_compose) =
            (f("k_prep_views")?, f("k_fill_u32")?, f("k_splat")?, f("k_close")?, f("k_close_min")?, f("k_warp")?, f("k_compose")?);
        let f_d0half = f("k_d0_to_half")?;
        let f_viewvec = f("k_view_vec")?;
        let scene = scene_gpu::SceneGpu::new(&stream, &module)?;
        let fu9 = if meta.is_fu9() {
            let fm = meta.fu9.as_ref().ok_or_else(|| anyhow!("the meta file says arch 'fu9' but has no `fu9` section; re-export the checkpoint with tools/export_fu9.py"))?;
            if meta.dynamic || engines.iter().any(|(r, _)| *r != src_res) {
                bail!("Fu9 silmask runs at the source resolution {src_res}px only");
            }
            Some(fu9::Fu9Gpu::new(&stream, &module, fm, k, src_res)?)
        } else {
            None
        };
        let fu7 = if meta.is_fu7() && !meta.is_fu9() {
            let fm = meta.fu7.as_ref().ok_or_else(|| anyhow!("the meta file says arch '{}' but has no `fu7` section; re-export the checkpoint with tools/export_fu7.py / export_fu8.py", meta.arch))?;
            if meta.dynamic {
                bail!("Fu7Functest / Fu8Curves have no dynamic-resolution engine");
            }
            if let Some((r, _)) = engines.iter().find(|(r, _)| *r != src_res) {
                bail!("Fu7Functest / Fu8Curves run at the source resolution {src_res}px only (the visibility test reads the full-frame warped depth); got an engine for {r}px");
            }
            let dir = engines[0].1.parent().unwrap_or_else(|| Path::new(".")).join(&fm.points_dir);
            Some(fu7::Fu7Gpu::new(&stream, &module, fm, k, max_views, &dir, meta.is_fu8())?)
        } else {
            None
        };

        let hw_s = src_res * src_res;
        let hw = hw_s; // target-side buffers are sized for the largest possible target
        let st = &stream;
        let raw = st.alloc_zeros::<u8>(max_views * NCH * hw_s)?;
        let nrm16 = st.alloc_zeros::<u16>(max_views * 3 * hw_s)?;
        let depth16 = st.alloc_zeros::<u16>(max_views * hw_s)?;
        let vpos = st.alloc_zeros::<f32>(max_views * 3)?;
        let vrot = st.alloc_zeros::<f32>(max_views * 9)?;
        let params = st.alloc_zeros::<f32>(NPARAMS)?;
        let zbuf = st.alloc_zeros::<u32>(k * hw)?;
        let zbuf2 = st.alloc_zeros::<u32>(k * hw)?;
        let d0 = st.alloc_zeros::<f32>(hw)?;
        let feats = st.alloc_zeros::<u16>(k * 13 * hw)?;
        let glob = st.alloc_zeros::<u16>(5 * hw)?;
        let wrgb = st.alloc_zeros::<u16>(k * 3 * hw)?;
        let wnrm = st.alloc_zeros::<u16>(k * 3 * hw)?;
        let vv = st.alloc_zeros::<u16>(k)?;
        let sig = st.alloc_zeros::<u16>(sig_dim.max(1))?;
        let view = st.alloc_zeros::<u16>(16)?;
        let o_rgb = st.alloc_zeros::<u16>(3 * hw)?;
        let o_nrm = st.alloc_zeros::<u16>(3 * hw)?;
        let o_alpha = st.alloc_zeros::<u16>(hw)?;
        let o_depth = st.alloc_zeros::<u16>(hw)?;
        let disp = st.alloc_zeros::<u32>(MAX_TILE_PX)?;
        let p = Ptrs {
            raw: dp(&raw, st), nrm16: dp(&nrm16, st), depth16: dp(&depth16, st), vpos: dp(&vpos, st), vrot: dp(&vrot, st),
            params: dp(&params, st), zbuf: dp(&zbuf, st), zbuf2: dp(&zbuf2, st), d0: dp(&d0, st), feats: dp(&feats, st),
            glob: dp(&glob, st), wrgb: dp(&wrgb, st), wnrm: dp(&wnrm, st), vv: dp(&vv, st), o_rgb: dp(&o_rgb, st),
            o_nrm: dp(&o_nrm, st), o_alpha: dp(&o_alpha, st), o_depth: dp(&o_depth, st), disp: dp(&disp, st),
            sig: dp(&sig, st), view: dp(&view, st),
        };

        let disp_cfg = DispCfg { cols: 1, rows: 1, tile: (initial_res as u32 * 3).min(DispCfg::max_tile(1, 1)), smooth: true };
        let mut slots = Vec::new();
        for _ in 0..2 {
            slots.push(Slot {
                params: Pinned::new(NPARAMS)?,
                out: Pinned::new(MAX_TILE_PX)?,
                ev_start: ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
                ev_end: ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?,
                ev_done: ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_BLOCKING_SYNC))?,
            });
        }
        let h_full = meta.h_full();
        let mut me = Self {
            ctx, stream, res: initial_res, src_res, k, vis_tol: meta.vis_tol as f32,
            focal_s: ((src_res as f64 / 2.0) / h_full) as f32,
            h_full: h_full as f32,
            bg: [meta.bg[0] as f32, meta.bg[1] as f32, meta.bg[2] as f32],
            f_prep, f_fill, f_splat, f_close, f_closemin, f_warp, f_compose, f_d0half, f_viewvec, sig_mode, sig_dim, sigs, fu7, fu9, sharp: None, sharp_on: false, module: module.clone(),
            engines: engines.iter().map(|(r, p)| (*r, EngineSlot { path: p.clone(), eng: None })).collect(),
            hole_iters: 2, finalized: false,
            dyn_range: if meta.dynamic && meta.res_max > 0 { Some((meta.res_min.max(16), meta.res_max)) } else { None },
            graph_stale: false,
            raw, nrm16, depth16, vpos, vrot, params, zbuf, zbuf2, d0, feats, glob, wrgb, wnrm, vv, sig, view, o_rgb, o_nrm, o_alpha, o_depth, disp, p,
            max_views, n_views: 0, disp_cfg, max_disp_px: MAX_TILE_PX, use_graph, graph: None, slots, scene,
        };
        me.ensure_engine(initial_res)?;
        if let Ok(path) = std::env::var("IMPOSTOR_SHARPEN") {
            if !path.trim().is_empty() {
                me.enable_sharpen(Path::new(path.trim()), sharpen::SharpCfg::from_env())?;
            }
        }
        Ok(me)
    }

    /// Loads the Fu9 outline engine and switches the sharpening step on (Co1 style impostor engines only). The CUDA graph is
    /// captured by `finalize`, which runs after this, so nothing has to be re-captured here.
    pub fn enable_sharpen(&mut self, fu9_engine: &Path, cfg: sharpen::SharpCfg) -> Result<()> {
        if self.finalized {
            bail!("enable_sharpen must be called before finalize (use set_sharpen to switch it afterwards)");
        }
        self.stream.synchronize()?;
        let s = sharpen::Sharpen::new(self, fu9_engine, cfg)?;
        self.sharp = Some(s);
        self.sharp_on = true;
        Ok(())
    }

    /// A sharpening step is loaded (IMPOSTOR_SHARPEN / `enable_sharpen`).
    pub fn sharpen_available(&self) -> bool {
        self.sharp.is_some()
    }
    pub fn sharpen_on(&self) -> bool {
        self.sharp.is_some() && self.sharp_on
    }
    /// Switches sharpening on / off (A/B in one process): runs one eager frame, then re-captures the graph.
    pub fn set_sharpen(&mut self, on: bool, fp: &FrameParams) -> Result<()> {
        if self.sharp.is_none() {
            bail!("no sharpening step loaded: start with IMPOSTOR_SHARPEN=<fu9 engine>");
        }
        if on == self.sharp_on {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.sharp_on = on;
        self.upload_params_now(fp)?;
        self.run_stages(&mut |_| Ok(()))?;
        self.stream.synchronize()?;
        if self.finalized {
            self.recapture()?;
        }
        Ok(())
    }

    /// Loads a Fu9 outline engine at any time (the GUI opens models first and offers sharpening afterwards). Before `finalize` this is
    /// `enable_sharpen`; afterwards the new step is loaded switched OFF and the graph is re-captured without it, so the caller then
    /// switches it on with `set_sharpen`. A step that was loaded before is replaced (its buffers must not stay in a captured graph).
    pub fn load_sharpen(&mut self, fu9_engine: &Path, cfg: sharpen::SharpCfg) -> Result<()> {
        if !self.finalized {
            return self.enable_sharpen(fu9_engine, cfg);
        }
        self.stream.synchronize()?;
        let s = sharpen::Sharpen::new(self, fu9_engine, cfg)?;
        self.graph = None; // the old graph may point into the step that is being dropped
        self.sharp = Some(s);
        self.sharp_on = false;
        self.recapture()
    }

    /// The Fu9 engine file the loaded sharpening step came from.
    pub fn sharpen_engine_path(&self) -> Option<PathBuf> {
        self.sharp.as_ref().map(|s| s.engine_path().to_path_buf())
    }

    /// Settings of the loaded sharpening step.
    pub fn sharpen_cfg(&self) -> Option<sharpen::SharpCfg> {
        self.sharp.as_ref().map(|s| s.cfg)
    }

    /// Changes band / margin / cut / pull live (they live in a device buffer, so the captured graph picks them up). A new output size
    /// is baked into the launch, so the graph is re-captured when that changed while sharpening is on.
    pub fn set_sharpen_cfg(&mut self, cfg: sharpen::SharpCfg) -> Result<()> {
        let res = self.res;
        let cu = self.cu();
        let Some(s) = self.sharp.as_mut() else {
            bail!("no sharpening step loaded");
        };
        let old_n = s.out_n(res);
        self.ctx.bind_to_thread()?;
        s.set_cfg(cfg, cu)?;
        let size_changed = s.out_n(res) != old_n;
        if size_changed && self.sharp_on && self.finalized {
            self.recapture()?;
        }
        Ok(())
    }

    /// Edge of the image compose / read-back see: the sharpened output size while sharpening is on, else the network resolution.
    pub fn out_res(&self) -> usize {
        match &self.sharp {
            Some(s) if self.sharp_on => s.out_n(self.res),
            _ => self.res,
        }
    }
    /// the sharpened buffers when they have the same size as the network output (so read-backs keep their `res`-based layout)
    fn sharp_same_res(&self) -> Option<&sharpen::Sharpen> {
        self.sharp.as_ref().filter(|s| self.sharp_on && s.out_n(self.res) == self.res)
    }

    fn cu(&self) -> sys::CUstream {
        self.stream.cu_stream()
    }

    /// Target resolutions that have an engine registered, ascending.
    pub fn engine_resolutions(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.engines.keys().copied().collect();
        v.sort_unstable();
        v
    }

    /// Registers another engine (e.g. one that was just built) for target resolution `res`.
    pub fn add_engine(&mut self, res: usize, path: PathBuf) -> Result<()> {
        if res == 0 || res > self.src_res {
            bail!("engine resolution {res}px is outside 1..={}px", self.src_res);
        }
        match self.engines.get_mut(&res) {
            Some(s) if s.path == path => {}
            Some(s) => *s = EngineSlot { path, eng: None }, // replaced (rebuilt) engine
            None => {
                self.engines.insert(res, EngineSlot { path, eng: None });
            }
        }
        Ok(())
    }

    pub fn h_full(&self) -> f32 {
        self.h_full
    }
    /// Model 3 only knows the assets that were baked into its signature file; every other model can show any asset.
    pub fn has_signature(&self, name: &str) -> bool {
        if let Some(f) = &self.fu7 {
            return f.has_points(name); // Fu7Functest only knows assets whose curves were baked (the ones that passed the alignment gate)
        }
        !self.sig_mode || self.sigs.contains_key(name)
    }
    /// Fu7Functest / Fu8Curves / Fu9: the viewer draws curves, not pixels
    pub fn is_fu7(&self) -> bool {
        self.fu7.is_some() || self.fu9.is_some()
    }
    /// Model 3 (signature): decode-only engine, no warp stages
    pub fn is_signature(&self) -> bool {
        self.sig_mode
    }
    /// `Some((min, max))` when ONE dynamic engine serves every target resolution in that range (multiples of 8).
    pub fn dyn_range(&self) -> Option<(usize, usize)> {
        self.dyn_range
    }
    pub fn hole_iters(&self) -> usize {
        self.hole_iters
    }

    /// Loads the engine for `res` (if not loaded yet), checks its tensor shapes and binds the shared buffers.
    fn ensure_engine(&mut self, res: usize) -> Result<()> {
        let slot = self.engines.get(&res).ok_or_else(|| anyhow!("no engine registered for target resolution {res}px (have {:?})", self.engine_resolutions()))?;
        if slot.eng.is_some() {
            return Ok(());
        }
        // a dynamic engine serves every resolution: reuse it when another slot already loaded the same file
        let shared = self.engines.values().filter(|s| s.path == slot.path).find_map(|s| s.eng.clone());
        let fresh = shared.is_none();
        let engine: Rc<Engine> = match shared {
            Some(e) => e,
            None => Rc::new(Engine::load(&slot.path)?),
        };
        if engine.dynamic && (res < engine.res_range.0 || res > engine.res_range.1 || res % 8 != 0) {
            bail!("engine {} is dynamic for {}..={}px (multiples of 8); {res}px is outside that", slot.path.display(), engine.res_range.0, engine.res_range.1);
        }
        if let Some(f) = &self.fu7 {
            // a curve model has its own tensors (x, xy, valid -> dl, off) and no image outputs
            f.check_and_bind(&engine, &slot.path)?;
            if fresh {
                println!("[engine] loaded {} (Fu7Functest, {} points per frame)", slot.path.display(), f.n_points());
            }
            if let Some(s) = self.engines.get_mut(&res) {
                s.eng = Some(engine);
            }
            return Ok(());
        }
        if let Some(f) = &self.fu9 {
            f.check_and_bind(&engine, &slot.path)?;
            if fresh {
                println!("[engine] loaded {} (Fu9 silmask, {res}px)", slot.path.display());
            }
            if let Some(s) = self.engines.get_mut(&res) {
                s.eng = Some(engine);
            }
            return Ok(());
        }
        let (r, kk) = (res as i64, self.k as i64);
        let want = |name: &str, dims: &[i64]| -> Result<()> {
            let d = engine.find(name)?;
            if !dims_match(&d.dims, dims) || d.dtype != 1 {
                bail!("engine {} tensor '{name}' is {:?} dtype {} but the runner needs {:?} fp16 for {res}px / K={}; re-export it", slot.path.display(), d.dims, d.dtype, dims, self.k);
            }
            Ok(())
        };
        if self.sig_mode {
            if !engine.has_depth {
                bail!("engine {} has no `depth` output; the signature model needs it (there is no warp to take depth from); re-export it", slot.path.display());
            }
            want("signature", &[1, self.sig_dim as i64])?;
            want("view", &[1, 16])?;
        } else {
            want("feats", &[1, kk, 13, r, r])?;
            want("glob", &[1, 5, r, r])?;
            want("vv", &[1, kk])?;
            want("wrgb", &[1, kk, 3, r, r])?;
            want("wnrm", &[1, kk, 3, r, r])?;
        }
        want("rgb", &[1, 3, r, r])?;
        want("nrm", &[1, 3, r, r])?;
        want("alpha_logit", &[1, 1, r, r])?;
        if engine.has_depth {
            want("depth", &[1, 1, r, r])?;
        }
        let p = &self.p;
        let mut binds: Vec<(&str, u64)> = vec![("rgb", p.o_rgb), ("nrm", p.o_nrm), ("alpha_logit", p.o_alpha)];
        if self.sig_mode {
            binds.extend([("signature", p.sig), ("view", p.view)]);
        } else {
            binds.extend([("feats", p.feats), ("glob", p.glob), ("vv", p.vv), ("wrgb", p.wrgb), ("wnrm", p.wnrm)]);
        }
        for (n, ptr) in binds {
            engine.set_addr(n, ptr)?;
        }
        if engine.has_depth {
            engine.set_addr("depth", p.o_depth)?;
        }
        if fresh {
            println!("[engine] loaded {} ({}, depth from {})", slot.path.display(), if engine.dynamic { format!("dynamic {}..={}px", engine.res_range.0, engine.res_range.1) } else { format!("{res}px") }, if engine.has_depth { "the network" } else { "the warp" });
        }
        if let Some(s) = self.engines.get_mut(&res) {
            s.eng = Some(engine);
        }
        Ok(())
    }

    fn engine(&self) -> Result<&Engine> {
        self.engines.get(&self.res).and_then(|s| s.eng.as_deref()).ok_or_else(|| anyhow!("no engine loaded for {}px", self.res))
    }

    /// Uploads an asset into the fixed device buffers and derives world-space normals / fp16 depth.
    pub fn load_asset(&mut self, a: &HostAsset) -> Result<()> {
        if a.n > self.max_views {
            bail!("asset {} has {} views but buffers were sized for {}", a.name, a.n, self.max_views);
        }
        if a.res != self.src_res {
            bail!("asset resolution {} != source resolution {} of the engine", a.res, self.src_res);
        }
        // Model 3 decodes from the asset's baked signature: look it up BEFORE touching any device state, so an asset without one
        // (e.g. flagged by the validator and skipped at bake time) fails cleanly and leaves the previous asset intact
        let sig_bits = if self.sig_mode {
            Some(self.sigs.get(&a.name).ok_or_else(|| {
                anyhow!("no baked signature for asset {} (the signature model only knows assets that were baked: {} of them; assets the validator flagged are skipped. Re-export with the asset included)", a.name, self.sigs.len())
            })?)
        } else {
            None
        };
        // Fu7Functest: read and check the asset's baked curve points BEFORE touching any device state (same reason as the signature above)
        let fu7_pts = match &self.fu7 {
            Some(f) => Some(f.read_points(&a.name, &a.ids, self.max_views)?),
            None => None,
        };
        self.ctx.bind_to_thread()?;
        let vpos: Vec<f32> = a.pos.iter().flat_map(|p| p.iter().map(|&x| x as f32)).collect();
        let vrot: Vec<f32> = a.rot.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect();
        unsafe {
            result::memcpy_htod_async(self.p.raw, &a.raw, self.cu())?;
            result::memcpy_htod_async(self.p.vpos, &vpos, self.cu())?;
            result::memcpy_htod_async(self.p.vrot, &vrot, self.cu())?;
            if let Some(bits) = sig_bits {
                result::memcpy_htod_async(self.p.sig, bits, self.cu())?;
            }
        }
        if let Some(pts) = fu7_pts {
            let cu = self.cu();
            if let Some(f) = self.fu7.as_mut() {
                f.upload(pts, cu)?;
            }
        }
        self.stream.synchronize()?;
        let hw = self.src_res * self.src_res;
        let (n, hwi, cam) = (a.n as i32, hw as i32, a.normal_cam as i32);
        let mut b = self.stream.launch_builder(&self.f_prep);
        b.arg(&self.p.raw).arg(&self.p.vrot).arg(&self.p.nrm16).arg(&self.p.depth16).arg(&n).arg(&hwi).arg(&cam);
        unsafe { b.launch(cfg1d(hw, a.n))? };
        self.stream.synchronize()?;
        self.n_views = a.n;
        Ok(())
    }

    /// The whole frame, stage by stage. `mark` is called after every stage (used by the profiler; no-op otherwise).
    fn run_stages(&self, mark: &mut dyn FnMut(&'static str) -> Result<()>) -> Result<()> {
        self.run_net_stages(mark)?;
        if let Some(s) = self.sharp.as_ref().filter(|_| self.sharp_on) {
            s.run(self, mark)?;
        }
        self.run_compose(mark)
    }

    /// clear, splat, close, warp, network: everything up to the raw network outputs in `o_*` (scene mode stops here).
    fn run_net_stages(&self, mark: &mut dyn FnMut(&'static str) -> Result<()>) -> Result<()> {
        if self.sig_mode {
            // Model 3: no warp. The viewpoint vector comes from the frame parameters (target position + rotation), the signature was
            // uploaded with the asset; the engine decodes both into the same G-buffer buffers the warp-based engines write.
            let (p, st) = (&self.p, &self.stream);
            {
                let mut b = st.launch_builder(&self.f_viewvec);
                b.arg(&p.params).arg(&p.view);
                unsafe { b.launch(cfg1d(16, 1))? };
            }
            mark("view")?;
            let eng = self.engine()?;
            eng.bind_res(self.res)?;
            eng.enqueue(self.cu() as *mut c_void)?;
            return mark("network");
        }
        let (hw_t, hw_s, k) = (self.res * self.res, self.src_res * self.src_res, self.k);
        let (wt, ws) = (self.res as i32, self.src_res as i32);
        let (p, st) = (&self.p, &self.stream);
        let (kk, f, tol) = (k as i32, self.focal_s, self.vis_tol);
        let inf = 0x7F80_0000u32;
        let nz = (k * hw_t) as i32;
        {
            let mut b = st.launch_builder(&self.f_fill);
            b.arg(&p.zbuf).arg(&inf).arg(&nz);
            unsafe { b.launch(cfg1d(k * hw_t, 1))? };
        }
        mark("clear")?;
        {
            let mut b = st.launch_builder(&self.f_splat);
            b.arg(&p.depth16).arg(&p.vpos).arg(&p.vrot).arg(&p.params).arg(&p.zbuf).arg(&kk).arg(&ws).arg(&wt).arg(&f);
            unsafe { b.launch(cfg1d(hw_s, k))? };
        }
        mark("splat")?;
        if let Some(f9) = &self.fu9 {
            // Fu9: the network needs every source mask, so each layer is hole-closed on its own (no fused min pass)
            let (mut cur, mut other) = (p.zbuf, p.zbuf2);
            for _ in 0..self.hole_iters.max(2) {
                let mut b = st.launch_builder(&self.f_close);
                b.arg(&cur).arg(&other).arg(&kk).arg(&wt).arg(&wt);
                unsafe { b.launch(cfg1d(hw_t, k))? };
                std::mem::swap(&mut cur, &mut other);
            }
            mark("close")?;
            f9.inputs(st, cur, k)?;
            mark("features")?;
            self.engine()?.enqueue(self.cu() as *mut c_void)?;
            return mark("network");
        }
        // hole closing: (iters - 1) ping-pong passes, then the last pass fused with the min over the K views
        let mut cur = p.zbuf;
        let mut other = p.zbuf2;
        for _ in 1..self.hole_iters.max(2) {
            let mut b = st.launch_builder(&self.f_close);
            b.arg(&cur).arg(&other).arg(&kk).arg(&wt).arg(&wt);
            unsafe { b.launch(cfg1d(hw_t, k))? };
            std::mem::swap(&mut cur, &mut other);
        }
        {
            let mut b = st.launch_builder(&self.f_closemin);
            b.arg(&cur).arg(&p.d0).arg(&kk).arg(&wt).arg(&wt);
            unsafe { b.launch(cfg1d(hw_t, 1))? };
        }
        mark("close")?;
        if let Some(fu) = &self.fu7 {
            // Fu7Functest: no colour warp. d0 (the warped target depth) only serves the visibility test of the curve points; the network
            // then decides per point whether to keep it and where to move it (drawn in run_compose)
            fu.features(st, p.params, p.vpos, p.vrot, p.d0, self.res, self.h_full, tol)?;
            mark("features")?;
            let eng = self.engine()?;
            eng.enqueue(self.cu() as *mut c_void)?;
            return mark("network");
        }
        {
            let mut b = st.launch_builder(&self.f_warp);
            b.arg(&p.raw).arg(&p.nrm16).arg(&p.depth16).arg(&p.vpos).arg(&p.vrot).arg(&p.params).arg(&p.d0)
                .arg(&p.feats).arg(&p.glob).arg(&p.wrgb).arg(&p.wnrm).arg(&p.vv)
                .arg(&kk).arg(&ws).arg(&wt).arg(&f).arg(&tol);
            unsafe { b.launch(cfg1d(hw_t, 1))? };
        }
        mark("warp")?;
        let eng = self.engine()?;
        eng.bind_res(self.res)?; // dynamic engine: bind the target resolution (host-side, no-op when unchanged)
        eng.enqueue(self.cu() as *mut c_void)?;
        if !eng.has_depth {
            // no depth output in this engine: the warp's fused depth feeds the depth view
            let n = hw_t as i32;
            let mut b = st.launch_builder(&self.f_d0half);
            b.arg(&p.d0).arg(&p.o_depth).arg(&n);
            unsafe { b.launch(cfg1d(hw_t, 1))? };
        }
        mark("network")?;
        Ok(())
    }

    fn run_compose(&self, mark: &mut dyn FnMut(&'static str) -> Result<()>) -> Result<()> {
        if let Some(f9) = &self.fu9 {
            f9.draw(&self.stream, self.p.params, self.p.depth16, self.p.disp, self.disp_cfg.size().0 as usize)?;
            return mark("draw");
        }
        if let Some(fu) = &self.fu7 {
            // the curves on a dark canvas: one square tile (the session forces a 1 x 1 layout for this model)
            fu.draw(&self.stream, self.p.params, self.p.disp, self.disp_cfg.size().0 as usize, self.h_full)?;
            return mark("draw");
        }
        let (p, st) = (&self.p, &self.stream);
        // sharpened outputs (N x N) replace Co1's own when sharpening is on
        let (c_rgb, c_nrm, c_alpha, c_depth, wt) = match self.sharp.as_ref().filter(|_| self.sharp_on) {
            Some(s) => (s.p_rgb, s.p_nrm, s.p_alpha, s.p_depth, s.out_n(self.res) as i32),
            None => (p.o_rgb, p.o_nrm, p.o_alpha, p.o_depth, self.res as i32),
        };
        let ws = self.src_res as i32;
        {
            let d = self.disp_cfg;
            let (ow, oh) = d.size();
            let (tile, cols, rows, sm) = (d.tile as i32, d.cols as i32, d.rows as i32, d.smooth as i32);
            let [b0, b1, b2] = self.bg;
            let mut b = st.launch_builder(&self.f_compose);
            b.arg(&c_rgb).arg(&c_nrm).arg(&c_alpha).arg(&c_depth).arg(&p.raw).arg(&p.nrm16).arg(&p.depth16).arg(&p.params).arg(&p.disp)
                .arg(&ws).arg(&wt).arg(&tile).arg(&cols).arg(&rows).arg(&sm).arg(&b0).arg(&b1).arg(&b2);
            let cfg = LaunchConfig { grid_dim: ((ow + 15) / 16, (oh + 15) / 16, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 };
            unsafe { b.launch(cfg)? };
        }
        mark("compose")
    }

    fn upload_params_now(&self, fp: &FrameParams) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let a = fp.to_array();
        unsafe { result::memcpy_htod_async(self.p.params, &a[..], self.cu())? };
        Ok(())
    }

    /// Runs the frame once eagerly (TensorRT initialises lazily on its first enqueue), then captures the CUDA graph.
    pub fn finalize(&mut self, fp: &FrameParams) -> Result<()> {
        self.upload_params_now(fp)?;
        self.run_stages(&mut |_| Ok(()))?;
        self.stream.synchronize()?;
        self.finalized = true;
        self.recapture()
    }

    fn recapture(&mut self) -> Result<()> {
        self.stream.synchronize()?;
        self.graph = None;
        if self.engine().map_or(false, |e| e.dynamic) {
            // the dynamic shapes may have been re-bound since the last run (scene mode, another resolution): bind them again and
            // run one eager frame so the capture below sees a settled engine
            self.run_stages(&mut |_| Ok(()))?;
            self.stream.synchronize()?;
        }
        if !self.use_graph {
            return Ok(());
        }
        self.stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let r = self.run_stages(&mut |_| Ok(()));
        let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        r?;
        self.graph = g?;
        if self.graph.is_none() {
            bail!("CUDA graph capture produced no graph");
        }
        Ok(())
    }

    /// Selects the target resolution (engine) and the number of hole-closing passes. Re-captures the graph when anything
    /// changed (a few ms); a not-yet-loaded engine is loaded and warmed up first (TensorRT initialises on its first run).
    pub fn set_target(&mut self, res: usize, hole_iters: usize, fp: &FrameParams) -> Result<()> {
        let iters = hole_iters.clamp(2, MAX_HOLE_ITERS);
        let loaded = self.engines.get(&res).map_or(false, |s| s.eng.is_some());
        if res == self.res && iters == self.hole_iters && loaded {
            return Ok(());
        }
        self.stream.synchronize()?;
        self.ensure_engine(res)?;
        self.res = res;
        self.hole_iters = iters;
        self.upload_params_now(fp)?;
        self.run_stages(&mut |_| Ok(()))?; // eager run: initialises a fresh engine and fills the buffers
        self.stream.synchronize()?;
        if self.finalized {
            self.recapture()?;
        }
        Ok(())
    }

    /// Changes panel layout / tile size / smoothing (re-captures the graph; cheap, rare).
    pub fn set_display(&mut self, cfg: DispCfg) -> Result<()> {
        let (w, h) = cfg.size();
        if (w * h) as usize > self.max_disp_px {
            bail!("display {w}x{h} exceeds the output buffer");
        }
        if cfg == self.disp_cfg {
            return Ok(());
        }
        self.disp_cfg = cfg;
        if self.finalized {
            self.recapture()?;
        }
        Ok(())
    }

    pub fn use_graph(&self) -> bool {
        self.graph.is_some()
    }

    /// Queues one frame into slot `slot` (0/1). The slot must have been waited on (or never used).
    pub fn submit(&mut self, fp: &FrameParams, slot: usize) -> Result<()> {
        self.ctx.bind_to_thread()?;
        if self.graph_stale {
            // scene mode changed the dynamic engine's shapes since the graph was captured: capture it again
            self.graph_stale = false;
            self.upload_params_now(fp)?;
            self.recapture()?;
        }
        let (w, h) = self.disp_cfg.size();
        let npix = (w * h) as usize;
        let cu = self.cu();
        let s = &mut self.slots[slot];
        s.params.as_mut_slice().copy_from_slice(&fp.to_array());
        unsafe {
            result::memcpy_htod_async(self.p.params, s.params.as_slice(), cu)?;
        }
        s.ev_start.record(&self.stream)?;
        if let Some(g) = &self.graph {
            g.launch()?;
        } else {
            self.run_stages(&mut |_| Ok(()))?;
        }
        let s = &mut self.slots[slot];
        s.ev_end.record(&self.stream)?;
        unsafe {
            result::memcpy_dtoh_async(&mut s.out.as_mut_slice()[..npix], self.p.disp, cu)?;
        }
        s.ev_done.record(&self.stream)?;
        Ok(())
    }

    /// Blocks until the slot's frame has been copied to host memory; `npix` = pixels of the frame that was submitted.
    pub fn wait_n(&self, slot: usize, npix: usize) -> Result<FrameOut<'_>> {
        let s = &self.slots[slot];
        s.ev_done.synchronize()?;
        let gpu_ms = s.ev_start.elapsed_ms(&s.ev_end)?;
        Ok(FrameOut { pixels: &s.out.as_slice()[..npix.min(MAX_TILE_PX)], gpu_ms })
    }

    /// Like `wait_n` for the current display layout.
    pub fn wait(&self, slot: usize) -> Result<FrameOut<'_>> {
        let (w, h) = self.disp_cfg.size();
        self.wait_n(slot, (w * h) as usize)
    }

    /// Profiling: per-stage GPU milliseconds averaged over `iters` eager (non-graph) frames.
    pub fn profile_stages(&mut self, fp: &FrameParams, iters: usize) -> Result<Vec<(&'static str, f32)>> {
        self.upload_params_now(fp)?;
        self.stream.synchronize()?;
        let mut acc: Vec<(&'static str, f32)> = Vec::new();
        for it in 0..iters + 3 {
            let mut evs: Vec<(&'static str, CudaEvent)> = Vec::new();
            let first = self.ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            first.record(&self.stream)?;
            let ctx = self.ctx.clone();
            let stream = self.stream.clone();
            self.run_stages(&mut |name| {
                let e = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
                e.record(&stream)?;
                evs.push((name, e));
                Ok(())
            })?;
            self.stream.synchronize()?;
            if it < 3 {
                continue;
            }
            let mut prev = &first;
            for (i, (name, e)) in evs.iter().enumerate() {
                let ms = prev.elapsed_ms(e)?;
                if acc.len() <= i {
                    acc.push((name, 0.0));
                }
                acc[i].1 += ms / iters as f32;
                prev = e;
            }
        }
        Ok(acc)
    }

    // ---- debugging / parity check ---------------------------------------------------------------------------
    /// One eager frame, synchronised (no graph, no read-back slot).
    pub fn run_once(&mut self, fp: &FrameParams) -> Result<()> {
        self.upload_params_now(fp)?;
        self.run_stages(&mut |_| Ok(()))?;
        self.stream.synchronize()?;
        Ok(())
    }
    // The device buffers are sized for the largest target; only the first `count` elements belong to the current target.
    fn dl<T: cudarc::driver::DeviceRepr + Clone + Default + Unpin>(&self, s: &CudaSlice<T>, count: usize) -> Result<Vec<T>> {
        let mut v = self.stream.clone_dtoh(s)?;
        v.truncate(count);
        Ok(v)
    }
    pub fn dl_feats(&self) -> Result<Vec<u16>> {
        self.dl(&self.feats, self.k * 13 * self.res * self.res)
    }
    pub fn dl_glob(&self) -> Result<Vec<u16>> {
        self.dl(&self.glob, 5 * self.res * self.res)
    }
    pub fn dl_rgb(&self) -> Result<Vec<u16>> {
        if let Some(s) = self.sharp_same_res() {
            return self.dl(&s.s_rgb, 3 * self.res * self.res);
        }
        self.dl(&self.o_rgb, 3 * self.res * self.res)
    }
    pub fn dl_alpha_logit(&self) -> Result<Vec<u16>> {
        if let Some(s) = self.sharp_same_res() {
            return self.dl(&s.s_alpha, self.res * self.res);
        }
        self.dl(&self.o_alpha, self.res * self.res)
    }
    pub fn dl_nrm(&self) -> Result<Vec<u16>> {
        if let Some(s) = self.sharp_same_res() {
            return self.dl(&s.s_nrm, 3 * self.res * self.res);
        }
        self.dl(&self.o_nrm, 3 * self.res * self.res)
    }
    /// Ground truth of source view `vt` as derived on the GPU: (world-space normals [3][HW], depth [HW]), both fp16.
    pub fn dl_view_gt(&self, vt: usize) -> Result<(Vec<u16>, Vec<u16>)> {
        if vt >= self.n_views {
            bail!("view {vt} is not loaded");
        }
        self.ctx.bind_to_thread()?;
        let hw = self.src_res * self.src_res;
        let (mut nrm, mut depth) = (vec![0u16; 3 * hw], vec![0u16; hw]);
        unsafe {
            result::memcpy_dtoh_async(&mut nrm[..], self.p.nrm16 + (vt * 3 * hw * 2) as u64, self.cu())?;
            result::memcpy_dtoh_async(&mut depth[..], self.p.depth16 + (vt * hw * 2) as u64, self.cu())?;
        }
        self.stream.synchronize()?;
        Ok((nrm, depth))
    }
    /// network depth if the engine has that output, else the warp's depth (see `net_depth`)
    pub fn dl_depth(&self) -> Result<Vec<u16>> {
        if let Some(s) = self.sharp_same_res() {
            return self.dl(&s.s_depth, self.res * self.res);
        }
        self.dl(&self.o_depth, self.res * self.res)
    }
    /// the loaded engine of the current resolution produces depth itself (texture/geometry models)
    pub fn net_depth(&self) -> bool {
        self.engines.get(&self.res).and_then(|s| s.eng.as_ref()).map_or(false, |e| e.has_depth)
    }
    pub fn bg(&self) -> [f32; 3] {
        self.bg
    }
}

impl Drop for Pipeline {
    fn drop(&mut self) {
        // finish in-flight work before the engines / buffers go away (the GUI drops a pipeline when you open another model)
        let _ = self.ctx.bind_to_thread();
        let _ = self.stream.synchronize();
        self.graph = None;
        self.engines.clear();
    }
}
