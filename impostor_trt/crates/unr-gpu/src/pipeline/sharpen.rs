//! Co1 + Fu9 sharpening: a deterministic (weight-free) edge step after the Co1 network, driven by Fu9 silmask's outline field.
//!
//! Per frame, after the Co1 network (all in the same stream, so it lands inside the CUDA graph):
//!   1. `k_sharp_params`: a copy of the frame parameters with the full-frame camera (Fu9 always sees the whole source frame);
//!   2. clear / splat / hole-close the K source depth maps on their own z-buffers at the source resolution;
//!   3. `k_fu9_input` + `k_fu9_blur` + the Fu9 TensorRT engine -> outline logits [1,1,S,S];
//!   4. `k_sharpen`: re-grids Co1's rgb / normals / depth / alpha to the output size N and redraws the alpha edge as one anti-aliased
//!      pixel from logit / |grad logit|, pulling colour, normal and depth from just inside the contour.
//! The result lives in `s_*` buffers (planar fp16, N x N); Co1's own outputs `o_*` are left untouched, so scene mode and everything
//! that reads them is unaffected. Compose and the read-back functions use `s_*` while sharpening is on.
//!
//! Configuration (environment, read once when the pipeline is created; every value is optional):
//!   IMPOSTOR_SHARPEN         path of the Fu9 engine (<name>.engine with its <name>.meta.json); unset = no sharpening available
//!   IMPOSTOR_SHARPEN_RES     output size N (<= 512); 0 / unset = follow the network resolution
//!   IMPOSTOR_SHARPEN_BAND    width of the zone around the contour where alpha comes from the curve, in network pixels (default 2)
//!   IMPOSTOR_SHARPEN_MARGIN  how far inside the contour colour is taken from, in network pixels (default 1.5)
//!   IMPOSTOR_SHARPEN_CUT     0..1, how much of the network alpha is removed far outside the contour (default 0 = keep it)
//!   IMPOSTOR_SHARPEN_PULL    0 / 1, take colour from inside the contour (default 1)
use super::fu9::{Fu9Gpu, Fu9Meta};
use super::{cfg1d, dp, Meta, Pipeline};
use crate::trt::Engine;
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{result, sys, CudaFunction, CudaSlice, PushKernelArg};
use std::ffi::c_void;
use std::path::{Path, PathBuf};

/// Largest output edge of the sharpened image.
pub const MAX_SHARP_N: usize = 512;
/// Fu9 was trained and benchmarked on the full frame with the classic two hole-closing passes.
const FU9_HOLE_ITERS: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct SharpCfg {
    pub out_res: usize,
    pub band: f32,
    pub margin: f32,
    pub cut: f32,
    pub pull: bool,
}

impl SharpCfg {
    pub fn from_env() -> Self {
        let f = |k: &str, d: f32| std::env::var(k).ok().and_then(|v| v.trim().parse::<f32>().ok()).unwrap_or(d);
        Self {
            out_res: f("IMPOSTOR_SHARPEN_RES", 0.0).max(0.0) as usize,
            band: f("IMPOSTOR_SHARPEN_BAND", 2.0).max(0.0),
            margin: f("IMPOSTOR_SHARPEN_MARGIN", 1.5).max(0.0),
            cut: f("IMPOSTOR_SHARPEN_CUT", 0.0).clamp(0.0, 1.0),
            pull: f("IMPOSTOR_SHARPEN_PULL", 1.0) >= 0.5,
        }
    }
}

#[allow(dead_code)] // the slices keep the device buffers alive; kernels use the cached raw pointers
pub struct Sharpen {
    pub cfg: SharpCfg,
    engine: Engine, // declared before `fu9` so it is released before the buffers it is bound to
    fu9: Fu9Gpu,
    path: PathBuf,
    f_params: CudaFunction,
    f_sharpen: CudaFunction,
    zf: CudaSlice<u32>,
    zf2: CudaSlice<u32>,
    p2: CudaSlice<f32>,
    pub(super) s_rgb: CudaSlice<u16>,
    pub(super) s_nrm: CudaSlice<u16>,
    pub(super) s_alpha: CudaSlice<u16>,
    pub(super) s_depth: CudaSlice<u16>,
    /// band, margin, cut, pull as 4 floats on the device (read by k_sharpen), so the viewer can change them live
    cfgbuf: CudaSlice<f32>,
    p_cfg: u64,
    p_zf: u64,
    p_zf2: u64,
    p_p2: u64,
    pub(super) p_rgb: u64,
    pub(super) p_nrm: u64,
    pub(super) p_alpha: u64,
    pub(super) p_depth: u64,
}

impl Sharpen {
    pub fn new(pl: &Pipeline, fu9_engine: &Path, cfg: SharpCfg) -> Result<Self> {
        if pl.sig_mode || pl.fu7.is_some() || pl.fu9.is_some() {
            bail!("sharpening needs a Co1 style impostor engine (warp + network), not a signature / curve model");
        }
        let fm = Meta::load(fu9_engine)?;
        if !fm.is_fu9() {
            bail!("{} is a '{}' engine, sharpening needs the Fu9 silmask engine", fu9_engine.display(), fm.arch);
        }
        let f9: &Fu9Meta = fm.fu9.as_ref().ok_or_else(|| anyhow!("{} has no `fu9` section; re-export it with tools/export_fu9.py", fu9_engine.display()))?;
        if fm.k != pl.k || fm.src_res() != pl.src_res {
            bail!("Fu9 engine is K={} at {}px but Co1 runs K={} at {}px: both must use the same source views", fm.k, fm.src_res(), pl.k, pl.src_res);
        }
        if (fm.h_full() as f32 - pl.h_full).abs() > 1e-4 {
            bail!("Fu9 engine and Co1 engine were exported for different cameras (fov)");
        }
        let (st, module) = (&pl.stream, &pl.module);
        let f = |n: &str| module.load_function(n).map_err(|e| anyhow!("kernel {n}: {e:?}"));
        let (f_params, f_sharpen) = (f("k_sharp_params")?, f("k_sharpen")?);
        let fu9 = Fu9Gpu::new(st, module, f9, pl.k, pl.src_res)?;
        let engine = Engine::load(fu9_engine)?;
        fu9.check_and_bind(&engine, fu9_engine)?;
        let hw_s = pl.src_res * pl.src_res;
        let zf = st.alloc_zeros::<u32>(pl.k * hw_s)?;
        let zf2 = st.alloc_zeros::<u32>(pl.k * hw_s)?;
        let p2 = st.alloc_zeros::<f32>(super::NPARAMS)?;
        let n2 = MAX_SHARP_N * MAX_SHARP_N;
        let s_rgb = st.alloc_zeros::<u16>(3 * n2)?;
        let s_nrm = st.alloc_zeros::<u16>(3 * n2)?;
        let s_alpha = st.alloc_zeros::<u16>(n2)?;
        let s_depth = st.alloc_zeros::<u16>(n2)?;
        let cfgbuf = st.alloc_zeros::<f32>(4)?;
        let p_cfg = dp(&cfgbuf, st);
        let (p_zf, p_zf2, p_p2) = (dp(&zf, st), dp(&zf2, st), dp(&p2, st));
        let (p_rgb, p_nrm, p_alpha, p_depth) = (dp(&s_rgb, st), dp(&s_nrm, st), dp(&s_alpha, st), dp(&s_depth, st));
        println!(
            "[sharpen] Fu9 outline {} | out {} | band {} margin {} cut {} pull {}",
            fu9_engine.display(),
            if cfg.out_res == 0 { "= network resolution".to_string() } else { format!("{}px", cfg.out_res.min(MAX_SHARP_N)) },
            cfg.band, cfg.margin, cfg.cut, cfg.pull
        );
        let me = Self {
            cfg, engine, fu9, path: fu9_engine.to_path_buf(), f_params, f_sharpen, zf, zf2, p2, s_rgb, s_nrm, s_alpha, s_depth, cfgbuf, p_cfg,
            p_zf, p_zf2, p_p2, p_rgb, p_nrm, p_alpha, p_depth,
        };
        pl.ctx.bind_to_thread()?;
        me.upload_cfg(st.cu_stream())?;
        Ok(me)
    }

    /// The Fu9 engine file this step was loaded from.
    pub fn engine_path(&self) -> &Path {
        &self.path
    }

    /// Writes band / margin / cut / pull to the device (stream-ordered, so a captured graph sees the new values on its next launch).
    pub fn upload_cfg(&self, cu: sys::CUstream) -> Result<()> {
        let a = [self.cfg.band, self.cfg.margin, self.cfg.cut, if self.cfg.pull { 1.0f32 } else { 0.0 }];
        unsafe { result::memcpy_htod_async(self.p_cfg, &a[..], cu)? };
        Ok(())
    }

    /// New settings. The caller re-captures the graph when `out_res` changed (it is baked into the launch).
    pub fn set_cfg(&mut self, cfg: SharpCfg, cu: sys::CUstream) -> Result<()> {
        self.cfg = cfg;
        self.upload_cfg(cu)
    }

    /// Output edge for network resolution `res`.
    pub fn out_n(&self, res: usize) -> usize {
        if self.cfg.out_res == 0 { res.min(MAX_SHARP_N) } else { self.cfg.out_res.clamp(16, MAX_SHARP_N) }
    }

    /// Everything after Co1's network, at the output size set in the config. `mark` is the profiler hook (stage names: fu9 splat / fu9
    /// features / fu9 network / sharpen).
    pub fn run(&self, pl: &Pipeline, mark: &mut dyn FnMut(&'static str) -> Result<()>) -> Result<()> {
        self.run_at(pl, self.out_n(pl.res), mark)
    }

    /// `run` with an explicit output edge `out_n` (<= MAX_SHARP_N). Scene mode uses the sprite's own network resolution, so the sprite
    /// slot and the composite pass keep their layout.
    pub fn run_at(&self, pl: &Pipeline, out_n: usize, mark: &mut dyn FnMut(&'static str) -> Result<()>) -> Result<()> {
        let (st, p) = (&pl.stream, &pl.p);
        let (kk, ws) = (pl.k as i32, pl.src_res as i32);
        let hw_s = pl.src_res * pl.src_res;
        {
            let mut b = st.launch_builder(&self.f_params);
            b.arg(&p.params).arg(&self.p_p2).arg(&pl.h_full);
            unsafe { b.launch(cfg1d(64, 1))? };
        }
        {
            let (inf, nz) = (0x7F80_0000u32, (pl.k * hw_s) as i32);
            let mut b = st.launch_builder(&pl.f_fill);
            b.arg(&self.p_zf).arg(&inf).arg(&nz);
            unsafe { b.launch(cfg1d(pl.k * hw_s, 1))? };
        }
        {
            let f = pl.focal_s;
            let mut b = st.launch_builder(&pl.f_splat);
            b.arg(&p.depth16).arg(&p.vpos).arg(&p.vrot).arg(&self.p_p2).arg(&self.p_zf).arg(&kk).arg(&ws).arg(&ws).arg(&f);
            unsafe { b.launch(cfg1d(hw_s, pl.k))? };
        }
        let (mut cur, mut other) = (self.p_zf, self.p_zf2);
        for _ in 0..FU9_HOLE_ITERS {
            let mut b = st.launch_builder(&pl.f_close);
            b.arg(&cur).arg(&other).arg(&kk).arg(&ws).arg(&ws);
            unsafe { b.launch(cfg1d(hw_s, pl.k))? };
            std::mem::swap(&mut cur, &mut other);
        }
        mark("fu9 splat")?;
        self.fu9.inputs(st, cur, pl.k)?;
        mark("fu9 features")?;
        self.engine.enqueue(st.cu_stream() as *mut c_void)?;
        mark("fu9 network")?;
        {
            let (wt, wf, n) = (pl.res as i32, pl.src_res as i32, out_n.min(MAX_SHARP_N) as i32);
            let lg = self.fu9.logits_ptr();
            let mut b = st.launch_builder(&self.f_sharpen);
            b.arg(&p.o_rgb).arg(&p.o_nrm).arg(&p.o_alpha).arg(&p.o_depth).arg(&lg).arg(&p.params)
                .arg(&self.p_rgb).arg(&self.p_nrm).arg(&self.p_alpha).arg(&self.p_depth)
                .arg(&wt).arg(&wf).arg(&n).arg(&self.p_cfg);
            unsafe { b.launch(cfg1d((n * n) as usize, 1))? };
        }
        mark("sharpen")
    }
}
