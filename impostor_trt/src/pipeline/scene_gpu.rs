//! GPU side of scene mode (child module of `pipeline`: it needs the pipeline's private buffers and stages).
//!
//! * Resident assets: several assets live in VRAM at once (own raw / normal / depth / pose buffers). Rendering an object
//!   just re-points the pipeline's cached device pointers (`Ptrs`) at that asset's buffers, so the unchanged warp kernels
//!   and the unchanged TensorRT engine render it. No copies, no engine re-binding.
//! * `render_scene`: per frame: base pass (sky / floor / light cubes) -> for every visible object, far to near:
//!   [params upload, clear, splat, close, warp, TensorRT, `k_sprite` composite] -> present. Executed eagerly (not as a
//!   CUDA graph) because the number of objects and their assets change every frame.
use super::{cfg1d, dp, FrameParams, Pinned, Pipeline, MAX_HOLE_ITERS, NPARAMS};
use crate::asset::{HostAsset, NCH};
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{result, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::sync::Arc;

/// Scene mode draws each object as a billboard whose virtual camera distance, size and depth are derived from the warp-based models'
/// conventions; the signature model always renders as if the camera were 2.5 R away and takes its signature per object as an engine
/// input, which needs its own resident-signature bookkeeping and a validated sprite camera. Not done yet, so refuse instead of drawing
/// wrongly scaled sprites.
pub const SIG_SCENE_MSG: &str = "scene mode is not available for asset-signature models yet (use the orbit viewer)";

// scene parameter block layout, mirrored in kernels.cu (SP_*)
pub const SP_CAM_POS: usize = 0;
pub const SP_CAM_ROT: usize = 3;
pub const SP_TH_H: usize = 12;
pub const SP_TH_V: usize = 13;
pub const SP_W: usize = 14;
pub const SP_H: usize = 15;
pub const SP_NLIGHT: usize = 16;
pub const SP_AMBIENT: usize = 17;
pub const SP_FOG: usize = 18;
pub const SP_LIGHTS: usize = 32;
pub const LIGHT_STRIDE: usize = 12;
pub const MAX_LIGHTS: usize = 8;
/// start of the per-object records
pub const SP_OBJ: usize = SP_LIGHTS + MAX_LIGHTS * LIGHT_STRIDE;
/// floats per object record (see k_sprite)
pub const OBJ_STRIDE: usize = 20;
/// most objects drawn per frame (the nearest ones)
pub const MAX_OBJ: usize = 64;
pub const SP_TOTAL: usize = SP_OBJ + MAX_OBJ * OBJ_STRIDE;
/// largest scene image
pub const MAX_SCENE_PX: usize = 1920 * 1080;

/// One object to draw this frame.
pub struct ObjDraw {
    pub asset: String,
    /// target camera in the object's local frame (the warp / network input)
    pub fp: FrameParams,
    pub hole_iters: usize,
    /// target (network) resolution for THIS object (LOD: far / small objects run a smaller network pass)
    pub res: usize,
    /// screen rectangle [x0, y0, x1, y1) the sprite can cover
    pub rect: [i32; 4],
    /// k_sprite record
    pub rec: [f32; OBJ_STRIDE],
}

pub struct SceneFrame {
    pub w: u32,
    pub h: u32,
    /// first SP_OBJ floats of the scene parameter block (camera, lights, ...)
    pub head: Vec<f32>,
    /// far to near
    pub objs: Vec<ObjDraw>,
}

#[allow(dead_code)] // buffers are held only to keep them alive
struct Resident {
    raw: CudaSlice<u8>,
    nrm16: CudaSlice<u16>,
    depth16: CudaSlice<u16>,
    vpos: CudaSlice<f32>,
    vrot: CudaSlice<f32>,
    /// raw, nrm16, depth16, vpos, vrot
    ptrs: [u64; 5],
}

pub struct SceneGpu {
    f_base: CudaFunction,
    f_sprite: CudaFunction,
    f_present: CudaFunction,
    #[allow(dead_code)]
    sc: CudaSlice<f32>,
    #[allow(dead_code)]
    sz: CudaSlice<f32>,
    #[allow(dead_code)]
    sp: CudaSlice<f32>,
    sc_ptr: u64,
    sz_ptr: u64,
    sp_ptr: u64,
    /// per output slot: scene block (SP_TOTAL floats) followed by MAX_OBJ frame-parameter blocks
    stage: Vec<Pinned<f32>>,
    residents: HashMap<String, Resident>,
}

impl SceneGpu {
    pub fn new(stream: &Arc<CudaStream>, module: &Arc<CudaModule>) -> Result<Self> {
        let f = |n: &str| module.load_function(n).map_err(|e| anyhow!("kernel {n}: {e:?}"));
        let st = stream;
        let sc = st.alloc_zeros::<f32>(3 * MAX_SCENE_PX)?;
        let sz = st.alloc_zeros::<f32>(MAX_SCENE_PX)?;
        let sp = st.alloc_zeros::<f32>(SP_TOTAL)?;
        let (sc_ptr, sz_ptr, sp_ptr) = (dp(&sc, st), dp(&sz, st), dp(&sp, st));
        let mut stage = Vec::new();
        for _ in 0..2 {
            stage.push(Pinned::<f32>::new(SP_TOTAL + MAX_OBJ * NPARAMS)?);
        }
        Ok(Self { f_base: f("k_scene_base")?, f_sprite: f("k_sprite")?, f_present: f("k_scene_present")?, sc, sz, sp, sc_ptr, sz_ptr, sp_ptr, stage, residents: HashMap::new() })
    }
}

fn cfg2d(w: usize, h: usize) -> LaunchConfig {
    LaunchConfig { grid_dim: (((w + 15) / 16) as u32, ((h + 15) / 16) as u32, 1), block_dim: (16, 16, 1), shared_mem_bytes: 0 }
}

impl Pipeline {
    pub fn has_resident(&self, name: &str) -> bool {
        self.scene.residents.contains_key(name)
    }

    pub fn drop_resident(&mut self, name: &str) {
        let _ = self.stream.synchronize();
        self.scene.residents.remove(name);
    }

    /// Loads / initialises the engine for every resolution in `rs` (one eager network pass each) so the first scene frame that
    /// picks a resolution does not stall on TensorRT's lazy initialisation. Restores the current resolution afterwards.
    pub fn warm_resolutions(&mut self, rs: &[usize]) -> Result<()> {
        self.ctx.bind_to_thread()?;
        self.stream.synchronize()?;
        let (saved_res, saved_iters) = (self.res, self.hole_iters);
        let mut outcome = Ok(());
        for &r in rs {
            if r == 0 || r > self.src_res {
                continue;
            }
            outcome = self.warm_one(r);
            if outcome.is_err() {
                break;
            }
        }
        self.res = saved_res;
        self.hole_iters = saved_iters;
        if self.dyn_range.is_some() {
            self.graph_stale = true; // the dynamic engine's shapes were re-bound: re-capture the orbit graph before its next replay
        }
        outcome
    }

    fn warm_one(&mut self, r: usize) -> Result<()> {
        self.ensure_engine(r)?;
        self.res = r;
        self.run_net_stages(&mut |_| Ok(()))?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Uploads an asset into its own VRAM buffers (alongside the one in the orbit viewer) for scene mode.
    pub fn add_resident(&mut self, a: &HostAsset) -> Result<()> {
        if self.sig_mode {
            bail!(SIG_SCENE_MSG);
        }
        if a.res != self.src_res {
            bail!("asset resolution {} != source resolution {} of the engine", a.res, self.src_res);
        }
        if self.scene.residents.contains_key(&a.name) {
            return Ok(());
        }
        if a.raw.len() != a.n * NCH * a.res * a.res {
            bail!("asset {} has no pixel data (already released)", a.name);
        }
        self.ctx.bind_to_thread()?;
        let hw = self.src_res * self.src_res;
        let n = a.n;
        let st = self.stream.clone();
        let raw = st.alloc_zeros::<u8>(n * NCH * hw)?;
        let nrm16 = st.alloc_zeros::<u16>(n * 3 * hw)?;
        let depth16 = st.alloc_zeros::<u16>(n * hw)?;
        let vpos = st.alloc_zeros::<f32>(n * 3)?;
        let vrot = st.alloc_zeros::<f32>(n * 9)?;
        let ptrs = [dp(&raw, &st), dp(&nrm16, &st), dp(&depth16, &st), dp(&vpos, &st), dp(&vrot, &st)];
        let vpos_h: Vec<f32> = a.pos.iter().flat_map(|p| p.iter().map(|&x| x as f32)).collect();
        let vrot_h: Vec<f32> = a.rot.iter().flat_map(|r| r.iter().map(|&x| x as f32)).collect();
        unsafe {
            result::memcpy_htod_async(ptrs[0], &a.raw, self.cu())?;
            result::memcpy_htod_async(ptrs[3], &vpos_h, self.cu())?;
            result::memcpy_htod_async(ptrs[4], &vrot_h, self.cu())?;
        }
        self.stream.synchronize()?;
        let (nn, hwi, cam) = (n as i32, hw as i32, a.normal_cam as i32);
        {
            let mut b = self.stream.launch_builder(&self.f_prep);
            b.arg(&ptrs[0]).arg(&ptrs[4]).arg(&ptrs[1]).arg(&ptrs[2]).arg(&nn).arg(&hwi).arg(&cam);
            unsafe { b.launch(cfg1d(hw, n))? };
        }
        self.stream.synchronize()?;
        self.scene.residents.insert(a.name.clone(), Resident { raw, nrm16, depth16, vpos, vrot, ptrs });
        Ok(())
    }

    /// Renders one first-person scene frame into output slot `slot` (read it back with `wait_n`).
    pub fn render_scene(&mut self, f: &SceneFrame, slot: usize) -> Result<()> {
        if self.sig_mode {
            bail!(SIG_SCENE_MSG);
        }
        let npix = (f.w as usize) * (f.h as usize);
        if npix == 0 || npix > MAX_SCENE_PX {
            bail!("scene image {}x{} is outside 1..={} pixels", f.w, f.h, MAX_SCENE_PX);
        }
        if f.head.len() != SP_OBJ {
            bail!("scene header has {} floats, expected {}", f.head.len(), SP_OBJ);
        }
        self.ctx.bind_to_thread()?;
        // the objects re-point the shared device pointers; always restore them (the orbit viewer's CUDA graph baked the originals)
        let saved = (self.p.raw, self.p.nrm16, self.p.depth16, self.p.vpos, self.p.vrot);
        let saved_iters = self.hole_iters;
        let saved_res = self.res;
        let r = self.render_scene_inner(f, slot);
        self.p.raw = saved.0;
        self.p.nrm16 = saved.1;
        self.p.depth16 = saved.2;
        self.p.vpos = saved.3;
        self.p.vrot = saved.4;
        self.hole_iters = saved_iters;
        self.res = saved_res;
        if self.dyn_range.is_some() {
            // objects bound other resolutions to the dynamic engine: the orbit viewer's captured graph is stale until re-captured
            self.graph_stale = true;
        }
        r
    }

    fn render_scene_inner(&mut self, f: &SceneFrame, slot: usize) -> Result<()> {
        let (w, h) = (f.w as usize, f.h as usize);
        let npix = w * h;
        let cu = self.cu();
        let nobj = f.objs.len().min(MAX_OBJ);
        {
            let stg = self.scene.stage[slot].as_mut_slice();
            stg[..SP_OBJ].copy_from_slice(&f.head);
            for (i, o) in f.objs.iter().enumerate().take(MAX_OBJ) {
                stg[SP_OBJ + i * OBJ_STRIDE..SP_OBJ + (i + 1) * OBJ_STRIDE].copy_from_slice(&o.rec);
                let po = SP_TOTAL + i * NPARAMS;
                stg[po..po + NPARAMS].copy_from_slice(&o.fp.to_array());
            }
        }
        let (sc, sz, sp) = (self.scene.sc_ptr, self.scene.sz_ptr, self.scene.sp_ptr);
        unsafe {
            result::memcpy_htod_async(sp, &self.scene.stage[slot].as_slice()[..SP_TOTAL], cu)?;
        }
        self.slots[slot].ev_start.record(&self.stream)?;
        {
            let mut b = self.stream.launch_builder(&self.scene.f_base);
            b.arg(&sp).arg(&sc).arg(&sz);
            unsafe { b.launch(cfg2d(w, h))? };
        }
        for (i, o) in f.objs.iter().enumerate().take(nobj) {
            let ptrs = match self.scene.residents.get(&o.asset) {
                Some(r) => r.ptrs,
                None => continue,
            };
            let [x0, y0, x1, y1] = o.rect;
            let (bw, bh) = ((x1 - x0).max(0), (y1 - y0).max(0));
            if bw == 0 || bh == 0 {
                continue;
            }
            self.p.raw = ptrs[0];
            self.p.nrm16 = ptrs[1];
            self.p.depth16 = ptrs[2];
            self.p.vpos = ptrs[3];
            self.p.vrot = ptrs[4];
            self.hole_iters = o.hole_iters.clamp(2, MAX_HOLE_ITERS);
            if o.res != self.res {
                // per-object resolution: a dynamic engine just re-binds its shapes; static engines are separate files (lazy-loaded).
                // Objects are drawn far -> near, so the resolution mostly rises along the frame: few switches per frame.
                self.ensure_engine(o.res)?;
                self.res = o.res;
            }
            unsafe {
                result::memcpy_htod_async(self.p.params, &self.scene.stage[slot].as_slice()[SP_TOTAL + i * NPARAMS..SP_TOTAL + (i + 1) * NPARAMS], cu)?;
            }
            self.run_net_stages(&mut |_| Ok(()))?;
            let obj_ptr = sp + ((SP_OBJ + i * OBJ_STRIDE) * std::mem::size_of::<f32>()) as u64;
            let wt = self.res as i32;
            let p = &self.p;
            let mut b = self.stream.launch_builder(&self.scene.f_sprite);
            b.arg(&sp).arg(&obj_ptr).arg(&p.o_rgb).arg(&p.o_nrm).arg(&p.o_alpha).arg(&p.o_depth).arg(&sc).arg(&sz).arg(&wt).arg(&x0).arg(&y0).arg(&bw).arg(&bh);
            unsafe { b.launch(cfg2d(bw as usize, bh as usize))? };
        }
        {
            let disp = self.p.disp;
            let (wi, hi) = (w as i32, h as i32);
            let mut b = self.stream.launch_builder(&self.scene.f_present);
            b.arg(&sc).arg(&disp).arg(&wi).arg(&hi);
            unsafe { b.launch(cfg2d(w, h))? };
        }
        let s = &mut self.slots[slot];
        s.ev_end.record(&self.stream)?;
        unsafe {
            result::memcpy_dtoh_async(&mut s.out.as_mut_slice()[..npix], self.p.disp, cu)?;
        }
        s.ev_done.record(&self.stream)?;
        Ok(())
    }
}
