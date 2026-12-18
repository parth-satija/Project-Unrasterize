//! GPU side of scene mode (child module of `pipeline`: it needs the pipeline's private buffers and stages).
//!
//! * Resident assets: several assets live in VRAM at once (own raw / normal / depth / pose buffers). Rendering an object
//!   just re-points the pipeline's cached device pointers (`Ptrs`) at that asset's buffers, so the unchanged warp kernels
//!   and the unchanged TensorRT engine render it. No copies, no engine re-binding.
//! * `render_scene`: per frame, a list of pass executors (`ScenePass`, default order `DEFAULT_SCENE_PASSES`): base pass (sky / floor /
//!   light cubes) -> sprite pass [for every object whose sprite is stale: params upload, clear, splat, close, warp, TensorRT, copy into the
//!   object's sprite slot; DLSS SR right after, when allowed] -> composite (`k_sprite`, every object far to near from its slot) -> present.
//!   Executed eagerly (not as a
//!   CUDA graph) because the number of objects and their assets change every frame.
use super::sr_backend::{SrBuffers, SrRuntime, SR_STRIDE};
use super::{cfg1d, dp, FrameParams, Pinned, Pipeline, MAX_HOLE_ITERS, NPARAMS};
use crate::asset::{HostAsset, NCH};
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{result, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

/// Scene mode draws each object as a billboard whose virtual camera distance, size and depth are derived from the warp-based models'
/// conventions; the signature model always renders as if the camera were 2.5 R away and takes its signature per object as an engine
/// input, which needs its own resident-signature bookkeeping and a validated sprite camera. Not done yet, so refuse instead of drawing
/// wrongly scaled sprites.
pub const SIG_SCENE_MSG: &str = "scene mode is not available for asset-signature models yet (use the orbit viewer)";

// scene parameter block layout and caps: defined once, in scene_layout.rs (kernels.cu gets them through the generated header)
pub use crate::scene_layout::{
    LIGHT_STRIDE, MAX_LIGHTS, MAX_OBJ, MAX_SCENE_PX, OBJ_STRIDE, SP_AMBIENT, SP_CAM_POS, SP_CAM_ROT, SP_FOG, SP_H, SP_LIGHTS,
    SP_NLIGHT, SP_OBJ, SP_TH_H, SP_TH_V, SP_TOTAL, SP_W,
};
/// most objects that go through DLSS Super Resolution in one frame (each is its own DLSS viewport)
pub const MAX_SR: usize = 8;
/// scene mode: sprites below this network resolution skip the Fu9 sharpening pass (see `Pipeline::pass_sprites`)
pub const SCENE_SHARPEN_MIN_RES: usize = 48;
/// the Depth view of `GpuAov` maps scene z from 0 (bright) to this many metres (black)
pub const AOV_DEPTH_RANGE_M: f32 = 60.0;
/// floats a `custom:kernel` pass can be given (`params` in the graph); the kernel reads them through its last argument
pub const CUSTOM_PARAMS: usize = 8;
/// where the per-object DLSS parameter blocks start in a staging buffer (after the scene block and the frame-parameter blocks)
const SR_OFF: usize = SP_TOTAL + MAX_OBJ * NPARAMS;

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
    /// sprite cache slot that holds (or will hold) this object's network output between frames (see `SpriteCache` in scene.rs)
    pub slot: usize,
    /// the slot already holds a sprite that is good enough: skip warp + network, only composite it
    pub reuse: bool,
    /// identity of the cache entry (placement hash); bookkeeping for the CPU side only
    pub key: u64,
    /// the sprite's size on screen in pixels this frame (INFINITY when the object fills the view); used by the DLSS SR planner
    pub span_px: f64,
    /// set by the session when this object goes through DLSS Super Resolution this frame (see `Session::plan_sr`)
    pub sr: Option<SrDraw>,
    /// the object's own say in whether it may use DLSS (`RenderPolicy::sr`); read by the session's SR planner
    pub sr_mode: SrMode,
}

/// Whether an object may go through DLSS Super Resolution (the render side's copy of `unr_world::components::SrMode`: this crate does
/// not know the world).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SrMode {
    /// the planner decides (only an object that needs more pixels than the highest native resolution)
    #[default]
    Auto,
    /// never
    Off,
    /// always (when DLSS is on): rendered at the highest native resolution and upscaled
    Force,
}

/// DLSS Super Resolution job of one object: it is rendered by the network at `ObjDraw::res` (the native cap) with a jittered sprite
/// camera, upscaled to `out_px` x `out_px` and composited from that.
#[derive(Clone, Copy, Debug)]
pub struct SrDraw {
    pub out_px: usize,
}

pub struct SceneFrame {
    pub w: u32,
    pub h: u32,
    /// first SP_OBJ floats of the scene parameter block (camera, lights, ...)
    pub head: Vec<f32>,
    /// far to near
    pub objs: Vec<ObjDraw>,
    /// hash of the settings the sprite cache depends on (resolutions, LOD, camera model); a change invalidates every sprite
    pub cache_cfg: u64,
    /// stale sprites that did not get a network pass this frame (over the per-frame budget): they get theirs in the next frames,
    /// so the frame has to be repeated even if nothing else changes
    pub deferred: usize,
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

/// One cached sprite: the network output (fp16 rgb, normal, alpha, depth) of an object's last warp + network run. The buffers
/// hold `cap` pixels (>= the largest resolution rendered into this slot so far, squared); far objects run tiny LOD passes, so
/// slots only grow when an object really needs more pixels. `filled` is false until a network pass has written it.
#[allow(dead_code)] // buffers are held only to keep them alive
struct Sprite {
    rgb: CudaSlice<u16>,
    nrm: CudaSlice<u16>,
    alpha: CudaSlice<u16>,
    depth: CudaSlice<u16>,
    ptrs: [u64; 4],
    cap: usize,
    filled: bool,
}

pub struct SceneGpu {
    /// DLSS Super Resolution backend; first field, so it is dropped before the CUDA buffers it shares memory with
    sr: Option<SrRuntime>,
    /// the `custom:kernel` passes of the active render graph (`ScenePass::Custom(i)` runs entry `i`)
    custom: Vec<CustomKernel>,
    f_aov_fill: CudaFunction,
    f_aov_depth: CudaFunction,
    /// the backend failed (it is switched off until the session resets it)
    sr_error: Option<String>,
    /// a non-fatal reason why an object was drawn without DLSS (e.g. no DLSS mode accepts its sizes)
    sr_note: Option<String>,
    /// objects that were drawn through DLSS in the last frame
    sr_drawn: usize,
    f_sr_pack: CudaFunction,
    f_sprite_sr: CudaFunction,
    #[allow(dead_code)]
    sr_blk: CudaSlice<f32>,
    sr_blk_ptr: u64,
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
    f_copy: CudaFunction,
    /// sprite cache, one optional slot per drawable object (allocated on first use)
    sprites: Vec<Option<Sprite>>,
}

impl SceneGpu {
    pub fn new(stream: &Arc<CudaStream>, module: &Arc<CudaModule>) -> Result<Self> {
        let f = |n: &str| module.load_function(n).map_err(|e| anyhow!("kernel {n}: {e:?}"));
        let st = stream;
        let sc = st.alloc_zeros::<f32>(3 * MAX_SCENE_PX)?;
        let sz = st.alloc_zeros::<f32>(MAX_SCENE_PX)?;
        let sp = st.alloc_zeros::<f32>(SP_TOTAL)?;
        let (sc_ptr, sz_ptr, sp_ptr) = (dp(&sc, st), dp(&sz, st), dp(&sp, st));
        let sr_blk = st.alloc_zeros::<f32>(MAX_SR * SR_STRIDE)?;
        let sr_blk_ptr = dp(&sr_blk, st);
        let mut stage = Vec::new();
        for _ in 0..2 {
            stage.push(Pinned::<f32>::new(SR_OFF + MAX_SR * SR_STRIDE)?);
        }
        Ok(Self {
            sr: None,
            custom: Vec::new(),
            f_aov_fill: f("k_aov_fill")?,
            f_aov_depth: f("k_aov_depth")?,
            sr_error: None,
            sr_note: None,
            sr_drawn: 0,
            f_sr_pack: f("k_sr_pack")?,
            f_sprite_sr: f("k_sprite_sr")?,
            sr_blk,
            sr_blk_ptr,
            f_base: f("k_scene_base")?,
            f_sprite: f("k_sprite")?,
            f_present: f("k_scene_present")?,
            sc,
            sz,
            sp,
            sc_ptr,
            sz_ptr,
            sp_ptr,
            stage,
            residents: HashMap::new(),
            f_copy: f("k_copy_u16")?,
            sprites: (0..MAX_OBJ).map(|_| None).collect(),
        })
    }
}

/// A `custom:kernel` pass as the render graph describes it: CUDA source, the entry point to launch and up to `CUSTOM_PARAMS` floats.
///
/// The kernel is compiled by NVRTC with the scene layout header (`SP_*`, `MAX_OBJ`, ... from `scene_layout.rs`) in front of `source`, and
/// launched over the scene image (16 x 16 threads per block) between the passes the graph puts it between. Its signature is fixed:
///
/// ```text
/// extern "C" __global__ void entry(const float* P,   // the scene parameter block (camera, lights, ... see scene_layout.rs)
///                                  float* colour,    // scene colour, 3 floats per pixel (linear, 0..1), read / write
///                                  float* z,         // scene z-depth in metres along the camera axis, 1 float per pixel, read / write
///                                  int w, int h,     // the scene image size
///                                  const float* user)// the `params` floats of the pass, CUSTOM_PARAMS of them
/// ```
///
/// Like a script, a kernel is trusted code: an out-of-range write corrupts the frame (or the context).
#[derive(Clone, Debug, PartialEq)]
pub struct CustomKernelSpec {
    /// the pass name (used in error messages and as the file name NVRTC reports)
    pub name: String,
    /// CUDA C++ source
    pub source: String,
    /// the `extern "C" __global__` function to launch
    pub entry: String,
    /// the `user` array (at most `CUSTOM_PARAMS`)
    pub params: Vec<f32>,
}

struct CustomKernel {
    func: CudaFunction,
    /// held to keep the device array alive
    #[allow(dead_code)]
    params: CudaSlice<f32>,
    params_ptr: u64,
}

/// Which scene buffer a GPU debug view shows that the lit picture does not (doc 03 section 5). `Beauty` and the plan-based views of
/// `unr-render::aov` need no GPU work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuAov {
    /// the surface normal in world space, as colour (0.5 + 0.5 n), over grey
    Normal,
    /// the sprite alpha, as grey
    Alpha,
    /// the scene z-depth as a palette (`AOV_DEPTH_RANGE_M`), near = bright
    Depth,
}

/// One stage of the scene frame. `Pipeline::render_scene_passes` executes a list of these in order; the render graph
/// (`unr-render::graph`) decides the list, and `DEFAULT_SCENE_PASSES` is today's fixed pipeline. Passes talk to each other only through
/// the frame's shared resources (scene colour / z, the sprite slot pool), never through locals, so a pass can be left out or reordered by
/// the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScenePass {
    /// `k_scene_base`: sky, floor and light cubes into scene colour + z
    Base,
    /// warp + TensorRT for the objects whose sprite is stale or new, into their slots of the sprite pool
    Sprites,
    /// DLSS Super Resolution is allowed this frame. It still executes inside `Sprites` (its input is the network output that is still
    /// in the shared buffers), so this entry only switches it on; its position in the list does not matter
    SuperRes,
    /// `k_sprite` / `k_sprite_sr` for every object, far to near, from the sprite pool
    Composite,
    /// `k_scene_present`: tone / format into the display buffer
    Present,
    /// A GPU debug view. Like `SuperRes` it only switches something on: the composite pass draws the view instead of the lit picture
    /// (normal, alpha) or turns its z into a palette when it is done (depth), so the list must contain `Composite`; where the entry
    /// stands does not matter
    Aov(GpuAov),
    /// the `i`-th kernel of `Pipeline::set_custom_kernels`, run where it stands in the list
    Custom(usize),
}

/// Today's fixed pipeline.
pub const DEFAULT_SCENE_PASSES: [ScenePass; 5] = [ScenePass::Base, ScenePass::Sprites, ScenePass::SuperRes, ScenePass::Composite, ScenePass::Present];

/// State of the frame being drawn that more than one pass needs (what the graph calls resources that are not device buffers).
struct SceneRun<'a> {
    f: &'a SceneFrame,
    slot: usize,
    w: usize,
    h: usize,
    npix: usize,
    nobj: usize,
    /// per object: its DLSS job (set up in `scene_begin`)
    sr_objs: Vec<Option<SrObj>>,
    /// per object: DLSS produced its colour this frame (written by the sprite pass, read by the composite pass)
    sr_ok: Vec<bool>,
    /// `sr_begin_frame` ran, so the DLSS frame has to be ended
    sr_frame: bool,
    /// the GPU debug view of this frame (`ScenePass::Aov`)
    aov: Option<GpuAov>,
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

    /// Device pointers of sprite slot `slot` (rgb, normal, alpha, depth), big enough for a `res` x `res` sprite. Allocated on first use
    /// and re-allocated (empty) when a bigger sprite is needed; capacity grows with headroom because a new allocation stalls the GPU.
    fn sprite_ptrs(&mut self, slot: usize, res: usize) -> Result<[u64; 4]> {
        let need = res * res;
        let have = self.scene.sprites[slot].as_ref().map_or(0, |s| s.cap);
        if have < need {
            self.ctx.bind_to_thread()?;
            let hw_max = self.src_res * self.src_res;
            // Slots start at a size that holds the sprites of far and medium objects; a slot that ever needs more (a near object)
            // jumps straight to the full size, so a slot is re-allocated at most once instead of at every LOD step.
            let base = (128 * 128).min(hw_max);
            let cap = if need <= base { base } else { hw_max.max(need) };
            if self.scene.sprites[slot].is_some() {
                self.stream.synchronize()?; // queued kernels may still read the old buffers
            }
            let st = self.stream.clone();
            let rgb = st.alloc_zeros::<u16>(3 * cap)?;
            let nrm = st.alloc_zeros::<u16>(3 * cap)?;
            let alpha = st.alloc_zeros::<u16>(cap)?;
            let depth = st.alloc_zeros::<u16>(cap)?;
            let ptrs = [dp(&rgb, &st), dp(&nrm, &st), dp(&alpha, &st), dp(&depth, &st)];
            self.scene.sprites[slot] = Some(Sprite { rgb, nrm, alpha, depth, ptrs, cap, filled: false });
        }
        self.scene.sprites[slot].as_ref().map(|s| s.ptrs).ok_or_else(|| anyhow!("sprite slot {slot} missing"))
    }

    /// Does this sprite slot hold the output of a completed network pass?
    pub fn sprite_filled(&self, slot: usize) -> bool {
        self.scene.sprites.get(slot).and_then(|s| s.as_ref()).map_or(false, |s| s.filled)
    }

    /// device-to-device fp16 copy of `n` elements
    fn copy_u16(&self, src: u64, dst: u64, n: usize) -> Result<()> {
        let ni = n as i32;
        let mut b = self.stream.launch_builder(&self.scene.f_copy);
        b.arg(&src).arg(&dst).arg(&ni);
        unsafe { b.launch(cfg1d(n, 1))? };
        Ok(())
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
        self.render_scene_passes(f, slot, &DEFAULT_SCENE_PASSES)
    }

    /// `render_scene` with an explicit pass list: the passes run in the order given, and a pass that is not in the list does no work.
    /// Every pass appears at most once.
    pub fn render_scene_passes(&mut self, f: &SceneFrame, slot: usize, passes: &[ScenePass]) -> Result<()> {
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
        let r = self.run_scene_passes(f, slot, passes);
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

    /// Runs `passes` in order on one frame, between `scene_begin` and `scene_end`.
    fn run_scene_passes(&mut self, f: &SceneFrame, slot: usize, passes: &[ScenePass]) -> Result<()> {
        let mut run = self.scene_begin(f, slot, passes.contains(&ScenePass::SuperRes))?;
        run.aov = passes.iter().find_map(|p| if let ScenePass::Aov(a) = p { Some(*a) } else { None });
        for p in passes {
            match p {
                ScenePass::Base => self.pass_base(&run)?,
                ScenePass::Sprites => self.pass_sprites(&mut run)?,
                ScenePass::SuperRes | ScenePass::Aov(_) => {} // switches, see their docs
                ScenePass::Composite => self.pass_composite(&run)?,
                ScenePass::Present => self.pass_present(&run)?,
                ScenePass::Custom(i) => self.pass_custom(&run, *i)?,
            }
        }
        self.scene_end(run)
    }

    /// Start of every scene frame: the DLSS frame, parameter staging and upload, the timing event.
    fn scene_begin<'a>(&mut self, f: &'a SceneFrame, slot: usize, sr_allowed: bool) -> Result<SceneRun<'a>> {
        let (w, h) = (f.w as usize, f.h as usize);
        let npix = w * h;
        let cu = self.cu();
        let nobj = f.objs.len().min(MAX_OBJ);
        // DLSS Super Resolution: which objects go through it this frame, and the sub-pixel jitter their sprite cameras must render with
        let sr_objs = if sr_allowed {
            self.sr_begin_frame(f, nobj)
        } else {
            self.scene.sr_drawn = 0;
            let mut none = Vec::new();
            none.resize_with(nobj, || None);
            none
        };
        let n_sr = sr_objs.iter().flatten().count();
        let sr_ok = vec![false; nobj];
        {
            let stg = self.scene.stage[slot].as_mut_slice();
            stg[..SP_OBJ].copy_from_slice(&f.head);
            for (i, o) in f.objs.iter().enumerate().take(MAX_OBJ) {
                stg[SP_OBJ + i * OBJ_STRIDE..SP_OBJ + (i + 1) * OBJ_STRIDE].copy_from_slice(&o.rec);
                let po = SP_TOTAL + i * NPARAMS;
                let mut fp = o.fp;
                if let Some(s) = sr_objs.get(i).and_then(|x| x.as_ref()) {
                    fp.trot = jitter_trot(fp.trot, fp.ht, o.res, s.jitter);
                }
                stg[po..po + NPARAMS].copy_from_slice(&fp.to_array());
            }
            for s in sr_objs.iter().flatten() {
                let off = SR_OFF + s.k * SR_STRIDE;
                stg[off..off + SR_STRIDE].copy_from_slice(&s.block);
            }
        }
        let sp = self.scene.sp_ptr;
        unsafe {
            result::memcpy_htod_async(sp, &self.scene.stage[slot].as_slice()[..SP_TOTAL], cu)?;
            if n_sr > 0 {
                result::memcpy_htod_async(self.scene.sr_blk_ptr, &self.scene.stage[slot].as_slice()[SR_OFF..SR_OFF + n_sr * SR_STRIDE], cu)?;
            }
        }
        self.slots[slot].ev_start.record(&self.stream)?;
        Ok(SceneRun { f, slot, w, h, npix, nobj, sr_objs, sr_ok, sr_frame: sr_allowed, aov: None })
    }

    /// `ScenePass::Base`: sky / floor / light cubes into scene colour + z.
    fn pass_base(&self, run: &SceneRun) -> Result<()> {
        let (sc, sz, sp) = (self.scene.sc_ptr, self.scene.sz_ptr, self.scene.sp_ptr);
        let mut b = self.stream.launch_builder(&self.scene.f_base);
        b.arg(&sp).arg(&sc).arg(&sz);
        unsafe { b.launch(cfg2d(run.w, run.h))? };
        Ok(())
    }

    /// `ScenePass::Sprites` (and DLSS, when allowed): network passes into the sprite slot pool.
    fn pass_sprites(&mut self, run: &mut SceneRun) -> Result<()> {
        let f = run.f;
        let (slot, nobj, cu) = (run.slot, run.nobj, self.cu());
        let sr_objs = &run.sr_objs;
        let sr_ok = &mut run.sr_ok;
        // 1) Network passes for the objects whose sprite is stale or new, grouped by resolution. Every sprite ends up in its own
        // slot, so the order of the passes does not matter, and on a dynamic engine each change of resolution re-binds all shapes,
        // which costs far more than the pass of a small sprite. (Compositing below still goes far to near.)
        let mut order: Vec<usize> = Vec::new();
        let mut spr: Vec<Option<[u64; 4]>> = vec![None; nobj];
        for (i, o) in f.objs.iter().enumerate().take(nobj) {
            let [x0, y0, x1, y1] = o.rect;
            if x1 <= x0 || y1 <= y0 {
                continue;
            }
            if o.slot >= MAX_OBJ {
                bail!("sprite slot {} is out of range (max {MAX_OBJ})", o.slot);
            }
            spr[i] = Some(self.sprite_ptrs(o.slot, o.res)?);
            let have = self.scene.sprites[o.slot].as_ref().map_or(false, |s| s.filled);
            // an object that goes through DLSS is rendered every frame (the jitter changes), whatever its cached sprite says
            if !(o.reuse && have) || sr_objs[i].is_some() {
                order.push(i);
            }
        }
        order.sort_by_key(|&i| f.objs[i].res);
        for &i in &order {
            let o = &f.objs[i];
            let Some(sprite) = spr[i] else { continue };
            let ptrs = match self.scene.residents.get(&o.asset) {
                Some(r) => r.ptrs,
                None => {
                    if let Some(s) = self.scene.sprites[o.slot].as_mut() {
                        s.filled = false;
                    }
                    continue;
                }
            };
            self.p.raw = ptrs[0];
            self.p.nrm16 = ptrs[1];
            self.p.depth16 = ptrs[2];
            self.p.vpos = ptrs[3];
            self.p.vrot = ptrs[4];
            self.hole_iters = o.hole_iters.clamp(2, MAX_HOLE_ITERS);
            if o.res != self.res {
                // per-object resolution: a dynamic engine just re-binds its shapes; static engines are separate files (lazy-loaded)
                self.ensure_engine(o.res)?;
                self.res = o.res;
            }
            unsafe {
                result::memcpy_htod_async(self.p.params, &self.scene.stage[slot].as_slice()[SP_TOTAL + i * NPARAMS..SP_TOTAL + (i + 1) * NPARAMS], cu)?;
            }
            self.run_net_stages(&mut |_| Ok(()))?;
            let n = o.res * o.res;
            // Co1 + Fu9 sharpening (the same switch as the orbit viewer): runs on this object's re-pointed asset buffers and parameter block, at
            // the sprite's own resolution, and its sharpened planes replace the network's own in the sprite slot (and in DLSS' input).
            // Tiny far-away sprites are left alone: a few pixels on screen gain nothing from a second network pass.
            let (src_rgb, src_nrm, src_alpha, src_depth) = match self.sharp.as_ref().filter(|_| self.sharp_on && o.res >= SCENE_SHARPEN_MIN_RES && o.res <= super::sharpen::MAX_SHARP_N) {
                Some(sh) => {
                    sh.run_at(self, o.res, &mut |_| Ok(()))?;
                    (sh.p_rgb, sh.p_nrm, sh.p_alpha, sh.p_depth)
                }
                None => (self.p.o_rgb, self.p.o_nrm, self.p.o_alpha, self.p.o_depth),
            };
            self.copy_u16(src_rgb, sprite[0], 3 * n)?;
            self.copy_u16(src_nrm, sprite[1], 3 * n)?;
            self.copy_u16(src_alpha, sprite[2], n)?;
            self.copy_u16(src_depth, sprite[3], n)?;
            if let Some(s) = self.scene.sprites[o.slot].as_mut() {
                s.filled = true;
            }
            // DLSS: the network output of this pass (still in the shared buffers, or the sharpened planes) becomes DLSS' input; the result is composited below
            if let Some(s) = sr_objs[i].as_ref() {
                match self.run_sr(s, o.res, [src_rgb, src_alpha, src_depth]) {
                    Ok(()) => sr_ok[i] = true,
                    Err(e) => self.scene.sr_error = Some(format!("DLSS stopped: {e:#}")),
                }
            }
        }
        Ok(())
    }

    /// `ScenePass::Composite`: every object far to near, from its slot of the sprite pool. With a GPU debug view (`ScenePass::Aov`) the
    /// normal / alpha views clear the colour to grey first and `k_sprite` writes the view instead of the lit colour, and the depth view
    /// turns the finished scene z into a palette at the end.
    fn pass_composite(&self, run: &SceneRun) -> Result<()> {
        let f = run.f;
        let nobj = run.nobj;
        let (sc, sz, sp) = (self.scene.sc_ptr, self.scene.sz_ptr, self.scene.sp_ptr);
        let sr_objs = &run.sr_objs;
        let sr_ok = &run.sr_ok;
        let aov_mode: i32 = match run.aov {
            Some(GpuAov::Normal) => 1,
            Some(GpuAov::Alpha) => 2,
            _ => 0,
        };
        if aov_mode != 0 {
            let (v, n) = (if aov_mode == 1 { 0.5f32 } else { 0.0f32 }, run.npix as i32);
            let mut b = self.stream.launch_builder(&self.scene.f_aov_fill);
            b.arg(&sc).arg(&v).arg(&n);
            unsafe { b.launch(cfg1d(3 * run.npix, 1))? };
        }
        // 2) Composite every object, far to near, from its own sprite slot (fresh or reused; the sprite's resolution is o.res).
        for (i, o) in f.objs.iter().enumerate().take(nobj) {
            if o.slot >= MAX_OBJ || o.rect[2] <= o.rect[0] || o.rect[3] <= o.rect[1] {
                continue;
            }
            // the sprite pool is the resource this pass reads: a slot that no network pass has filled draws nothing
            let Some(sprite) = self.scene.sprites[o.slot].as_ref().filter(|s| s.filled).map(|s| s.ptrs) else { continue };
            let [x0, y0, x1, y1] = o.rect;
            let (bw, bh) = ((x1 - x0).max(0), (y1 - y0).max(0));
            let obj_ptr = sp + ((SP_OBJ + i * OBJ_STRIDE) * std::mem::size_of::<f32>()) as u64;
            let wt = o.res as i32;
            if let (Some(s), true, 0) = (sr_objs[i].as_ref(), sr_ok[i], aov_mode) {
                // upscaled by DLSS: colour + alpha from its output, normal / depth from the native sprite
                let (pitch, wo, srcol) = (s.bufs.pitch_color_out as i32, s.out_px as i32, s.bufs.color_out);
                let mut b = self.stream.launch_builder(&self.scene.f_sprite_sr);
                b.arg(&sp).arg(&obj_ptr).arg(&sprite[1]).arg(&sprite[2]).arg(&sprite[3]).arg(&srcol).arg(&pitch).arg(&wo).arg(&sc).arg(&sz).arg(&wt).arg(&x0).arg(&y0).arg(&bw).arg(&bh);
                unsafe { b.launch(cfg2d(bw as usize, bh as usize))? };
                continue;
            }
            let mut b = self.stream.launch_builder(&self.scene.f_sprite);
            b.arg(&sp).arg(&obj_ptr).arg(&sprite[0]).arg(&sprite[1]).arg(&sprite[2]).arg(&sprite[3]).arg(&sc).arg(&sz).arg(&wt).arg(&x0).arg(&y0).arg(&bw).arg(&bh).arg(&aov_mode);
            unsafe { b.launch(cfg2d(bw as usize, bh as usize))? };
        }
        if run.aov == Some(GpuAov::Depth) {
            let (w, h, range) = (run.w as i32, run.h as i32, AOV_DEPTH_RANGE_M);
            let mut b = self.stream.launch_builder(&self.scene.f_aov_depth);
            b.arg(&sz).arg(&sc).arg(&w).arg(&h).arg(&range);
            unsafe { b.launch(cfg2d(run.w, run.h))? };
        }
        Ok(())
    }

    /// `ScenePass::Custom`: a user kernel over the scene colour and z (see `CustomKernelSpec`).
    fn pass_custom(&self, run: &SceneRun, i: usize) -> Result<()> {
        let Some(k) = self.scene.custom.get(i) else { bail!("custom kernel {i} is not loaded (the graph has {} of them)", self.scene.custom.len()) };
        let (sc, sz, sp) = (self.scene.sc_ptr, self.scene.sz_ptr, self.scene.sp_ptr);
        let (w, h, user) = (run.w as i32, run.h as i32, k.params_ptr);
        let mut b = self.stream.launch_builder(&k.func);
        b.arg(&sp).arg(&sc).arg(&sz).arg(&w).arg(&h).arg(&user);
        unsafe { b.launch(cfg2d(run.w, run.h))? };
        Ok(())
    }

    /// Compiles the `custom:kernel` passes of a render graph and makes them the table `ScenePass::Custom(i)` indexes. All or nothing: when
    /// one fails to compile or has no such entry point, the error names it and the previous table stays in place (this is what lets a
    /// runtime graph edit roll back).
    pub fn set_custom_kernels(&mut self, specs: &[CustomKernelSpec]) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let mut table = Vec::with_capacity(specs.len());
        for s in specs {
            if s.params.len() > CUSTOM_PARAMS {
                bail!("custom kernel \"{}\": {} params, at most {CUSTOM_PARAMS}", s.name, s.params.len());
            }
            let header = crate::scene_layout::header().replace("#line 1 \"kernels.cu\"", &format!("#line 1 \"{}\"", s.name));
            let module = super::compile_source(&self.ctx, &format!("{header}{}", s.source), &format!("custom kernel \"{}\"", s.name))?;
            let func = module.load_function(&s.entry).map_err(|e| anyhow!("custom kernel \"{}\": no `extern \"C\" __global__` function called `{}` ({e:?})", s.name, s.entry))?;
            let mut init = [0f32; CUSTOM_PARAMS];
            init[..s.params.len()].copy_from_slice(&s.params);
            let params = self.stream.clone_htod(&init[..])?;
            let params_ptr = dp(&params, &self.stream);
            table.push(CustomKernel { func, params, params_ptr });
        }
        self.stream.synchronize()?; // frames in flight may still run the old kernels
        self.scene.custom = table;
        Ok(())
    }

    /// How many custom kernels are loaded.
    pub fn custom_kernel_count(&self) -> usize {
        self.scene.custom.len()
    }

    /// `ScenePass::Present`: scene colour to the display buffer.
    fn pass_present(&self, run: &SceneRun) -> Result<()> {
        let (w, h) = (run.w, run.h);
        let sc = self.scene.sc_ptr;
        let disp = self.p.disp;
        let (wi, hi) = (w as i32, h as i32);
        let mut b = self.stream.launch_builder(&self.scene.f_present);
        b.arg(&sc).arg(&disp).arg(&wi).arg(&hi);
        unsafe { b.launch(cfg2d(w, h))? };
        Ok(())
    }

    /// End of every scene frame: timing event, read-back of the display buffer, the DLSS frame.
    fn scene_end(&mut self, run: SceneRun) -> Result<()> {
        let SceneRun { slot, npix, sr_ok, sr_frame, .. } = run;
        let cu = self.cu();
        let s = &mut self.slots[slot];
        s.ev_end.record(&self.stream)?;
        unsafe {
            result::memcpy_dtoh_async(&mut s.out.as_mut_slice()[..npix], self.p.disp, cu)?;
        }
        s.ev_done.record(&self.stream)?;
        self.scene.sr_drawn = sr_ok.iter().filter(|b| **b).count();
        if let (true, Some(rt)) = (sr_frame, self.scene.sr.as_mut()) {
            rt.end_frame();
        }
        Ok(())
    }
}

// ---- DLSS Super Resolution ------------------------------------------------------------------------------------------------

/// One object that goes through DLSS this frame.
struct SrObj {
    /// DLSS viewport id (= the object's sprite slot: stable while the object keeps its slot)
    id: u32,
    /// index of its parameter block in the staging buffer / `sr_blk`
    k: usize,
    out_px: usize,
    /// sub-pixel offset (render pixels) the sprite camera renders with
    jitter: (f32, f32),
    bufs: SrBuffers,
    block: [f32; SR_STRIDE],
}

impl Pipeline {
    /// Starts DLSS Super Resolution for scene objects: loads Streamline, creates the D3D12 device on this GPU, the shared fence.
    /// Returns the GPU's name. Does nothing when it is already running.
    pub fn enable_sr(&mut self, sl_dir: Option<&Path>) -> Result<String> {
        if let Some(rt) = &self.scene.sr {
            return Ok(rt.gpu_name().to_string());
        }
        self.ctx.bind_to_thread()?;
        self.stream.synchronize()?;
        let rt = SrRuntime::create(sl_dir, 0)?;
        let name = rt.gpu_name().to_string();
        self.scene.sr = Some(rt);
        self.scene.sr_error = None;
        self.scene.sr_note = None;
        Ok(name)
    }

    /// Shuts the DLSS backend down (after a failure, before trying again).
    pub fn reset_sr(&mut self) {
        let _ = self.ctx.bind_to_thread();
        let _ = self.stream.synchronize();
        self.scene.sr = None;
        self.scene.sr_error = None;
        self.scene.sr_note = None;
        self.scene.sr_drawn = 0;
    }

    /// DLSS is running and healthy: objects planned for it are rendered through it.
    pub fn sr_ready(&self) -> bool {
        self.scene.sr.is_some() && self.scene.sr_error.is_none()
    }
    /// objects drawn through DLSS in the last scene frame
    pub fn sr_drawn(&self) -> usize {
        self.scene.sr_drawn
    }
    /// why DLSS was switched off (the backend failed)
    pub fn sr_error(&self) -> Option<String> {
        self.scene.sr_error.clone()
    }
    /// why the last object that could not use DLSS was drawn without it
    pub fn sr_note(&self) -> Option<String> {
        self.scene.sr_note.clone()
    }

    /// Starts the DLSS frame and every viewport of this frame's SR objects; returns, per object (index = position in `f.objs`), what the
    /// renderer needs. An object that cannot be started is simply left out (it is drawn with the plain sprite path).
    fn sr_begin_frame(&mut self, f: &SceneFrame, nobj: usize) -> Vec<Option<SrObj>> {
        let mut out: Vec<Option<SrObj>> = Vec::new();
        out.resize_with(nobj, || None);
        self.scene.sr_drawn = 0;
        if self.scene.sr_error.is_some() {
            return out;
        }
        let Some(rt) = self.scene.sr.as_mut() else { return out };
        if let Err(e) = rt.begin_frame() {
            self.scene.sr_error = Some(format!("{e:#}"));
            return out;
        }
        let mut k = 0usize;
        for (i, o) in f.objs.iter().enumerate().take(nobj) {
            let Some(sd) = &o.sr else { continue };
            let [x0, y0, x1, y1] = o.rect;
            if k >= MAX_SR || x1 <= x0 || y1 <= y0 || o.slot >= MAX_OBJ {
                continue;
            }
            let id = o.slot as u32;
            if rt.needs_rebuild(id, o.res as u32, sd.out_px as u32) {
                // the old buffers of this viewport may still be read by the previous frame's kernels
                let _ = self.stream.synchronize();
            }
            let pos = [f.head[SP_CAM_POS] as f64, f.head[SP_CAM_POS + 1] as f64, f.head[SP_CAM_POS + 2] as f64];
            let mut rot = [0f64; 9];
            for (j, r) in rot.iter_mut().enumerate() {
                *r = o.rec[4 + j] as f64;
            }
            // the window of the sprite as the player sees it: the network's half extent shrunk by D' / D
            let ht = o.rec[0] as f64 / (o.rec[17] as f64).max(1e-6);
            match rt.begin_object(id, o.key, o.res as u32, sd.out_px as u32, pos, rot, ht, o.rec[1] as f64, o.rec[18] as f64) {
                Ok(b) => {
                    out[i] = Some(SrObj { id, k, out_px: sd.out_px, jitter: b.jitter, bufs: b.bufs, block: b.block });
                    k += 1;
                }
                Err(e) => self.scene.sr_note = Some(format!("{} drawn without DLSS: {e:#}", o.asset)),
            }
        }
        out
    }

    /// Packs the network output (`src` = rgb, alpha, depth planes, `res` x `res`; the shared `o_*` buffers or the sharpened planes) into
    /// DLSS' inputs and queues the upscale; the result is ready on the stream afterwards.
    fn run_sr(&mut self, s: &SrObj, res: usize, src: [u64; 3]) -> Result<()> {
        let blk = self.scene.sr_blk_ptr + (s.k * SR_STRIDE * std::mem::size_of::<f32>()) as u64;
        let [rgb, alpha, depth] = src;
        let (ci, di, mi) = (s.bufs.color_in, s.bufs.depth_in, s.bufs.mvec_in);
        let (r, pc, pd, pm) = (res as i32, s.bufs.pitch_color_in as i32, s.bufs.pitch_depth_in as i32, s.bufs.pitch_mvec_in as i32);
        {
            let mut b = self.stream.launch_builder(&self.scene.f_sr_pack);
            b.arg(&blk).arg(&rgb).arg(&alpha).arg(&depth).arg(&ci).arg(&di).arg(&mi).arg(&r).arg(&pc).arg(&pd).arg(&pm);
            unsafe { b.launch(cfg2d(res, res))? };
        }
        let cus = self.stream.cu_stream();
        let rt = self.scene.sr.as_mut().ok_or_else(|| anyhow!("the DLSS backend is gone"))?;
        rt.upscale(s.id, cus)
    }
}

/// The sprite camera `trot` (row-major, columns = the camera's x / y / z axes, as in `FrameParams`) turned about its own centre so
/// that every pixel samples the scene `j` render pixels (x right, y down) away from where it would without jitter: the sampling grid
/// moves by `j`, the object does not. The frame spans +-`ht` tangent units over `res` pixels, so one pixel is `2 ht / res`; the
/// rotation is tiny (well under a pixel), so turning the camera is the same as sliding its window.
pub fn jitter_trot(trot: [f32; 9], ht: f32, res: usize, j: (f32, f32)) -> [f32; 9] {
    let k = 2.0 * ht as f64 / res.max(1) as f64;
    let (ox, oy) = (j.0 as f64 * k, -(j.1 as f64) * k);
    // new axes in the old camera's coordinates: the image centre looks along (ox, oy, -1)
    let n = (ox * ox + oy * oy + 1.0).sqrt();
    let z = [-ox / n, -oy / n, 1.0 / n];
    let xl = (z[2] * z[2] + z[0] * z[0]).sqrt();
    let x = [z[2] / xl, 0.0, -z[0] / xl]; // up x z with up = (0, 1, 0)
    let y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
    let m = [x, y, z];
    let mut out = [0f32; 9];
    for i in 0..3 {
        for a in 0..3 {
            let mut s = 0.0f64;
            for c in 0..3 {
                s += trot[i * 3 + c] as f64 * m[a][c];
            }
            out[i * 3 + a] = s as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const I3: [f32; 9] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

    fn col(m: &[f32; 9], a: usize) -> [f64; 3] {
        [m[a] as f64, m[3 + a] as f64, m[6 + a] as f64]
    }
    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    }

    #[test]
    fn no_jitter_keeps_the_camera() {
        let r = jitter_trot(I3, 0.4, 256, (0.0, 0.0));
        for i in 0..9 {
            assert!((r[i] - I3[i]).abs() < 1e-6, "{r:?}");
        }
    }

    #[test]
    fn jittered_camera_stays_orthonormal() {
        let r = jitter_trot(I3, 0.4, 256, (0.37, -0.42));
        for a in 0..3 {
            assert!((dot(col(&r, a), col(&r, a)) - 1.0).abs() < 1e-5);
            for b in a + 1..3 {
                assert!(dot(col(&r, a), col(&r, b)).abs() < 1e-5);
            }
        }
        // right-handed: x cross y = z
        let (x, y, z) = (col(&r, 0), col(&r, 1), col(&r, 2));
        let c = [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        for i in 0..3 {
            assert!((c[i] - z[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn jitter_slides_the_window_by_that_many_pixels() {
        // the pixel (px, py) of the jittered camera must look where the pixel (px + jx, py + jy) of the plain camera looks (first order)
        let (ht, res, j) = (0.4f64, 256usize, (0.3f32, -0.2f32));
        let r = jitter_trot(I3, ht as f32, res, j);
        let ray = |m: &[f32; 9], px: f64, py: f64| {
            let (xn, yn) = ((px + 0.5) / res as f64 * 2.0 - 1.0, 1.0 - (py + 0.5) / res as f64 * 2.0);
            // camera-space ray (xn ht, yn ht, -1) into world
            let v = [xn * ht, yn * ht, -1.0];
            let w = [0, 1, 2].map(|i| m[i * 3] as f64 * v[0] + m[i * 3 + 1] as f64 * v[1] + m[i * 3 + 2] as f64 * v[2]);
            [w[0] / -w[2], w[1] / -w[2]] // tangents at depth 1
        };
        let (a, b) = (ray(&r, 100.0, 60.0), ray(&I3, 100.0 + j.0 as f64, 60.0 + j.1 as f64));
        assert!((a[0] - b[0]).abs() < 2e-5 && (a[1] - b[1]).abs() < 2e-5, "{a:?} vs {b:?}");
    }
}
