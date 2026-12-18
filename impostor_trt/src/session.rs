//! A viewing session: one model (K + a set of target-resolution engines) rendering one asset, plus all camera / display
//! state and the frame pipelining. It knows nothing about windows; `viewer.rs` (winit) and `gui.rs` (egui) drive it.
//!
//! Frame pipelining: frame N is submitted to the GPU, then frame N-1 (already finished or finishing) is returned to the
//! caller. CPU and GPU overlap; `flush()` returns the last submitted frame once nothing changes any more.
//!
//! Multires models: the target camera is a tight, per-asset crop (`HostAsset::half_ext`, tangent units) rendered at a
//! selectable resolution. `CropMode` / `loosen` pick the crop, `set_target_res` the resolution.
use crate::asset::{self, HostAsset};
use crate::geom::{azel_to_dir, camera_axes, dot, scale, V3};
use crate::pipeline::scene_gpu::{SceneFrame, ScenePass, SrDraw, DEFAULT_SCENE_PASSES};
use crate::pipeline::sharpen::SharpCfg;
use crate::pipeline::{DispCfg, FrameParams, Meta, Pipeline};
use crate::scene::{BuildParams, RenderState};
use crate::sr_plan::{self, SrCfg, SrTracker};
use anyhow::{anyhow, bail, Context, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use unr_render::aov::{Aov, Overlay};
use unr_render::graph::{self, Edit, Graph, ModelCaps, ModelSet, NewPass};
use unr_runtime::Engine;
use unr_script::builder::{self, BuilderState, Item, PopulateCfg, Rng};
use unr_script::GraphOp;

pub use unr_assets::{DIST_MAX, DIST_MIN, DIST_TRAIN};
pub const EL_MAX: f64 = 88.0;
/// scene mode keeps the decoded views of at most this many different assets in VRAM
pub const MAX_RESIDENT: usize = 8;
/// after the view stops changing, scene mode keeps rendering this many frames while DLSS SR objects are on screen, so the
/// temporal upscaler can accumulate its jittered samples and converge
const SR_SETTLE_FRAMES: u32 = 32;
/// resolution steps of the scene LOD for a dynamic engine (any multiple of 8 would work, but few steps mean few shape changes
/// per frame and a small set to pre-warm)
const LOD_STEPS: [usize; 9] = [32, 48, 64, 96, 128, 192, 256, 384, 512];

#[derive(Clone, Debug)]
pub struct DataDirs {
    pub cache_dir: PathBuf,
    pub data_root: PathBuf,
    pub calib_dir: PathBuf,
}

/// How the target camera of a multires model is cropped.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CropMode {
    /// the per-asset tight crop the model was trained on
    Tight,
    /// tight crop scaled with the dolly distance, so the object keeps filling the frame when you zoom
    Fit,
    /// the full source frame (what a normal model always renders)
    Full,
}

impl CropMode {
    pub const ALL: [CropMode; 3] = [CropMode::Tight, CropMode::Fit, CropMode::Full];
    pub fn label(self) -> &'static str {
        match self {
            CropMode::Tight => "Tight",
            CropMode::Fit => "Fit to zoom",
            CropMode::Full => "Full frame",
        }
    }
    pub fn next(self) -> Self {
        match self {
            CropMode::Tight => CropMode::Fit,
            CropMode::Fit => CropMode::Full,
            CropMode::Full => CropMode::Tight,
        }
    }
}

struct Info {
    view: i64,
    offset: f64,
    sources: Vec<i64>,
}

struct Pending {
    slot: usize,
    w: u32,
    h: u32,
    info: Info,
    /// the debug view to paint onto this frame's image when it comes back (scene mode; the plan belongs to THIS frame, not to the one
    /// being planned by the time the image is shown)
    overlay: Option<Overlay>,
}

/// A finished frame, packed 0x00RRGGBB.
pub struct Shown {
    pub w: u32,
    pub h: u32,
    pub pixels: Vec<u32>,
}

/// Panel layout for a channel / source selection: (columns, rows).
/// Channel modes: 0 rgb, 1 normals, 2 rgb|normals, 3 depth, 4 rgb|normals|depth.
pub fn layout(chan: i32, src: i32) -> (u32, u32) {
    let nch = match chan {
        2 => 2,
        4 => 3,
        _ => 1,
    };
    let nsrc = match src {
        2 => 2,
        3 => 3,
        _ => 1,
    };
    if nsrc == 1 {
        (nch, 1)
    } else {
        (nsrc, nch)
    }
}

pub fn wrap(az: f64) -> f64 {
    (az + 180.0).rem_euclid(360.0) - 180.0
}

/// What the DLSS super-resolution policy decided for the last scene frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct SrStats {
    /// objects that need more pixels than the highest native resolution
    pub wanting: usize,
    /// of those, the ones inside the per-frame budget
    pub using: usize,
    /// the highest native network resolution (the LOD ladder's cap)
    pub native_cap: usize,
    /// side of the largest upscaled sprite
    pub largest_out: usize,
    /// objects that were actually drawn through DLSS in the last frame (0 while the DLSS backend is not running)
    pub drawn: usize,
}

pub struct Session {
    pub meta: Meta,
    pub dirs: DataDirs,
    pub pipe: Pipeline,
    pub names: Vec<String>,
    pub asset_idx: usize,
    pub host: HostAsset,
    /// the model is a multires model: tight crops and a selectable target resolution
    pub multires: bool,
    // camera
    pub az: f64,
    pub el: f64,
    pub dist: f64,
    pub auto_orbit: bool,
    // display (change through the setters: they re-layout the GPU output)
    pub chan: i32,
    pub src: i32,
    pub snap: bool,
    pub hold: bool,
    pub smooth: bool,
    pub tile: u32,
    pub crop: CropMode,
    /// 0 = the crop mode as is, 1 = full frame
    pub loosen: f32,
    pub dirty: bool,
    // stats
    pub fps: f64,
    pub gpu_ms: f32,
    pub last_info: String,
    /// scene mode: the engine (world, scripts, input, time, scene file) and what is drawn from it (resident assets, sprite cache, pass
    /// budget). The player, the camera and the editor tool are scripts and entities of `engine.world`.
    pub engine: Engine,
    pub scene: RenderState,
    /// settings of the random population (Populate in the scene panel)
    pub populate: PopulateCfg,
    pub scene_mode: bool,
    /// scene mode: the render graph validated against this model when scene mode was entered; the scene renderer runs its passes
    graph: Option<Graph>,
    /// scene mode: the debug view painted over the picture (`Beauty` = none). Set by the graph's `builtin:aov` pass when scene mode is
    /// entered, by a script (`engine().render().set_aov`) or by the UI (`set_aov`)
    pub aov: Aov,
    /// scene mode: every object picks its own network resolution from its size on screen (multires models only)
    pub lod: bool,
    /// network pixels per screen pixel of an object's sprite (1 = sharp 1:1; lower = faster and softer)
    pub lod_scale: f32,
    /// the graph's `lod ladder` (None = the built-in steps)
    ladder_override: Option<Vec<usize>>,
    /// DLSS Super Resolution policy for scene objects (see `sr_plan`) and what it decided for the last frame
    pub sr_cfg: SrCfg,
    sr_tracker: SrTracker,
    pub sr_stats: SrStats,
    /// folder with the Streamline DLLs (None = the default search)
    pub sr_sdk_dir: Option<PathBuf>,
    /// why the DLSS backend could not start / was switched off (shown in the DLSS panel; `sr_retry` clears it)
    pub sr_error: Option<String>,
    /// rendered frames since the scene last changed (see `SR_SETTLE_FRAMES`)
    sr_settle: u32,
    pending: Option<Pending>,
    next_slot: usize,
    last_tick: Instant,
    last_frame: Instant,
    /// `render_scene_on_demand`: key of the last scene frame that was submitted
    scene_key_last: Option<u64>,
}

fn max_views(cache_dir: &Path, names: &[String]) -> Result<usize> {
    let mut m = 0;
    for n in names {
        m = m.max(asset::peek_views(&cache_dir.join(format!("{n}.gzc")))?);
    }
    Ok(m)
}

impl Session {
    /// `engines`: (target resolution, engine file) pairs; `initial_res` must be one of them.
    pub fn new(meta: Meta, engines: Vec<(usize, PathBuf)>, initial_res: usize, dirs: DataDirs, start_asset: Option<String>, tile: u32, use_graph: bool) -> Result<Self> {
        let names = asset::list_assets(&dirs.cache_dir)?;
        let mv = max_views(&dirs.cache_dir, &names)?;
        let mut pipe = Pipeline::new(&meta, &engines, initial_res, mv, use_graph)?;
        // start on an asset this model can show: the requested one, else a held-out one, else any. (Fu7Functest and signature models only
        // know some assets: the split comes from the calibration check alone, so the first held-out asset may have no baked data.)
        let usable = |n: &String| pipe.has_signature(n);
        let is_val = |n: &&String| meta.split.get(*n).map(|s| s == "VAL").unwrap_or(false);
        let wanted = start_asset.clone();
        let start = start_asset
            .filter(|n| usable(n))
            .or_else(|| names.iter().filter(is_val).find(|n| usable(n)).cloned())
            .or_else(|| names.iter().find(|n| usable(n)).cloned())
            .ok_or_else(|| anyhow!("none of the {} cached assets has data for this model (baked curve points / signatures); re-export it", names.len()))?;
        if let Some(w) = wanted.filter(|w| *w != start) {
            println!("[session] asset {w} has no data for this model; starting on {start}");
        }
        let asset_idx = names.iter().position(|n| *n == start).with_context(|| format!("asset {start:?} not in cache; have {names:?}"))?;
        let host = asset::load_asset(&start, &dirs.cache_dir, &dirs.data_root, &dirs.calib_dir, meta.src_res(), meta.fov_rad)?;
        pipe.load_asset(&host)?;
        let multires = meta.multires;
        let now = Instant::now();
        let mut s = Session {
            multires, meta, dirs, pipe, names, asset_idx, host,
            az: 35.0, el: 20.0, dist: DIST_TRAIN, auto_orbit: false,
            chan: 0, src: 0, snap: false, hold: true, smooth: true, tile: tile.max(64),
            crop: CropMode::Tight, loosen: 0.0, dirty: true,
            fps: 0.0, gpu_ms: 0.0, last_info: String::new(), engine: Engine::new(), scene: RenderState::new(), populate: PopulateCfg::default(), scene_mode: false, graph: None, aov: Aov::Beauty, lod: true, lod_scale: 1.0, ladder_override: None,
            sr_cfg: SrCfg::default(), sr_tracker: SrTracker::default(), sr_stats: SrStats::default(),
            sr_sdk_dir: None, sr_error: None, sr_settle: 0,
            pending: None, next_slot: 0, last_tick: now, last_frame: now, scene_key_last: None,
        };
        // key bindings: `input.kdl` next to Cargo.toml, if there is one (it only lists what differs from the defaults)
        if let Err(e) = s.engine.load_input_map(&crate::settings::Paths::detect().crate_dir.join("input.kdl")) {
            eprintln!("[input] {e:#} (using the default bindings)");
        }
        let c = s.disp_cfg();
        s.pipe.set_display(c)?;
        let (fp, _) = s.make_frame()?;
        s.pipe.finalize(&fp)?;
        println!(
            "[session] CUDA graph: {} | target {}px | {} | {} | depth from {}",
            if s.pipe.use_graph() { "on" } else { "off" },
            s.pipe.res,
            if s.multires { "multires model" } else { "standard model" },
            s.meta.arch_label(),
            if s.pipe.net_depth() { "the network" } else { "the warp" }
        );
        Ok(s)
    }

    pub fn disp_cfg(&self) -> DispCfg {
        // Fu7Functest draws one square canvas of curves; the channel / source panels of the image models do not apply (chan then picks the
        // curve display mode instead, see the Fu7Functest section of kernels.cu)
        let (cols, rows) = if self.meta.is_fu7() { (1, 1) } else { layout(self.chan, self.src) };
        DispCfg { cols, rows, tile: self.tile.clamp(64, DispCfg::max_tile(cols, rows)), smooth: self.smooth }
    }

    /// Target camera half-extent (tangent units) for the current crop settings.
    pub fn target_h(&self) -> f64 {
        let h_full = self.meta.h_full();
        if !self.multires {
            return h_full;
        }
        let tight = self.host.half_ext.clamp(1e-3, h_full);
        let dist = if self.snap { DIST_TRAIN } else { self.dist.clamp(DIST_MIN, DIST_MAX) };
        let base = match self.crop {
            CropMode::Tight => tight,
            CropMode::Fit => (tight * DIST_TRAIN / dist).min(h_full),
            CropMode::Full => h_full,
        };
        (base + self.loosen as f64 * (h_full - base)).clamp(1e-3, h_full)
    }

    /// Hole-closing passes needed so the source splats still cover the target grid (same rule as training:
    /// ceil(2 * r * h_full / (src_res * h)), at least the classic 2).
    fn iters_for(&self, res: usize, ht: f64) -> usize {
        let n = (2.0 * res as f64 * self.meta.h_full() / (self.pipe.src_res as f64 * ht)).ceil();
        (n as usize).clamp(2, 12)
    }

    fn make_frame(&mut self) -> Result<(FrameParams, Info)> {
        // Fu7Functest's "original" (O / C) is the snapped view's own curves: it only lines up when the camera IS that dataset view
        if self.meta.is_fu7() && self.src > 0 {
            self.snap = true;
        }
        let k = self.meta.k;
        let el = self.el.clamp(-EL_MAX, EL_MAX);
        let dist = self.dist.clamp(DIST_MIN, DIST_MAX);
        let mut q = azel_to_dir(self.az, el);
        let a = &mut self.host;
        let t = (0..a.n).max_by(|&i, &j| dot(a.dirs[i], q).partial_cmp(&dot(a.dirs[j], q)).unwrap()).unwrap();
        let (sel, tpos, trot): (_, V3, [f64; 9]);
        if self.snap {
            q = a.dirs[t];
            sel = if self.hold { a.loo_select(t, k)? } else { a.sel.select(q, k) };
            tpos = a.pos[t];
            trot = a.rot[t];
        } else {
            sel = a.sel.select(q, k);
            tpos = scale(q, dist);
            trot = camera_axes(scale(q, -1.0));
        }
        let offset = dot(a.dirs[t], q).clamp(-1.0, 1.0).acos().to_degrees();
        let sources = (0..6).filter(|&i| sel.valid[i]).map(|i| a.ids[sel.idx[i]]).collect();
        let (h_full, ht) = (self.meta.h_full(), self.target_h());
        let fp = FrameParams {
            tpos: [tpos[0] as f32, tpos[1] as f32, tpos[2] as f32],
            trot: trot.map(|x| x as f32),
            sel,
            view_t: t as i32,
            chan: self.chan,
            src: self.src,
            ht: ht as f32,
            // Fu7Functest: `ht` stays the full frame (the warp's depth map is a full-frame depth for the visibility test) and `rel` is the
            // tight per-asset crop the network was trained on (half_ext / h_full): the object fills the canvas
            rel: if self.meta.is_fu7() { (self.host.half_ext / h_full).clamp(0.02, 1.0) as f32 } else { (ht / h_full) as f32 },
        };
        let a = &self.host;
        let info = Info { view: a.ids[t], offset, sources };
        let want = self.iters_for(self.pipe.res, ht);
        if want != self.pipe.hole_iters() {
            let res = self.pipe.res;
            self.pipe.set_target(res, want, &fp)?;
        }
        Ok((fp, info))
    }

    /// Benchmark: runs the network once for dataset view `t`, held out from its own sources, at the training distance.
    /// The outputs stay in the pipeline's buffers. Call with no frame in flight (`flush` first).
    pub fn eval_view(&mut self, t: usize) -> Result<FrameParams> {
        let k = self.meta.k;
        let snap = std::mem::replace(&mut self.snap, true);
        let ht = self.target_h();
        self.snap = snap;
        let a = &mut self.host;
        let sel = a.loo_select(t, k)?;
        let (tpos, trot) = (a.pos[t], a.rot[t]);
        let h_full = self.meta.h_full();
        let fp = FrameParams {
            tpos: [tpos[0] as f32, tpos[1] as f32, tpos[2] as f32],
            trot: trot.map(|x| x as f32),
            sel,
            view_t: t as i32,
            chan: 0,
            src: 0,
            ht: ht as f32,
            rel: if self.meta.is_fu7() { (self.host.half_ext / h_full).clamp(0.02, 1.0) as f32 } else { (ht / h_full) as f32 },
        };
        let (res, want) = (self.pipe.res, self.iters_for(self.pipe.res, ht));
        if want != self.pipe.hole_iters() {
            self.pipe.set_target(res, want, &fp)?;
        }
        self.pipe.run_once(&fp)?;
        self.dirty = true;
        Ok(fp)
    }

    fn present(&mut self, p: Pending) -> Result<Shown> {
        let out = self.pipe.wait_n(p.slot, (p.w * p.h) as usize)?;
        self.gpu_ms = self.gpu_ms * 0.9 + out.gpu_ms * 0.1;
        let mut pixels = out.pixels.to_vec();
        if let Some(o) = &p.overlay {
            o.paint(&mut pixels);
        }
        self.last_info = format!(
            "view {} ({:.1}° off{}) src {:?}",
            p.info.view,
            p.info.offset,
            if self.snap {
                if self.meta.is_signature() {
                    // the baked signature averages ALL views, including the one shown: hold-out cannot apply to this model
                    ", snapped, signature from all views"
                } else if self.hold {
                    ", held out"
                } else {
                    ", snapped"
                }
            } else {
                ""
            },
            p.info.sources
        );
        Ok(Shown { w: p.w, h: p.h, pixels })
    }

    /// Returns the last submitted frame that has not been shown yet (call when nothing changes any more).
    pub fn flush(&mut self) -> Result<Option<Shown>> {
        match self.pending.take() {
            Some(p) => Ok(Some(self.present(p)?)),
            None => Ok(None),
        }
    }

    /// Submits one frame. Returns the frame to show: the previous one (pipelined) or, with `sync`, the one just submitted.
    pub fn render(&mut self, sync: bool) -> Result<Option<Shown>> {
        let t0 = Instant::now();
        let dt = t0.duration_since(self.last_tick).as_secs_f64();
        self.last_tick = t0;
        if self.auto_orbit {
            self.az = wrap(self.az + 40.0 * dt);
        }
        let (fp, info) = self.make_frame()?;
        let slot = self.next_slot;
        self.next_slot ^= 1;
        self.pipe.submit(&fp, slot)?;
        let (w, h) = self.disp_cfg().size();
        let cur = Pending { slot, w, h, info, overlay: None };
        let shown = if sync {
            let stale = self.flush()?;
            drop(stale);
            Some(self.present(cur)?)
        } else {
            match self.pending.replace(cur) {
                Some(prev) => Some(self.present(prev)?),
                None => None,
            }
        };
        self.dirty = false;
        let now = Instant::now();
        let ft = now.duration_since(self.last_frame).as_secs_f64().max(1e-6);
        self.last_frame = now;
        self.fps = if self.fps == 0.0 { 1.0 / ft } else { self.fps * 0.95 + 0.05 / ft };
        Ok(shown)
    }

    /// Makes `name` drawable in scene mode: decodes it and uploads it to its own VRAM buffers.
    pub fn ensure_resident(&mut self, name: &str) -> Result<()> {
        self.ensure_resident_keep(name, &[])
    }

    /// `ensure_resident`, but the assets in `keep` are never freed to make room (they may not be placed yet, so nothing else says
    /// they are in use).
    pub fn ensure_resident_keep(&mut self, name: &str, keep: &[String]) -> Result<()> {
        if self.scene.hosts.contains_key(name) && self.pipe.has_resident(name) {
            return Ok(());
        }
        let _ = self.flush()?;
        if self.scene.hosts.len() >= MAX_RESIDENT {
            // free assets nothing uses
            let mut used: Vec<String> = self.engine.assets_used();
            used.extend(keep.iter().cloned());
            if let Item::Asset(n) = &BuilderState::read(&self.engine.world).item {
                used.push(n.clone());
            }
            let unused: Vec<String> = self.scene.hosts.keys().filter(|k| !used.contains(k)).cloned().collect();
            for n in unused {
                self.pipe.drop_resident(&n);
                self.scene.hosts.remove(&n);
                self.scene.sprites.drop_asset(&n);
            }
            if self.scene.hosts.len() >= MAX_RESIDENT {
                bail!("scene mode keeps at most {MAX_RESIDENT} different assets in memory; remove all placed copies of one first");
            }
        }
        let mut a = asset::load_asset(name, &self.dirs.cache_dir, &self.dirs.data_root, &self.dirs.calib_dir, self.meta.src_res(), self.meta.fov_rad)?;
        self.pipe.add_resident(&a)?;
        a.raw = Vec::new(); // the pixels live on the GPU now
        self.scene.hosts.insert(name.to_string(), a);
        self.dirty = true;
        Ok(())
    }

    /// Fills the world with random assets around the player, band by band (`world.populate`). Returns (placed, wanted).
    /// The assets come from a random subset of the cache: the ones already placed (when the scene is kept) topped up with random
    /// ones, at most `variety`, because only MAX_RESIDENT different assets fit in VRAM (and the selected item stays resident too).
    pub fn populate(&mut self) -> Result<(usize, usize)> {
        let cfg = self.populate.clone();
        let wanted: usize = cfg.bands.iter().map(|b| b.count).sum();
        if wanted == 0 {
            return Ok((0, 0));
        }
        let _ = self.flush()?;
        if cfg.clear_first {
            builder::clear_objects(&mut self.engine.world);
        }
        let seed = if cfg.seed != 0 {
            cfg.seed
        } else {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
        };
        let mut rng = Rng::new(seed);
        let mut pool: Vec<String> = self.engine.assets_used();
        let st = BuilderState::read(&self.engine.world);
        let reserve = match &st.item {
            Item::Asset(n) if !n.is_empty() && !pool.contains(n) => 1,
            _ => 0,
        };
        let want = cfg.variety.clamp(1, MAX_RESIDENT.saturating_sub(reserve).max(1));
        let mut others: Vec<String> = self.names.iter().filter(|n| !pool.contains(*n)).cloned().collect();
        rng.shuffle(&mut others);
        while pool.len() < want {
            match others.pop() {
                Some(n) => pool.push(n),
                None => break,
            }
        }
        // load them all, protecting each from being evicted by the next; an asset that fails to load is simply left out
        let mut loaded: Vec<String> = Vec::new();
        let mut first_err: Option<anyhow::Error> = None;
        for n in pool.clone() {
            match self.ensure_resident_keep(&n, &pool) {
                Ok(()) => loaded.push(n),
                Err(e) => {
                    first_err.get_or_insert(e);
                }
            }
        }
        if loaded.is_empty() {
            return Err(first_err.unwrap_or_else(|| anyhow::anyhow!("no assets to populate the scene with")));
        }
        let ext = self.scene.extents();
        let placed = builder::populate_objects(&mut self.engine.world, &ext, &cfg, st.scale, &loaded, &mut rng);
        self.dirty = true;
        Ok((placed, wanted))
    }

    /// `populate` with exactly these assets (used by the scene benchmark). Returns how many objects were placed.
    pub fn populate_with(&mut self, cfg: &PopulateCfg, names: &[String]) -> Result<usize> {
        let _ = self.flush()?;
        builder::clear_objects(&mut self.engine.world);
        for n in names {
            self.ensure_resident_keep(n, names)?;
        }
        let st = BuilderState::read(&self.engine.world);
        let ext = self.scene.extents();
        let mut rng = Rng::new(cfg.seed.max(1));
        let placed = builder::populate_objects(&mut self.engine.world, &ext, cfg, st.scale, names, &mut rng);
        self.dirty = true;
        Ok(placed)
    }

    /// Saves the scene as a `.uscn` file (`SceneState::save`: the file the scene came from is edited in place).
    pub fn save_scene(&mut self, path: &Path) -> Result<unr_runtime::SaveReport> {
        self.engine.save(path)
    }

    /// Loads a scene (`.uscn`; an old `.json` goes through the importer), makes the assets it needs resident and runs its scatter
    /// generators. Returns the file that was read and the problems that did not stop the load (an asset that would not load, ...).
    pub fn load_scene(&mut self, path: &Path) -> Result<(PathBuf, Vec<String>)> {
        let _ = self.flush()?;
        let names = self.engine.load(path)?;
        self.scene.sprites = Default::default();
        let mut warnings = Vec::new();
        for n in &names {
            if let Err(e) = self.ensure_resident_keep(n, &names) {
                warnings.push(format!("{n}: {e:#}"));
            }
        }
        if let Err(e) = self.engine.run_pending_generators(&self.scene.extents()) {
            warnings.push(format!("scatter: {e:#}"));
        }
        self.dirty = true;
        Ok((unr_runtime::scene_load_path(path), warnings))
    }

    pub fn enter_scene(&mut self) -> Result<()> {
        if self.meta.is_fu7() {
            bail!("Fu7Functest draws curves (outline, creases, material boundaries), not objects with colour and depth, so scene mode is not available for it");
        }
        // the render graph says what the scene renderer runs and whether this model can do it (a signature model cannot: `ModelCaps`)
        let graph = self.load_graph()?;
        let _ = self.flush()?;
        self.install_graph(graph)?;
        let cur = self.host.name.clone();
        self.ensure_resident(&cur)?;
        let rs = self.scene_ladder();
        if rs.len() > 1 {
            // initialise every resolution the LOD may pick now, not in the middle of the first frames
            self.pipe.warm_resolutions(&rs)?;
        }
        let mut st = BuilderState::read(&self.engine.world);
        if matches!(&st.item, Item::Asset(n) if n.is_empty()) {
            st.select(Item::Asset(cur));
            BuilderState::write(&mut self.engine.world, st);
        }
        self.scene_mode = true;
        self.dirty = true;
        Ok(())
    }

    /// The models a graph or a `RenderPolicy::model` may name: the one this session runs, as `"default"`.
    fn models(&self) -> ModelSet {
        ModelSet::single(ModelCaps::of(&self.meta))
    }

    fn graphs_dir() -> PathBuf {
        crate::settings::Paths::detect().crate_dir.join("graphs")
    }

    /// The render graph of scene mode: `graphs/default.ugraph` next to Cargo.toml when there is one, else the built-in default. A graph
    /// that does not parse, or does not suit the model, is an error (naming the file when it came from one).
    fn load_graph(&self) -> Result<Graph> {
        let file = Self::graphs_dir().join("default.ugraph");
        let (text, from_file) = match std::fs::read_to_string(&file) {
            Ok(t) => (t, true),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (graph::DEFAULT_GRAPH.to_string(), false),
            Err(e) => bail!("{}: {e}", file.display()),
        };
        graph::parse_with(&text, &self.models()).map_err(|e| if from_file { anyhow!("{}: {e}", file.display()) } else { anyhow!(e) })
    }

    /// Makes `graph` the running graph: compiles its `custom:kernel` passes (all or nothing: on an error the old graph keeps running
    /// untouched), then takes its routing and the numbers it sets (only the ones it mentions) and its debug view when that changed. Call
    /// with no frame in flight (`flush` first).
    fn install_graph(&mut self, graph: Graph) -> Result<()> {
        let dir = Self::graphs_dir();
        let read = |f: &str| std::fs::read_to_string(dir.join(f)).map_err(|e| format!("{}: {e}", dir.join(f).display()));
        let kernels = graph.custom_kernels(&read).map_err(|e| anyhow!(e))?;
        self.pipe.set_custom_kernels(&kernels)?;
        let a = graph.applied();
        self.scene.set_routing(graph.routing());
        self.scene.apply(&a);
        if let Some(v) = a.lod_scale {
            self.lod_scale = v as f32;
        }
        if a.ladder != self.ladder_override {
            self.ladder_override = a.ladder.clone();
            self.scene.sprites = Default::default(); // another ladder, other sprite sizes
        }
        if let Some(v) = a.sr_max_objects {
            self.sr_cfg.max_objects = v;
        }
        if let Some(v) = a.sr_enter_ratio {
            self.sr_cfg.enter_ratio = v;
        }
        if let Some(v) = a.sr_exit_ratio {
            self.sr_cfg.exit_ratio = v;
        }
        if let Some(v) = a.sr_max_ratio {
            self.sr_cfg.max_ratio = v;
        }
        let new_aov = graph.aov();
        if self.graph.as_ref().map(|g| g.aov()) != Some(new_aov) {
            self.aov = new_aov;
        }
        for p in self.scene.policy_problems(&self.engine.world) {
            eprintln!("[graph] {p}");
        }
        self.graph = Some(graph);
        self.dirty = true;
        Ok(())
    }

    /// Applies the render graph edits scripts recorded (`engine().render().graph()`) as one batch: they are applied to a copy of the
    /// running graph, the copy is validated as a whole and its custom kernels are compiled, and only then does it replace the running
    /// graph. Any failure leaves the running graph and kernels exactly as they were and reports the reason to the scripts and the HUD.
    fn apply_graph_edits(&mut self) {
        let ops = self.engine.take_graph_edit();
        if ops.is_empty() {
            return;
        }
        let Some(current) = self.graph.clone() else {
            self.engine.reject_graph_edit("there is no render graph yet (it is loaded when scene mode starts)");
            return;
        };
        let edits: Vec<Edit> = ops
            .into_iter()
            .map(|op| match op {
                GraphOp::Enable { pass, on } => Edit::Enable { pass, on },
                GraphOp::Set { target, values } => Edit::Set { target, values },
                GraphOp::InsertAfter { after, name, kind, enabled, settings } => Edit::InsertAfter { after, pass: NewPass { name, kind, enabled, settings } },
                GraphOp::Remove { pass } => Edit::Remove { pass },
                GraphOp::Replace { text } => Edit::Replace { text },
            })
            .collect();
        let result = current.edited(&edits, &self.models()).map_err(|e| anyhow!(e)).and_then(|g| {
            let _ = self.flush()?;
            self.install_graph(g)
        });
        match result {
            Ok(()) => {
                // a new ladder may name resolutions the engine has not run yet
                let rs = self.scene_ladder();
                if rs.len() > 1 {
                    if let Err(e) = self.pipe.warm_resolutions(&rs) {
                        self.engine.say(format!("render graph: {e:#}"));
                    }
                }
            }
            Err(e) => self.engine.reject_graph_edit(format!("{e:#}")),
        }
    }

    /// The passes of this frame: the graph's enabled passes, with DLSS following the app's DLSS setting (see
    /// `Graph::scene_passes_with_superres`), and the GPU debug view (`Normal`, `Depth`, `Alpha`) the session shows, if any.
    fn scene_pass_list(&mut self) -> Vec<ScenePass> {
        let mut list = match &self.graph {
            Some(g) => g.scene_passes_with_superres(self.sr_cfg.enabled),
            None => DEFAULT_SCENE_PASSES.to_vec(),
        };
        if let Some(v) = self.aov.gpu() {
            if list.contains(&ScenePass::Composite) {
                list.push(ScenePass::Aov(v));
            } else {
                self.engine.say(format!("the {} view is drawn by the composite pass, which the render graph does not run", self.aov.name()));
            }
        }
        list
    }

    /// The render graph of scene mode (None until the scene was entered).
    pub fn graph(&self) -> Option<&Graph> {
        self.graph.as_ref()
    }

    /// Switches one pass on or off. An edit that breaks the graph is refused and the running graph stays.
    pub fn set_pass(&mut self, pass: &str, on: bool) -> Result<()> {
        let Some(g) = &self.graph else { return Ok(()) };
        let models = graph::ModelSet::single(ModelCaps::of(&self.meta));
        let next = g.edited(&[graph::Edit::Enable { pass: pass.to_string(), on }], &models).map_err(|e| anyhow!(e))?;
        self.graph = Some(next);
        self.dirty = true;
        Ok(())
    }

    /// Shows a debug view over the scene (`Aov::Beauty` = the normal picture).
    pub fn set_aov(&mut self, aov: Aov) {
        if aov != self.aov {
            self.aov = aov;
            self.dirty = true;
        }
    }

    /// Switches the debug view when a script asked for one (`engine().render().set_aov(..)`); a name that is not a view is reported on
    /// the HUD.
    fn apply_aov_request(&mut self) {
        self.apply_graph_edits();
        if let Some(name) = self.engine.take_aov_request() {
            match Aov::parse(&name) {
                Ok(a) => self.set_aov(a),
                Err(e) => self.engine.say(e),
            }
        }
    }

    pub fn exit_scene(&mut self) -> Result<()> {
        let _ = self.flush()?;
        self.scene_mode = false;
        self.dirty = true;
        Ok(())
    }

    /// Resolution steps usable by the scene LOD / the T key, ascending: a ladder inside the range of a dynamic engine, otherwise
    /// the resolutions that have an engine.
    fn ladder(&self) -> Vec<usize> {
        let base = match self.pipe.dyn_range() {
            Some((lo, hi)) => {
                let steps: &[usize] = self.ladder_override.as_deref().unwrap_or(&LOD_STEPS);
                let mut v: Vec<usize> = steps.iter().copied().filter(|r| *r >= lo && *r <= hi).collect();
                if self.ladder_override.is_none() && !v.contains(&hi) {
                    v.push(hi);
                }
                v
            }
            None => {
                let have = self.pipe.engine_resolutions();
                match &self.ladder_override {
                    Some(o) => have.iter().copied().filter(|r| o.contains(r)).collect(),
                    None => have,
                }
            }
        };
        if base.is_empty() {
            // the graph's ladder names nothing this model can run: keep the built-in steps
            match self.pipe.dyn_range() {
                Some((lo, hi)) => vec![lo.max(LOD_STEPS[0]), hi],
                None => self.pipe.engine_resolutions(),
            }
        } else {
            base
        }
    }

    /// Applies the super-resolution policy to this frame's objects: which of them need more pixels than the highest native
    /// resolution, and which of those fit the per-frame budget. When the DLSS backend is running, the chosen objects are marked
    /// (`ObjDraw::sr`) and the renderer draws them through DLSS; otherwise this only reports.
    fn plan_sr(&mut self, frame: &mut SceneFrame, bp: &BuildParams) {
        let native_cap = bp.res_list.last().copied().unwrap_or(0);
        let live = self.pipe.sr_ready();
        let mut cands = Vec::new();
        let n = frame.objs.len();
        for (idx, o) in frame.objs.iter().enumerate() {
            // the translucent placement preview never uses SR
            if o.rec[13] < 1.0 {
                continue;
            }
            // an object that fills the whole view has an infinite span: it needs the full window
            let span = if o.span_px.is_finite() { o.span_px } else { bp.w.max(bp.h) as f64 };
            if let Some(job) = sr_plan::plan_object_mode(&bp.res_list, span, bp.lod_scale, &self.sr_cfg, self.sr_tracker.was_sr(o.key), o.sr_mode) {
                // a cached sprite from before the object grew has fewer pixels than the native cap: it is re-rendered at the cap first
                if live && o.res != native_cap {
                    continue;
                }
                cands.push((o.key, (n - idx) as f64, job)); // objs are far -> near, so a larger idx is nearer
            }
        }
        let wanting = cands.len();
        let chosen = self.sr_tracker.select(cands, &self.sr_cfg);
        if live {
            for c in &chosen {
                if let Some(o) = frame.objs.iter_mut().find(|o| o.key == c.0) {
                    o.sr = Some(SrDraw { out_px: c.1.out_px });
                    o.reuse = false; // DLSS needs a fresh, jittered render every frame
                }
            }
        }
        self.sr_stats = SrStats {
            wanting,
            using: chosen.len(),
            native_cap,
            largest_out: chosen.iter().map(|c| c.1.out_px).max().unwrap_or(0),
            drawn: 0,
        };
    }

    /// Starts the DLSS backend when Super Resolution is switched on in scene mode (once; a failure is kept in `sr_error`).
    fn ensure_sr(&mut self) {
        if !sr_plan::RENDERER_CONNECTED || !self.sr_cfg.enabled || self.sr_error.is_some() || self.pipe.sr_ready() {
            return;
        }
        match self.pipe.enable_sr(self.sr_sdk_dir.as_deref()) {
            Ok(gpu) => println!("[dlss] Super Resolution ready on {gpu}"),
            Err(e) => {
                eprintln!("[dlss] could not start: {e:#}");
                self.sr_error = Some(format!("{e:#}"));
            }
        }
    }

    /// Shuts a failed DLSS backend down and allows starting it again.
    pub fn sr_retry(&mut self) {
        self.pipe.reset_sr();
        self.sr_error = None;
    }

    /// Resolutions the scene may give its objects (ascending). Just the current one when LOD is off or the model was not trained
    /// at several resolutions.
    pub fn scene_ladder(&self) -> Vec<usize> {
        if !self.multires || !self.lod {
            return vec![self.pipe.res];
        }
        self.ladder()
    }

    /// Renders one first-person scene frame of `w` x `h` pixels (pipelined like `render`).
    pub fn render_scene(&mut self, w: u32, h: u32) -> Result<Option<Shown>> {
        let t_frame = Instant::now();
        let bp = BuildParams {
            w, h, h_full: self.meta.h_full(), k: self.meta.k, multires: self.multires, res: self.pipe.res, src_res: self.pipe.src_res,
            res_list: self.scene_ladder(), lod_scale: self.lod_scale as f64,
        };
        let frame = self.scene.build_frame(&self.engine.world, &bp);
        self.ensure_sr();
        let mut frame = frame;
        self.plan_sr(&mut frame, &bp);
        let overlay = Overlay::plan(self.aov, &frame);
        let slot = self.next_slot;
        self.next_slot ^= 1;
        let passes = self.scene_pass_list();
        self.pipe.render_scene_passes(&frame, slot, &passes)?;
        self.sr_stats.drawn = self.pipe.sr_drawn();
        if let Some(e) = self.pipe.sr_error() {
            self.sr_error = Some(e);
        }
        {
            // remember which sprites the GPU now holds, so the next frames can skip the network for objects that did not change
            let pipe = &self.pipe;
            self.scene.commit_sprites(&frame, |s| pipe.sprite_filled(s));
        }
        let cur = Pending { slot, w, h, info: Info { view: -1, offset: 0.0, sources: Vec::new() }, overlay };
        let shown = match self.pending.replace(cur) {
            Some(prev) => Some(self.present(prev)?),
            None => None,
        };
        // what this frame cost: building it, issuing it, and waiting for the previous frame's GPU work (not vsync, not the UI)
        let work_ms = t_frame.elapsed().as_secs_f64() * 1000.0;
        self.scene.adapt_pass_budget(work_ms, frame.deferred);
        let mut hist: BTreeMap<usize, usize> = BTreeMap::new();
        for o in &frame.objs {
            *hist.entry(o.res).or_insert(0) += 1;
        }
        let lod = hist.iter().map(|(r, n)| format!("{n}x{r}")).collect::<Vec<_>>().join(" ");
        let rendered = frame.objs.iter().filter(|o| !o.reuse).count();
        let cap = if self.scene.frame_ms_target > 0.0 { format!(" / max {:.0}", self.scene.frame_ms_target) } else { String::new() };
        self.last_info = format!("{} objects drawn [{}px], {} network passes ({} deferred), {:.1}{} ms, {} light blocks", frame.objs.len(), lod, rendered, frame.deferred, self.scene.work_ms, cap, self.engine.light_count());
        if self.sr_cfg.enabled && self.sr_stats.wanting > 0 {
            let verb = if self.sr_stats.drawn > 0 { "use" } else { "would use" };
            self.last_info += &format!(", {} object(s) past the native {} px {verb} DLSS SR ({} drawn)", self.sr_stats.using, self.sr_stats.native_cap, self.sr_stats.drawn);
        }
        // sprites over this frame's pass budget are still waiting: keep rendering until they have had their turn, even if the view
        // itself stands still (render_scene_on_demand would otherwise see an unchanged scene and stop). Same for DLSS objects: they
        // keep getting new jitter frames for a while so the upscaler converges.
        if self.sr_stats.drawn > 0 {
            self.sr_settle += 1;
        }
        self.dirty = frame.deferred > 0 || (self.sr_stats.drawn > 0 && self.sr_settle < SR_SETTLE_FRAMES);
        let now = Instant::now();
        let ft = now.duration_since(self.last_frame).as_secs_f64().max(1e-6);
        self.last_frame = now;
        if ft < 0.25 {
            // a longer gap means the scene sat idle (frames are only drawn on demand), which is not a frame time
            self.fps = if self.fps == 0.0 { 1.0 / ft } else { self.fps * 0.95 + 0.05 / ft };
        }
        Ok(shown)
    }

    /// Everything `render_scene` draws from, as one number: window size, LOD settings and the whole world.
    fn scene_key(&self, w: u32, h: u32) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hs = std::collections::hash_map::DefaultHasher::new();
        (w, h, self.meta.k, self.multires, self.pipe.res, self.pipe.src_res, self.lod, self.lod_scale.to_bits(), self.scene_ladder(), self.aov, self.scene.fingerprint(&self.engine.world)).hash(&mut hs);
        // Co1 + Fu9 sharpening changes every sprite
        (self.pipe.sharpen_on(), self.pipe.sharpen_cfg().map(|c| (c.band.to_bits(), c.margin.to_bits(), c.cut.to_bits(), c.pull))).hash(&mut hs);
        hs.finish()
    }

    /// `render_scene`, but only when something that decides the image changed since the last submitted frame (or `dirty` was
    /// raised). Otherwise nothing is submitted and the GPU stays idle; the last submitted frame is flushed to the caller instead.
    /// Returns (frame to show, whether a frame was submitted). After a submit, call again once more: the pipeline hands back
    /// frame N-1 first, and the next call (unchanged state) flushes frame N.
    pub fn render_scene_on_demand(&mut self, w: u32, h: u32) -> Result<(Option<Shown>, bool)> {
        self.apply_aov_request();
        let key = self.scene_key(w, h);
        if !self.dirty && self.scene_key_last == Some(key) {
            return Ok((self.flush()?, false));
        }
        if self.scene_key_last != Some(key) {
            self.sr_settle = 0; // the picture changed: DLSS starts converging again
        }
        let shown = self.render_scene(w, h)?;
        self.scene_key_last = Some(key);
        Ok((shown, true))
    }

    /// Call when the animation clock should restart (e.g. auto-orbit toggled on).
    pub fn reset_clock(&mut self) {
        self.last_tick = Instant::now();
    }

    pub fn relayout(&mut self) -> Result<()> {
        let c = self.disp_cfg();
        self.pipe.set_display(c)?;
        self.dirty = true;
        Ok(())
    }

    pub fn switch_asset(&mut self, delta: isize) -> Result<()> {
        let n = self.names.len() as isize;
        // step over assets a signature model has no signature for (the others are all available)
        let mut idx = self.asset_idx as isize;
        for _ in 0..n {
            idx = (idx + delta).rem_euclid(n);
            if self.pipe.has_signature(&self.names[idx as usize]) {
                break;
            }
        }
        self.set_asset(idx as usize)
    }

    pub fn set_asset(&mut self, idx: usize) -> Result<()> {
        let _ = self.flush()?;
        let idx = idx.min(self.names.len() - 1);
        // load + upload first, switch the session's state only when that worked: loading can fail (a signature model has no signature
        // for an asset that was not baked), and the GPU must keep showing the asset the session still says it is showing
        let host = asset::load_asset(&self.names[idx], &self.dirs.cache_dir, &self.dirs.data_root, &self.dirs.calib_dir, self.meta.src_res(), self.meta.fov_rad)?;
        self.pipe.load_asset(&host)?;
        self.asset_idx = idx;
        self.host = host;
        self.dirty = true;
        Ok(())
    }

    pub fn set_chan(&mut self, c: i32) -> Result<()> {
        self.chan = c;
        self.relayout()
    }

    pub fn set_src(&mut self, s: i32) -> Result<()> {
        self.src = s;
        if s != 0 && !self.snap {
            self.set_snap(true);
        }
        self.relayout()
    }

    pub fn set_tile(&mut self, tile: u32) -> Result<()> {
        if tile != self.tile {
            let _ = self.flush()?;
            self.tile = tile;
            self.relayout()?;
        }
        Ok(())
    }

    pub fn set_smooth(&mut self, on: bool) -> Result<()> {
        self.smooth = on;
        self.relayout()
    }

    pub fn set_snap(&mut self, on: bool) {
        if !on && self.snap {
            // leave the camera where the snapped view was
            let q = azel_to_dir(self.az, self.el.clamp(-EL_MAX, EL_MAX));
            let t = (0..self.host.n).max_by(|&i, &j| dot(self.host.dirs[i], q).partial_cmp(&dot(self.host.dirs[j], q)).unwrap()).unwrap();
            let d = self.host.dirs[t];
            self.az = d[1].atan2(d[0]).to_degrees();
            self.el = d[2].clamp(-1.0, 1.0).asin().to_degrees();
        }
        self.snap = on;
        self.dirty = true;
    }

    pub fn reset(&mut self) {
        self.az = 35.0;
        self.el = 20.0;
        self.dist = DIST_TRAIN;
        self.dirty = true;
    }

    /// Switches the target resolution (another engine). Cheap after the engine has been loaded once.
    pub fn set_target_res(&mut self, res: usize) -> Result<()> {
        if res == self.pipe.res {
            return Ok(());
        }
        let _ = self.flush()?;
        let (fp, _) = self.make_frame()?;
        let iters = self.iters_for(res, self.target_h());
        self.pipe.set_target(res, iters, &fp)?;
        self.dirty = true;
        Ok(())
    }

    /// Target resolutions that have an engine, ascending.
    pub fn resolutions(&self) -> Vec<usize> {
        self.pipe.engine_resolutions()
    }

    /// Next engine resolution after the current one (wraps).
    pub fn cycle_res(&mut self) -> Result<()> {
        let rs = self.ladder();
        let cur = self.pipe.res;
        // from a size that is not a step (dynamic slider): go to the next larger step
        let next = rs.iter().copied().find(|r| *r > cur).or_else(|| rs.first().copied());
        if let Some(r) = next {
            self.set_target_res(r)?;
        }
        Ok(())
    }

    // ---- Co1 + Fu9 edge sharpening --------------------------------------------------------------------------------------

    /// The model can be sharpened: a Co1 style impostor engine (warp + network), not a signature or a curve / outline model.
    pub fn sharpen_supported(&self) -> bool {
        !self.meta.is_signature() && !self.meta.is_fu7()
    }

    /// A Fu9 outline engine is loaded (sharpening can be switched on and off without loading anything).
    pub fn sharpen_loaded(&self) -> bool {
        self.pipe.sharpen_available()
    }

    /// Sharpening is part of the frame right now.
    pub fn sharpen_on(&self) -> bool {
        self.pipe.sharpen_on()
    }

    pub fn sharpen_engine_path(&self) -> Option<PathBuf> {
        self.pipe.sharpen_engine_path()
    }

    pub fn sharpen_cfg(&self) -> Option<SharpCfg> {
        self.pipe.sharpen_cfg()
    }

    /// Loads a Fu9 engine (switched off; follow with `set_sharpen(true)`). Refused with a message when it does not match this model
    /// (K, source resolution, camera, not a Fu9 engine); the session keeps working as before in that case.
    pub fn load_sharpen(&mut self, engine: &Path, cfg: SharpCfg) -> Result<()> {
        if !self.sharpen_supported() {
            bail!("sharpening needs a Co1 style impostor model (warp + network), not a signature / curve model");
        }
        let _ = self.flush()?;
        self.pipe.load_sharpen(engine, cfg)?;
        self.dirty = true;
        Ok(())
    }

    /// Switches the sharpening step on or off (one eager frame and a graph re-capture). Scene mode re-renders every sprite, because the
    /// cached ones were drawn with the other setting.
    pub fn set_sharpen(&mut self, on: bool) -> Result<()> {
        let _ = self.flush()?;
        let (fp, _) = self.make_frame()?;
        self.pipe.set_sharpen(on, &fp)?;
        self.scene.sprites = Default::default();
        self.dirty = true;
        Ok(())
    }

    /// New band / margin / cut / pull / output size for the loaded sharpening step (scene sprites are re-rendered).
    pub fn set_sharpen_cfg(&mut self, cfg: SharpCfg) -> Result<()> {
        let _ = self.flush()?;
        self.pipe.set_sharpen_cfg(cfg)?;
        self.scene.sprites = Default::default();
        self.dirty = true;
        Ok(())
    }

    pub fn split_label(&self) -> &str {
        self.meta.split.get(&self.host.name).map(|s| s.as_str()).unwrap_or("?")
    }

    /// One-line status (window title / overlay).
    pub fn status(&self) -> String {
        let crop = if self.multires { format!(" | {}px {} {:.0}%", self.pipe.res, self.crop.label(), self.target_h() / self.meta.h_full() * 100.0) } else { String::new() };
        format!(
            "{} [{}] | az {:.0} el {:.0} d {:.2}R | {:.0} fps | gpu {:.2} ms | {} | {} K={}{} {}",
            self.host.name, self.split_label(), self.az, self.el, self.dist, self.fps, self.gpu_ms, self.last_info, self.meta.arch, self.meta.k, crop,
            if self.pipe.use_graph() { "graph" } else { "eager" }
        )
    }
}
