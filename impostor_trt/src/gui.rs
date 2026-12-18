//! Desktop GUI (egui). One window for the whole workflow:
//!
//!   pick a checkpoint  ->  it is inspected (standard / multires, resolutions, step)  ->  "Open viewer"
//!   ->  missing ONNX files / TensorRT engines are exported and built in the background (cached per checkpoint,
//!       rebuilt automatically when the checkpoint, GPU or TensorRT version changes)  ->  the model renders live in the window.
//!
//! Multires checkpoints (trained with --multires) get a target-resolution switch and crop controls; every resolution is its
//! own cached engine and can be built from the Model section at any time (also while viewing).
//!
//! The GPU session lives on the UI thread (CUDA context + CUDA graph); everything slow (Python, TensorRT builds, file
//! dialogs) runs on worker threads and reports back through channels.
use crate::pipeline::sharpen::SharpCfg;
use crate::pipeline::{DispCfg, Meta};
use crate::prep::{self, BuildEnv, CkptInfo, EngineState, EnvInfo, Job, JobMsg, PrepRequest, PyCmd};
use crate::session::{self, CropMode, DataDirs, Session, Shown, DIST_MAX, DIST_MIN, EL_MAX};
use crate::settings::{Paths, Settings};
use anyhow::Result;
use eframe::egui::{self, Color32, RichText};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::time::{Duration, Instant};

mod bench_ui;
mod dlss_ui;
mod editor_ui;
mod gizmo;
mod scene_ui;
mod theme;

const GOOD: Color32 = Color32::from_rgb(110, 200, 130);
const WARN: Color32 = Color32::from_rgb(230, 180, 80);
const BAD: Color32 = Color32::from_rgb(235, 100, 100);
const ACCENT: Color32 = Color32::from_rgb(120, 170, 255);
const PURPLE: Color32 = Color32::from_rgb(200, 160, 255);

pub fn run() -> Result<()> {
    let paths = Paths::detect();
    let settings = Settings::load(&paths);
    let opts = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default().with_inner_size([1360.0, 860.0]).with_min_inner_size([980.0, 620.0]).with_title("impostor_trt"),
        // eframe presents with vsync by default, which caps the scene at the monitor refresh (60 FPS); "vsync": true in impostor_gui.json restores it
        vsync: settings.vsync,
        ..Default::default()
    };
    eframe::run_native("impostor_trt", opts, Box::new(move |cc| {
        theme::apply(&cc.egui_ctx);
        Ok(Box::new(GuiApp::new(paths, settings)))
    }))
        .map_err(|e| anyhow::anyhow!("GUI failed: {e}"))
}

enum InfoState {
    Loading,
    Ok(CkptInfo),
    Err(String),
}

enum Source {
    Ckpt { path: PathBuf, info: InfoState },
    Engine { path: PathBuf, meta: Meta },
}

enum EnvState {
    Checking,
    Ok(EnvInfo),
    Bad(String),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DialogKind {
    Ckpt,
    Engine,
    CacheDir,
    DataRoot,
    CalibDir,
    EnginesDir,
    Python,
    /// the Fu9 outline engine of Co1 + Fu9 sharpening
    SharpEngine,
}

enum Pick {
    Ckpt(PathBuf),
    Engine(PathBuf),
}

struct JobUi {
    job: Job,
    stage: String,
    stage_i: usize,
    stage_n: usize,
    progress: Option<(String, i32, i32)>,
    started: Instant,
    open_when_done: bool,
    cancelling: bool,
}

struct LoadReq {
    meta: Meta,
    engines: Vec<(usize, PathBuf)>,
    initial: usize,
}

struct DataStatus {
    assets: std::result::Result<usize, String>,
    poses_dir: bool,
    calib_files: usize,
}

struct GuiApp {
    paths: Paths,
    settings: Settings,
    // environment
    gpu: String,
    trt_ver: i32,
    py_env: EnvState,
    env_rx: Option<Receiver<EnvInfo>>,
    // model selection
    ckpts: Vec<PathBuf>,
    engines_found: Vec<PathBuf>,
    filter: String,
    source: Option<Source>,
    inspect_rx: Option<Receiver<(PathBuf, std::result::Result<CkptInfo, String>)>>,
    wanted: BTreeSet<usize>,
    custom_res: BTreeSet<usize>,
    custom_input: u32,
    states: BTreeMap<usize, EngineState>,
    states_dirty: bool,
    force_rebuild: bool,
    // data
    data: Option<DataStatus>,
    data_dirty: bool,
    // jobs / session
    job: Option<JobUi>,
    session: Option<Session>,
    loading: Option<LoadReq>,
    loading_painted: bool,
    tex: Option<egui::TextureHandle>,
    tex_size: (u32, u32),
    continuous: bool,
    // ui
    log: VecDeque<String>,
    show_log: bool,
    error: Option<String>,
    notice: Option<String>,
    dialog: Option<(DialogKind, Receiver<Option<PathBuf>>)>,
    /// scene mode mouse capture: 0 = free cursor, 1 = just captured, 2 = looking around
    look: u8,
    dlss: dlss_ui::DlssUi,
    editor: editor_ui::EditorUi,
    bench: bench_ui::BenchUi,
}

fn trt_label(v: i32) -> String {
    if v <= 0 { "n/a".into() } else { format!("{}.{}.{}", v / 10000, (v / 100) % 100, v % 100) }
}

impl GuiApp {
    fn new(paths: Paths, settings: Settings) -> Self {
        let gpu = unr_gpu::device_name().unwrap_or_else(|| "no CUDA GPU found".into());
        let mut app = Self {
            gpu,
            trt_ver: crate::trt::version(),
            py_env: EnvState::Checking,
            env_rx: None,
            ckpts: Vec::new(),
            engines_found: Vec::new(),
            filter: String::new(),
            source: None,
            inspect_rx: None,
            wanted: BTreeSet::new(),
            custom_res: BTreeSet::new(),
            custom_input: 128,
            states: BTreeMap::new(),
            states_dirty: false,
            force_rebuild: false,
            data: None,
            data_dirty: true,
            job: None,
            session: None,
            loading: None,
            loading_painted: false,
            tex: None,
            tex_size: (0, 0),
            continuous: false,
            log: VecDeque::new(),
            show_log: false,
            error: None,
            notice: None,
            dialog: None,
            look: 0,
            dlss: Default::default(),
            editor: Default::default(),
            bench: Default::default(),
            paths,
            settings,
        };
        app.start_env_check();
        app.rescan();
        let last = PathBuf::from(&app.settings.ckpt);
        if !app.settings.ckpt.is_empty() && last.is_file() {
            app.select_ckpt(last);
        }
        app
    }

    // ---- small helpers ------------------------------------------------------------------------------------------------

    fn log_line(&mut self, s: impl Into<String>) {
        self.log.push_back(s.into());
        while self.log.len() > 3000 {
            self.log.pop_front();
        }
    }

    fn fail(&mut self, msg: impl Into<String>) {
        let m = msg.into();
        self.log_line(format!("ERROR: {m}"));
        self.error = Some(m);
    }

    fn fail_session(&mut self, e: anyhow::Error) {
        self.session = None;
        self.fail(format!("{e:#}"));
    }

    fn save(&self) {
        self.settings.save(&self.paths);
    }

    fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.paths.project_dir).unwrap_or(p).to_string_lossy().into_owned()
    }

    fn py(&self) -> PyCmd {
        PyCmd::from_settings(&self.settings)
    }

    fn env_cuda(&self) -> Option<bool> {
        match &self.py_env {
            EnvState::Ok(e) => Some(e.cuda),
            _ => None,
        }
    }

    fn build_env(&self) -> BuildEnv {
        BuildEnv { gpu: self.gpu.clone(), trt: self.trt_ver }
    }

    fn dirs(&self) -> DataDirs {
        DataDirs {
            cache_dir: PathBuf::from(&self.settings.cache_dir),
            data_root: PathBuf::from(&self.settings.data_root),
            calib_dir: PathBuf::from(&self.settings.calib_dir),
        }
    }

    fn rescan(&mut self) {
        self.ckpts = prep::scan_checkpoints(&self.paths.project_dir);
        self.engines_found = prep::scan_engines(Path::new(&self.settings.engines_dir));
    }

    fn start_env_check(&mut self) {
        self.py_env = EnvState::Checking;
        let (py, paths) = (self.py(), self.paths.clone());
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let _ = tx.send(prep::check_env(&py, &paths));
        });
        self.env_rx = Some(rx);
    }

    // ---- model selection ----------------------------------------------------------------------------------------------

    fn select_ckpt(&mut self, path: PathBuf) {
        if self.job.is_some() {
            self.notice = Some("A build is running; wait for it or cancel it first.".into());
            return;
        }
        self.settings.ckpt = path.to_string_lossy().into_owned();
        self.save();
        self.source = Some(Source::Ckpt { path: path.clone(), info: InfoState::Loading });
        self.states.clear();
        self.wanted.clear();
        self.custom_res.clear();
        let (py, paths) = (self.py(), self.paths.clone());
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let r = prep::inspect_ckpt(&py, &paths, &path);
            let _ = tx.send((path, r));
        });
        self.inspect_rx = Some(rx);
    }

    fn select_engine(&mut self, path: PathBuf) {
        match Meta::load(&path) {
            Ok(meta) => {
                self.source = Some(Source::Engine { path, meta });
                self.states.clear();
            }
            Err(e) => self.fail(format!("{e:#}")),
        }
    }

    /// "One dynamic engine" mode (only for multires checkpoints with the option on): (smallest, largest) target resolution.
    fn dyn_range(&self) -> Option<(usize, usize)> {
        if !self.settings.dynamic_res {
            return None;
        }
        match &self.source {
            Some(Source::Ckpt { info: InfoState::Ok(i), .. }) if i.multires => {
                let hi = i.resolution;
                Some((((self.settings.dynamic_min / 8) * 8).clamp(16, hi), hi))
            }
            _ => None,
        }
    }

    fn dyn_mode(&self) -> bool {
        self.dyn_range().is_some()
    }

    fn choices(&self) -> Vec<usize> {
        let mut v = match &self.source {
            Some(Source::Ckpt { info: InfoState::Ok(i), .. }) => i.res_choices(),
            _ => Vec::new(),
        };
        v.extend(self.custom_res.iter().copied());
        v.sort_unstable();
        v.dedup();
        v
    }

    fn default_wanted(info: &CkptInfo) -> BTreeSet<usize> {
        let ch = info.res_choices();
        let mut w = BTreeSet::new();
        if let Some(max) = ch.last() {
            w.insert(*max);
        }
        if info.multires {
            if let Some(mid) = ch.iter().filter(|r| **r < info.resolution).min_by_key(|r| (**r as i64 - 128).abs()) {
                w.insert(*mid);
            }
        }
        w
    }

    fn ckpt_dir_and_stamp(&self) -> Option<(PathBuf, prep::Stamp)> {
        let Some(Source::Ckpt { path, .. }) = &self.source else { return None };
        let stamp = prep::make_stamp(path, &self.settings.weights, &self.settings.precision, self.settings.k).ok()?;
        Some((prep::model_dir(Path::new(&self.settings.engines_dir), path), stamp))
    }

    fn refresh_states(&mut self) {
        self.states_dirty = false;
        self.states.clear();
        let Some((dir, stamp)) = self.ckpt_dir_and_stamp() else { return };
        let env = self.build_env();
        if self.dyn_mode() {
            // one engine for every resolution: its state lives under key 0
            let stem = prep::file_stem(&self.settings.weights, self.settings.k, &self.settings.precision, "dyn");
            self.states.insert(0, prep::engine_state(&dir, &stem, &stamp, &env));
            return;
        }
        for r in self.choices() {
            let stem = prep::file_stem(&self.settings.weights, self.settings.k, &self.settings.precision, r);
            self.states.insert(r, prep::engine_state(&dir, &stem, &stamp, &env));
        }
    }

    fn refresh_data(&mut self) {
        self.data_dirty = false;
        let cache = PathBuf::from(&self.settings.cache_dir);
        let assets = crate::asset::list_assets(&cache).map(|v| v.len()).map_err(|e| format!("{e}"));
        let calib_files = std::fs::read_dir(&self.settings.calib_dir)
            .map(|rd| rd.flatten().filter(|e| e.path().extension().map_or(false, |x| x == "json")).count())
            .unwrap_or(0);
        self.data = Some(DataStatus { assets, poses_dir: Path::new(&self.settings.data_root).is_dir(), calib_files });
    }

    // ---- background work ----------------------------------------------------------------------------------------------

    fn open_dialog(&mut self, kind: DialogKind) {
        if self.dialog.is_some() {
            return;
        }
        let start: Option<PathBuf> = match kind {
            DialogKind::Ckpt => Some(self.paths.project_dir.join("runs")),
            DialogKind::Engine | DialogKind::EnginesDir | DialogKind::SharpEngine => Some(PathBuf::from(&self.settings.engines_dir)),
            DialogKind::CacheDir => Some(PathBuf::from(&self.settings.cache_dir)),
            DialogKind::DataRoot => Some(PathBuf::from(&self.settings.data_root)),
            DialogKind::CalibDir => Some(PathBuf::from(&self.settings.calib_dir)),
            DialogKind::Python => None,
        };
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let mut d = rfd::FileDialog::new();
            if let Some(s) = start.filter(|s| s.is_dir()) {
                d = d.set_directory(s);
            }
            let r = match kind {
                DialogKind::Ckpt => d.add_filter("checkpoint", &["pt", "pth"]).pick_file(),
                DialogKind::Engine | DialogKind::SharpEngine => d.add_filter("TensorRT engine", &["engine"]).pick_file(),
                DialogKind::Python => d.pick_file(),
                _ => d.pick_folder(),
            };
            let _ = tx.send(r);
        });
        self.dialog = Some((kind, rx));
    }

    fn poll(&mut self) {
        // python environment
        if let Some(rx) = &self.env_rx {
            if let Ok(info) = rx.try_recv() {
                self.py_env = if info.ok { EnvState::Ok(info) } else { EnvState::Bad(info.error.unwrap_or_else(|| "unknown error".into())) };
                self.env_rx = None;
            }
        }
        // checkpoint inspection
        let got = self.inspect_rx.as_ref().and_then(|rx| rx.try_recv().ok());
        if let Some((path, res)) = got {
            self.inspect_rx = None;
            let current = matches!(&self.source, Some(Source::Ckpt { path: p, .. }) if *p == path);
            if current {
                match res {
                    Ok(info) => {
                        let choices = info.res_choices();
                        if info.is_signature() {
                            // no source views at run time (K is meaningless) and the baked signatures belong to the EMA weights
                            self.settings.k = 3;
                            self.settings.weights = "ema".into();
                        }
                        let saved: BTreeSet<usize> = self.settings.wanted_res.iter().copied().filter(|r| choices.contains(r)).collect();
                        self.wanted = if saved.is_empty() { Self::default_wanted(&info) } else { saved };
                        if info.k_max < self.settings.k {
                            self.notice = Some(format!("This checkpoint was trained with K up to {}; K={} is extrapolation.", info.k_max, self.settings.k));
                        }
                        self.source = Some(Source::Ckpt { path, info: InfoState::Ok(info) });
                        self.states_dirty = true;
                    }
                    Err(e) => self.source = Some(Source::Ckpt { path, info: InfoState::Err(e) }),
                }
            }
        }
        // file dialogs
        let mut done: Option<(DialogKind, Option<PathBuf>)> = None;
        if let Some((kind, rx)) = &self.dialog {
            match rx.try_recv() {
                Ok(r) => done = Some((*kind, r)),
                Err(TryRecvError::Disconnected) => done = Some((*kind, None)),
                Err(TryRecvError::Empty) => {}
            }
        }
        if let Some((kind, path)) = done {
            self.dialog = None;
            if let Some(p) = path {
                let s = p.to_string_lossy().into_owned();
                match kind {
                    DialogKind::Ckpt => self.select_ckpt(p),
                    DialogKind::Engine => self.select_engine(p),
                    DialogKind::CacheDir => { self.settings.cache_dir = s; self.data_dirty = true; self.save(); }
                    DialogKind::DataRoot => { self.settings.data_root = s; self.data_dirty = true; self.save(); }
                    DialogKind::CalibDir => { self.settings.calib_dir = s; self.data_dirty = true; self.save(); }
                    DialogKind::EnginesDir => { self.settings.engines_dir = s; self.states_dirty = true; self.rescan(); self.save(); }
                    DialogKind::Python => { self.settings.python = s; self.settings.use_wsl = false; self.save(); self.start_env_check(); }
                    DialogKind::SharpEngine => { self.settings.sharpen_engine = s; self.save(); }
                }
            }
        }
        // build job
        let mut msgs: Vec<JobMsg> = Vec::new();
        if let Some(j) = &self.job {
            while let Ok(m) = j.job.rx.try_recv() {
                msgs.push(m);
            }
        }
        for m in msgs {
            match m {
                JobMsg::Log(s) => self.log_line(s),
                JobMsg::Stage { label, index, total } => {
                    self.log_line(format!("== {label} =="));
                    if let Some(j) = &mut self.job {
                        j.stage = label;
                        j.stage_i = index;
                        j.stage_n = total;
                        j.progress = None;
                    }
                }
                JobMsg::Progress { phase, step, steps } => {
                    if let Some(j) = &mut self.job {
                        j.progress = Some((phase, step, steps));
                    }
                }
                JobMsg::Finished(r) => self.finish_job(r),
            }
        }
    }

    fn finish_job(&mut self, r: std::result::Result<(), String>) {
        let Some(ju) = self.job.take() else { return };
        self.refresh_states();
        match r {
            Ok(()) => {
                self.log_line(format!("finished in {} s", ju.started.elapsed().as_secs()));
                if ju.open_when_done {
                    self.open_model();
                } else {
                    self.add_engines_to_session();
                }
            }
            Err(e) if e == "cancelled" => self.notice = Some("Build cancelled.".into()),
            Err(e) => self.fail(e),
        }
    }

    fn start_prepare(&mut self, open_when_done: bool) {
        let Some(Source::Ckpt { path, info: InfoState::Ok(info) }) = &self.source else { return };
        let ckpt = path.clone();
        let src_res = info.resolution;
        if self.env_cuda() == Some(false) && self.settings.precision != "fp32" {
            self.fail("The Python environment has no CUDA-enabled torch, but fp16 / int8 export needs it (int8 calibrates on real frames). Switch Python (Advanced) or use fp32.");
            return;
        }
        let choices = self.choices();
        let dyn_cfg = self.dyn_range();
        let res: Vec<usize> = match dyn_cfg {
            Some((_, hi)) => vec![hi], // one dynamic engine, exported / built for the whole range
            None => self.wanted.iter().copied().filter(|r| choices.contains(r)).collect(),
        };
        if res.is_empty() {
            self.fail("Tick at least one resolution to build.");
            return;
        }
        if self.settings.precision == "int8" {
            let no_ort = matches!(&self.py_env, EnvState::Ok(e) if !e.onnxruntime);
            if no_ort {
                self.fail("int8 export needs onnx and onnxruntime in the Python environment (pip install onnx onnxruntime), then press Test Python under Advanced.");
                return;
            }
            if dyn_cfg.is_none() && res.iter().any(|r| *r != src_res) {
                self.fail(format!("int8 engines are calibrated at the full source resolution ({src_res} px): untick the smaller resolutions or use the dynamic-resolution engine."));
                return;
            }
        }
        let dir = prep::model_dir(Path::new(&self.settings.engines_dir), &ckpt);
        let req = PrepRequest {
            py: self.py(),
            paths: self.paths.clone(),
            ckpt,
            dir,
            weights: self.settings.weights.clone(),
            precision: self.settings.precision.clone(),
            k: self.settings.k,
            res,
            dynamic_min: dyn_cfg.map(|(lo, _)| lo),
            opt_level: self.settings.opt_level,
            workspace_mb: self.settings.workspace_mb,
            calib_dir: Some(PathBuf::from(&self.settings.calib_dir)).filter(|p| p.is_dir()),
            force: self.force_rebuild,
            env: self.build_env(),
        };
        self.force_rebuild = false;
        self.error = None;
        self.show_log = true;
        self.log_line("---- preparing engines ----");
        self.job = Some(JobUi {
            job: prep::spawn_prepare(req),
            stage: "Starting".into(),
            stage_i: 0,
            stage_n: 1,
            progress: None,
            started: Instant::now(),
            open_when_done,
            cancelling: false,
        });
    }

    /// Everything that is built for the selected checkpoint, as (resolution, engine file).
    fn ready_engines(&self) -> Vec<(usize, PathBuf)> {
        let Some((dir, _)) = self.ckpt_dir_and_stamp() else { return Vec::new() };
        if self.dyn_mode() {
            if self.states.get(&0) != Some(&EngineState::Ready) {
                return Vec::new();
            }
            let path = prep::engine_path(&dir, &prep::file_stem(&self.settings.weights, self.settings.k, &self.settings.precision, "dyn"));
            return match Meta::load(&path) {
                Ok(m) => m.expand(&path),
                Err(_) => Vec::new(),
            };
        }
        self.states
            .iter()
            .filter(|(_, s)| **s == EngineState::Ready)
            .map(|(r, _)| (*r, prep::engine_path(&dir, &prep::file_stem(&self.settings.weights, self.settings.k, &self.settings.precision, r))))
            .collect()
    }

    fn open_model(&mut self) {
        self.error = None;
        let req = match &self.source {
            Some(Source::Engine { path, meta }) => Some(LoadReq { meta: meta.clone(), engines: meta.expand(path), initial: meta.res }),
            Some(Source::Ckpt { info: InfoState::Ok(_), .. }) => {
                let ready = self.ready_engines();
                let initial = ready.iter().map(|(r, _)| *r).filter(|r| self.wanted.contains(r)).max().or_else(|| ready.iter().map(|(r, _)| *r).max());
                match initial {
                    None => None,
                    Some(initial) => {
                        let path = ready.iter().find(|(r, _)| *r == initial).map(|(_, p)| p.clone()).unwrap();
                        match Meta::load(&path) {
                            Ok(meta) => Some(LoadReq { meta, engines: ready, initial }),
                            Err(e) => {
                                self.fail(format!("{e:#}"));
                                return;
                            }
                        }
                    }
                }
            }
            _ => None,
        };
        match req {
            Some(r) => {
                // full checkpoint path (names benchmark exports); an engine file records it in its meta json
                let ckpt = match &self.source {
                    Some(Source::Ckpt { path, .. }) => path.to_string_lossy().into_owned(),
                    Some(Source::Engine { path, .. }) => std::fs::read(Meta::path_for(path))
                        .ok()
                        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
                        .and_then(|v| v["ckpt_path"].as_str().map(str::to_string))
                        .unwrap_or_default(),
                    None => String::new(),
                };
                self.bench.opened(ckpt);
                self.session = None; // free VRAM before the new model loads
                self.loading = Some(r);
                self.loading_painted = false;
            }
            None => self.fail("No built engine for this checkpoint yet."),
        }
    }

    fn do_load(&mut self, req: LoadReq) {
        let tile = self.settings.tile;
        match Session::new(req.meta, req.engines, req.initial, self.dirs(), None, tile, self.settings.use_graph) {
            Ok(mut s) => {
                s.smooth = self.settings.smooth;
                if let Err(e) = s.relayout() {
                    self.fail(format!("{e:#}"));
                    return;
                }
                self.log_line(format!("viewing {} ({} px)", s.host.name, s.pipe.res));
                // a Fu9 engine that IMPOSTOR_SHARPEN already loaded: show its numbers in the sharpening controls
                if let Some(c) = s.sharpen_cfg() {
                    self.settings.sharpen_res = c.out_res;
                    self.settings.sharpen_band = c.band;
                    self.settings.sharpen_margin = c.margin;
                    self.settings.sharpen_cut = c.cut;
                    self.settings.sharpen_pull = c.pull;
                    if let Some(p) = s.sharpen_engine_path() {
                        self.settings.sharpen_engine = p.to_string_lossy().into_owned();
                    }
                }
                self.session = Some(s);
                // sharpening was on last time: switch it on again for models that support it (a problem is a message, not a failure)
                let again = self.settings.sharpen && self.session.as_ref().map_or(false, |s| s.sharpen_supported() && !s.sharpen_on());
                if again {
                    let mut errs = Vec::new();
                    self.apply_sharpen(true, &mut errs);
                    if let Some(e) = errs.into_iter().next() {
                        self.fail_session(e);
                    }
                }
            }
            Err(e) => self.fail(format!("{e:#}")),
        }
    }

    fn add_engines_to_session(&mut self) {
        let ready = self.ready_engines();
        if let Some(s) = self.session.as_mut() {
            for (r, p) in ready {
                let _ = s.pipe.add_engine(r, p);
            }
        }
    }

    // ---- keyboard -----------------------------------------------------------------------------------------------------

    fn handle_keys(&mut self, ctx: &egui::Context) {
        if self.session.as_ref().map_or(true, |s| s.scene_mode) || self.loading.is_some() || ctx.wants_keyboard_input() {
            return;
        }
        use egui::Key as K;
        let all = [
            K::Num1, K::Num2, K::Num3, K::Num4, K::N, K::D, K::O, K::C, K::V, K::H, K::R, K::P, K::T, K::X, K::Space, K::OpenBracket, K::CloseBracket,
            K::ArrowLeft, K::ArrowRight, K::ArrowUp, K::ArrowDown, K::Comma, K::Period,
        ];
        let pressed: Vec<K> = ctx.input(|i| all.iter().copied().filter(|k| i.key_pressed(*k)).collect());
        if pressed.is_empty() {
            return;
        }
        let smooth_now = &mut self.settings.smooth;
        let mut err = None;
        if let Some(s) = self.session.as_mut() {
            for k in pressed {
                let r: Result<()> = (|| {
                    match k {
                        K::Num1 => s.set_chan(0)?,
                        K::Num2 => s.set_chan(1)?,
                        K::Num3 => s.set_chan(2)?,
                        K::Num4 => s.set_chan(4)?,
                        K::N => s.set_chan(if s.chan == 1 { 0 } else { 1 })?,
                        K::D => s.set_chan(if s.chan == 3 { 0 } else { 3 })?,
                        K::O => s.set_src((s.src + 1) % 4)?,
                        K::C => s.set_src(if s.src == 2 { 0 } else { 2 })?,
                        K::V => { let on = !s.snap; s.set_snap(on); }
                        K::H => { s.hold = !s.hold; s.dirty = true; }
                        K::R => s.reset(),
                        K::P => { let on = !s.smooth; s.set_smooth(on)?; *smooth_now = on; }
                        K::T => s.cycle_res()?,
                        K::X => { s.crop = s.crop.next(); s.dirty = true; }
                        K::Comma => { s.loosen = (s.loosen - 0.1).max(0.0); s.dirty = true; }
                        K::Period => { s.loosen = (s.loosen + 0.1).min(1.0); s.dirty = true; }
                        K::Space => { s.auto_orbit = !s.auto_orbit; s.reset_clock(); }
                        K::OpenBracket => s.switch_asset(-1)?,
                        K::CloseBracket => s.switch_asset(1)?,
                        K::ArrowLeft => { s.az = session::wrap(s.az + 5.0); s.dirty = true; }
                        K::ArrowRight => { s.az = session::wrap(s.az - 5.0); s.dirty = true; }
                        K::ArrowUp => { s.el = (s.el + 5.0).min(EL_MAX); s.dirty = true; }
                        K::ArrowDown => { s.el = (s.el - 5.0).max(-EL_MAX); s.dirty = true; }
                        _ => {}
                    }
                    Ok(())
                })();
                if let Err(e) = r {
                    err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = err {
            self.fail_session(e);
        }
    }

    // ---- UI: panels ---------------------------------------------------------------------------------------------------

    fn ui_header(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("impostor_trt");
            ui.separator();
            ui.label(RichText::new(&self.gpu).color(ACCENT));
            ui.label(RichText::new(format!("TensorRT {}", trt_label(self.trt_ver))).weak());
            ui.separator();
            match &self.py_env {
                EnvState::Checking => {
                    ui.spinner();
                    ui.weak("checking Python...");
                }
                EnvState::Ok(e) => {
                    let txt = format!("Python {} / torch {}{}", e.python.as_deref().unwrap_or("?"), e.torch.as_deref().unwrap_or("?"), if e.cuda { " + CUDA" } else { " (no CUDA)" });
                    ui.label(RichText::new(txt).color(if e.cuda { GOOD } else { WARN }));
                }
                EnvState::Bad(m) => {
                    ui.label(RichText::new("Python not usable").color(BAD)).on_hover_text(m.as_str());
                    ui.weak("(see Settings)");
                }
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.show_log, "Log");
                ui.toggle_value(&mut self.bench.open, "Benchmark");
            });
        });
    }

    fn ui_model(&mut self, ui: &mut egui::Ui) {
        // ---- picker
        let selected_text = match &self.source {
            Some(Source::Ckpt { path, .. }) => self.rel(path),
            Some(Source::Engine { path, .. }) => format!("engine: {}", path.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()),
            None => "(choose a checkpoint)".into(),
        };
        let ckpts = self.ckpts.clone();
        let engines = self.engines_found.clone();
        let rels: Vec<String> = ckpts.iter().map(|p| self.rel(p)).collect();
        let cur_ckpt = match &self.source {
            Some(Source::Ckpt { path, .. }) => Some(path.clone()),
            _ => None,
        };
        let cur_engine = match &self.source {
            Some(Source::Engine { path, .. }) => Some(path.clone()),
            _ => None,
        };
        let mut pick: Option<Pick> = None;
        let busy = self.job.is_some();
        ui.add_enabled_ui(!busy, |ui| {
            egui::ComboBox::from_id_salt("model_pick").selected_text(selected_text).width(ui.available_width() - 8.0).show_ui(ui, |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("filter..."));
                let f = self.filter.to_lowercase();
                egui::ScrollArea::vertical().max_height(280.0).show(ui, |ui| {
                    ui.weak("Checkpoints (newest first)");
                    for (p, r) in ckpts.iter().zip(&rels) {
                        if !f.is_empty() && !r.to_lowercase().contains(&f) {
                            continue;
                        }
                        if ui.selectable_label(cur_ckpt.as_ref() == Some(p), r.as_str()).clicked() {
                            pick = Some(Pick::Ckpt(p.clone()));
                        }
                    }
                    if !engines.is_empty() {
                        ui.separator();
                        ui.weak("Prebuilt engines");
                        for p in &engines {
                            let name = p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                            if !f.is_empty() && !name.to_lowercase().contains(&f) {
                                continue;
                            }
                            if ui.selectable_label(cur_engine.as_ref() == Some(p), name).clicked() {
                                pick = Some(Pick::Engine(p.clone()));
                            }
                        }
                    }
                });
            });
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(!busy, egui::Button::new("Browse checkpoint...")).clicked() {
                self.open_dialog(DialogKind::Ckpt);
            }
            if ui.add_enabled(!busy, egui::Button::new("Open engine...")).clicked() {
                self.open_dialog(DialogKind::Engine);
            }
            if ui.add_enabled(!busy, egui::Button::new("Rescan")).clicked() {
                self.rescan();
            }
        });
        match pick {
            Some(Pick::Ckpt(p)) => self.select_ckpt(p),
            Some(Pick::Engine(p)) => self.select_engine(p),
            None => {}
        }
        ui.add_space(6.0);

        // ---- model card + options
        enum Card {
            None,
            Loading,
            Err(String),
            Ckpt(CkptInfo),
            Engine(Box<Meta>),
        }
        let card = match &self.source {
            None => Card::None,
            Some(Source::Ckpt { info: InfoState::Loading, .. }) => Card::Loading,
            Some(Source::Ckpt { info: InfoState::Err(e), .. }) => Card::Err(e.clone()),
            Some(Source::Ckpt { info: InfoState::Ok(i), .. }) => Card::Ckpt(i.clone()),
            Some(Source::Engine { meta, .. }) => Card::Engine(Box::new(meta.clone())),
        };
        match card {
            Card::None => {
                ui.weak("Pick a trained checkpoint (.pt). It is inspected, exported to ONNX and compiled to a TensorRT engine for you.");
                return;
            }
            Card::Loading => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Reading checkpoint...");
                });
                return;
            }
            Card::Err(e) => {
                ui.colored_label(BAD, e);
                return;
            }
            Card::Engine(m) => {
                ui.label(RichText::new(if m.multires { "Multires engine" } else { "Standard engine" }).strong().color(ACCENT));
                ui.label(format!("{} model, {} px target / {} px source, K={}, {} {}", m.arch_label(), m.res, m.src_res(), m.k, m.weights, m.precision));
                if !m.ckpt.is_empty() {
                    ui.weak(format!("from {} (step {})", m.ckpt, m.step.map_or("?".into(), |s| s.to_string())));
                }
                if m.multires {
                    ui.weak("Open a checkpoint instead to switch between several resolutions.");
                }
            }
            Card::Ckpt(info) => self.ui_ckpt_card(ui, &info),
        }

        // ---- primary action
        ui.add_space(8.0);
        self.ui_primary(ui);
    }

    fn ui_ckpt_card(&mut self, ui: &mut egui::Ui, info: &CkptInfo) {
        ui.horizontal(|ui| {
            let bg = if info.is_texgeo() || info.is_signature() { PURPLE } else { Color32::from_rgb(170, 170, 170) };
            ui.label(RichText::new(info.arch_name().to_uppercase()).strong().color(Color32::BLACK).background_color(bg));
            if info.is_texgeo() {
                ui.weak(format!("signature {} | FiLM {} | depth from the network", info.signature_dim, info.cond_dim));
            } else if info.is_signature() {
                ui.weak(format!("signature {} | decode only, no warp | depth from the network", info.signature_dim));
            }
        });
        if info.is_signature() {
            ui.weak("The encoder is not part of the engine: each asset's signature is baked once from its renders (needs the pose / renders folder under Data; slow the first time, then cached next to the checkpoint). Only baked assets can be shown; scene mode is not available yet.");
        }
        ui.horizontal(|ui| {
            if info.multires {
                ui.label(RichText::new("MULTIRES").strong().color(Color32::BLACK).background_color(ACCENT));
                ui.label(format!("{} px frames, target {:?}", info.resolution, info.res_set));
            } else {
                ui.label(RichText::new("STANDARD").strong().color(Color32::BLACK).background_color(GOOD));
                ui.label(format!("{} px, same camera as the sources", info.resolution));
            }
        });
        ui.weak(format!(
            "step {} | best val PSNR {} | K<= {} | {:.1} M params | {:.0} MB{}",
            info.step.map_or("?".into(), |s| s.to_string()),
            info.best.map_or("?".into(), |b| format!("{b:.2} dB")),
            info.k_max, info.params_m, info.size_mb,
            if info.fast { " | FAST (BatchNorm, half-res net)" } else { "" }
        ));
        ui.add_space(4.0);

        let busy = self.job.is_some();
        let mut changed = false;
        ui.add_enabled_ui(!busy, |ui| {
            ui.horizontal(|ui| {
                ui.label("Weights");
                changed |= ui.selectable_value(&mut self.settings.weights, "ema".to_string(), "EMA").changed();
                if !info.is_signature() {
                    changed |= ui.selectable_value(&mut self.settings.weights, "raw".to_string(), "Raw").changed();
                }
                ui.label("   Precision");
                changed |= ui.selectable_value(&mut self.settings.precision, "fp16".to_string(), "fp16").changed();
                changed |= ui.selectable_value(&mut self.settings.precision, "fp32".to_string(), "fp32").changed();
                changed |= ui
                    .selectable_value(&mut self.settings.precision, "int8".to_string(), "int8")
                    .on_hover_text("Post-training static quantization (explicit Q/DQ), calibrated on real frames while exporting. Needs onnx + onnxruntime in the Python environment. Parts that are not quantized run fp32: compare quality (impostor_trt check) and speed with fp16.")
                    .changed();
                if !info.is_signature() {
                    ui.label("   K");
                    changed |= ui.selectable_value(&mut self.settings.k, 3, "3").changed();
                    changed |= ui.selectable_value(&mut self.settings.k, 6, "6").changed();
                }
            });
        });
        if changed {
            self.states_dirty = true;
            self.save();
        }
        if self.settings.k > info.k_max {
            ui.colored_label(WARN, format!("Trained with K up to {}; K={} is extrapolation.", info.k_max, self.settings.k));
        }

        if self.settings.precision == "int8" {
            ui.colored_label(WARN, "int8: post-training quantization calibrated on real frames at export; layers that are not quantized run fp32. Check quality (impostor_trt check) and speed against fp16.");
            if info.multires && !self.settings.dynamic_res {
                ui.colored_label(WARN, "int8 needs a static engine at the full source resolution, or the dynamic-resolution engine below.");
            }
        }

        // ---- one dynamic engine instead of one engine per resolution
        if info.multires {
            ui.add_space(4.0);
            let mut dynchg = false;
            ui.add_enabled_ui(!busy, |ui| {
                dynchg |= ui
                    .checkbox(&mut self.settings.dynamic_res, "One dynamic-resolution engine (recommended for scenes)")
                    .on_hover_text("A single TensorRT engine renders any size (multiples of 8) chosen at run time: no rebuild when the resolution changes, and scene mode can give every object its own resolution (LOD). Slightly slower per frame than a static engine tuned for one size.")
                    .changed();
            });
            if self.settings.dynamic_res {
                ui.horizontal(|ui| {
                    ui.label("smallest size");
                    let mut m = self.settings.dynamic_min as u32;
                    if ui.add_enabled(!busy, egui::DragValue::new(&mut m).range(16..=info.resolution as u32).speed(8).suffix(" px")).changed() {
                        self.settings.dynamic_min = (((m / 8) * 8).max(16)) as usize;
                        dynchg = true;
                    }
                    ui.label(format!("largest {} px", info.resolution));
                });
            }
            if dynchg {
                self.states_dirty = true;
                self.save();
            }
            if self.settings.dynamic_res {
                match self.states.get(&0).copied().unwrap_or(EngineState::Missing) {
                    EngineState::Ready => ui.label(RichText::new("dynamic engine built").color(GOOD)),
                    EngineState::OnnxReady => ui.label(RichText::new("ONNX ready, engine pending").color(WARN)),
                    EngineState::Missing => ui.label(RichText::new("dynamic engine not built").weak()),
                };
                ui.weak("The per-resolution engines below are not used in this mode.");
                return;
            }
        }

        // ---- resolutions
        ui.add_space(4.0);
        if info.multires {
            ui.label(RichText::new("Target resolutions to build").strong());
            ui.weak("Each one is its own engine (static shapes). Build only what you need; add more later.");
        } else {
            ui.label(RichText::new("Engine").strong());
        }
        let choices = self.choices();
        let mut wanted_changed = false;
        ui.add_enabled_ui(!busy, |ui| {
            for r in &choices {
                let mut on = self.wanted.contains(r);
                let st = self.states.get(r).copied().unwrap_or(EngineState::Missing);
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut on, format!("{r} px")).changed() {
                        if on { self.wanted.insert(*r); } else { self.wanted.remove(r); }
                        wanted_changed = true;
                    }
                    match st {
                        EngineState::Ready => ui.label(RichText::new("built").color(GOOD)),
                        EngineState::OnnxReady => ui.label(RichText::new("ONNX ready, engine pending").color(WARN)),
                        EngineState::Missing => ui.label(RichText::new("not built").weak()),
                    };
                });
            }
        });
        if info.multires {
            let max = info.resolution as u32;
            ui.add_enabled_ui(!busy, |ui| {
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut self.custom_input).range(16..=max).speed(8).suffix(" px"));
                    if ui.button("Add resolution").clicked() {
                        let r = ((self.custom_input / 8) * 8).clamp(16, max) as usize;
                        self.custom_res.insert(r);
                        self.wanted.insert(r);
                        wanted_changed = true;
                        self.states_dirty = true;
                    }
                });
            });
        }
        if wanted_changed {
            self.settings.wanted_res = self.wanted.iter().copied().collect();
            self.save();
        }
    }

    fn ui_primary(&mut self, ui: &mut egui::Ui) {
        let is_engine = matches!(self.source, Some(Source::Engine { .. }));
        let busy = self.job.is_some() || self.loading.is_some();
        let choices = self.choices();
        let missing = if self.dyn_mode() {
            usize::from(self.states.get(&0) != Some(&EngineState::Ready))
        } else {
            self.wanted.iter().filter(|r| choices.contains(r) && self.states.get(r) != Some(&EngineState::Ready)).count()
        };
        let has_session = self.session.is_some();
        let label = if is_engine {
            "Open viewer".to_string()
        } else if missing == 0 {
            if has_session { "Reload viewer".to_string() } else { "Open viewer".to_string() }
        } else if has_session {
            format!("Build {missing} engine(s)")
        } else {
            format!("Prepare {missing} engine(s) and open")
        };
        let can = !busy && (is_engine || self.dyn_mode() || !self.wanted.is_empty() || !self.ready_engines().is_empty());
        let w = ui.available_width() - 8.0;
        if ui.add_enabled(can, egui::Button::new(RichText::new(label).strong().size(15.0)).min_size(egui::vec2(w, 34.0))).clicked() {
            if is_engine || missing == 0 {
                self.open_model();
            } else {
                self.start_prepare(!has_session);
            }
        }
        if !is_engine && missing > 0 && !busy {
            ui.weak("Exports ONNX from the checkpoint and compiles TensorRT engines (a few minutes each, cached afterwards).");
        }

        // ---- running job
        let mut cancel = false;
        if let Some(j) = &self.job {
            ui.add_space(6.0);
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.label(RichText::new(format!("{} ({}/{})", j.stage, (j.stage_i + 1).min(j.stage_n), j.stage_n)).strong());
                match &j.progress {
                    Some((phase, step, steps)) if *steps > 0 => {
                        ui.add(egui::ProgressBar::new((*step as f32 / *steps as f32).clamp(0.0, 1.0)).text(format!("{phase} {step}/{steps}")));
                    }
                    Some((phase, _, _)) => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.weak(phase.as_str());
                        });
                    }
                    None => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.weak("working...");
                        });
                    }
                }
                ui.weak(format!("elapsed {} s", j.started.elapsed().as_secs()));
                if ui.add_enabled(!j.cancelling, egui::Button::new("Cancel")).clicked() {
                    cancel = true;
                }
            });
        }
        if cancel {
            if let Some(j) = &mut self.job {
                j.job.cancel.store(true, Ordering::Relaxed);
                j.cancelling = true;
            }
        }
    }

    fn ui_data(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        let mut browse: Option<DialogKind> = None;
        let mut row = |ui: &mut egui::Ui, label: &str, val: &mut String, kind: DialogKind| {
            ui.label(label);
            ui.horizontal(|ui| {
                changed |= ui.add(egui::TextEdit::singleline(val).desired_width(ui.available_width() - 90.0)).changed();
                if ui.button("Browse").clicked() {
                    browse = Some(kind);
                }
            });
        };
        row(ui, "Baked assets (*.gzc)", &mut self.settings.cache_dir, DialogKind::CacheDir);
        row(ui, "Pose files (assets folder)", &mut self.settings.data_root, DialogKind::DataRoot);
        row(ui, "Calibration (calib_cache)", &mut self.settings.calib_dir, DialogKind::CalibDir);
        if changed {
            self.data_dirty = true;
            self.save();
        }
        if let Some(k) = browse {
            self.open_dialog(k);
        }
        if let Some(d) = &self.data {
            match &d.assets {
                Ok(n) => ui.colored_label(GOOD, format!("{n} baked assets found")),
                Err(_) => ui.colored_label(BAD, "no .gzc files in the baked assets folder"),
            };
            if !d.poses_dir {
                ui.colored_label(BAD, "pose folder does not exist");
            }
            if d.calib_files == 0 {
                ui.colored_label(WARN, "no calibration json found (world-space normals assumed, tight crops measured)");
            }
        }
    }

    fn ui_view(&mut self, ui: &mut egui::Ui) {
        if self.session.is_none() {
            ui.weak("Open a model to see the controls.");
            return;
        }
        if self.session.as_ref().map_or(false, |s| s.scene_mode) {
            ui.weak("Scene mode is on: the orbit controls are hidden (see the Scene tab).");
            return;
        }
        let mut errs: Vec<anyhow::Error> = Vec::new();
        let mut want_res: Option<usize> = None;
        let auto_tile = &mut self.settings.auto_tile;
        let tile_setting = &mut self.settings.tile;
        let smooth_setting = &mut self.settings.smooth;
        let mut settings_dirty = false;
        let Some(s) = self.session.as_mut() else { return };

        // asset
        ui.horizontal(|ui| {
            if ui.button("<").clicked() {
                errs.extend(s.switch_asset(-1).err());
            }
            let mut sel: Option<usize> = None;
            egui::ComboBox::from_id_salt("asset_pick").selected_text(format!("{} [{}]", s.host.name, s.split_label())).width(ui.available_width() - 40.0).show_ui(ui, |ui| {
                egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                    for (i, n) in s.names.iter().enumerate() {
                        if !s.pipe.has_signature(n) {
                            continue; // a signature model only knows the assets that were baked into its signature file
                        }
                        let split = s.meta.split.get(n).map(|x| x.as_str()).unwrap_or("?");
                        if ui.selectable_label(i == s.asset_idx, format!("{n}  [{split}]")).clicked() {
                            sel = Some(i);
                        }
                    }
                });
            });
            if let Some(i) = sel {
                errs.extend(s.set_asset(i).err());
            }
            if ui.button(">").clicked() {
                errs.extend(s.switch_asset(1).err());
            }
        });

        let mut chan = s.chan;
        let depth_hint = if s.pipe.net_depth() { "depth predicted by the network (D)" } else { "warp depth: this engine has no depth output (D)" };
        ui.horizontal_wrapped(|ui| {
            ui.label("Show");
            ui.selectable_value(&mut chan, 0, "RGB");
            ui.selectable_value(&mut chan, 1, "Normals");
            ui.selectable_value(&mut chan, 2, "Both");
            ui.selectable_value(&mut chan, 3, "Depth").on_hover_text(depth_hint);
            ui.selectable_value(&mut chan, 4, "All").on_hover_text("RGB + normals + depth (4)");
        });
        if chan != s.chan {
            errs.extend(s.set_chan(chan).err());
        }
        let mut src = s.src;
        ui.horizontal(|ui| {
            ui.label("Compare");
            ui.selectable_value(&mut src, 0, "Neural");
            ui.selectable_value(&mut src, 1, "Original");
            ui.selectable_value(&mut src, 2, "Side by side");
            ui.selectable_value(&mut src, 3, "Error");
        });
        if src != s.src {
            errs.extend(s.set_src(src).err());
        }

        let mut snap = s.snap;
        if ui.checkbox(&mut snap, "Snap to dataset views").on_hover_text("V").changed() {
            s.set_snap(snap);
        }
        if ui.checkbox(&mut s.hold, "Hold out the shown view from its sources").on_hover_text("H: what the model saw during training").changed() {
            s.dirty = true;
        }
        let mut orbit = s.auto_orbit;
        if ui.checkbox(&mut orbit, "Auto-orbit").on_hover_text("Space").changed() {
            s.auto_orbit = orbit;
            s.reset_clock();
        }
        let mut sm = s.smooth;
        if ui.checkbox(&mut sm, "Smooth upscaling").on_hover_text("P").changed() {
            errs.extend(s.set_smooth(sm).err());
            *smooth_setting = sm;
            settings_dirty = true;
        }
        if ui.checkbox(auto_tile, "Fit image to window").changed() {
            settings_dirty = true;
        }
        if !*auto_tile {
            let mut t = *tile_setting;
            if ui.add(egui::Slider::new(&mut t, 128..=1024).step_by(32.0).text("image size")).changed() {
                *tile_setting = t;
                errs.extend(s.set_tile(t).err());
                settings_dirty = true;
            }
        }

        ui.add_space(4.0);
        let (mut az, mut el, mut dist) = (s.az, s.el, s.dist);
        let mut cam = false;
        cam |= ui.add(egui::Slider::new(&mut az, -180.0..=180.0).text("azimuth")).changed();
        cam |= ui.add(egui::Slider::new(&mut el, -EL_MAX..=EL_MAX).text("elevation")).changed();
        cam |= ui.add(egui::Slider::new(&mut dist, DIST_MIN..=DIST_MAX).text("distance")).changed();
        if cam {
            s.az = az;
            s.el = el;
            s.dist = dist;
            s.auto_orbit = false;
            s.dirty = true;
        }
        if ui.button("Reset camera").on_hover_text("R / double-click").clicked() {
            s.reset();
        }

        if s.multires {
            ui.add_space(6.0);
            ui.separator();
            ui.label(RichText::new("Multires target camera").strong().color(ACCENT));
            let rs = s.resolutions();
            let cur = s.pipe.res;
            if let Some((lo, hi)) = s.pipe.dyn_range() {
                let mut r = cur as u32;
                if ui.add(egui::Slider::new(&mut r, lo as u32..=hi as u32).step_by(8.0).text("resolution (px)")).changed() {
                    want_res = Some((((r + 4) / 8) * 8).clamp(lo as u32, hi as u32) as usize);
                }
                ui.weak("Dynamic engine: any size, no rebuild (T steps through the usual sizes). Scene mode picks a size per object.");
            } else {
                ui.horizontal_wrapped(|ui| {
                    ui.label("Resolution");
                    for r in &rs {
                        if ui.selectable_label(*r == cur, format!("{r} px")).on_hover_text("T cycles").clicked() {
                            want_res = Some(*r);
                        }
                    }
                });
                ui.weak("More resolutions: tick them under Model > Target resolutions and build.");
            }
            let before = (s.crop, s.loosen);
            ui.horizontal(|ui| {
                ui.label("Crop");
                for m in CropMode::ALL {
                    ui.selectable_value(&mut s.crop, m, m.label());
                }
            });
            ui.add(egui::Slider::new(&mut s.loosen, 0.0..=1.0).text("loosen crop"));
            if (s.crop, s.loosen) != before {
                s.dirty = true;
            }
            let h_full = s.meta.h_full();
            ui.weak(format!(
                "camera spans {:.0}% of the frame (this asset's tight crop: {:.0}%{})",
                s.target_h() / h_full * 100.0,
                s.host.half_ext / h_full * 100.0,
                if s.host.half_ext_measured { ", measured from masks" } else { "" }
            ));
        }
        if let Some(r) = want_res {
            errs.extend(s.set_target_res(r).err());
        }
        self.ui_sharpen(ui, &mut errs);
        ui.checkbox(&mut self.continuous, "Render continuously (benchmark)");
        if settings_dirty {
            self.settings.save(&self.paths);
        }
        if let Some(e) = errs.into_iter().next() {
            self.fail_session(e);
        }
    }

    // ---- Co1 + Fu9 edge sharpening ------------------------------------------------------------------------------------

    fn sharp_cfg(&self) -> SharpCfg {
        let st = &self.settings;
        SharpCfg {
            out_res: st.sharpen_res.min(crate::pipeline::sharpen::MAX_SHARP_N),
            band: st.sharpen_band.max(0.0),
            margin: st.sharpen_margin.max(0.0),
            cut: st.sharpen_cut.clamp(0.0, 1.0),
            pull: st.sharpen_pull,
        }
    }

    /// The Fu9 engine for sharpening: the path in the settings, else IMPOSTOR_SHARPEN, else the first Fu9 engine in the engine cache
    /// (that one is written back to the settings so the path field shows what is used).
    fn resolve_sharpen_engine(&mut self) -> Option<PathBuf> {
        let typed = self.settings.sharpen_engine.trim().to_string();
        if !typed.is_empty() {
            return Some(PathBuf::from(typed));
        }
        if let Ok(e) = std::env::var("IMPOSTOR_SHARPEN") {
            if !e.trim().is_empty() {
                return Some(PathBuf::from(e.trim()));
            }
        }
        let found = self.engines_found.iter().find(|p| Meta::load(p.as_path()).map_or(false, |m| m.is_fu9())).cloned();
        if let Some(p) = &found {
            self.settings.sharpen_engine = p.to_string_lossy().into_owned();
            self.save();
        }
        found
    }

    /// Switches Co1 + Fu9 sharpening on or off, loading the Fu9 engine first when it is not loaded yet (or another one was chosen).
    /// A Fu9 engine that does not fit the model is a message and leaves the session as it was; a failure while switching is returned in
    /// `errs` (the GPU state is then in doubt). Returns whether the requested state was reached.
    fn apply_sharpen(&mut self, on: bool, errs: &mut Vec<anyhow::Error>) -> bool {
        if !on {
            return match self.session.as_mut() {
                Some(s) if s.sharpen_loaded() => match s.set_sharpen(false) {
                    Ok(()) => true,
                    Err(e) => {
                        errs.push(e);
                        false
                    }
                },
                _ => true,
            };
        }
        let Some(path) = self.resolve_sharpen_engine() else {
            self.notice = Some("No Fu9 engine found. Export one with tools\\export_fu9.py, build it (impostor_trt build), then pick the .engine file next to the sharpening switch.".into());
            return false;
        };
        let cfg = self.sharp_cfg();
        let Some(s) = self.session.as_mut() else { return false };
        if s.sharpen_engine_path().as_deref() != Some(path.as_path()) {
            if let Err(e) = s.load_sharpen(&path, cfg) {
                self.notice = Some(format!("Fu9 sharpening is not available with this model / engine: {e:#}"));
                return false;
            }
        }
        match s.set_sharpen(true) {
            Ok(()) => true,
            Err(e) => {
                errs.push(e);
                false
            }
        }
    }

    /// Co1 + Fu9 edge sharpening: a weight-free step after the Co1 network that redraws the alpha edge as one anti-aliased pixel from the
    /// Fu9 outline field and pulls colour, normals and depth from just inside the contour. Only for Co1 style impostor models.
    fn ui_sharpen(&mut self, ui: &mut egui::Ui, errs: &mut Vec<anyhow::Error>) {
        let (supported, loaded, is_on, in_scene) = match self.session.as_ref() {
            Some(s) => (s.sharpen_supported(), s.sharpen_loaded(), s.sharpen_on(), s.scene_mode),
            None => return,
        };
        if !supported {
            return; // signature and curve / outline models have no Co1 edge to sharpen
        }
        ui.add_space(6.0);
        ui.separator();
        ui.label(RichText::new("Fu9 edge sharpening (Co1)").strong().color(ACCENT));
        let mut on = is_on;
        let toggled = ui
            .checkbox(&mut on, "Sharpen edges with Fu9")
            .on_hover_text("Runs the small Fu9 silhouette network next to Co1 and redraws the object's edge from its outline: a crisp one-pixel anti-aliased alpha edge, with colour, normals and depth taken from just inside the contour. Needs a Fu9 engine exported for the same source views as this model. Works in the orbit viewer and in scene mode (there every sprite the network re-renders gets the extra pass, except tiny far-away ones).")
            .changed();
        if toggled && self.apply_sharpen(on, errs) {
            self.settings.sharpen = on;
            self.save();
        }

        let mut browse = false;
        let mut path_changed = false;
        ui.horizontal(|ui| {
            ui.label("Fu9 engine");
            path_changed |= ui
                .add(egui::TextEdit::singleline(&mut self.settings.sharpen_engine).hint_text("auto: first Fu9 engine in the engine cache").desired_width(ui.available_width() - 90.0))
                .changed();
            if ui.button("Browse").clicked() {
                browse = true;
            }
        });
        if path_changed {
            self.save();
        }
        if browse {
            self.open_dialog(DialogKind::SharpEngine);
        }
        if is_on && in_scene {
            ui.weak(format!("Scene sprites are sharpened at their own resolution; those under {} px are skipped. Every sprite that is re-rendered costs one more small network pass.", crate::pipeline::scene_gpu::SCENE_SHARPEN_MIN_RES));
        } else if is_on {
            if let Some(s) = self.session.as_ref() {
                ui.weak(format!("network {} px -> sharpened {} px", s.pipe.res, s.pipe.out_res()));
            }
        } else if !loaded {
            ui.weak("Pick the Fu9 engine (<name>.engine with its .meta.json from tools/export_fu9.py) or leave the field empty to use the first one found; it is loaded when you switch sharpening on.");
        }
        if path_changed && loaded {
            ui.weak("A different engine is loaded the next time sharpening is switched on.");
        }

        if loaded {
            let mut chg = false;
            egui::CollapsingHeader::new("Sharpen settings").default_open(false).show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("output size");
                    chg |= ui
                        .add(egui::DragValue::new(&mut self.settings.sharpen_res).range(0..=crate::pipeline::sharpen::MAX_SHARP_N).speed(8).suffix(" px"))
                        .on_hover_text("Orbit viewer only (scene sprites keep their own network resolution). 0 = the network resolution. The sharpened image can be re-gridded to a larger size (at most 512 px).")
                        .changed();
                });
                chg |= ui
                    .add(egui::Slider::new(&mut self.settings.sharpen_band, 0.0..=8.0).text("edge band"))
                    .on_hover_text("Width of the zone around the contour where alpha comes from the curve, in network pixels.")
                    .changed();
                chg |= ui
                    .add(egui::Slider::new(&mut self.settings.sharpen_margin, 0.0..=6.0).text("colour margin"))
                    .on_hover_text("How far inside the contour colour, normals and depth are taken from, in network pixels.")
                    .changed();
                chg |= ui
                    .add(egui::Slider::new(&mut self.settings.sharpen_cut, 0.0..=1.0).text("cut outside"))
                    .on_hover_text("How much of the network alpha is removed far outside the contour (0 keeps it).")
                    .changed();
                chg |= ui.checkbox(&mut self.settings.sharpen_pull, "Take colour from inside the contour").changed();
            });
            if chg {
                self.save();
                let cfg = self.sharp_cfg();
                if let Some(s) = self.session.as_mut() {
                    if let Err(e) = s.set_sharpen_cfg(cfg) {
                        errs.push(e);
                    }
                }
            }
        }
    }

    fn ui_advanced(&mut self, ui: &mut egui::Ui) {
        let mut env_changed = false;
        ui.label(RichText::new("Python (for ONNX export)").strong());
        if ui.checkbox(&mut self.settings.use_wsl, "Run Python inside WSL").on_hover_text("Your training venvs under the project folder are Linux venvs; use this if you trained in WSL").changed() {
            env_changed = true;
        }
        if self.settings.use_wsl {
            ui.horizontal(|ui| {
                ui.label("distro");
                env_changed |= ui.add(egui::TextEdit::singleline(&mut self.settings.wsl_distro).hint_text("default").desired_width(90.0)).changed();
            });
            ui.horizontal(|ui| {
                ui.label("python");
                env_changed |= ui.add(egui::TextEdit::singleline(&mut self.settings.python_wsl).hint_text("e.g. /mnt/d/project/.venv/bin/python").desired_width(ui.available_width() - 16.0)).changed();
            });
        } else {
            ui.horizontal(|ui| {
                env_changed |= ui.add(egui::TextEdit::singleline(&mut self.settings.python).hint_text("python").desired_width(ui.available_width() - 90.0)).changed();
                if ui.button("Browse").clicked() {
                    self.open_dialog(DialogKind::Python);
                }
            });
        }
        ui.horizontal(|ui| {
            if ui.button("Test Python").clicked() {
                env_changed = true;
            }
            if let EnvState::Bad(m) = &self.py_env {
                ui.colored_label(BAD, "failed");
                ui.label(RichText::new(m.as_str()).small().weak());
            }
        });
        if env_changed {
            self.save();
            self.start_env_check();
        }

        ui.add_space(6.0);
        ui.label(RichText::new("TensorRT build").strong());
        let mut ch = false;
        ui.horizontal(|ui| {
            ui.label("optimisation level");
            ch |= ui.add(egui::DragValue::new(&mut self.settings.opt_level).range(0..=5)).changed();
        });
        ui.horizontal(|ui| {
            ui.label("workspace");
            ch |= ui.add(egui::DragValue::new(&mut self.settings.workspace_mb).range(512..=32768).speed(128).suffix(" MB")).changed();
        });
        ch |= ui.checkbox(&mut self.settings.use_graph, "Use CUDA graph when viewing").changed();
        ui.checkbox(&mut self.force_rebuild, "Rebuild everything next time (ignore cache)");
        ui.horizontal(|ui| {
            ui.label("engine cache");
            ch |= ui.add(egui::TextEdit::singleline(&mut self.settings.engines_dir).desired_width(ui.available_width() - 90.0)).changed();
            if ui.button("Browse").clicked() {
                self.open_dialog(DialogKind::EnginesDir);
            }
        });
        if ch {
            self.states_dirty = true;
            self.save();
        }
        let can_clear = self.session.is_none() && self.job.is_none() && self.ckpt_dir_and_stamp().is_some();
        if ui.add_enabled(can_clear, egui::Button::new("Delete cached engines of this checkpoint")).clicked() {
            if let Some((dir, _)) = self.ckpt_dir_and_stamp() {
                match std::fs::remove_dir_all(&dir) {
                    Ok(()) => self.notice = Some(format!("Deleted {}", dir.display())),
                    Err(e) => self.notice = Some(format!("Nothing deleted: {e}")),
                }
                self.states_dirty = true;
            }
        }
    }

    // ---- UI: central view ---------------------------------------------------------------------------------------------

    fn ui_welcome(&mut self, ui: &mut egui::Ui) {
        ui.vertical_centered(|ui| {
            ui.add_space(ui.available_height() * 0.28);
            ui.heading("Neural impostor viewer");
            ui.add_space(8.0);
            ui.label("1. Choose a checkpoint in the Model tab on the right (a .pt from train_neural_impostor.py or train_neural_texture_geometry.py, standard or multires).");
            ui.label("2. Press the big button. Missing ONNX files and TensorRT engines are built for you.");
            ui.label("3. Orbit with the mouse, scroll to dolly, double-click to reset.");
            ui.add_space(10.0);
            ui.weak("Keys: 1/2/3/4 channels | D depth | O/C compare | V snap | H hold-out | Space orbit | [ ] asset | T resolution | X crop | , . loosen");
        });
    }

    fn ui_central(&mut self, ui: &mut egui::Ui) {
        if self.loading.is_some() {
            ui.vertical_centered(|ui| {
                ui.add_space(ui.available_height() * 0.4);
                ui.spinner();
                ui.label("Loading model (TensorRT engine, kernels, first asset)...");
            });
            return;
        }
        if self.session.is_none() {
            if let Some(j) = &self.job {
                ui.vertical_centered(|ui| {
                    ui.add_space(ui.available_height() * 0.35);
                    ui.spinner();
                    ui.heading(&j.stage);
                    ui.weak("Engine builds take a few minutes the first time. They are cached per checkpoint.");
                });
            } else {
                self.ui_welcome(ui);
            }
            return;
        }
        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point();
        let avail = ui.available_size();
        let continuous = self.continuous;
        if self.session.as_ref().map_or(false, |s| s.scene_mode) {
            self.ui_scene_central(ui);
            return;
        }
        let auto_tile = self.settings.auto_tile;
        let tile_setting = self.settings.tile;
        let mut failure: Option<anyhow::Error> = None;
        let mut shown: Option<Shown> = None;
        {
            let Some(s) = self.session.as_mut() else { return };
            let (cols, rows) = session::layout(s.chan, s.src);
            let want_tile = if auto_tile {
                let maxt = DispCfg::max_tile(cols, rows);
                (((avail.x * ppp / cols as f32).min(avail.y * ppp / rows as f32) / 32.0).floor() as u32 * 32).clamp(128, maxt)
            } else {
                tile_setting
            };
            if let Err(e) = s.set_tile(want_tile) {
                failure = Some(e);
            }
            if failure.is_none() {
                let active = s.dirty || s.auto_orbit || continuous;
                let r = if active { s.render(false) } else { s.flush() };
                match r {
                    Ok(sh) => shown = sh,
                    Err(e) => failure = Some(e),
                }
                if active {
                    ctx.request_repaint();
                }
            }
        }
        if let Some(e) = failure {
            self.fail_session(e);
            return;
        }
        if let Some(sh) = shown {
            upload(&ctx, &mut self.tex, &mut self.tex_size, sh);
            ctx.request_repaint(); // the stats bar was drawn before this frame arrived
        }
        let Some(tex) = &self.tex else { return };
        let (w, h) = self.tex_size;
        let size = egui::vec2(w as f32 / ppp, h as f32 / ppp);
        let mut resp: Option<egui::Response> = None;
        ui.add_space(((avail.y - size.y) / 2.0).max(0.0));
        ui.vertical_centered(|ui| {
            resp = Some(ui.add(egui::Image::new((tex.id(), size)).sense(egui::Sense::click_and_drag())));
        });
        let Some(r) = resp else { return };

        // mouse: drag = orbit, wheel = dolly, double-click = reset
        if let Some(s) = self.session.as_mut() {
            if r.dragged() {
                let d = r.drag_delta() * ppp;
                let k = 180.0 / (h.max(1) as f64 / rows_of(s) as f64).max(1.0);
                s.auto_orbit = false;
                s.az = session::wrap(s.az - d.x as f64 * k);
                s.el = (s.el + d.y as f64 * k).clamp(-EL_MAX, EL_MAX);
                s.dirty = true;
            }
            if r.double_clicked() {
                s.reset();
            }
            if r.hovered() {
                let sc = ctx.input(|i| i.smooth_scroll_delta.y);
                if sc != 0.0 {
                    s.dist = (s.dist * (-(sc as f64) * 0.002).exp()).clamp(DIST_MIN, DIST_MAX);
                    s.dirty = true;
                }
            }
        }
    }
}

fn rows_of(s: &Session) -> u32 {
    session::layout(s.chan, s.src).1
}

fn upload(ctx: &egui::Context, tex: &mut Option<egui::TextureHandle>, size: &mut (u32, u32), sh: Shown) {
    let mut rgba = Vec::with_capacity(sh.pixels.len() * 4);
    for p in &sh.pixels {
        rgba.extend_from_slice(&[(*p >> 16) as u8, (*p >> 8) as u8, *p as u8, 255]);
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([sh.w as usize, sh.h as usize], &rgba);
    match tex {
        Some(t) => t.set(img, egui::TextureOptions::NEAREST),
        None => *tex = Some(ctx.load_texture("view", img, egui::TextureOptions::NEAREST)),
    }
    *size = (sh.w, sh.h);
}

impl eframe::App for GuiApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.poll();
        if self.states_dirty {
            self.refresh_states();
        }
        if self.data_dirty {
            self.refresh_data();
        }
        self.handle_keys(ctx);
        self.sync_dlss(ctx);

        egui::TopBottomPanel::top("header").show(ctx, |ui| {
            ui.add_space(4.0);
            self.ui_header(ui);
            ui.add_space(4.0);
        });

        if self.error.is_some() || self.notice.is_some() {
            egui::TopBottomPanel::top("messages").show(ctx, |ui| {
                let mut clear_err = false;
                let mut clear_note = false;
                if let Some(e) = &self.error {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(BAD, e.as_str());
                        if ui.button("Dismiss").clicked() {
                            clear_err = true;
                        }
                    });
                }
                if let Some(n) = &self.notice {
                    ui.horizontal_wrapped(|ui| {
                        ui.colored_label(WARN, n.as_str());
                        if ui.button("OK").clicked() {
                            clear_note = true;
                        }
                    });
                }
                if clear_err {
                    self.error = None;
                }
                if clear_note {
                    self.notice = None;
                }
            });
        }

        self.ui_layout(ctx);
        self.ui_bench(ctx);

        egui::CentralPanel::default().show(ctx, |ui| self.ui_central(ui));
        // leaving scene mode (or closing the model) must give the mouse back
        if self.look != 0 && !self.session.as_ref().map_or(false, |s| s.scene_mode) {
            self.set_look(ctx, false);
        }

        // model load is deferred by one frame so the "Loading..." message is on screen while the GPU session is built
        if self.loading.is_some() {
            if self.loading_painted {
                if let Some(req) = self.loading.take() {
                    self.loading_painted = false;
                    self.do_load(req);
                    ctx.request_repaint();
                }
            } else {
                self.loading_painted = true;
                ctx.request_repaint();
            }
        }
        if self.job.is_some() || self.dialog.is_some() || self.inspect_rx.is_some() || self.env_rx.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }
}
