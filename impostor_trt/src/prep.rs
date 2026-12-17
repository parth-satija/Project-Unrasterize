//! Everything between "a checkpoint file" and "an engine the viewer can load":
//!   * running the helper Python scripts (environment check, checkpoint inspection, ONNX export), natively or through WSL
//!   * an engine cache: one folder per checkpoint, one ONNX + engine + meta.json per (weights, precision, K, resolution),
//!     stamped with the checkpoint's size / mtime and the GPU + TensorRT version so stale engines are rebuilt automatically
//!   * the background "prepare" job (export ONNX -> build TensorRT engines) with log, progress and cancel
use crate::settings::{Paths, Settings};
use crate::trt;
use anyhow::{bail, Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// ---- running Python -------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct PyCmd {
    program: String,
    pre: Vec<String>,
    wsl: bool,
}

/// `D:\project\x` -> `/mnt/d/project/x` (paths handed to Python running inside WSL)
pub fn win_to_wsl(p: &str) -> String {
    let p = p.strip_prefix(r"\\?\").unwrap_or(p);
    let b = p.as_bytes();
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/') {
        format!("/mnt/{}/{}", (b[0] as char).to_ascii_lowercase(), p[3..].replace('\\', "/"))
    } else {
        p.replace('\\', "/")
    }
}

impl PyCmd {
    pub fn from_settings(s: &Settings) -> Self {
        if s.use_wsl {
            let mut pre = Vec::new();
            if !s.wsl_distro.trim().is_empty() {
                pre.push("-d".to_string());
                pre.push(s.wsl_distro.trim().to_string());
            }
            pre.push("-e".to_string());
            pre.push(if s.python_wsl.trim().is_empty() { "python3".to_string() } else { s.python_wsl.trim().to_string() });
            return Self { program: "wsl.exe".into(), pre, wsl: true };
        }
        let p = s.python.trim();
        if p.is_empty() {
            return Self { program: "python".into(), pre: vec![], wsl: false };
        }
        if Path::new(p).is_file() {
            return Self { program: p.to_string(), pre: vec![], wsl: false };
        }
        let mut it = p.split_whitespace();
        let program = it.next().unwrap_or("python").to_string();
        Self { program, pre: it.map(|x| x.to_string()).collect(), wsl: false }
    }

    pub fn arg_path(&self, p: &Path) -> String {
        let s = p.to_string_lossy().into_owned();
        if self.wsl { win_to_wsl(&s) } else { s }
    }

    pub fn label(&self) -> String {
        format!("{} {}", self.program, self.pre.join(" ")).trim().to_string()
    }

    fn command(&self, cwd: &Path) -> Command {
        let mut c = Command::new(&self.program);
        c.args(&self.pre)
            .current_dir(cwd)
            .env("PYTHONUNBUFFERED", "1")
            .env("PYTHONIOENCODING", "utf-8")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        }
        c
    }
}

/// Runs a script to completion and returns its stdout. Used for the quick helpers (env check, inspect).
fn run_capture(py: &PyCmd, paths: &Paths, script: &str, args: &[String]) -> Result<String> {
    let mut cmd = py.command(&paths.crate_dir);
    cmd.arg(py.arg_path(&paths.tool(script))).args(args);
    let mut child = cmd.spawn().with_context(|| format!("cannot start `{}` (see Settings > Python)", py.label()))?;
    let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let t_err = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = err.read_to_string(&mut s);
        s
    });
    let mut stdout = String::new();
    let _ = out.read_to_string(&mut stdout);
    let status = child.wait()?;
    let stderr = t_err.join().unwrap_or_default();
    if stdout.trim().is_empty() {
        let tail: String = stderr.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
        bail!("{script} printed nothing (exit {:?}): {tail}", status.code());
    }
    Ok(stdout)
}

fn last_json_line(s: &str) -> Option<&str> {
    s.lines().rev().map(str::trim).find(|l| l.starts_with('{') && l.ends_with('}'))
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct EnvInfo {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    pub python: Option<String>,
    pub torch: Option<String>,
    #[serde(default)]
    pub cuda: bool,
    pub gpu: Option<String>,
    #[serde(default)]
    pub onnxruntime: bool,
}

pub fn check_env(py: &PyCmd, paths: &Paths) -> EnvInfo {
    match run_capture(py, paths, "inspect_ckpt.py", &["--env".to_string()]) {
        Ok(out) => last_json_line(&out)
            .and_then(|l| serde_json::from_str::<EnvInfo>(l).ok())
            .unwrap_or_else(|| EnvInfo { ok: false, error: Some(format!("unexpected output: {}", out.trim())), ..Default::default() }),
        Err(e) => EnvInfo { ok: false, error: Some(format!("{e:#}")), ..Default::default() },
    }
}

fn default_arch() -> String {
    "impostor".into()
}

#[derive(Deserialize, Clone, Debug, Default)]
pub struct CkptInfo {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub error: Option<String>,
    /// "impostor", "texgeo" or "signature" (older inspect output has none = impostor)
    #[serde(default = "default_arch")]
    pub arch: String,
    #[serde(default)]
    pub arch_label: String,
    #[serde(default)]
    pub has_depth: bool,
    #[serde(default)]
    pub signature_dim: usize,
    #[serde(default)]
    pub cond_dim: usize,
    #[serde(default)]
    pub multires: bool,
    #[serde(default)]
    pub res_set: Vec<usize>,
    #[serde(default)]
    pub resolution: usize,
    #[serde(default)]
    pub k_max: usize,
    #[serde(default)]
    pub base_ch: usize,
    /// trained with `--fast` (BatchNorm, half-resolution network); the exported graph has the same inputs/outputs as the baseline
    #[serde(default)]
    pub fast: bool,
    pub step: Option<i64>,
    pub best: Option<f64>,
    #[serde(default)]
    pub params_m: f64,
    #[serde(default)]
    pub size_mb: f64,
}

impl CkptInfo {
    pub fn is_texgeo(&self) -> bool {
        self.arch == "texgeo"
    }
    /// Model 3: decode-only engine fed with a baked per-asset signature; fixed resolution, no warp, no K
    pub fn is_signature(&self) -> bool {
        self.arch == "signature"
    }
    /// Fu7Functest / Fu8Curves: curve points in, kept curves out (drawn as an outline / silhouette); fixed resolution, K = 3, no scene mode
    pub fn is_fu7(&self) -> bool {
        self.arch == "fu7" || self.arch == "fu8" || self.arch == "fu9" // fu9 (silmask) behaves like them in the GUI
    }
    pub fn arch_name(&self) -> &str {
        match self.arch.as_str() {
            "texgeo" => "Texture + Geometry",
            "signature" => "Asset Signature",
            "fu7" => "Fu7Functest (curves)",
            "fu8" => "Fu8Curves (curves)",
            "fu9" => "Fu9 Silmask (outline)",
            _ => "Impostor U-Net",
        }
    }
    /// Target resolutions this model can be exported at (a normal model only at its training resolution).
    pub fn res_choices(&self) -> Vec<usize> {
        let mut v = if self.multires { self.res_set.clone() } else { Vec::new() };
        v.push(self.resolution);
        v.retain(|r| *r >= 16 && *r <= self.resolution);
        v.sort_unstable();
        v.dedup();
        v
    }
}

pub fn inspect_ckpt(py: &PyCmd, paths: &Paths, ckpt: &Path) -> std::result::Result<CkptInfo, String> {
    let out = run_capture(py, paths, "inspect_ckpt.py", &[py.arg_path(ckpt)]).map_err(|e| format!("{e:#}"))?;
    let line = last_json_line(&out).ok_or_else(|| format!("unexpected output: {}", out.trim()))?;
    let info: CkptInfo = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if info.ok {
        Ok(info)
    } else {
        Err(info.error.unwrap_or_else(|| "unknown error".into()))
    }
}

/// Sheets, videos, comparisons and report.html from a full benchmark's export folder.
pub fn run_visuals(py: &PyCmd, paths: &Paths, dir: &Path) -> std::result::Result<(), String> {
    let out = run_capture(py, paths, "bench_visuals.py", &[py.arg_path(dir)]).map_err(|e| format!("{e:#}"))?;
    let line = last_json_line(&out).ok_or_else(|| format!("unexpected output: {}", out.trim()))?;
    let v: serde_json::Value = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if v["ok"] == true { Ok(()) } else { Err(v["error"].to_string()) }
}

/// LPIPS of the (prediction, ground truth) pairs in `data` (see bench_all.rs), one value per pair.
pub fn run_lpips(py: &PyCmd, paths: &Paths, data: &[u8]) -> std::result::Result<Vec<f64>, String> {
    #[derive(Deserialize)]
    struct Out {
        ok: bool,
        #[serde(default)]
        values: Vec<f64>,
        #[serde(default)]
        error: String,
    }
    let file = paths.crate_dir.join("bench_lpips.tmp");
    std::fs::write(&file, data).map_err(|e| e.to_string())?;
    let out = run_capture(py, paths, "lpips_eval.py", &[py.arg_path(&file)]).map_err(|e| format!("{e:#}"));
    let _ = std::fs::remove_file(&file);
    let out = out?;
    let line = last_json_line(&out).ok_or_else(|| format!("unexpected output: {}", out.trim()))?;
    let r: Out = serde_json::from_str(line).map_err(|e| e.to_string())?;
    if r.ok { Ok(r.values) } else { Err(r.error) }
}

// ---- engine cache ---------------------------------------------------------------------------------------------------

/// What an engine was built for / with. Everything that makes a cached engine stale.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stamp {
    pub ckpt_size: u64,
    pub ckpt_mtime: u64,
    pub weights: String,
    pub precision: String,
    pub k: usize,
}

#[derive(Clone, Debug, Default)]
pub struct BuildEnv {
    pub gpu: String,
    pub trt: i32,
}

pub fn make_stamp(ckpt: &Path, weights: &str, precision: &str, k: usize) -> Result<Stamp> {
    let md = std::fs::metadata(ckpt).with_context(|| format!("cannot stat {}", ckpt.display()))?;
    let mt = md.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    Ok(Stamp { ckpt_size: md.len(), ckpt_mtime: mt, weights: weights.into(), precision: precision.into(), k })
}

fn sanitize(s: &str) -> String {
    s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

/// `engines/<parent folder>__<checkpoint stem>`
pub fn model_dir(engines_dir: &Path, ckpt: &Path) -> PathBuf {
    let stem = ckpt.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "model".into());
    let parent = ckpt.parent().and_then(|p| p.file_name()).map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    engines_dir.join(format!("{}__{}", sanitize(&parent), sanitize(&stem)))
}

pub fn file_stem(weights: &str, k: usize, precision: &str, res: impl std::fmt::Display) -> String {
    format!("{weights}_k{k}_{precision}_r{res}")
}

pub fn engine_path(dir: &Path, stem: &str) -> PathBuf {
    dir.join(format!("{stem}.engine"))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineState {
    Missing,
    OnnxReady,
    Ready,
}

fn read_json(p: &Path) -> Option<Value> {
    serde_json::from_slice(&std::fs::read(p).ok()?).ok()
}

fn stamp_matches(meta: &Value, s: &Stamp) -> bool {
    let st = &meta["stamp"];
    st["ckpt_size"].as_u64() == Some(s.ckpt_size)
        && st["ckpt_mtime"].as_u64() == Some(s.ckpt_mtime)
        && st["weights"].as_str() == Some(s.weights.as_str())
        && st["precision"].as_str() == Some(s.precision.as_str())
        && st["k"].as_u64() == Some(s.k as u64)
}

fn built_matches(meta: &Value, env: &BuildEnv) -> bool {
    let b = &meta["built"];
    b["trt"].as_i64() == Some(env.trt as i64) && b["gpu"].as_str() == Some(env.gpu.as_str())
}

pub fn engine_state(dir: &Path, stem: &str, st: &Stamp, env: &BuildEnv) -> EngineState {
    let meta = match read_json(&dir.join(format!("{stem}.meta.json"))) {
        Some(m) if stamp_matches(&m, st) => m,
        _ => return EngineState::Missing,
    };
    if engine_path(dir, stem).exists() && built_matches(&meta, env) {
        EngineState::Ready
    } else if dir.join(format!("{stem}.onnx")).exists() {
        EngineState::OnnxReady
    } else {
        EngineState::Missing
    }
}

fn patch_meta(path: &Path, f: impl FnOnce(&mut Value)) -> Result<()> {
    let mut v = read_json(path).unwrap_or_else(|| json!({}));
    f(&mut v);
    std::fs::write(path, serde_json::to_string_pretty(&v)?).with_context(|| format!("writing {}", path.display()))
}

// ---- the prepare job ------------------------------------------------------------------------------------------------

pub struct PrepRequest {
    pub py: PyCmd,
    pub paths: Paths,
    pub ckpt: PathBuf,
    pub dir: PathBuf,
    pub weights: String,
    pub precision: String,
    pub k: usize,
    pub res: Vec<usize>,
    /// Some(smallest resolution): build ONE dynamic-resolution engine instead (`res` then holds just its largest size)
    pub dynamic_min: Option<usize>,
    pub opt_level: i32,
    pub workspace_mb: usize,
    pub calib_dir: Option<PathBuf>,
    pub force: bool,
    pub env: BuildEnv,
}

pub enum JobMsg {
    Log(String),
    /// coarse stage: "Exporting ONNX", "Building engine 128px (2/3)", ...
    Stage { label: String, index: usize, total: usize },
    /// TensorRT builder progress inside the current stage
    Progress { phase: String, step: i32, steps: i32 },
    Finished(std::result::Result<(), String>),
}

pub struct Job {
    pub rx: Receiver<JobMsg>,
    pub cancel: Arc<AtomicBool>,
}

pub fn spawn_prepare(req: PrepRequest) -> Job {
    let (tx, rx) = channel();
    let cancel = Arc::new(AtomicBool::new(false));
    let c2 = cancel.clone();
    std::thread::spawn(move || {
        let r = run_prepare(&req, &tx, &c2).map_err(|e| format!("{e:#}"));
        let _ = tx.send(JobMsg::Finished(r));
    });
    Job { rx, cancel }
}

fn pump_lines(mut r: impl Read + Send + 'static, tx: Sender<JobMsg>) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = [0u8; 4096];
        let mut acc: Vec<u8> = Vec::new();
        loop {
            match r.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    acc.extend_from_slice(&buf[..n]);
                    // progress bars use \r: treat both as line ends
                    while let Some(pos) = acc.iter().position(|b| *b == b'\n' || *b == b'\r') {
                        let line: Vec<u8> = acc.drain(..=pos).collect();
                        let s = String::from_utf8_lossy(&line).trim().to_string();
                        if !s.is_empty() {
                            let _ = tx.send(JobMsg::Log(s));
                        }
                    }
                }
            }
        }
        let s = String::from_utf8_lossy(&acc).trim().to_string();
        if !s.is_empty() {
            let _ = tx.send(JobMsg::Log(s));
        }
    })
}

fn run_streaming(mut cmd: Command, py: &PyCmd, tx: &Sender<JobMsg>, cancel: &AtomicBool) -> Result<i32> {
    let mut child = cmd.spawn().with_context(|| format!("cannot start `{}` (see Settings > Python)", py.label()))?;
    let h1 = pump_lines(child.stdout.take().unwrap(), tx.clone());
    let h2 = pump_lines(child.stderr.take().unwrap(), tx.clone());
    loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = child.kill();
            let _ = child.wait();
            let _ = h1.join();
            let _ = h2.join();
            bail!("cancelled");
        }
        match child.try_wait()? {
            Some(st) => {
                let _ = h1.join();
                let _ = h2.join();
                return Ok(st.code().unwrap_or(-1));
            }
            None => std::thread::sleep(Duration::from_millis(50)),
        }
    }
}

fn run_prepare(req: &PrepRequest, tx: &Sender<JobMsg>, cancel: &Arc<AtomicBool>) -> Result<()> {
    let log = |s: String| {
        let _ = tx.send(JobMsg::Log(s));
    };
    std::fs::create_dir_all(&req.dir).with_context(|| format!("cannot create {}", req.dir.display()))?;
    let stamp = make_stamp(&req.ckpt, &req.weights, &req.precision, req.k)?;
    let dyn_min = req.dynamic_min;
    let stem_of = |r: usize| if dyn_min.is_some() { file_stem(&req.weights, req.k, &req.precision, "dyn") } else { file_stem(&req.weights, req.k, &req.precision, r) };

    let (mut need_onnx, mut need_build) = (Vec::new(), Vec::new());
    for &r in &req.res {
        match engine_state(&req.dir, &stem_of(r), &stamp, &req.env) {
            EngineState::Ready if !req.force => {}
            EngineState::OnnxReady if !req.force => need_build.push(r),
            _ => {
                need_onnx.push(r);
                need_build.push(r);
            }
        }
    }
    if need_build.is_empty() {
        log("all requested engines are up to date".into());
        return Ok(());
    }
    let total = usize::from(!need_onnx.is_empty()) + need_build.len();
    let mut index = 0usize;

    if !need_onnx.is_empty() {
        let list = need_onnx.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(",");
        let _ = tx.send(JobMsg::Stage { label: format!("Exporting ONNX ({list} px)"), index, total });
        index += 1;
        let tag = if dyn_min.is_some() { "dyn" } else { "{res}" };
        let template = req.dir.join(format!("{}.onnx", file_stem(&req.weights, req.k, &req.precision, tag)));
        let mut cmd = req.py.command(&req.paths.crate_dir);
        cmd.arg(req.py.arg_path(&req.paths.tool("export_onnx.py")))
            .args(["--ckpt", &req.py.arg_path(&req.ckpt)])
            .args(["--weights", &req.weights])
            .args(["--precision", &req.precision])
            .args(["--k", &req.k.to_string()])
            .args(["--res", &list])
            .args(["--out", &req.py.arg_path(&template)])
            .arg("--no_verify");
        if let Some(m) = dyn_min {
            // one graph with symbolic H, W (the exporter still checks it at other sizes with onnxruntime, also with --no_verify)
            cmd.arg("--dynamic").args(["--res_min", &m.to_string()]);
        }
        if let Some(c) = &req.calib_dir {
            cmd.args(["--calib_dir", &req.py.arg_path(c)]);
        }
        log(format!("$ {} {}", req.py.label(), cmd.get_args().map(|a| a.to_string_lossy().into_owned()).collect::<Vec<_>>().join(" ")));
        let code = run_streaming(cmd, &req.py, tx, cancel)?;
        if code != 0 {
            bail!("ONNX export failed (exit code {code}); the log above shows why");
        }
        for &r in &need_onnx {
            let stem = stem_of(r);
            if !req.dir.join(format!("{stem}.onnx")).exists() {
                bail!("the export finished but {stem}.onnx was not written");
            }
            patch_meta(&req.dir.join(format!("{stem}.meta.json")), |v| {
                v["stamp"] = json!({ "ckpt_size": stamp.ckpt_size, "ckpt_mtime": stamp.ckpt_mtime, "weights": stamp.weights, "precision": stamp.precision, "k": stamp.k });
                if let Some(o) = v.as_object_mut() {
                    o.remove("built");
                }
            })?;
        }
    }

    for &r in &need_build {
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let stem = stem_of(r);
        let label = match dyn_min {
            Some(m) => format!("Building ONE dynamic TensorRT engine ({m}..{r} px)"),
            None => format!("Building TensorRT engine {r} px"),
        };
        let _ = tx.send(JobMsg::Stage { label, index, total });
        index += 1;
        let (onnx, engine) = (req.dir.join(format!("{stem}.onnx")), engine_path(&req.dir, &stem));
        log(format!("building {} (opt level {}, this takes minutes)", engine.display(), req.opt_level));
        let t0 = Instant::now();
        let mut last = Instant::now();
        let mut on_prog = |phase: &str, step: i32, steps: i32| -> bool {
            if cancel.load(Ordering::Relaxed) {
                return false;
            }
            if last.elapsed() > Duration::from_millis(100) {
                last = Instant::now();
                let _ = tx.send(JobMsg::Progress { phase: phase.to_string(), step, steps });
            }
            true
        };
        let res = match dyn_min {
            Some(m) => {
                let opt = 128usize.max(m).min(r);
                trt::build_dynamic_with_progress(&onnx, &engine, req.opt_level, req.workspace_mb, (m as i32, opt as i32, r as i32), &mut on_prog)
            }
            None => trt::build_with_progress(&onnx, &engine, req.opt_level, req.workspace_mb, &mut on_prog),
        };
        if let Err(e) = res {
            if cancel.load(Ordering::Relaxed) {
                let _ = std::fs::remove_file(&engine);
                bail!("cancelled");
            }
            return Err(e.context(format!("building the {r}px engine")));
        }
        let secs = t0.elapsed().as_secs();
        patch_meta(&req.dir.join(format!("{stem}.meta.json")), |v| {
            v["built"] = json!({ "gpu": req.env.gpu, "trt": req.env.trt, "opt_level": req.opt_level, "seconds": secs });
        })?;
        log(format!("engine {r}px ready ({secs} s)"));
    }
    Ok(())
}

// ---- discovery ------------------------------------------------------------------------------------------------------

/// Checkpoints under <project>/runs and <project>/models, newest first.
pub fn scan_checkpoints(project: &Path) -> Vec<PathBuf> {
    fn walk(dir: &Path, depth: usize, out: &mut Vec<(SystemTime, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_lowercase();
            if p.is_dir() {
                if depth < 4 && !matches!(name.as_str(), "calib_cache" | "target" | "samples" | "__pycache__" | ".git") {
                    walk(&p, depth + 1, out);
                }
            } else if (name.ends_with(".pt") || name.ends_with(".pth")) && !name.contains("_tmp") && !name.contains("signatures") {
                let mt = e.metadata().and_then(|m| m.modified()).unwrap_or(UNIX_EPOCH);
                out.push((mt, p));
            }
        }
    }
    let mut v = Vec::new();
    walk(&project.join("runs"), 0, &mut v);
    walk(&project.join("models"), 0, &mut v);
    v.sort_by(|a, b| b.0.cmp(&a.0));
    v.into_iter().map(|x| x.1).collect()
}

/// Ready-made engines (`*.engine` with a `.meta.json` next to them) directly in the engines folder.
pub fn scan_engines(engines_dir: &Path) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(engines_dir) else { return Vec::new() };
    let mut v: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().map_or(false, |x| x == "engine") && p.with_extension("meta.json").exists())
        .collect();
    v.sort();
    v
}
