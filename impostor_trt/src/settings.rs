//! GUI settings (persisted to `impostor_gui.json` next to Cargo.toml) and project path detection.
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug)]
pub struct Paths {
    /// the impostor_trt folder (holds tools/export_onnx.py)
    pub crate_dir: PathBuf,
    /// its parent, i.e. the training project (runs/, models/, gpu_cache/, assets2/)
    pub project_dir: PathBuf,
}

impl Paths {
    pub fn detect() -> Self {
        let marker = |d: &Path| d.join("tools").join("export_onnx.py").exists();
        let mut cands: Vec<PathBuf> = Vec::new();
        if let Ok(c) = std::env::current_dir() {
            cands.push(c);
        }
        if let Ok(e) = std::env::current_exe() {
            let mut p = e.parent().map(Path::to_path_buf);
            while let Some(d) = p {
                cands.push(d.clone());
                p = d.parent().map(Path::to_path_buf);
            }
        }
        let crate_dir = cands.into_iter().find(|d| marker(d)).unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));
        let project_dir = crate_dir.parent().map(Path::to_path_buf).unwrap_or_else(|| crate_dir.clone());
        Self { crate_dir, project_dir }
    }
    pub fn settings_file(&self) -> PathBuf {
        self.crate_dir.join("impostor_gui.json")
    }
    pub fn tool(&self, name: &str) -> PathBuf {
        self.crate_dir.join("tools").join(name)
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Settings {
    /// command that starts Python (a path, or e.g. `py -3.11`)
    pub python: String,
    /// run Python inside WSL instead (the training venvs under the project are Linux venvs)
    pub use_wsl: bool,
    pub wsl_distro: String,
    /// python executable as seen from inside WSL
    pub python_wsl: String,
    pub ckpt: String,
    pub weights: String,
    pub precision: String,
    pub k: usize,
    pub opt_level: i32,
    pub workspace_mb: usize,
    pub cache_dir: String,
    pub data_root: String,
    pub calib_dir: String,
    pub engines_dir: String,
    pub use_graph: bool,
    pub smooth: bool,
    /// fit the image to the window
    pub auto_tile: bool,
    pub tile: u32,
    /// target resolutions to build for multires models
    pub wanted_res: Vec<usize>,
    /// multires models: build ONE engine that renders any target resolution (multiples of 8) chosen at run time, instead of one
    /// engine per resolution (recommended for scene mode: every object then picks its own resolution without any rebuild)
    pub dynamic_res: bool,
    /// smallest resolution of that dynamic engine
    pub dynamic_min: usize,
    /// scene mode: internal render resolution as a fraction of the window, and where scenes are saved
    pub scene_scale: f32,
    pub scene_file: String,
    /// wait for the monitor refresh when presenting (caps the frame rate at the refresh rate); takes effect on restart
    pub vsync: bool,
    /// DLSS: folder holding sl.interposer.dll (the Streamline SDK's bin\x64); empty = look in the usual places
    pub dlss_sdk_dir: String,
    /// DLSS Super Resolution for scene objects that need more pixels than the highest native network resolution
    pub dlss_sr: bool,
    /// at most this many (the nearest) objects use it per frame
    pub dlss_max_objects: usize,
    /// Co1 + Fu9 edge sharpening: switched on when a Co1 style model is opened (needs the Fu9 engine below)
    pub sharpen: bool,
    /// Fu9 silmask engine (<name>.engine with its .meta.json); empty = IMPOSTOR_SHARPEN, else the first Fu9 engine found in `engines_dir`
    pub sharpen_engine: String,
    /// sharpened output size in pixels (at most 512); 0 = follow the network resolution
    pub sharpen_res: usize,
    /// width of the zone around the contour where alpha comes from the curve, in network pixels
    pub sharpen_band: f32,
    /// how far inside the contour colour is taken from, in network pixels
    pub sharpen_margin: f32,
    /// 0..1, how much of the network alpha is removed far outside the contour
    pub sharpen_cut: f32,
    /// take colour from inside the contour
    pub sharpen_pull: bool,
}

impl Settings {
    pub fn defaults(p: &Paths) -> Self {
        let s = |x: PathBuf| x.to_string_lossy().into_owned();
        Self {
            python: "python".into(),
            use_wsl: false,
            wsl_distro: String::new(),
            python_wsl: "python3".into(),
            ckpt: String::new(),
            weights: "ema".into(),
            precision: "fp16".into(),
            k: 3,
            opt_level: 5,
            workspace_mb: 4096,
            cache_dir: s(p.project_dir.join("gpu_cache")),
            data_root: s(p.project_dir.join("assets2")),
            calib_dir: s(p.project_dir.join("runs").join("impostor").join("calib_cache")),
            engines_dir: s(p.crate_dir.join("engines")),
            use_graph: true,
            smooth: true,
            auto_tile: true,
            tile: 512,
            wanted_res: Vec::new(),
            dynamic_res: false,
            dynamic_min: 32,
            scene_scale: 0.6,
            scene_file: s(p.crate_dir.join("scene.uscn")),
            vsync: false,
            dlss_sdk_dir: String::new(),
            dlss_sr: false,
            dlss_max_objects: 4,
            sharpen: false,
            sharpen_engine: String::new(),
            sharpen_res: 0,
            sharpen_band: 2.0,
            sharpen_margin: 1.5,
            sharpen_cut: 0.0,
            sharpen_pull: true,
        }
    }

    /// Saved values override the defaults key by key, so new settings appear with sensible values in old files.
    pub fn load(p: &Paths) -> Self {
        let mut base = serde_json::to_value(Self::defaults(p)).unwrap_or_default();
        if let Ok(bytes) = std::fs::read(p.settings_file()) {
            if let (Ok(serde_json::Value::Object(saved)), Some(obj)) = (serde_json::from_slice::<serde_json::Value>(&bytes), base.as_object_mut()) {
                for (k, v) in saved {
                    obj.insert(k, v);
                }
            }
        }
        let mut st = serde_json::from_value(base).unwrap_or_else(|_| Self::defaults(p));
        // scenes are `.uscn` now: an old setting that names a `scene.json` points at its `.uscn` sibling (Load still finds the old
        // `.json` while the `.uscn` does not exist yet, and imports it; the first Save writes the `.uscn`)
        if Path::new(&st.scene_file).extension().map_or(false, |e| e.eq_ignore_ascii_case("json")) {
            st.scene_file = Path::new(&st.scene_file).with_extension("uscn").to_string_lossy().into_owned();
        }
        st
    }

    pub fn save(&self, p: &Paths) {
        if let Ok(txt) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(p.settings_file(), txt);
        }
    }
}
