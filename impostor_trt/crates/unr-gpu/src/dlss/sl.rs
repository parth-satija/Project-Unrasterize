//! Dynamic loader + thin wrappers for Streamline (`sl.interposer.dll`). Windows only.
//!
//! * The interposer is loaded by full path (never from the system search path), and ITS exports `D3D12CreateDevice` /
//!   `CreateDXGIFactory1` are used to create the device and the swapchain factory, so Streamline can proxy the swapchain
//!   (required by Multi Frame Generation). This is the "load dynamically and redirect the D3D calls" integration of
//!   ProgrammingGuide.md section 2.
//! * Feature entry points (`slDLSSSetOptions`, `slDLSSGSetOptions`, `slPCLSetMarker`, ...) are looked up with
//!   `slGetFeatureFunction` after `slInit`, exactly like the SDK's inline helpers do.
//! * NOT done here: verifying the Authenticode / NVIDIA signature of sl.interposer.dll (WinVerifyTrust, see
//!   ProgrammingGuide.md 2.1.1). NVIDIA recommends it for shipping builds; development DLLs are unsigned anyway.
use super::abi::*;
use super::abi_guids::SDK_VERSION;
use anyhow::{anyhow, bail, Context, Result};
use std::ffi::{c_char, c_void, CStr, CString};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use windows::core::{PCSTR, PCWSTR};
use windows::Win32::Foundation::HMODULE;
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryExW, LOAD_WITH_ALTERED_SEARCH_PATH};

type FnInit = unsafe extern "C" fn(*const Preferences, u64) -> i32;
type FnShutdown = unsafe extern "C" fn() -> i32;
type FnIsFeatureSupported = unsafe extern "C" fn(Feature, *const AdapterInfo) -> i32;
type FnSetD3DDevice = unsafe extern "C" fn(*mut c_void) -> i32;
type FnGetFeatureFunction = unsafe extern "C" fn(Feature, *const c_char, *mut *mut c_void) -> i32;
type FnGetNewFrameToken = unsafe extern "C" fn(*mut *mut FrameToken, *const u32) -> i32;
type FnSetConstants = unsafe extern "C" fn(*const Constants, *const FrameToken, *const ViewportHandle) -> i32;
type FnSetTagForFrame = unsafe extern "C" fn(*const FrameToken, *const ViewportHandle, *const ResourceTag, u32, *mut c_void) -> i32;
type FnEvaluate = unsafe extern "C" fn(Feature, *const FrameToken, *const *const BaseStructure, u32, *mut c_void) -> i32;
type FnGetRequirements = unsafe extern "C" fn(Feature, *mut FeatureRequirements) -> i32;
type FnGetVersion = unsafe extern "C" fn(Feature, *mut FeatureVersion) -> i32;
type FnFreeResources = unsafe extern "C" fn(Feature, *const ViewportHandle) -> i32;
// feature functions
type FnDlssOptimal = unsafe extern "C" fn(*const DlssOptions, *mut DlssOptimalSettings) -> i32;
type FnDlssSetOptions = unsafe extern "C" fn(*const ViewportHandle, *const DlssOptions) -> i32;
type FnDlssgSetOptions = unsafe extern "C" fn(*const ViewportHandle, *const DlssgOptions) -> i32;
type FnDlssgGetState = unsafe extern "C" fn(*const ViewportHandle, *mut DlssgState, *const DlssgOptions) -> i32;
type FnPclSetMarker = unsafe extern "C" fn(u32, *const FrameToken) -> i32;
type FnReflexSleep = unsafe extern "C" fn(*const FrameToken) -> i32;
type FnReflexSetOptions = unsafe extern "C" fn(*const ReflexOptions) -> i32;
// the interposer's proxies of the D3D / DXGI entry points
pub type FnCreateDxgiFactory1 = unsafe extern "system" fn(*const windows::core::GUID, *mut *mut c_void) -> windows::core::HRESULT;
pub type FnD3d12CreateDevice =
    unsafe extern "system" fn(*mut c_void, i32, *const windows::core::GUID, *mut *mut c_void) -> windows::core::HRESULT;

unsafe extern "C" fn log_cb(kind: u32, msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    let s = CStr::from_ptr(msg).to_string_lossy();
    let tag = match kind {
        0 => "info",
        1 => "WARN",
        _ => "ERROR",
    };
    eprintln!("[sl {tag}] {}", s.trim_end());
}

pub struct InitCfg {
    /// NVIDIA-issued application id (NGX features require one); 0 = none
    pub app_id: u32,
    pub features: Vec<Feature>,
    pub verbose: bool,
    pub show_console: bool,
    pub log_dir: Option<PathBuf>,
}

#[derive(Default)]
struct FeatureFns {
    dlss_optimal: Option<FnDlssOptimal>,
    dlss_set_options: Option<FnDlssSetOptions>,
    dlssg_set_options: Option<FnDlssgSetOptions>,
    dlssg_get_state: Option<FnDlssgGetState>,
    pcl_set_marker: Option<FnPclSetMarker>,
    reflex_sleep: Option<FnReflexSleep>,
    reflex_set_options: Option<FnReflexSetOptions>,
}

pub struct Sl {
    lib: HMODULE,
    pub dir: PathBuf,
    init: FnInit,
    shutdown: FnShutdown,
    is_supported: FnIsFeatureSupported,
    set_d3d_device: FnSetD3DDevice,
    get_feature_function: FnGetFeatureFunction,
    new_frame_token: FnGetNewFrameToken,
    set_constants: FnSetConstants,
    set_tag: FnSetTagForFrame,
    evaluate: FnEvaluate,
    get_requirements: FnGetRequirements,
    get_version: FnGetVersion,
    free_resources: FnFreeResources,
    pub create_dxgi_factory1: FnCreateDxgiFactory1,
    pub d3d12_create_device: FnD3d12CreateDevice,
    f: FeatureFns,
    initialised: bool,
    _plugin_path: Vec<u16>,
    _log_path: Vec<u16>,
    _ids: Vec<CString>,
}

fn ck(what: &str, r: i32) -> Result<()> {
    if r == SL_OK { Ok(()) } else { bail!("{what} failed: sl::Result {r} ({})", result_name(r)) }
}

/// Where sl.interposer.dll lives: `explicit`, $STREAMLINE_DIR, next to the executable, then third_party/streamline/bin/x64.
pub fn locate_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    let mut cands: Vec<PathBuf> = Vec::new();
    if let Some(p) = explicit {
        cands.push(p.to_path_buf());
    }
    if let Some(p) = std::env::var_os("STREAMLINE_DIR") {
        cands.push(PathBuf::from(p));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            cands.push(d.to_path_buf());
        }
    }
    for base in [std::env::current_dir().ok(), Some(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join(".."))].into_iter().flatten() {
        cands.push(base.join("third_party").join("streamline").join("bin").join("x64"));
    }
    for c in &cands {
        if c.join("sl.interposer.dll").is_file() {
            return std::fs::canonicalize(c).with_context(|| format!("resolving {}", c.display()));
        }
    }
    bail!(
        "sl.interposer.dll not found. Download the Streamline SDK (github.com/NVIDIA-RTX/Streamline), copy its bin\\x64 folder \
         to third_party\\streamline\\bin\\x64 (or pass --sl-dir / set STREAMLINE_DIR). Searched: {}",
        cands.iter().map(|p| p.display().to_string()).collect::<Vec<_>>().join("; ")
    )
}

fn wide(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

impl Sl {
    /// Loads the interposer and resolves the core API. Call `init` next, BEFORE any D3D12 / DXGI call.
    pub fn load(dir: &Path) -> Result<Self> {
        let dll = std::fs::canonicalize(dir.join("sl.interposer.dll")).with_context(|| format!("{}\\sl.interposer.dll", dir.display()))?;
        // `canonicalize` yields a \\?\ path: strip it, LoadLibraryEx with altered search path wants a plain absolute path
        let shown = dll.display().to_string();
        let plain = PathBuf::from(shown.strip_prefix(r"\\?\").unwrap_or(&shown).to_string());
        let w = wide(&plain);
        let lib = unsafe { LoadLibraryExW(PCWSTR(w.as_ptr()), None, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .map_err(|e| anyhow!("cannot load {}: {e}", plain.display()))?;
        macro_rules! sym {
            ($name:expr, $ty:ty) => {{
                let c = CString::new($name).unwrap();
                match unsafe { GetProcAddress(lib, PCSTR(c.as_ptr() as *const u8)) } {
                    Some(p) => unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, $ty>(p) },
                    None => bail!("sl.interposer.dll does not export {}", $name),
                }
            }};
        }
        Ok(Self {
            lib,
            dir: plain.parent().map(Path::to_path_buf).unwrap_or_default(),
            init: sym!("slInit", FnInit),
            shutdown: sym!("slShutdown", FnShutdown),
            is_supported: sym!("slIsFeatureSupported", FnIsFeatureSupported),
            set_d3d_device: sym!("slSetD3DDevice", FnSetD3DDevice),
            get_feature_function: sym!("slGetFeatureFunction", FnGetFeatureFunction),
            new_frame_token: sym!("slGetNewFrameToken", FnGetNewFrameToken),
            set_constants: sym!("slSetConstants", FnSetConstants),
            set_tag: sym!("slSetTagForFrame", FnSetTagForFrame),
            evaluate: sym!("slEvaluateFeature", FnEvaluate),
            get_requirements: sym!("slGetFeatureRequirements", FnGetRequirements),
            get_version: sym!("slGetFeatureVersion", FnGetVersion),
            free_resources: sym!("slFreeResources", FnFreeResources),
            create_dxgi_factory1: sym!("CreateDXGIFactory1", FnCreateDxgiFactory1),
            d3d12_create_device: sym!("D3D12CreateDevice", FnD3d12CreateDevice),
            f: FeatureFns::default(),
            initialised: false,
            _plugin_path: Vec::new(),
            _log_path: Vec::new(),
            _ids: Vec::new(),
        })
    }

    pub fn init(&mut self, cfg: &InitCfg) -> Result<()> {
        self._plugin_path = wide(&self.dir);
        let plugin_ptrs: [*const u16; 1] = [self._plugin_path.as_ptr()];
        let mut p = Preferences::new();
        p.show_console = cfg.show_console;
        p.log_level = if cfg.verbose { LOG_VERBOSE } else { LOG_DEFAULT };
        p.paths_to_plugins = plugin_ptrs.as_ptr();
        p.num_paths_to_plugins = 1;
        if let Some(d) = &cfg.log_dir {
            std::fs::create_dir_all(d).ok();
            self._log_path = wide(d);
            p.path_to_logs_and_data = self._log_path.as_ptr();
        }
        p.log_message_callback = Some(log_cb);
        p.flags |= PREF_USE_FRAME_BASED_RESOURCE_TAGGING;
        p.application_id = cfg.app_id;
        // Without an NVIDIA-issued application id Streamline REQUIRES the engine type + version; the project id is any GUID
        self._ids = vec![
            CString::new(concat!("impostor_trt ", env!("CARGO_PKG_VERSION"))).unwrap(),
            CString::new("6f1d3c52-8a4e-4b7d-9e21-5c0a7b8d4f13").unwrap(),
        ];
        p.engine = ENGINE_CUSTOM;
        p.engine_version = self._ids[0].as_ptr();
        p.project_id = self._ids[1].as_ptr();
        p.features_to_load = cfg.features.as_ptr();
        p.num_features_to_load = cfg.features.len() as u32;
        ck("slInit", unsafe { (self.init)(&p, SDK_VERSION) })?;
        self.initialised = true;
        Ok(())
    }

    /// Looks up the per-feature entry points of the features that loaded. Call after `init`.
    pub fn resolve_feature_functions(&mut self) {
        macro_rules! feat {
            ($feature:expr, $name:expr, $ty:ty) => {{
                let c = CString::new($name).unwrap();
                let mut p: *mut c_void = std::ptr::null_mut();
                let r = unsafe { (self.get_feature_function)($feature, c.as_ptr(), &mut p) };
                if r == SL_OK && !p.is_null() { Some(unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }) } else { None }
            }};
        }
        self.f.dlss_optimal = feat!(FEATURE_DLSS, "slDLSSGetOptimalSettings", FnDlssOptimal);
        self.f.dlss_set_options = feat!(FEATURE_DLSS, "slDLSSSetOptions", FnDlssSetOptions);
        self.f.dlssg_set_options = feat!(FEATURE_DLSS_G, "slDLSSGSetOptions", FnDlssgSetOptions);
        self.f.dlssg_get_state = feat!(FEATURE_DLSS_G, "slDLSSGGetState", FnDlssgGetState);
        self.f.pcl_set_marker = feat!(FEATURE_PCL, "slPCLSetMarker", FnPclSetMarker);
        self.f.reflex_sleep = feat!(FEATURE_REFLEX, "slReflexSleep", FnReflexSleep);
        self.f.reflex_set_options = feat!(FEATURE_REFLEX, "slReflexSetOptions", FnReflexSetOptions);
    }

    pub fn has_dlss(&self) -> bool {
        self.f.dlss_set_options.is_some() && self.f.dlss_optimal.is_some()
    }
    pub fn has_dlssg(&self) -> bool {
        self.f.dlssg_set_options.is_some() && self.f.pcl_set_marker.is_some() && self.f.reflex_sleep.is_some()
    }

    /// raw sl::Result for `feature` on the adapter with this LUID (0 = supported)
    pub fn feature_supported(&self, feature: Feature, mut luid: [u8; 8]) -> i32 {
        let a = AdapterInfo::from_luid(&mut luid);
        unsafe { (self.is_supported)(feature, &a) }
    }
    pub fn requirements(&self, feature: Feature) -> Result<FeatureRequirements> {
        let mut r = FeatureRequirements::new();
        ck("slGetFeatureRequirements", unsafe { (self.get_requirements)(feature, &mut r) })?;
        Ok(r)
    }
    pub fn version(&self, feature: Feature) -> Result<FeatureVersion> {
        let mut v = FeatureVersion::new();
        ck("slGetFeatureVersion", unsafe { (self.get_version)(feature, &mut v) })?;
        Ok(v)
    }

    /// Tell Streamline which device to use (the raw ID3D12Device*). Required even when the device came from the interposer.
    pub fn set_d3d_device(&self, device: *mut c_void) -> Result<()> {
        ck("slSetD3DDevice", unsafe { (self.set_d3d_device)(device) })
    }

    /// A token for the frame being built. `index` = our own frame counter (keeps Reflex / DLSS-G frame ids consistent).
    pub fn frame_token(&self, index: u32) -> Result<*mut FrameToken> {
        let mut t: *mut FrameToken = std::ptr::null_mut();
        ck("slGetNewFrameToken", unsafe { (self.new_frame_token)(&mut t, &index) })?;
        if t.is_null() {
            bail!("slGetNewFrameToken returned a null token");
        }
        Ok(t)
    }

    pub fn set_constants(&self, c: &Constants, frame: *mut FrameToken, viewport: u32) -> Result<()> {
        let vp = ViewportHandle::new(viewport);
        ck("slSetConstants", unsafe { (self.set_constants)(c, frame, &vp) })
    }
    /// `cmd` = the ID3D12GraphicsCommandList the volatile resources were written on (must be recording)
    pub fn set_tags(&self, frame: *mut FrameToken, viewport: u32, tags: &[ResourceTag], cmd: *mut c_void) -> Result<()> {
        let vp = ViewportHandle::new(viewport);
        ck("slSetTagForFrame", unsafe { (self.set_tag)(frame, &vp, tags.as_ptr(), tags.len() as u32, cmd) })
    }
    /// evaluate a feature (DLSS-SR) on `cmd`; inputs are optional extra structs (typically none: tags + constants + options are set before)
    pub fn evaluate(&self, feature: Feature, frame: *mut FrameToken, viewport: u32, cmd: *mut c_void) -> Result<()> {
        let vp = ViewportHandle::new(viewport);
        let inputs: [*const BaseStructure; 1] = [&vp.base as *const BaseStructure];
        ck("slEvaluateFeature", unsafe { (self.evaluate)(feature, frame, inputs.as_ptr(), 1, cmd) })
    }
    pub fn free_viewport(&self, feature: Feature, viewport: u32) {
        let vp = ViewportHandle::new(viewport);
        let _ = unsafe { (self.free_resources)(feature, &vp) };
    }

    // ---- DLSS Super Resolution ----------------------------------------------------------------------------------
    pub fn dlss_optimal_settings(&self, o: &DlssOptions) -> Result<DlssOptimalSettings> {
        let f = self.f.dlss_optimal.context("slDLSSGetOptimalSettings is not available (is the DLSS plugin loaded?)")?;
        let mut s = DlssOptimalSettings::new();
        ck("slDLSSGetOptimalSettings", unsafe { f(o, &mut s) })?;
        Ok(s)
    }
    pub fn dlss_set_options(&self, viewport: u32, o: &DlssOptions) -> Result<()> {
        let f = self.f.dlss_set_options.context("slDLSSSetOptions is not available")?;
        let vp = ViewportHandle::new(viewport);
        ck("slDLSSSetOptions", unsafe { f(&vp, o) })
    }

    // ---- Multi Frame Generation + its prerequisites ---------------------------------------------------------------
    pub fn dlssg_set_options(&self, viewport: u32, o: &DlssgOptions) -> Result<()> {
        let f = self.f.dlssg_set_options.context("slDLSSGSetOptions is not available (is the DLSS-G plugin loaded?)")?;
        let vp = ViewportHandle::new(viewport);
        ck("slDLSSGSetOptions", unsafe { f(&vp, o) })
    }
    pub fn dlssg_state(&self, viewport: u32, o: Option<&DlssgOptions>) -> Result<DlssgState> {
        let f = self.f.dlssg_get_state.context("slDLSSGGetState is not available")?;
        let vp = ViewportHandle::new(viewport);
        let mut s = DlssgState::new();
        ck("slDLSSGGetState", unsafe { f(&vp, &mut s, o.map_or(std::ptr::null(), |x| x as *const _)) })?;
        Ok(s)
    }
    pub fn pcl_marker(&self, marker: u32, frame: *mut FrameToken) {
        if let Some(f) = self.f.pcl_set_marker {
            let _ = unsafe { f(marker, frame) };
        }
    }
    pub fn reflex_sleep(&self, frame: *mut FrameToken) {
        if let Some(f) = self.f.reflex_sleep {
            let _ = unsafe { f(frame) };
        }
    }
    pub fn reflex_set_options(&self, o: &ReflexOptions) -> Result<()> {
        let f = self.f.reflex_set_options.context("slReflexSetOptions is not available")?;
        ck("slReflexSetOptions", unsafe { f(o) })
    }

    pub fn shutdown(&mut self) {
        if self.initialised {
            let _ = unsafe { (self.shutdown)() };
            self.initialised = false;
        }
    }
}

impl Drop for Sl {
    fn drop(&mut self) {
        self.shutdown();
        // The interposer stays loaded on purpose: D3D objects created through it may outlive this struct, and unloading
        // a DLL that proxies live COM objects crashes.
        let _ = &self.lib;
    }
}
