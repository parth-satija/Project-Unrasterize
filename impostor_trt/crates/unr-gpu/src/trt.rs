//! Safe wrapper over the C shim in csrc/trt_shim.cpp.
use anyhow::{anyhow, bail, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::Path;

#[repr(C)]
pub struct RawEngine {
    _p: [u8; 0],
}

extern "C" {
    fn trt_build3(onnx: *const c_char, engine: *const c_char, opt_level: c_int, workspace_mb: usize, res_min: c_int, res_opt: c_int, res_max: c_int, progress: Option<ProgressCb>, user: *mut c_void, err: *mut c_char, err_len: usize) -> c_int;
    fn trt_is_dynamic(e: *mut RawEngine) -> c_int;
    fn trt_res_range(e: *mut RawEngine, lo: *mut c_int, hi: *mut c_int) -> c_int;
    fn trt_set_res(e: *mut RawEngine, res: c_int) -> c_int;
    fn trt_version() -> c_int;
    fn trt_load(engine: *const c_char, err: *mut c_char, err_len: usize) -> *mut RawEngine;
    fn trt_num_io(e: *mut RawEngine) -> c_int;
    fn trt_io_desc(e: *mut RawEngine, i: c_int, name: *mut c_char, name_len: usize, is_input: *mut c_int, dtype: *mut c_int, nd: *mut c_int, dims: *mut i64) -> c_int;
    fn trt_set_addr(e: *mut RawEngine, name: *const c_char, ptr: *mut c_void) -> c_int;
    fn trt_enqueue(e: *mut RawEngine, stream: *mut c_void) -> c_int;
    fn trt_free(e: *mut RawEngine);
}

fn err_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
}

fn cpath(p: &Path) -> Result<CString> {
    CString::new(p.to_string_lossy().as_bytes()).map_err(|_| anyhow!("path contains NUL"))
}

/// ONNX -> TensorRT plan (strongly typed: precision comes from the ONNX types).
pub fn build(onnx: &Path, engine: &Path, opt_level: i32, workspace_mb: usize) -> Result<()> {
    build_with_progress(onnx, engine, opt_level, workspace_mb, &mut |_, _, _| true)
}

type ProgressCb = unsafe extern "C" fn(*const c_char, c_int, c_int, *mut c_void) -> c_int;
type ProgressFn<'a> = &'a mut dyn FnMut(&str, i32, i32) -> bool;

unsafe extern "C" fn trampoline(phase: *const c_char, step: c_int, n: c_int, user: *mut c_void) -> c_int {
    let f = &mut *(user as *mut ProgressFn);
    let name = if phase.is_null() { "" } else { CStr::from_ptr(phase).to_str().unwrap_or("") };
    if f(name, step, n) { 0 } else { 1 }
}

/// Like `build`, with a progress callback `(phase, step, steps) -> keep_going` (return false to cancel).
pub fn build_with_progress(onnx: &Path, engine: &Path, opt_level: i32, workspace_mb: usize, on_progress: ProgressFn) -> Result<()> {
    build_ranged(onnx, engine, opt_level, workspace_mb, (0, 0, 0), on_progress)
}

/// Builds an engine whose square target resolution is DYNAMIC: `range` = (min, opt, max). The ONNX must come from
/// `tools/export_onnx.py --dynamic`. One engine then serves every resolution in the range (see `Engine::bind_res`).
pub fn build_dynamic_with_progress(onnx: &Path, engine: &Path, opt_level: i32, workspace_mb: usize, range: (i32, i32, i32), on_progress: ProgressFn) -> Result<()> {
    build_ranged(onnx, engine, opt_level, workspace_mb, range, on_progress)
}

fn build_ranged(onnx: &Path, engine: &Path, opt_level: i32, workspace_mb: usize, range: (i32, i32, i32), on_progress: ProgressFn) -> Result<()> {
    let (o, e) = (cpath(onnx)?, cpath(engine)?);
    let mut err = [0 as c_char; 4096];
    let mut fref: ProgressFn = on_progress;
    let user = &mut fref as *mut ProgressFn as *mut c_void;
    let rc = unsafe { trt_build3(o.as_ptr(), e.as_ptr(), opt_level, workspace_mb, range.0, range.1, range.2, Some(trampoline), user, err.as_mut_ptr(), err.len()) };
    if rc == 7 {
        bail!("cancelled");
    }
    if rc != 0 {
        bail!("TensorRT build failed (code {rc}): {}", err_string(&err));
    }
    Ok(())
}

/// Runtime TensorRT version, e.g. 100900 (used to detect engines built by another version).
pub fn version() -> i32 {
    unsafe { trt_version() }
}

#[derive(Debug, Clone)]
pub struct IoDesc {
    pub name: String,
    #[allow(dead_code)]
    pub is_input: bool,
    /// TensorRT DataType: 0 float, 1 half, 3 int32, ...
    pub dtype: i32,
    pub dims: Vec<i64>,
}

pub struct Engine {
    raw: *mut RawEngine,
    pub io: Vec<IoDesc>,
    /// the network also produces a `depth` output (texture/geometry models)
    pub has_depth: bool,
    /// built from a --dynamic ONNX: the target resolution is bound at run time with `bind_res`
    pub dynamic: bool,
    /// (smallest, largest) target resolution of the optimisation profile (dynamic engines only)
    pub res_range: (usize, usize),
}

// The engine is only ever used from the thread that owns the pipeline.
unsafe impl Send for Engine {}

impl Engine {
    pub fn load(path: &Path) -> Result<Self> {
        let p = cpath(path)?;
        let mut err = [0 as c_char; 4096];
        let raw = unsafe { trt_load(p.as_ptr(), err.as_mut_ptr(), err.len()) };
        if raw.is_null() {
            bail!("cannot load engine {}: {}", path.display(), err_string(&err));
        }
        let n = unsafe { trt_num_io(raw) };
        let mut io = Vec::new();
        for i in 0..n {
            let mut name = [0 as c_char; 256];
            let (mut inp, mut dt, mut nd) = (0, 0, 0);
            let mut dims = [0i64; 8];
            let rc = unsafe { trt_io_desc(raw, i, name.as_mut_ptr(), name.len(), &mut inp, &mut dt, &mut nd, dims.as_mut_ptr()) };
            if rc != 0 {
                bail!("trt_io_desc({i}) failed");
            }
            io.push(IoDesc { name: err_string(&name), is_input: inp != 0, dtype: dt, dims: dims[..nd as usize].to_vec() });
        }
        let has_depth = io.iter().any(|d| d.name == "depth" && !d.is_input);
        let dynamic = unsafe { trt_is_dynamic(raw) } != 0;
        let (mut lo, mut hi): (c_int, c_int) = (0, 0);
        if dynamic && unsafe { trt_res_range(raw, &mut lo, &mut hi) } != 0 {
            unsafe { trt_free(raw) };
            bail!("{}: dynamic engine without an optimisation profile range", path.display());
        }
        Ok(Self { raw, io, has_depth, dynamic, res_range: (lo.max(0) as usize, hi.max(0) as usize) })
    }

    pub fn find(&self, name: &str) -> Result<&IoDesc> {
        self.io.iter().find(|d| d.name == name).ok_or_else(|| {
            let have: Vec<_> = self.io.iter().map(|d| d.name.as_str()).collect();
            anyhow!("engine has no tensor '{name}' (it has {have:?}); re-export with tools/export_onnx.py")
        })
    }

    /// Binds a device pointer to a named I/O tensor.
    pub fn set_addr(&self, name: &str, ptr: u64) -> Result<()> {
        let c = CString::new(name)?;
        if unsafe { trt_set_addr(self.raw, c.as_ptr(), ptr as *mut c_void) } != 0 {
            bail!("setTensorAddress('{name}') failed");
        }
        Ok(())
    }

    pub fn enqueue(&self, stream: *mut c_void) -> Result<()> {
        if unsafe { trt_enqueue(self.raw, stream) } != 0 {
            bail!("enqueueV3 failed (see [TensorRT] messages)");
        }
        Ok(())
    }

    /// Binds the dynamic input dimensions to the square target resolution `res` (no-op for static engines, and when `res` is
    /// already bound). Host-side only, so it can be called per object per frame and while a CUDA graph is being captured.
    pub fn bind_res(&self, res: usize) -> Result<()> {
        if !self.dynamic {
            return Ok(());
        }
        if res < self.res_range.0 || res > self.res_range.1 {
            bail!("{res}px is outside the {}..={}px this dynamic engine was built for", self.res_range.0, self.res_range.1);
        }
        match unsafe { trt_set_res(self.raw, res as c_int) } {
            0 => Ok(()),
            rc => bail!("setInputShape for {res}px failed (code {rc}; see [TensorRT] messages)"),
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { trt_free(self.raw) }
    }
}
