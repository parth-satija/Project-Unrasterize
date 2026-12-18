//! Fu9 silmask on the GPU (`train_silmask.py`, arch "fu9"): a small U-Net that corrects the outline of the warped mask.
//!
//! Per frame:
//!   1. the shared stages clear and splat the K source depth maps; here every source layer is then hole-closed on its own;
//!   2. `k_fu9_input` + `k_fu9_blur` build the 7 input channels exactly like `build_x` in the training script:
//!      mask, depth - 2.5, 3 per-source masks, their count / 3, the step 1 baseline (eroded and blurred mask);
//!   3. the TensorRT engine returns logits [1,1,H,H];
//!   4. `k_fu9_draw` draws their level 0 contour on a dark canvas.
use super::{cfg1d, dp};
use crate::trt::Engine;
use anyhow::{anyhow, bail, Result};
use cudarc::driver::{CudaFunction, CudaModule, CudaSlice, CudaStream, PushKernelArg};
use serde::Deserialize;
use std::path::Path;
use std::sync::Arc;

/// input channels of the network
const N_CH: usize = 7;

/// The `fu9` section of `<engine>.meta.json`, written by tools/export_fu9.py.
#[derive(Deserialize, Clone, Debug)]
pub struct Fu9Meta {
    pub erode: usize,
    pub blur: f32,
    pub level: f32,
}

#[allow(dead_code)] // the slices keep the device buffers alive; kernels use the cached raw pointers
pub struct Fu9Gpu {
    meta: Fu9Meta,
    res: usize,
    f_input: CudaFunction,
    f_blur: CudaFunction,
    f_draw: CudaFunction,
    x: CudaSlice<u16>,
    ero: CudaSlice<f32>,
    logits: CudaSlice<u16>,
    p_x: u64,
    p_ero: u64,
    p_logits: u64,
}

impl Fu9Gpu {
    pub fn new(st: &Arc<CudaStream>, module: &Arc<CudaModule>, meta: &Fu9Meta, k: usize, res: usize) -> Result<Self> {
        if k != 3 {
            bail!("Fu9 silmask needs K = 3 source views, the meta file says {k}");
        }
        let f = |name: &str| module.load_function(name).map_err(|e| anyhow!("kernel {name}: {e:?}"));
        let (f_input, f_blur, f_draw) = (f("k_fu9_input")?, f("k_fu9_blur")?, f("k_fu9_draw")?);
        let hw = res * res;
        let x = st.alloc_zeros::<u16>(N_CH * hw)?;
        let ero = st.alloc_zeros::<f32>(hw)?;
        let logits = st.alloc_zeros::<u16>(hw)?;
        let (p_x, p_ero, p_logits) = (dp(&x, st), dp(&ero, st), dp(&logits, st));
        println!("[fu9] Fu9 silmask: {res}px, erode {}, blur {}, level {}", meta.erode, meta.blur, meta.level);
        Ok(Self { meta: meta.clone(), res, f_input, f_blur, f_draw, x, ero, logits, p_x, p_ero, p_logits })
    }

    /// device pointer of the fp16 logits [1,1,res,res] (read by the sharpening kernel)
    pub fn logits_ptr(&self) -> u64 {
        self.p_logits
    }

    pub fn check_and_bind(&self, e: &Engine, path: &Path) -> Result<()> {
        let r = self.res as i64;
        for (name, dims, ptr) in [("x", [1, N_CH as i64, r, r], self.p_x), ("logits", [1, 1, r, r], self.p_logits)] {
            let d = e.find(name)?;
            if d.dims != dims || d.dtype != 1 {
                bail!("engine {} tensor '{name}' is {:?} dtype {} but Fu9 silmask needs {:?} fp16; re-export it", path.display(), d.dims, d.dtype, dims);
            }
            e.set_addr(name, ptr)?;
        }
        Ok(())
    }

    /// Before the network. `zbuf` = the hole-closed z-buffers of the K sources [K][res*res].
    pub fn inputs(&self, st: &Arc<CudaStream>, zbuf: u64, k: usize) -> Result<()> {
        let (kk, w, e, sigma) = (k as i32, self.res as i32, self.meta.erode as i32, self.meta.blur);
        let hw = self.res * self.res;
        {
            let mut b = st.launch_builder(&self.f_input);
            b.arg(&zbuf).arg(&self.p_x).arg(&self.p_ero).arg(&kk).arg(&w).arg(&e);
            unsafe { b.launch(cfg1d(hw, 1))? };
        }
        {
            let mut b = st.launch_builder(&self.f_blur);
            b.arg(&self.p_ero).arg(&self.p_x).arg(&w).arg(&sigma);
            unsafe { b.launch(cfg1d(hw, 1))? };
        }
        Ok(())
    }

    /// After the network: draw into `disp` (tile x tile pixels, 0x00RRGGBB).
    pub fn draw(&self, st: &Arc<CudaStream>, params: u64, depth16: u64, disp: u64, tile: usize) -> Result<()> {
        let (w, t, level) = (self.res as i32, tile as i32, self.meta.level);
        let lw = (tile as f32 / 640.0).max(1.1);
        let mut b = st.launch_builder(&self.f_draw);
        b.arg(&params).arg(&self.p_x).arg(&self.p_logits).arg(&depth16).arg(&disp).arg(&w).arg(&t).arg(&level).arg(&lw);
        unsafe { b.launch(cfg1d(tile * tile, 1))? };
        Ok(())
    }
}
