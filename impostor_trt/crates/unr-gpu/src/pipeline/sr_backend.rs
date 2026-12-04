//! The renderer's side of DLSS Super Resolution: a small facade over `dlss::sr` that the scene renderer (`scene_gpu.rs`) drives.
//!
//! Per rendered scene frame the renderer does, for every object that uses SR:
//!   1. `begin_frame()`                    once
//!   2. `begin_object(..)`                 per object: creates / re-uses its DLSS viewport, returns the sub-pixel jitter the object's
//!                                         sprite camera must be rendered with, the exchange buffers, and the parameter block for
//!                                         `k_sr_pack` (current + previous sprite camera, depth / motion conventions)
//!   3. network pass + `k_sr_pack`         (CUDA, same stream)
//!   4. `upscale(id, stream)`              DLSS, ordered against CUDA with the shared fence
//!   5. `k_sprite_sr`                      composites the upscaled colour
//!   6. `end_frame()`                      frees viewports that have been idle for a while
//!
//! Without Windows or without `--features dlss` this is a stub whose `create` fails with an explanation, so the renderer needs no
//! `cfg`s of its own.

/// floats of the per-object parameter block `k_sr_pack` reads (see kernels.cu)
pub const SR_STRIDE: usize = 32;

/// device pointers + row pitches (bytes) of one viewport's exchange buffers
#[derive(Clone, Copy, Debug)]
pub struct SrBuffers {
    pub color_in: u64,
    pub depth_in: u64,
    pub mvec_in: u64,
    pub color_out: u64,
    pub pitch_color_in: u32,
    pub pitch_depth_in: u32,
    pub pitch_mvec_in: u32,
    pub pitch_color_out: u32,
}

/// what `begin_object` hands the renderer
pub struct SrBegin {
    /// sub-pixel offset (render pixels) the sprite camera must sample with this frame
    pub jitter: (f32, f32),
    pub bufs: SrBuffers,
    /// parameter block for `k_sr_pack`
    pub block: [f32; SR_STRIDE],
}

#[cfg(all(feature = "dlss", windows))]
pub use real::SrRuntime;
#[cfg(not(all(feature = "dlss", windows)))]
pub use stub::SrRuntime;

#[cfg(all(feature = "dlss", windows))]
mod real {
    use super::{SrBegin, SrBuffers, SR_STRIDE};
    use crate::dlss::abi::{result_name, FEATURE_DLSS, SL_OK};
    use crate::dlss::d3d::{cuda_luid, Dx};
    use crate::dlss::math::Cam;
    use crate::dlss::sl::{locate_dir, InitCfg, Sl};
    use crate::dlss::sr::SrSession;
    use anyhow::{bail, Context, Result};
    use cudarc::driver::sys::CUstream;
    use std::collections::HashMap;
    use std::path::Path;

    /// a viewport that was not used for this many rendered frames is freed (its VRAM goes back)
    const IDLE_FRAMES: u64 = 90;
    /// far plane of the depth DLSS sees (the scene draws up to `scene::MAX_DRAW_DIST` = 120 m)
    const FAR: f64 = 150.0;
    const NEAR: f64 = 0.05;

    pub struct SrRuntime {
        ses: SrSession,
        /// rendered frames so far (counted by `begin_frame`)
        frame: u64,
        /// viewport id -> (key of the object that last used it, frame it was last used in)
        used: HashMap<u32, (u64, u64)>,
        /// viewport id -> (sprite camera of this frame, discard history)
        pending: HashMap<u32, (Cam, bool)>,
        gpu: String,
        broken: bool,
    }

    impl SrRuntime {
        /// Loads Streamline, checks that this GPU supports Super Resolution, creates the D3D12 device on the CUDA GPU.
        /// The CUDA context of the renderer must be current on this thread.
        pub fn create(sl_dir: Option<&Path>, cuda_ordinal: usize) -> Result<Self> {
            let luid = cuda_luid(cuda_ordinal)?;
            let dir = locate_dir(sl_dir)?;
            let mut sl = Sl::load(&dir)?;
            sl.init(&InitCfg { app_id: 0, features: vec![FEATURE_DLSS], verbose: true, show_console: false, log_dir: None })?;
            sl.resolve_feature_functions();
            let r = sl.feature_supported(FEATURE_DLSS, luid);
            if r != SL_OK {
                bail!("Streamline says DLSS Super Resolution is not supported: {} ({r}). Streamline's own messages are on the console (lines starting with [sl ...]); `Check this machine` runs the same check in a separate process", result_name(r));
            }
            let dx = Dx::create(&sl, luid)?;
            // Streamline initialises a plugin's entry points once it has the D3D12 device (slSetD3DDevice, inside Dx::create), so look
            // them up again now; the first lookup, before the device existed, may have come back empty
            sl.resolve_feature_functions();
            if !sl.has_dlss() {
                bail!("Streamline accepted DLSS but did not hand out its functions even with the D3D12 device set (sl.dlss.dll / nvngx_dlss.dll next to sl.interposer.dll?); see the [sl ...] lines on the console");
            }
            let gpu = dx.adapter_name.clone();
            let mut ses = SrSession::new(sl, dx)?;
            ses.near = NEAR;
            ses.far = FAR;
            Ok(Self { ses, frame: 0, used: HashMap::new(), pending: HashMap::new(), gpu, broken: false })
        }

        pub fn gpu_name(&self) -> &str {
            &self.gpu
        }

        pub fn begin_frame(&mut self) -> Result<()> {
            if self.broken {
                bail!("DLSS was switched off after an earlier error");
            }
            self.frame += 1;
            self.pending.clear();
            self.ses.new_frame()
        }

        /// Would `begin_object` re-create the viewport? The caller synchronises its CUDA stream first (the old buffers may still be read).
        pub fn needs_rebuild(&self, id: u32, render: u32, out: u32) -> bool {
            self.ses.needs_rebuild(id, render, out)
        }

        /// `id` = viewport id (stable per object), `key` = identity of the object (a different one under the same id resets the history),
        /// `render` / `out` = render and output size (square), `pos` / `rot` / `ht` = this frame's UNJITTERED sprite camera in world space
        /// (eye position, row-major axes with the camera x / y / z axes as columns, half extent of the real window in tangent units),
        /// `scale` = metres per R, `dshift` = D - D' in R units (see `k_sprite`).
        #[allow(clippy::too_many_arguments)]
        pub fn begin_object(&mut self, id: u32, key: u64, render: u32, out: u32, pos: [f64; 3], rot: [f64; 9], ht: f64, scale: f64, dshift: f64) -> Result<SrBegin> {
            if self.broken {
                bail!("DLSS was switched off after an earlier error");
            }
            let cam = Cam { pos, rot, ht };
            let jitter = self.ses.begin(id, render, out)?;
            let io = self.ses.io(id).context("DLSS viewport missing right after begin")?;
            let prev = self.ses.prev_cam(id);
            let reset = match self.used.get(&id) {
                Some(&(k, f)) => k != key || f + 1 != self.frame,
                None => true,
            };
            self.used.insert(id, (key, self.frame));
            self.pending.insert(id, (cam, reset));

            let p = prev.unwrap_or(cam);
            let mut b = [0f32; SR_STRIDE];
            for (o, c) in [(0usize, &cam), (13usize, &p)] {
                let (r, u, f) = (c.right(), c.up(), c.fwd());
                for i in 0..3 {
                    b[o + i] = c.pos[i] as f32;
                    b[o + 3 + i] = r[i] as f32;
                    b[o + 6 + i] = u[i] as f32;
                    b[o + 9 + i] = f[i] as f32;
                }
                b[o + 12] = c.ht as f32;
            }
            b[26] = scale as f32;
            b[27] = dshift as f32;
            b[28] = self.ses.near as f32;
            b[29] = self.ses.far as f32;
            b[30] = if prev.is_some() { 1.0 } else { 0.0 };
            b[31] = if self.ses.conv.mv_prev_minus_cur { 1.0 } else { -1.0 };
            Ok(SrBegin {
                jitter,
                bufs: SrBuffers {
                    color_in: io.color_in,
                    depth_in: io.depth_in,
                    mvec_in: io.mvec_in,
                    color_out: io.color_out,
                    pitch_color_in: io.pitch_color_in,
                    pitch_depth_in: io.pitch_depth_in,
                    pitch_mvec_in: io.pitch_mvec_in,
                    pitch_color_out: io.pitch_color_out,
                },
                block: b,
            })
        }

        /// Runs DLSS on viewport `id` (its inputs were written on `stream`); the result is ready on `stream` afterwards.
        pub fn upscale(&mut self, id: u32, stream: CUstream) -> Result<()> {
            let (cam, reset) = self.pending.remove(&id).with_context(|| format!("viewport {id} was not started with begin_object"))?;
            let r = self.ses.upscale(id, stream, cam, reset);
            if r.is_err() {
                // the command list / fences may be in an unknown state: do not risk the next frame
                self.broken = true;
            }
            r
        }

        pub fn end_frame(&mut self) {
            let frame = self.frame;
            let keep: Vec<u32> = self.used.iter().filter(|(_, (_, f))| frame.saturating_sub(*f) < IDLE_FRAMES).map(|(k, _)| *k).collect();
            self.used.retain(|k, _| keep.contains(k));
            self.ses.retain(&keep);
        }
    }
}

#[cfg(not(all(feature = "dlss", windows)))]
mod stub {
    use super::SrBegin;
    use anyhow::Result;
    use cudarc::driver::sys::CUstream;
    use std::path::Path;

    /// This build has no DLSS support: `create` always fails, so the renderer never holds one.
    pub struct SrRuntime;

    #[allow(dead_code)]
    impl SrRuntime {
        pub fn create(_sl_dir: Option<&Path>, _cuda_ordinal: usize) -> Result<Self> {
            anyhow::bail!("this build has no DLSS support (rebuild on Windows with `--features dlss`)")
        }
        pub fn gpu_name(&self) -> &str {
            ""
        }
        pub fn begin_frame(&mut self) -> Result<()> {
            Ok(())
        }
        pub fn needs_rebuild(&self, _id: u32, _render: u32, _out: u32) -> bool {
            false
        }
        #[allow(clippy::too_many_arguments)]
        pub fn begin_object(&mut self, _id: u32, _key: u64, _render: u32, _out: u32, _pos: [f64; 3], _rot: [f64; 9], _ht: f64, _scale: f64, _dshift: f64) -> Result<SrBegin> {
            anyhow::bail!("this build has no DLSS support")
        }
        pub fn upscale(&mut self, _id: u32, _stream: CUstream) -> Result<()> {
            anyhow::bail!("this build has no DLSS support")
        }
        pub fn end_frame(&mut self) {}
    }
}
