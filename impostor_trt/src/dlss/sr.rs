//! DLSS Super Resolution runner: one `Viewport` per upscaled image (per object in scene mode), each with its own temporal history.
//! Windows only. The renderer (CUDA) writes DLSS' inputs into the viewport's shared buffers, calls `upscale`, and reads the result
//! from `io().color_out`; everything in between (copy -> textures, Streamline tags/constants/evaluate, copy back) happens on the
//! D3D12 queue and is ordered against CUDA with a shared fence, never on the CPU.
//!
//! Frame protocol, per rendered frame:
//!   1. `new_frame()`                         once (Streamline frame token, advances the frame index)
//!   2. `begin(id, render, out)`              per viewport: (re)creates it if the sizes changed, returns the sub-pixel jitter the
//!                                            CUDA renderer MUST apply to that sprite's camera this frame
//!   3. CUDA writes io(id).color_in / depth_in / mvec_in on `stream`
//!   4. `upscale(id, stream, cam, reset)`     result lands in io(id).color_out, ordered on `stream`
//!
//! Buffer formats (rows padded to 256 B, see `interop::row_pitch`):
//!   color_in  RGBA16F  straight (non-premultiplied) colour in 0..1 + sprite alpha
//!   depth_in  R32F     hardware depth, 0 = near, 1 = far, background = 1
//!   mvec_in   RG32F    pixels (render grid), previous - current, jitter NOT included
//!   color_out RGBA16F  upscaled colour + alpha
use super::abi::*;
use super::d3d::Dx;
use super::interop::{row_pitch, SharedBuffer, SharedFence};
use super::math::{build_constants, jitter, jitter_phases, Cam, Conv};
use super::sl::Sl;
use anyhow::{bail, Context, Result};
use cudarc::driver::sys::{CUdeviceptr, CUstream};
use std::collections::HashMap;
use std::mem::ManuallyDrop;
use windows::core::{Interface, PCWSTR};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject, INFINITE};

const F_COLOR: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const F_DEPTH: DXGI_FORMAT = DXGI_FORMAT_R32_FLOAT;
const F_MVEC: DXGI_FORMAT = DXGI_FORMAT_R32G32_FLOAT;
const BPP_COLOR: u32 = 8;
const BPP_DEPTH: u32 = 4;
const BPP_MVEC: u32 = 8;
const RING: usize = 16;

/// device pointers + row pitches (bytes) of one viewport's exchange buffers
#[derive(Clone, Copy, Debug)]
pub struct SrIo {
    pub render: u32,
    pub out: u32,
    pub color_in: CUdeviceptr,
    pub pitch_color_in: u32,
    pub depth_in: CUdeviceptr,
    pub pitch_depth_in: u32,
    pub mvec_in: CUdeviceptr,
    pub pitch_mvec_in: u32,
    pub color_out: CUdeviceptr,
    pub pitch_color_out: u32,
}

struct Tex {
    res: ID3D12Resource,
    state: D3D12_RESOURCE_STATES,
}

struct Viewport {
    render: u32,
    out: u32,
    mode: u32,
    color_in: SharedBuffer,
    depth_in: SharedBuffer,
    mvec_in: SharedBuffer,
    color_out: SharedBuffer,
    t_color: Tex,
    t_depth: Tex,
    t_mvec: Tex,
    t_out: Tex,
    prev: Option<Cam>,
    frames: u32,
    jitter: (f32, f32),
    fresh: bool,
}

pub struct SrSession {
    // declaration order = drop order: resources first, device/SL last
    vps: HashMap<u32, Viewport>,
    list: ID3D12GraphicsCommandList,
    allocs: Vec<(ID3D12CommandAllocator, u64)>,
    fence: SharedFence,
    fence_value: u64,
    event: HANDLE,
    frame: u32,
    /// number of `upscale` calls so far: picks the command allocator (a frame may upscale several viewports)
    calls: usize,
    token: *mut FrameToken,
    pub conv: Conv,
    pub near: f64,
    pub far: f64,
    pub dx: Dx,
    pub sl: Sl,
}

fn transition(res: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // bitwise copy, no AddRef: the barrier only lives for the duration of the call
                pResource: unsafe { std::mem::transmute_copy(res) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

fn buf_loc(buf: &ID3D12Resource, fmt: DXGI_FORMAT, w: u32, h: u32, pitch: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(buf) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: fmt, Width: w, Height: h, Depth: 1, RowPitch: pitch },
            },
        },
    }
}
fn tex_loc(tex: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(tex) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    }
}

fn make_tex(dev: &ID3D12Device, w: u32, h: u32, fmt: DXGI_FORMAT, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES, name: &str) -> Result<Tex> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: w as u64,
        Height: h,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: flags,
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut res: Option<ID3D12Resource> = None;
    unsafe { dev.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut res) }.with_context(|| format!("create texture {name} {w}x{h}"))?;
    let res = res.context("no resource")?;
    let wname: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    unsafe { res.SetName(PCWSTR(wname.as_ptr())).ok() };
    Ok(Tex { res, state })
}

/// the DLSS quality preset whose render-size range contains `render` for this output size, the closest to its optimum
pub fn pick_mode(sl: &Sl, render: u32, out: u32) -> Result<u32> {
    let mut best: Option<(u32, u32)> = None; // (distance to optimum, mode)
    for mode in [DLSS_DLAA, DLSS_MAX_QUALITY, DLSS_BALANCED, DLSS_MAX_PERFORMANCE, DLSS_ULTRA_PERFORMANCE] {
        let mut o = DlssOptions::new();
        o.mode = mode;
        o.output_width = out;
        o.output_height = out;
        let Ok(s) = sl.dlss_optimal_settings(&o) else { continue };
        if (s.render_width_min..=s.render_width_max).contains(&render) {
            let d = s.optimal_render_width.abs_diff(render);
            if best.map_or(true, |b| d < b.0) {
                best = Some((d, mode));
            }
        }
    }
    best.map(|b| b.1).with_context(|| format!("no DLSS mode accepts a {render} px render size for a {out} px output"))
}

impl SrSession {
    pub fn new(sl: Sl, dx: Dx) -> Result<Self> {
        let dev = &dx.device;
        let fence = SharedFence::new(dev)?;
        let mut allocs = Vec::new();
        for _ in 0..RING {
            let a: ID3D12CommandAllocator = unsafe { dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.context("CreateCommandAllocator")?;
            allocs.push((a, 0u64));
        }
        let list: ID3D12GraphicsCommandList =
            unsafe { dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocs[0].0, None::<&ID3D12PipelineState>) }.context("CreateCommandList")?;
        unsafe { list.Close() }?;
        let event = unsafe { CreateEventW(None, false, false, PCWSTR::null()) }.context("CreateEvent")?;
        Ok(Self {
            vps: HashMap::new(),
            list,
            allocs,
            fence,
            fence_value: 0,
            event,
            frame: 0,
            calls: 0,
            token: std::ptr::null_mut(),
            conv: Conv::default(),
            near: 0.05,
            far: 20.0,
            dx,
            sl,
        })
    }

    /// Starts a new rendered frame (all viewports of one frame share the Streamline frame token).
    pub fn new_frame(&mut self) -> Result<()> {
        self.frame = self.frame.wrapping_add(1);
        self.token = self.sl.frame_token(self.frame)?;
        Ok(())
    }

    /// Does `begin(id, render, out)` have to re-create the viewport (it exists with other sizes)? The caller must then make sure the
    /// GPU is done with the old buffers (CUDA stream synchronised) before calling it.
    pub fn needs_rebuild(&self, id: u32, render: u32, out: u32) -> bool {
        self.vps.get(&id).map_or(false, |v| v.render != render || v.out != out)
    }

    /// The sprite camera `upscale` last used for viewport `id` (the previous frame's camera while a frame is being built).
    pub fn prev_cam(&self, id: u32) -> Option<Cam> {
        self.vps.get(&id).and_then(|v| v.prev)
    }

    /// Creates (or re-creates after a size change) viewport `id` and returns the jitter (render pixels) to render this frame with.
    pub fn begin(&mut self, id: u32, render: u32, out: u32) -> Result<(f32, f32)> {
        let stale = self.vps.get(&id).map_or(true, |v| v.render != render || v.out != out);
        if stale {
            if self.vps.contains_key(&id) {
                self.wait_cpu(self.fence_value)?; // the D3D12 queue may still be using the old buffers
            }
            self.vps.remove(&id);
            self.sl.free_viewport(FEATURE_DLSS, id);
            let mode = pick_mode(&self.sl, render, out)?;
            let mut o = DlssOptions::new();
            o.mode = mode;
            o.output_width = out;
            o.output_height = out;
            o.color_buffers_hdr = B_FALSE; // our colours are display-referred 0..1
            o.use_auto_exposure = B_TRUE; // so no exposure texture is needed
            o.alpha_upscaling_enabled = B_TRUE; // sprites are cut-outs: the alpha channel is upscaled with the colour
            self.sl.dlss_set_options(id, &o)?;
            let dev = &self.dx.device;
            let (pc, pd, pm, po) = (row_pitch(render, BPP_COLOR), row_pitch(render, BPP_DEPTH), row_pitch(render, BPP_MVEC), row_pitch(out, BPP_COLOR));
            let vp = Viewport {
                render,
                out,
                mode,
                color_in: SharedBuffer::new(dev, pc as u64 * render as u64)?,
                depth_in: SharedBuffer::new(dev, pd as u64 * render as u64)?,
                mvec_in: SharedBuffer::new(dev, pm as u64 * render as u64)?,
                color_out: SharedBuffer::new(dev, po as u64 * out as u64)?,
                t_color: make_tex(dev, render, render, F_COLOR, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "sr color in")?,
                t_depth: make_tex(dev, render, render, F_DEPTH, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "sr depth")?,
                t_mvec: make_tex(dev, render, render, F_MVEC, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, "sr mvec")?,
                t_out: make_tex(dev, out, out, F_COLOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "sr color out")?,
                prev: None,
                frames: 0,
                jitter: (0.0, 0.0),
                fresh: true,
            };
            self.vps.insert(id, vp);
        }
        let vp = self.vps.get_mut(&id).unwrap();
        let phases = jitter_phases(vp.render, vp.out);
        vp.jitter = jitter(vp.frames, phases);
        Ok(vp.jitter)
    }

    pub fn io(&self, id: u32) -> Option<SrIo> {
        self.vps.get(&id).map(|v| SrIo {
            render: v.render,
            out: v.out,
            color_in: v.color_in.dptr,
            pitch_color_in: row_pitch(v.render, BPP_COLOR),
            depth_in: v.depth_in.dptr,
            pitch_depth_in: row_pitch(v.render, BPP_DEPTH),
            mvec_in: v.mvec_in.dptr,
            pitch_mvec_in: row_pitch(v.render, BPP_MVEC),
            color_out: v.color_out.dptr,
            pitch_color_out: row_pitch(v.out, BPP_COLOR),
        })
    }

    pub fn mode(&self, id: u32) -> Option<u32> {
        self.vps.get(&id).map(|v| v.mode)
    }

    /// Frees viewports that were not used this frame (an object that left the SR set), so their VRAM goes back.
    pub fn retain(&mut self, keep: &[u32]) {
        let drop: Vec<u32> = self.vps.keys().copied().filter(|k| !keep.contains(k)).collect();
        if !drop.is_empty() {
            let _ = self.wait_cpu(self.fence_value);
        }
        for k in drop {
            self.vps.remove(&k);
            self.sl.free_viewport(FEATURE_DLSS, k);
        }
    }

    fn wait_cpu(&self, value: u64) -> Result<()> {
        unsafe {
            if self.fence.fence.GetCompletedValue() < value {
                self.fence.fence.SetEventOnCompletion(value, self.event)?;
                WaitForSingleObject(self.event, INFINITE);
            }
        }
        Ok(())
    }

    /// Runs DLSS on viewport `id`. The inputs must already be written (on `stream`); the output is ready on `stream` afterwards.
    /// `cam` = the sprite camera of THIS frame (the one `begin`'s jitter was applied to); `reset` = discard history (asset swap, teleport...).
    pub fn upscale(&mut self, id: u32, stream: CUstream, cam: Cam, reset: bool) -> Result<()> {
        if self.token.is_null() {
            bail!("SrSession::new_frame() must be called before upscale()");
        }
        let (near, far, conv) = (self.near, self.far, self.conv);
        let token = self.token;
        let slot = self.calls % RING;
        self.calls += 1;
        // GPU must be done with this allocator's previous use before we reset it
        self.wait_cpu(self.allocs[slot].1)?;
        let v_in = self.fence_value + 1;
        let v_out = self.fence_value + 2;
        self.fence_value = v_out;
        self.allocs[slot].1 = v_out;

        let vp = self.vps.get_mut(&id).with_context(|| format!("viewport {id} was not created with begin()"))?;
        // 1. CUDA -> D3D12: inputs are written, tell the queue
        self.fence.cuda_signal(stream, v_in)?;

        let alloc = &self.allocs[slot].0;
        let list = &self.list;
        unsafe {
            alloc.Reset()?;
            list.Reset(alloc, None::<&ID3D12PipelineState>)?;
            // shared buffers are in COMMON (implicitly promoted to COPY_SOURCE/DEST); textures: SRV -> COPY_DEST -> copy -> SRV
            let ins = [(&mut vp.t_color, &vp.color_in, F_COLOR, BPP_COLOR), (&mut vp.t_depth, &vp.depth_in, F_DEPTH, BPP_DEPTH), (&mut vp.t_mvec, &vp.mvec_in, F_MVEC, BPP_MVEC)];
            let to_dst: Vec<_> = ins.iter().map(|(t, _, _, _)| transition(&t.res, t.state, D3D12_RESOURCE_STATE_COPY_DEST)).collect();
            list.ResourceBarrier(&to_dst);
            for (t, b, fmt, bpp) in ins.iter() {
                let src = buf_loc(&b.resource, *fmt, vp.render, vp.render, row_pitch(vp.render, *bpp));
                let dst = tex_loc(&t.res);
                list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            }
            let to_srv: Vec<_> = ins.iter().map(|(t, _, _, _)| transition(&t.res, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)).collect();
            list.ResourceBarrier(&to_srv);
        }
        // (states are back to NON_PIXEL_SHADER_RESOURCE after the round trip above)

        // 2. Streamline: constants, tags, evaluate
        let c = build_constants(&cam, &vp.prev.unwrap_or(cam), vp.render, near, far, vp.jitter, reset || vp.fresh, &conv);
        self.sl.set_constants(&c, token, id)?;
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32;
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32;
        let r = vp.render;
        let mut res_depth = Resource::tex2d(vp.t_depth.res.as_raw(), srv, r, r, F_DEPTH.0 as u32);
        let mut res_mvec = Resource::tex2d(vp.t_mvec.res.as_raw(), srv, r, r, F_MVEC.0 as u32);
        let mut res_color = Resource::tex2d(vp.t_color.res.as_raw(), srv, r, r, F_COLOR.0 as u32);
        let mut res_out = Resource::tex2d(vp.t_out.res.as_raw(), uav, vp.out, vp.out, F_COLOR.0 as u32);
        let ext_in = Extent { top: 0, left: 0, width: r, height: r };
        let ext_out = Extent { top: 0, left: 0, width: vp.out, height: vp.out };
        let tags = [
            ResourceTag::new(&mut res_depth, BUF_DEPTH, LIFE_VALID_UNTIL_EVALUATE, ext_in),
            ResourceTag::new(&mut res_mvec, BUF_MOTION_VECTORS, LIFE_VALID_UNTIL_EVALUATE, ext_in),
            ResourceTag::new(&mut res_color, BUF_SCALING_INPUT_COLOR, LIFE_VALID_UNTIL_EVALUATE, ext_in),
            ResourceTag::new(&mut res_out, BUF_SCALING_OUTPUT_COLOR, LIFE_VALID_UNTIL_EVALUATE, ext_out),
        ];
        self.sl.set_tags(token, id, &tags, list.as_raw())?;
        self.sl.evaluate(FEATURE_DLSS, token, id, list.as_raw())?;

        // 3. result -> shared output buffer (the output texture is expected back in UAV state after evaluate)
        unsafe {
            list.ResourceBarrier(&[transition(&vp.t_out.res, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let src = tex_loc(&vp.t_out.res);
            let dst = buf_loc(&vp.color_out.resource, F_COLOR, vp.out, vp.out, row_pitch(vp.out, BPP_COLOR));
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            list.ResourceBarrier(&[transition(&vp.t_out.res, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            list.Close()?;
            self.dx.queue.Wait(&self.fence.fence, v_in)?;
            self.dx.queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
            self.dx.queue.Signal(&self.fence.fence, v_out)?;
        }
        // 4. D3D12 -> CUDA: the stream continues once DLSS is done
        self.fence.cuda_wait(stream, v_out)?;
        vp.prev = Some(cam);
        vp.frames = vp.frames.wrapping_add(1);
        vp.fresh = false;
        Ok(())
    }
}

impl Drop for SrSession {
    fn drop(&mut self) {
        // let the GPU finish before the resources go away, then shut Streamline down while the device is still alive
        let _ = self.wait_cpu(self.fence_value);
        self.vps.clear();
        self.sl.shutdown();
    }
}
