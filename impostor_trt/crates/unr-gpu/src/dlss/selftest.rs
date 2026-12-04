//! `dlss-selftest`: drives the real CUDA -> D3D12 -> DLSS Super Resolution -> CUDA path with a synthetic object whose ground truth is
//! known exactly, and measures the result. Windows + RTX only. It answers, on YOUR machine and without touching the neural
//! network: does the interop work, does DLSS accept our tags / constants, is the output sane, and does it beat plain bilinear
//! upscaling? With `sweep` it also settles the two conventions Streamline's public docs do not state (motion-vector sign, jitter
//! sign) by measuring all four combinations.
use super::abi::*;
use super::d3d::{cuda_luid, Dx};
use super::math::{depth_ndc, Conv};
use super::sl::{locate_dir, InitCfg, Sl};
use super::sr::SrSession;
use super::synth;
use anyhow::{anyhow, bail, Context, Result};
use cudarc::driver::{sys, CudaContext};
use std::ffi::c_void;
use std::path::PathBuf;

pub struct SelfTestArgs {
    pub sl_dir: Option<PathBuf>,
    pub app_id: u32,
    pub verbose: bool,
    pub cuda_ordinal: usize,
    pub render: u32,
    pub out: u32,
    pub frames: u32,
    pub sweep: bool,
    pub dump: Option<PathBuf>,
}

fn cu(what: &str, r: sys::CUresult) -> Result<()> {
    if r == sys::CUresult::CUDA_SUCCESS { Ok(()) } else { bail!("{what}: {r:?}") }
}

fn f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
}
fn unf16(b: u16) -> f32 {
    half::f16::from_bits(b).to_f32()
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
    if mse <= 1e-12 { 99.0 } else { 10.0 * (1.0 / mse).log10() }
}

const BG: f32 = 0.5;

/// bilinear upscale of a straight-alpha frame, composited over BG at the output size
fn bilinear_over_bg(f: &synth::Frame, out: usize) -> Vec<f32> {
    let n = f.res;
    let mut o = vec![0f32; out * out * 3];
    for y in 0..out {
        for x in 0..out {
            let (sx, sy) = ((x as f32 + 0.5) * n as f32 / out as f32 - 0.5, (y as f32 + 0.5) * n as f32 / out as f32 - 0.5);
            let (x0, y0) = (sx.floor(), sy.floor());
            let (fx, fy) = (sx - x0, sy - y0);
            let mut acc = [0f32; 3];
            let mut cov = 0f32;
            for (dx, dy, w) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
                let (ix, iy) = ((x0 as i64 + dx).clamp(0, n as i64 - 1) as usize, (y0 as i64 + dy).clamp(0, n as i64 - 1) as usize);
                let i = iy * n + ix;
                for k in 0..3 {
                    acc[k] += w * f.rgb[i * 3 + k] * f.alpha[i];
                }
                cov += w * f.alpha[i];
            }
            for k in 0..3 {
                o[(y * out + x) * 3 + k] = acc[k] + BG * (1.0 - cov);
            }
        }
    }
    o
}

fn write_ppm(path: &std::path::Path, rgb: &[f32], res: usize) -> Result<()> {
    let mut b = format!("P6\n{res} {res}\n255\n").into_bytes();
    b.extend(rgb.iter().map(|v| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8));
    std::fs::write(path, b).with_context(|| path.display().to_string())
}

struct Outcome {
    label: String,
    dlss: f64,
    bilinear: f64,
    finite: bool,
    rgb: Vec<f32>,
}

fn run_config(ses: &mut SrSession, stream: sys::CUstream, id: u32, conv: Conv, a: &SelfTestArgs) -> Result<Outcome> {
    ses.conv = conv;
    let (render, out) = (a.render as usize, a.out as usize);
    let (near, far) = (ses.near, ses.far);
    let mut prev = synth::orbit(3.0, 0.0, 0.25, 0.46);
    let mut last_cam = prev;
    let mut last_plain = synth::render(&prev, render, (0.0, 0.0));
    for f in 0..a.frames {
        let cam = synth::orbit(3.0, 0.025 * f as f64, 0.25, 0.46);
        ses.new_frame()?;
        let (jx, jy) = ses.begin(id, a.render, a.out)?;
        let io = ses.io(id).context("viewport missing")?;
        let fr = synth::render(&cam, render, (jx, jy));
        let mv = synth::motion_vectors(&cam, &prev, &fr, &conv);
        // pack into the exchange layouts (rows padded to 256 B)
        let mut color = vec![0u8; io.pitch_color_in as usize * render];
        let mut depth = vec![0u8; io.pitch_depth_in as usize * render];
        let mut mvec = vec![0u8; io.pitch_mvec_in as usize * render];
        for y in 0..render {
            for x in 0..render {
                let i = y * render + x;
                let c = y * io.pitch_color_in as usize + x * 8;
                for (k, v) in [fr.rgb[i * 3], fr.rgb[i * 3 + 1], fr.rgb[i * 3 + 2], fr.alpha[i]].into_iter().enumerate() {
                    color[c + k * 2..c + k * 2 + 2].copy_from_slice(&f16(v).to_le_bytes());
                }
                let d = if fr.alpha[i] > 0.0 { depth_ndc(fr.z[i] as f64, near, far) as f32 } else { 1.0 };
                let o = y * io.pitch_depth_in as usize + x * 4;
                depth[o..o + 4].copy_from_slice(&d.to_le_bytes());
                let m = y * io.pitch_mvec_in as usize + x * 8;
                mvec[m..m + 4].copy_from_slice(&mv[i][0].to_le_bytes());
                mvec[m + 4..m + 8].copy_from_slice(&mv[i][1].to_le_bytes());
            }
        }
        unsafe {
            cu("upload color", sys::cuMemcpyHtoDAsync_v2(io.color_in, color.as_ptr() as *const c_void, color.len(), stream))?;
            cu("upload depth", sys::cuMemcpyHtoDAsync_v2(io.depth_in, depth.as_ptr() as *const c_void, depth.len(), stream))?;
            cu("upload mvec", sys::cuMemcpyHtoDAsync_v2(io.mvec_in, mvec.as_ptr() as *const c_void, mvec.len(), stream))?;
        }
        ses.upscale(id, stream, cam, f == 0)?;
        unsafe { cu("sync", sys::cuStreamSynchronize(stream))? };
        prev = cam;
        last_cam = cam;
        if f + 1 == a.frames {
            last_plain = synth::render(&cam, render, (0.0, 0.0));
        }
    }
    // read the last result back
    let io = ses.io(id).unwrap();
    let mut raw = vec![0u8; io.pitch_color_out as usize * out];
    unsafe {
        cu("download", sys::cuMemcpyDtoHAsync_v2(raw.as_mut_ptr() as *mut c_void, io.color_out, raw.len(), stream))?;
        cu("sync", sys::cuStreamSynchronize(stream))?;
    }
    let mut rgb = vec![0f32; out * out * 3];
    let mut finite = true;
    for y in 0..out {
        for x in 0..out {
            let c = y * io.pitch_color_out as usize + x * 8;
            let v: Vec<f32> = (0..4).map(|k| unf16(u16::from_le_bytes([raw[c + k * 2], raw[c + k * 2 + 1]]))).collect();
            finite &= v.iter().all(|t| t.is_finite());
            let al = v[3].clamp(0.0, 1.0);
            for k in 0..3 {
                rgb[(y * out + x) * 3 + k] = v[k] * al + BG * (1.0 - al);
            }
        }
    }
    let (gt_p, gt_a) = synth::render_gt(&last_cam, out, 4);
    let gt: Vec<f32> = (0..out * out * 3).map(|i| gt_p[i] + BG * (1.0 - gt_a[i / 3])).collect();
    let bil = bilinear_over_bg(&last_plain, out);
    Ok(Outcome {
        label: format!("mv {} / jitter {}", if conv.mv_prev_minus_cur { "prev-cur" } else { "cur-prev" }, if conv.jitter_sign > 0.0 { "+" } else { "-" }),
        dlss: psnr(&rgb, &gt),
        bilinear: psnr(&bil, &gt),
        finite,
        rgb,
    })
}

pub fn run(a: &SelfTestArgs) -> Result<()> {
    if a.render < 32 || a.out <= a.render {
        bail!("need 32 <= --render < --out");
    }
    let luid = cuda_luid(a.cuda_ordinal)?;
    let ctx = CudaContext::new(a.cuda_ordinal).map_err(|e| anyhow!("CUDA context: {e:?}"))?;
    ctx.bind_to_thread().map_err(|e| anyhow!("bind context: {e:?}"))?;
    let stream = ctx.default_stream();
    let cus = stream.cu_stream();

    let dir = locate_dir(a.sl_dir.as_deref())?;
    let mut sl = Sl::load(&dir)?;
    sl.init(&InitCfg { app_id: a.app_id, features: vec![FEATURE_DLSS], verbose: a.verbose, show_console: false, log_dir: None })?;
    sl.resolve_feature_functions();
    if sl.feature_supported(FEATURE_DLSS, luid) != SL_OK || !sl.has_dlss() {
        bail!("DLSS Super Resolution is not supported here; run `dlss-info` for the reason");
    }
    let dx = Dx::create(&sl, luid)?;
    println!("GPU {}: render {} px -> output {} px, {} frames per configuration", dx.adapter_name, a.render, a.out, a.frames);
    let mut ses = SrSession::new(sl, dx)?;

    let configs: Vec<Conv> = if a.sweep {
        let mut v = Vec::new();
        for mv in [true, false] {
            for js in [1.0f32, -1.0] {
                v.push(Conv { mv_prev_minus_cur: mv, jitter_sign: js });
            }
        }
        v
    } else {
        vec![Conv::default()]
    };
    let mut results = Vec::new();
    for (i, c) in configs.iter().enumerate() {
        let o = run_config(&mut ses, cus, i as u32, *c, a)?;
        let mode = ses.mode(i as u32).unwrap_or(0);
        println!("{:<26} DLSS {:>6.2} dB   bilinear {:>6.2} dB   gain {:>+6.2} dB   output finite: {}   (DLSS mode {mode})", o.label, o.dlss, o.bilinear, o.dlss - o.bilinear, o.finite);
        results.push((*c, o));
    }
    let best = results.iter().max_by(|x, y| x.1.dlss.partial_cmp(&y.1.dlss).unwrap()).unwrap();
    println!();
    if !best.1.finite {
        println!("RESULT: FAIL - DLSS produced non-finite values.");
    } else if best.1.dlss < best.1.bilinear {
        println!("RESULT: DLSS ran but did NOT beat bilinear ({:.2} vs {:.2} dB). The interop works; check tags / extents / depth convention with --verbose.", best.1.dlss, best.1.bilinear);
    } else {
        println!("RESULT: OK - DLSS beats bilinear by {:.2} dB with {}.", best.1.dlss - best.1.bilinear, best.1.label);
        if a.sweep {
            let d = Conv::default();
            if best.0.mv_prev_minus_cur != d.mv_prev_minus_cur || best.0.jitter_sign != d.jitter_sign {
                println!("        The defaults are NOT the best combination: set Conv::default() in math.rs to mv_prev_minus_cur: {}, jitter_sign: {:.1}.", best.0.mv_prev_minus_cur, best.0.jitter_sign);
            } else {
                println!("        The default conventions (mv prev-cur, jitter +) are the best of the four.");
            }
        }
    }
    if let Some(dir) = &a.dump {
        std::fs::create_dir_all(dir)?;
        let out = a.out as usize;
        let cam = synth::orbit(3.0, 0.025 * (a.frames - 1) as f64, 0.25, 0.46);
        let (gp, ga) = synth::render_gt(&cam, out, 4);
        let gt: Vec<f32> = (0..out * out * 3).map(|i| gp[i] + BG * (1.0 - ga[i / 3])).collect();
        write_ppm(&dir.join("ground_truth.ppm"), &gt, out)?;
        for (c, o) in &results {
            let name = format!("dlss_mv{}_j{}.ppm", if c.mv_prev_minus_cur { "prevcur" } else { "curprev" }, if c.jitter_sign > 0.0 { "p" } else { "m" });
            write_ppm(&dir.join(name), &o.rgb, out)?;
        }
        println!("images written to {}", dir.display());
    }
    Ok(())
}
