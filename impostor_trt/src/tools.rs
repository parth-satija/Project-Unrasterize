//! Headless tools: `bench` (GPU throughput, per-stage breakdown) and `check` (parity against the PyTorch pipeline).
use crate::asset::HostAsset;
use crate::geom::{azel_to_dir, camera_axes, scale, Selection};
use crate::pipeline::{FrameParams, Pipeline};
use anyhow::{anyhow, bail, Result};
use half::f16;
use std::path::Path;
use std::time::Instant;

fn frame_at(a: &mut HostAsset, k: usize, az: f64, el: f64, dist: f64, chan: i32, src: i32, h_full: f32) -> FrameParams {
    let q = azel_to_dir(az, el);
    let sel = a.sel.select(q, k);
    let t = scale(q, dist);
    let r = camera_axes(scale(q, -1.0));
    let tv = (0..a.n).max_by(|&i, &j| crate::geom::dot(a.dirs[i], q).partial_cmp(&crate::geom::dot(a.dirs[j], q)).unwrap()).unwrap();
    FrameParams { tpos: [t[0] as f32, t[1] as f32, t[2] as f32], trot: r.map(|x| x as f32), sel, view_t: tv as i32, chan, src, ht: h_full, rel: 1.0 }
}

pub fn bench(pipe: &mut Pipeline, a: &mut HostAsset, frames: usize) -> Result<()> {
    let k = pipe.k;
    let hf = pipe.h_full();
    let fp0 = frame_at(a, k, 30.0, 20.0, 2.5, 0, 0, hf);
    pipe.finalize(&fp0)?;
    println!("[bench] asset {} | K={k} | res {} | graph {}", a.name, pipe.res, if pipe.use_graph() { "on" } else { "off" });

    let mut run = |chan: i32, src: i32, label: &str, pipe: &mut Pipeline| -> Result<()> {
        let (cols, rows) = crate::session::layout(chan, src);
        pipe.set_display(crate::pipeline::DispCfg { cols, rows, tile: pipe.res as u32 * 3, smooth: true })?;
        // warm-up
        for i in 0..30 {
            let fp = frame_at(a, k, 30.0 + 3.0 * i as f64, 20.0, 2.5, chan, src, hf);
            pipe.submit(&fp, i & 1)?;
            pipe.wait(i & 1)?;
        }
        // pipelined: submit N, wait N-1 (exactly the viewer's steady state)
        let t0 = Instant::now();
        let mut gpu = 0.0f64;
        for i in 0..frames {
            let fp = frame_at(a, k, 30.0 + 0.7 * i as f64, 20.0 + 10.0 * (i as f64 * 0.01).sin(), 2.5, chan, src, hf);
            pipe.submit(&fp, i & 1)?;
            if i > 0 {
                gpu += pipe.wait((i - 1) & 1)?.gpu_ms as f64;
            }
        }
        pipe.wait((frames - 1) & 1)?;
        let dt = t0.elapsed().as_secs_f64();
        let (w, h) = pipe.disp_cfg.size();
        println!(
            "[bench] {label:<16} {w}x{h}: {:7.3} ms/frame wall = {:7.0} fps | gpu {:.3} ms/frame",
            dt * 1e3 / frames as f64,
            frames as f64 / dt,
            gpu / (frames - 1) as f64
        );
        Ok(())
    };
    run(0, 0, "rgb / neural", pipe)?;
    run(2, 0, "both / neural", pipe)?;
    run(4, 0, "all / neural", pipe)?;
    run(2, 3, "both / error", pipe)?;

    pipe.set_display(crate::pipeline::DispCfg { cols: 1, rows: 1, tile: pipe.res as u32 * 3, smooth: true })?;
    println!("[bench] per-stage GPU time (eager launches, rgb/neural, 200-frame mean):");
    let st = pipe.profile_stages(&fp0, 200)?;
    let total: f32 = st.iter().map(|x| x.1).sum();
    for (n, ms) in &st {
        println!("          {n:<8} {ms:7.3} ms  {:5.1}%", 100.0 * ms / total);
    }
    println!("          {:<8} {total:7.3} ms  (graph replay removes launch gaps; see wall/gpu above)", "total");
    Ok(())
}

// ---- parity check ---------------------------------------------------------------------------------------------
fn read_npy(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let b = std::fs::read(path).map_err(|e| anyhow!("{}: {e}", path.display()))?;
    if b.len() < 12 || &b[..6] != b"\x93NUMPY" {
        bail!("{} is not an .npy file", path.display());
    }
    let (hl, off) = if b[6] == 1 { (u16::from_le_bytes([b[8], b[9]]) as usize, 10) } else { (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12) };
    let hdr = std::str::from_utf8(&b[off..off + hl])?;
    if !hdr.contains("<f4") || hdr.contains("True") {
        bail!("{}: need little-endian float32, C order (header {hdr})", path.display());
    }
    let s = hdr.find("'shape':").ok_or_else(|| anyhow!("no shape"))?;
    let l = hdr[s..].find('(').unwrap() + s + 1;
    let r = hdr[l..].find(')').unwrap() + l;
    let shape: Vec<usize> = hdr[l..r].split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let data = b[off + hl..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Ok((shape, data))
}

pub fn check(pipe: &mut Pipeline, a: &mut HostAsset, dir: &Path) -> Result<()> {
    let k = pipe.k;
    let hw = pipe.res * pipe.res;
    let m: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json"))?)?;
    let (az, el, dist) = (m["az"].as_f64().unwrap(), m["el"].as_f64().unwrap(), m["dist"].as_f64().unwrap());
    let mut sel = Selection { idx: [0; 6], bary: [0.0; 6], valid: [false; 6] };
    for i in 0..k {
        sel.idx[i] = m["idx"][i].as_u64().unwrap() as usize;
        sel.bary[i] = m["bary"][i].as_f64().unwrap() as f32;
        sel.valid[i] = m["valid"][i].as_bool().unwrap();
    }
    let mut fp = frame_at(a, k, az, el, dist, 0, 0, pipe.h_full());
    let mine = fp.sel;
    let (mut a1, mut a2): (Vec<_>, Vec<_>) = (mine.idx[..k].to_vec(), sel.idx[..k].to_vec());
    a1.sort();
    a2.sort();
    if !pipe.is_signature() {
        println!("[check] view selection: rust {:?} vs python {:?} -> {}", &mine.idx[..k], &sel.idx[..k], if a1 == a2 { "same views" } else { "DIFFERENT (check hull / poses)" });
    }
    fp.sel = sel; // isolate the warp + network from the selector
    pipe.run_once(&fp)?;

    let up = |v: Vec<u16>| -> Vec<f32> { v.into_iter().map(|h| f16::from_bits(h).to_f32()).collect() };
    if pipe.is_signature() {
        println!("[check] signature model: no warp. Comparing the network outputs for the baked signature of {} and the GPU-built viewpoint vector", a.name);
    } else {
    let (shape, rf) = read_npy(&dir.join("feats.npy"))?;
    let feats = up(pipe.dl_feats()?);
    if rf.len() != feats.len() {
        bail!("feats.npy shape {shape:?} does not match K={k}, res={}", pipe.res);
    }
    println!("[check] warp features vs PyTorch (fp16 storage; a few boundary pixels may differ by 1 texel):");
    println!("        ch  name      mean|d|     max|d|   frac>0.05");
    let names = ["rgb.r", "rgb.g", "rgb.b", "nrm.x", "nrm.y", "nrm.z", "vis", "mask", "dz", "bary", "ang", "cos_t", "cos_s"];
    for c in 0..13 {
        let (mut sum, mut mx, mut bad, mut n) = (0.0f64, 0.0f32, 0usize, 0usize);
        for v in 0..k {
            let o = (v * 13 + c) * hw;
            for i in 0..hw {
                let d = (feats[o + i] - rf[o + i]).abs();
                sum += d as f64;
                mx = mx.max(d);
                bad += (d > 0.05) as usize;
                n += 1;
            }
        }
        println!("        {c:2}  {:<8} {:9.5} {:9.4} {:9.5}", names[c], sum / n as f64, mx, bad as f64 / n as f64);
    }
    let (_, rg) = read_npy(&dir.join("glob.npy"))?;
    let glob = up(pipe.dl_glob()?);
    let gm = glob.iter().zip(&rg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    println!("[check] global channels max|d| = {gm:.4}");
    }

    let (_, comp_ref) = read_npy(&dir.join("comp.npy"))?;
    let rgb = up(pipe.dl_rgb()?);
    let al: Vec<f32> = up(pipe.dl_alpha_logit()?).into_iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
    let bg = pipe.bg();
    let (mut mse, mut mx) = (0.0f64, 0.0f32);
    for c in 0..3 {
        for i in 0..hw {
            let comp = al[i] * rgb[c * hw + i] + (1.0 - al[i]) * bg[c];
            let d = (comp - comp_ref[c * hw + i]).abs();
            mse += (d * d) as f64;
            mx = mx.max(d);
        }
    }
    mse /= (3 * hw) as f64;
    let psnr = -10.0 * mse.max(1e-12).log10();
    println!("[check] composited RGB vs PyTorch: PSNR {psnr:.2} dB, max|d| {mx:.3}");

    // normals: mean angular error over the pixels the reference model calls foreground
    if let (Ok((_, nrm_ref)), Ok((_, alpha_ref))) = (read_npy(&dir.join("nrm.npy")), read_npy(&dir.join("alpha.npy"))) {
        let nrm = up(pipe.dl_nrm()?);
        let (mut sum, mut n) = (0.0f64, 0usize);
        for i in 0..hw.min(alpha_ref.len()) {
            if alpha_ref[i] > 0.5 {
                let (mut dot, mut a2, mut b2) = (0f32, 0f32, 0f32);
                for c in 0..3 {
                    let (x, y) = (nrm[c * hw + i], nrm_ref[c * hw + i]);
                    dot += x * y;
                    a2 += x * x;
                    b2 += y * y;
                }
                let cosv = (dot / (a2.sqrt() * b2.sqrt()).max(1e-6)).clamp(-1.0, 1.0);
                sum += cosv.acos().to_degrees() as f64;
                n += 1;
            }
        }
        println!("[check] normals vs PyTorch: mean angular error {:.3} deg over {n} foreground px", sum / n.max(1) as f64);
    }
    // depth (R units): only meaningful when the engine itself predicts it (texture/geometry models)
    if pipe.net_depth() {
        if let (Ok((_, d_ref)), Ok((_, alpha_ref))) = (read_npy(&dir.join("depth.npy")), read_npy(&dir.join("alpha.npy"))) {
            let depth = up(pipe.dl_depth()?);
            let (mut sum, mut mx, mut n) = (0.0f64, 0.0f32, 0usize);
            for i in 0..hw.min(alpha_ref.len()) {
                if alpha_ref[i] > 0.5 {
                    let d = (depth[i] - d_ref[i]).abs();
                    sum += d as f64;
                    mx = mx.max(d);
                    n += 1;
                }
            }
            println!("[check] depth vs PyTorch: mean |d| {:.5} R, max {mx:.4} R over {n} foreground px", sum / n.max(1) as f64);
        } else {
            println!("[check] depth: reference has no depth.npy; re-run tools\\dump_reference.py to compare it");
        }
    }
    println!("[check] {}", if psnr > 35.0 { "PASS (fp16 TensorRT vs bf16 PyTorch)" } else { "LOW: inspect the feature table above first; if features agree, the engine precision is the cause (try --precision fp32)" });
    Ok(())
}
