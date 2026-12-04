//! Asset loading: .gzc container (see gzc_format.py), camera poses, calibration. CPU side only.
use unr_math::geom::{camera_axes, norm, scale, Selection, Selector, V3};
use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub const NCH: usize = 11;

#[derive(Deserialize)]
struct GzcHeader {
    res: usize,
    #[serde(rename = "R")]
    r: f64,
    n: usize,
    view_ids: Vec<i64>,
    offsets: Vec<Vec<u64>>,
    sizes: Vec<Vec<u64>>,
}

fn parse_header(bytes: &[u8]) -> Result<(GzcHeader, usize)> {
    if bytes.len() < 8 || &bytes[..4] != b"GZC1" {
        bail!("not a .gzc file");
    }
    let hl = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let h: GzcHeader = serde_json::from_slice(bytes.get(8..8 + hl).ok_or_else(|| anyhow!("truncated header"))?)?;
    Ok((h, (8 + hl + 63) / 64 * 64))
}

/// Number of views in a .gzc (reads only the header).
pub fn peek_views(path: &Path) -> Result<usize> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut pre = [0u8; 8];
    f.read_exact(&mut pre)?;
    let hl = u32::from_le_bytes([pre[4], pre[5], pre[6], pre[7]]) as usize;
    let mut buf = pre.to_vec();
    buf.resize(8 + hl, 0);
    f.read_exact(&mut buf[8..])?;
    Ok(parse_header(&buf)?.0.n)
}

/// Asset names in the cache folder, natural order (shorter names first, like the Python viewer).
pub fn list_assets(cache_dir: &Path) -> Result<Vec<String>> {
    let mut v: Vec<String> = std::fs::read_dir(cache_dir)
        .with_context(|| format!("cannot read cache dir {}", cache_dir.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let p = e.path();
            (p.extension()? == "gzc").then(|| p.file_stem().unwrap().to_string_lossy().into_owned())
        })
        .collect();
    v.sort_by_key(|n| (n.len(), n.clone()));
    if v.is_empty() {
        bail!("no .gzc files in {}", cache_dir.display());
    }
    Ok(v)
}

/// Extent of the object in its own (asset-local) frame, R units, measured from the depth maps (robust quantiles, so a few
/// stray pixels do not matter). Scene mode uses it to stand the object on the floor and for collision / picking.
#[derive(Clone, Copy, Debug)]
pub struct Bounds {
    pub zmin: f64,
    pub zmax: f64,
    /// horizontal radius: distance from the local z axis
    pub rad_xy: f64,
    /// radius of the bounding sphere around the local origin
    pub rad: f64,
}

pub struct HostAsset {
    pub name: String,
    pub n: usize,
    pub res: usize,
    #[allow(dead_code)]
    pub r: f64,
    pub ids: Vec<i64>,
    pub pos: Vec<V3>,
    pub rot: Vec<[f64; 9]>,
    pub dirs: Vec<V3>,
    pub normal_cam: bool,
    /// Tight-crop half-extent of the object in tangent units (<= tan(fov/2)); the target camera of --multires models spans
    /// +-half_ext. From the calibration json, or measured from the depth masks when the json predates it.
    pub half_ext: f64,
    pub half_ext_measured: bool,
    /// object extent in its local frame (see `Bounds`)
    pub bounds: Bounds,
    /// uint8 [n][11][H][W]
    pub raw: Vec<u8>,
    pub sel: Selector,
    loo: HashMap<(usize, usize), Selection>,
}

impl HostAsset {
    /// A pixel-less asset (`raw` is empty) with `n` views spread over the sphere. For planners, tests and tools that only need the
    /// geometry (view selector, bounds, crop); it cannot be uploaded to the GPU.
    pub fn synthetic(name: &str, n: usize, bounds: Bounds, half_ext: f64) -> Self {
        let ga = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        let dirs: Vec<V3> = (0..n)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
                let r = (1.0 - z * z).sqrt();
                [r * (ga * i as f64).cos(), r * (ga * i as f64).sin(), z]
            })
            .collect();
        let pos: Vec<V3> = dirs.iter().map(|d| scale(*d, 2.5)).collect();
        let rot: Vec<[f64; 9]> = dirs.iter().map(|d| camera_axes(scale(*d, -1.0))).collect();
        let sel = Selector::new(&dirs, (0..n).collect()).expect("synthetic views form a valid hull");
        HostAsset { name: name.into(), n, res: 64, r: 2.5, ids: (0..n as i64).collect(), pos, rot, dirs, normal_cam: false, half_ext, half_ext_measured: false, bounds, raw: Vec::new(), sel, loo: HashMap::new() }
    }
    /// Sources for dataset view t with t itself removed from the pool (the training-time situation).
    pub fn loo_select(&mut self, t: usize, k: usize) -> Result<Selection> {
        if let Some(s) = self.loo.get(&(t, k)) {
            return Ok(*s);
        }
        let pool: Vec<usize> = (0..self.n).filter(|&i| i != t).collect();
        let dirs: Vec<V3> = pool.iter().map(|&i| self.dirs[i]).collect();
        let sel = Selector::new(&dirs, pool).map_err(|e| anyhow!(e))?.select(self.dirs[t], k);
        self.loo.insert((t, k), sel);
        Ok(sel)
    }
}

/// Same as measure_extent in train_neural_impostor.py: the largest distance of any foreground pixel from the image centre
/// over all (non-degenerate) views, +0.5 px, 3% margin, in tangent units, capped at the full frame.
fn measure_half_ext(raw: &[u8], n: usize, res: usize, dirs: &[V3], h_full: f64) -> f64 {
    let hw = res * res;
    let c = res as f64 / 2.0;
    let mut e = 0.0f64;
    for v in 0..n {
        if dirs[v][2].abs() > 0.999_999_5 {
            continue;
        }
        let base = v * NCH * hw;
        let (lo, hi) = (&raw[base + 9 * hw..base + 10 * hw], &raw[base + 10 * hw..base + 11 * hw]);
        for y in 0..res {
            for x in 0..res {
                let p = y * res + x;
                let bits = lo[p] as u16 | ((hi[p] as u16) << 8);
                if bits != 0 && bits & 0x8000 == 0 && (bits & 0x7C00) != 0x7C00 {
                    e = e.max((x as f64 + 0.5 - c).abs()).max((y as f64 + 0.5 - c).abs());
                }
            }
        }
    }
    if e <= 0.0 {
        return h_full;
    }
    ((e + 0.5) / c * h_full * 1.03).min(h_full)
}

fn quantile(v: &mut [f32], q: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let i = (((v.len() - 1) as f64) * q).round() as usize;
    let (_, m, _) = v.select_nth_unstable_by(i, |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    *m as f64
}

/// Unprojects the depth maps of up to 24 views (every 2nd pixel) into the object's local frame and returns robust extents.
fn measure_bounds(raw: &[u8], n: usize, res: usize, pos: &[V3], rot: &[[f64; 9]], h_full: f64) -> Bounds {
    let hw = res * res;
    let c = res as f64 / 2.0;
    let f_s = c / h_full;
    let nv = n.min(24).max(1);
    let (mut zs, mut rxy, mut r3): (Vec<f32>, Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new(), Vec::new());
    for s in 0..nv {
        let v = s * n / nv;
        let base = v * NCH * hw;
        let (lo, hi) = (&raw[base + 9 * hw..base + 10 * hw], &raw[base + 10 * hw..base + 11 * hw]);
        let r = &rot[v];
        for y in (0..res).step_by(2) {
            for x in (0..res).step_by(2) {
                let p = y * res + x;
                let d = half::f16::from_bits(lo[p] as u16 | ((hi[p] as u16) << 8)).to_f32() as f64;
                if !(d > 0.0) || !d.is_finite() {
                    continue;
                }
                // same unprojection as k_splat: source camera space looks down -Z, +Y up
                let cs = [(x as f64 + 0.5 - c) / f_s * d, -(y as f64 + 0.5 - c) / f_s * d, -d];
                let w = [0usize, 1, 2].map(|i| pos[v][i] + r[i * 3] * cs[0] + r[i * 3 + 1] * cs[1] + r[i * 3 + 2] * cs[2]);
                zs.push(w[2] as f32);
                rxy.push((w[0] * w[0] + w[1] * w[1]).sqrt() as f32);
                r3.push((w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt() as f32);
            }
        }
    }
    if zs.is_empty() {
        return Bounds { zmin: -1.0, zmax: 1.0, rad_xy: 1.0, rad: 1.15 };
    }
    Bounds { zmin: quantile(&mut zs, 0.003), zmax: quantile(&mut zs, 0.997), rad_xy: quantile(&mut rxy, 0.995), rad: quantile(&mut r3, 0.995) }
}

pub fn load_asset(name: &str, cache_dir: &Path, data_root: &Path, calib_dir: &Path, expect_res: usize, fov_rad: f64) -> Result<HostAsset> {
    let t0 = std::time::Instant::now();
    let path: PathBuf = cache_dir.join(format!("{name}.gzc"));
    let file = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let (hdr, data_start) = parse_header(&file)?;
    if hdr.res != expect_res {
        bail!("{} was baked at {}px but the engine is {}px", path.display(), hdr.res, expect_res);
    }
    let (n, hw) = (hdr.n, hdr.res * hdr.res);
    let vb = NCH * hw;

    // poses (the .gzc holds none)
    let mut pos = Vec::with_capacity(n);
    let mut rot = Vec::with_capacity(n);
    let mut dirs = Vec::with_capacity(n);
    for &id in &hdr.view_ids {
        let pf = data_root.join(name).join(format!("view_{id:02}_pose.json"));
        let txt = std::fs::read(&pf).with_context(|| format!("pose file {} (point --data-root at the folder with view_XX_pose.json)", pf.display()))?;
        let v: serde_json::Value = serde_json::from_slice(&txt)?;
        let vec: Vec<f64> = v["vec"].as_array().ok_or_else(|| anyhow!("no 'vec' in {}", pf.display()))?.iter().filter_map(|x| x.as_f64()).collect();
        if vec.len() < 10 {
            bail!("pose vec too short in {}", pf.display());
        }
        let fwd = [vec[4], vec[5], vec[6]];
        let p = [vec[7], vec[8], vec[9]];
        pos.push(p);
        rot.push(camera_axes(fwd));
        dirs.push(scale(p, 1.0 / norm(p)));
    }

    let h_full = (fov_rad / 2.0).tan();
    let cj = calib_dir.join(format!("{name}.json"));
    let mut calib_half_ext: Option<f64> = None;
    let normal_cam = match std::fs::read(&cj) {
        Ok(b) => {
            let v = serde_json::from_slice::<serde_json::Value>(&b)?;
            calib_half_ext = v["half_ext"].as_f64().filter(|h| *h > 0.0);
            v["normal_space"].as_str() == Some("camera")
        }
        Err(_) => {
            eprintln!("[warn] no calibration file {}; assuming world-space normals", cj.display());
            false
        }
    };

    // decode all zstd frames in parallel
    let mut raw = vec![0u8; n * vb];
    let nthreads = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(n).max(1);
    let per = (n + nthreads - 1) / nthreads;
    std::thread::scope(|sc| -> Result<()> {
        let mut handles = Vec::new();
        for (ci, chunk) in raw.chunks_mut(per * vb).enumerate() {
            let (hdr, file) = (&hdr, &file);
            handles.push(sc.spawn(move || -> Result<()> {
                let mut dec = zstd::bulk::Decompressor::new()?;
                for (lv, vchunk) in chunk.chunks_mut(vb).enumerate() {
                    let v = ci * per + lv;
                    for c in 0..NCH {
                        let o = data_start + hdr.offsets[v][c] as usize;
                        let s = hdr.sizes[v][c] as usize;
                        let got = dec.decompress_to_buffer(&file[o..o + s], &mut vchunk[c * hw..(c + 1) * hw])?;
                        if got != hw {
                            bail!("view {v} plane {c}: decoded {got} bytes, expected {hw}");
                        }
                    }
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| anyhow!("decoder thread panicked"))??;
        }
        Ok(())
    })?;

    let sel = Selector::new(&dirs, (0..n).collect()).map_err(|e| anyhow!("{name}: {e}"))?;
    let (half_ext, half_ext_measured) = match calib_half_ext {
        Some(h) => (h.min(h_full), false),
        None => (measure_half_ext(&raw, n, hdr.res, &dirs, h_full), true),
    };
    println!(
        "[asset] {name}: {n} views, R={:.3}, normals={}, {} hull faces, tight crop {:.0}% of frame ({}) ({:.0} ms)",
        hdr.r,
        if normal_cam { "camera" } else { "world" },
        sel.n_faces(),
        half_ext / h_full * 100.0,
        if half_ext_measured { "measured" } else { "calibration" },
        t0.elapsed().as_secs_f64() * 1e3
    );
    let bounds = measure_bounds(&raw, n, hdr.res, &pos, &rot, h_full);
    println!("[asset] {name}: local extent z {:.2}..{:.2} R, radius {:.2} R (horizontal {:.2} R)", bounds.zmin, bounds.zmax, bounds.rad, bounds.rad_xy);
    Ok(HostAsset { name: name.into(), n, res: hdr.res, r: hdr.r, ids: hdr.view_ids, pos, rot, dirs, normal_cam, half_ext, half_ext_measured, bounds, raw, sel, loo: HashMap::new() })
}
