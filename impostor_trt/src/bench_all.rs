//! Full benchmark of the open model: image / geometry quality against the dataset views, plus GPU performance.
//! Driven one small step at a time from the GUI thread (which owns the CUDA context), so the window stays responsive.
//! Metric definitions follow `evaluate()` in train_neural_impostor.py; views are held out from their own sources.
use crate::asset::HostAsset;
use crate::pipeline::{DispCfg, FrameParams};
use crate::session::{CropMode, Session};
use anyhow::{bail, Result};
use half::f16;
use std::collections::VecDeque;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// (key, label). "up" / "down" in the label says which direction is better.
pub const QUALITY: [(&str, &str); 23] = [
    ("psnr", "PSNR, composited (dB, up)"),
    ("psnr_fg", "PSNR, foreground (dB, up)"),
    ("ssim", "SSIM (up)"),
    ("lpips", "LPIPS alex (down)"),
    ("mae", "RGB MAE (down)"),
    ("iou", "Alpha IoU (up)"),
    ("alpha_mae", "Alpha MAE (down)"),
    ("depth_l1", "Depth L1 (R, down)"),
    ("depth_rmse", "Depth RMSE (R, down)"),
    ("normal_deg", "Normal error, mean (deg, down)"),
    ("normal_med", "Normal error, median (deg, down)"),
    ("normal_11", "Normals within 11.25 deg (%, up)"),
    ("normal_30", "Normals within 30 deg (%, up)"),
    ("glow_core", "Glow core (signed, 0 best)"),
    ("glow_rim", "Glow rim (signed, 0 best)"),
    ("glow_halo", "Glow halo (signed, 0 best)"),
    ("glow_gain", "Contrast gain (1 best)"),
    // curve / outline models (Fu7, Fu8, Fu9): drawn lines against the drawn original, distances in px of a 256 px canvas
    ("line_f1_1", "Line F1 within 1 px (up)"),
    ("line_f1_2", "Line F1 within 2 px (up)"),
    ("line_prec_2", "Line precision, 2 px (up)"),
    ("line_rec_2", "Line recall, 2 px (up)"),
    ("line_chamfer", "Line chamfer distance (px, down)"),
    ("line_hd95", "Line Hausdorff 95% (px, down)"),
];
/// canvas size the curve models are rendered at for metrics and images
const CURVE_TILE: usize = 384;
const CURVE_Q: usize = 17;
const NQ: usize = QUALITY.len();
const LPIPS: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Scope {
    Current,
    HeldOut,
    All,
}

#[derive(Clone)]
pub struct Options {
    pub scope: Scope,
    /// 0 = every view
    pub views: usize,
    pub all_res: bool,
    pub lpips: bool,
    pub frames: usize,
    /// full benchmark: one held-out and one trained asset, images dumped to <dir>/raw.bin
    pub visuals: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self { scope: Scope::HeldOut, views: 8, all_res: false, lpips: true, frames: 300, visuals: None }
    }
}

pub struct Row {
    pub res: usize,
    pub asset: String,
    pub view: i64,
    pub m: [f64; NQ],
}

pub struct Perf {
    pub res: usize,
    /// (label, value)
    pub lines: Vec<(String, String)>,
}

struct Item {
    res: usize,
    asset: usize,
}

struct Saved {
    asset: usize,
    res: usize,
    crop: CropMode,
    loosen: f32,
}

pub struct Run {
    opts: Options,
    queue: VecDeque<Item>,
    views: VecDeque<usize>,
    cur: Option<Item>,
    saved: Saved,
    perf_done: Vec<usize>,
    pub done: usize,
    pub total: usize,
    pub rows: Vec<Row>,
    pub perf: Vec<Perf>,
    /// records for tools/lpips_eval.py, one per row
    lpips_data: Vec<u8>,
    pub quality: bool,
    pub visuals: Option<PathBuf>,
    pub started: Instant,
}

impl Run {
    pub fn new(s: &mut Session, opts: Options) -> Result<Self> {
        let res_list: Vec<usize> = if !opts.all_res || !s.multires {
            vec![s.pipe.res]
        } else if let Some((lo, hi)) = s.pipe.dyn_range() {
            [64, 96, 128, 192, 256, 384, 512].into_iter().filter(|r| *r >= lo && *r <= hi).collect()
        } else {
            s.resolutions()
        };
        let usable: Vec<usize> = (0..s.names.len()).filter(|&i| s.pipe.has_signature(&s.names[i])).collect();
        let assets: Vec<usize> = match opts.scope {
            Scope::Current => vec![s.asset_idx],
            Scope::All => usable,
            Scope::HeldOut => usable.into_iter().filter(|&i| s.meta.split.get(&s.names[i]).map_or(false, |x| x == "VAL")).collect(),
        };
        let assets = if opts.visuals.is_some() {
            let val = |i: &usize| s.meta.split.get(&s.names[*i]).map_or(false, |x| x == "VAL");
            let all: Vec<usize> = (0..s.names.len()).filter(|&i| s.pipe.has_signature(&s.names[i])).collect();
            let pair = (all.iter().copied().find(|i| val(i)), all.iter().copied().find(|i| !val(i)));
            let (Some(held), Some(trained)) = pair else { bail!("the full benchmark needs one held-out (VAL) and one trained asset") };
            vec![held, trained]
        } else {
            assets
        };
        if assets.is_empty() || res_list.is_empty() {
            bail!("nothing to benchmark: no matching assets (try the scope 'All assets')");
        }
        let queue: VecDeque<Item> = res_list.iter().flat_map(|&res| assets.iter().map(move |&asset| Item { res, asset })).collect();
        let saved = Saved { asset: s.asset_idx, res: s.pipe.res, crop: s.crop, loosen: s.loosen };
        let total = queue.len();
        let quality = true;
        let visuals = opts.visuals.clone();
        Ok(Self { visuals, opts, queue, views: VecDeque::new(), cur: None, saved, perf_done: Vec::new(), done: 0, total, rows: Vec::new(), perf: Vec::new(), lpips_data: Vec::new(), quality, started: Instant::now() })
    }

    /// One unit of work (load an asset, one performance pass, or one view). Returns true when everything is finished.
    pub fn step(&mut self, s: &mut Session) -> Result<bool> {
        let _ = s.flush()?;
        s.crop = CropMode::Tight;
        s.loosen = 0.0;
        if self.cur.is_none() {
            let Some(item) = self.queue.pop_front() else { return Ok(true) };
            s.set_asset(item.asset)?;
            s.set_target_res(item.res)?;
            let n = s.host.n;
            let want = if self.opts.views == 0 { n } else { self.opts.views.min(n) };
            self.views = (0..want).map(|i| i * n / want).collect();
            self.cur = Some(item);
            return Ok(false);
        }
        let (res, asset) = self.cur.as_ref().map(|c| (c.res, c.asset)).unwrap_or((s.pipe.res, s.asset_idx));
        if s.asset_idx != asset {
            s.set_asset(asset)?; // the user switched assets while the benchmark was running
        }
        s.set_target_res(res)?;
        if !self.perf_done.contains(&res) {
            let fp = s.eval_view(self.views.front().copied().unwrap_or(0))?;
            let lines = performance(s, &fp, self.opts.frames);
            s.relayout()?; // give the viewer its panel layout back, also after an error
            self.perf.push(Perf { res, lines: lines? });
            self.perf_done.push(res);
            return Ok(false);
        }
        match self.views.pop_front().filter(|_| self.quality) {
            Some(t) => {
                let fp = s.eval_view(t)?;
                let m = if s.meta.is_fu7() {
                    let m = self.measure_curves(s, t, &fp);
                    s.relayout()?; // give the viewer its panel layout back, also after an error
                    m?
                } else {
                    self.measure(s, t, &fp)?
                };
                self.rows.push(Row { res, asset: s.host.name.clone(), view: s.host.ids[t] as i64, m });
                Ok(false)
            }
            None => {
                self.cur = None;
                self.done += 1;
                Ok(self.queue.is_empty())
            }
        }
    }

    /// Puts the viewer back the way it was before the run.
    pub fn restore(&self, s: &mut Session) -> Result<()> {
        let _ = s.flush()?;
        s.crop = self.saved.crop;
        s.loosen = self.saved.loosen;
        s.set_asset(self.saved.asset)?;
        s.set_target_res(self.saved.res)?;
        s.relayout()
    }

    pub fn take_lpips(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.lpips_data)
    }

    /// Fu7 / Fu8 / Fu9: render the viewer's own canvases (model, original, compare, error) and compare the lines.
    fn measure_curves(&mut self, s: &mut Session, t: usize, fp: &FrameParams) -> Result<[f64; NQ]> {
        let n = CURVE_TILE;
        s.pipe.set_display(DispCfg { cols: 1, rows: 1, tile: n as u32, smooth: false })?;
        let count = if self.opts.visuals.is_some() { 4 } else { 2 };
        let mut imgs: Vec<Vec<u32>> = Vec::with_capacity(count);
        for src in 0..count {
            let mut p = *fp;
            p.src = src as i32;
            p.chan = 0;
            s.pipe.submit(&p, 0)?;
            imgs.push(s.pipe.wait(0)?.pixels.to_vec());
        }
        let lines = |img: &[u32]| -> Vec<bool> {
            img.iter().map(|&c| [(16i32, 16), (8, 20), (0, 24)].iter().map(|&(sh, bg)| (((c >> sh) & 255) as i32 - bg).abs()).sum::<i32>() > 90).collect()
        };
        let (pred, gt) = (lines(&imgs[0]), lines(&imgs[1]));
        let m = line_metrics(&pred, &gt, n);

        if let Some(dir) = &self.opts.visuals {
            let split = s.meta.split.get(&s.host.name).map_or("TRAIN", |x| x.as_str());
            let f1 = if m[CURVE_Q + 1].is_finite() { m[CURVE_Q + 1] } else { 0.0 };
            let head = serde_json::json!({"asset": s.host.name, "view": s.host.ids[t] as i64, "res": s.pipe.res, "split": split, "kind": "curves", "size": n, "f1": f1}).to_string();
            let mut rec = (head.len() as u32).to_le_bytes().to_vec();
            rec.extend_from_slice(head.as_bytes());
            for img in &imgs {
                for &c in img {
                    rec.extend_from_slice(&[(c >> 16) as u8, (c >> 8) as u8, c as u8]);
                }
            }
            std::fs::OpenOptions::new().create(true).append(true).open(dir.join("raw.bin"))?.write_all(&rec)?;
        }
        Ok(m)
    }

    fn measure(&mut self, s: &mut Session, t: usize, fp: &FrameParams) -> Result<[f64; NQ]> {
        let res = s.pipe.res;
        let hw = res * res;
        let up = |v: Vec<u16>| -> Vec<f32> { v.into_iter().map(|h| f16::from_bits(h).to_f32()).collect() };
        let rgb = up(s.pipe.dl_rgb()?);
        let alpha: Vec<f32> = up(s.pipe.dl_alpha_logit()?).into_iter().map(|x| 1.0 / (1.0 + (-x).exp())).collect();
        let nrm = up(s.pipe.dl_nrm()?);
        let depth = up(s.pipe.dl_depth()?);
        let bg = s.pipe.bg();
        let gt = ground_truth(s, t, fp.rel, res)?;
        let comp: Vec<f32> = (0..3 * hw).map(|i| (alpha[i % hw] * rgb[i] + (1.0 - alpha[i % hw]) * bg[i / hw]).clamp(0.0, 1.0)).collect();

        let mut m = [f64::NAN; NQ];
        let (mut se, mut ae, mut se_fg) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..3 * hw {
            let d = (comp[i] - gt.rgb[i]) as f64;
            se += d * d;
            ae += d.abs();
            if gt.mask[i % hw] {
                let f = (rgb[i] - gt.rgb[i]) as f64;
                se_fg += f * f;
            }
        }
        let n_fg = gt.mask.iter().filter(|x| **x).count();
        let db = |mse: f64| -10.0 * mse.max(1e-10).log10();
        m[0] = db(se / (3 * hw) as f64);
        if n_fg > 0 {
            m[1] = db(se_fg / (3 * n_fg) as f64);
        }
        m[2] = ssim(&comp, &gt.rgb, res);
        m[4] = ae / (3 * hw) as f64;

        let (mut inter, mut union, mut a_err) = (0usize, 0usize, 0.0f64);
        let (mut dl1, mut dl2, mut nd) = (0.0f64, 0.0f64, 0usize);
        let mut angles: Vec<f64> = Vec::with_capacity(n_fg);
        for i in 0..hw {
            let (p, g) = (alpha[i] > 0.5, gt.mask[i]);
            inter += (p && g) as usize;
            union += (p || g) as usize;
            a_err += (alpha[i] - if g { 1.0 } else { 0.0 }).abs() as f64;
            if !g {
                continue;
            }
            if gt.depth[i] > 0.0 {
                let d = (depth[i] - gt.depth[i]) as f64;
                dl1 += d.abs();
                dl2 += d * d;
                nd += 1;
            }
            let (mut dot, mut a2, mut b2) = (0f32, 0f32, 0f32);
            for c in 0..3 {
                let (x, y) = (nrm[c * hw + i], gt.nrm[c * hw + i]);
                dot += x * y;
                a2 += x * x;
                b2 += y * y;
            }
            angles.push((dot / (a2.sqrt() * b2.sqrt()).max(1e-6)).clamp(-1.0, 1.0).acos().to_degrees() as f64);
        }
        m[5] = inter as f64 / union.max(1) as f64;
        m[6] = a_err / hw as f64;
        if nd > 0 {
            m[7] = dl1 / nd as f64;
            m[8] = (dl2 / nd as f64).sqrt();
        }
        if !angles.is_empty() {
            angles.sort_by(f64::total_cmp);
            let n = angles.len() as f64;
            m[9] = angles.iter().sum::<f64>() / n;
            m[10] = angles[angles.len() / 2];
            m[11] = 100.0 * angles.iter().filter(|a| **a <= 11.25).count() as f64 / n;
            m[12] = 100.0 * angles.iter().filter(|a| **a <= 30.0).count() as f64 / n;
        }
        let g = glow(&rgb, &gt, res);
        m[13..17].copy_from_slice(&g);

        if let Some(dir) = &self.opts.visuals {
            let split = s.meta.split.get(&s.host.name).map_or("TRAIN", |x| x.as_str());
            let head = serde_json::json!({"asset": s.host.name, "view": s.host.ids[t] as i64, "res": res, "split": split}).to_string();
            let mut rec = (head.len() as u32).to_le_bytes().to_vec();
            rec.extend_from_slice(head.as_bytes());
            let byte = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            rec.extend(gt.rgb.iter().chain(&comp).map(|&v| byte(v)));
            rec.extend(gt.nrm.iter().chain(&nrm).map(|&v| byte(v * 0.5 + 0.5)));
            // depth: 0 = background, 1..255 spans the ground truth's range in this view
            let fg = || gt.depth.iter().copied().filter(|d| *d > 0.0);
            let lo = fg().fold(f32::MAX, f32::min);
            let span = (fg().fold(0.0, f32::max) - lo).max(1e-6);
            let code = |d: f32| 1 + (((d - lo) / span).clamp(0.0, 1.0) * 254.0) as u8;
            rec.extend((0..hw).map(|i| if gt.mask[i] { code(gt.depth[i]) } else { 0 }));
            rec.extend((0..hw).map(|i| if alpha[i] > 0.5 { code(depth[i]) } else { 0 }));
            rec.extend(gt.mask.iter().map(|&x| if x { 255u8 } else { 0 }));
            rec.extend(alpha.iter().map(|&v| byte(v)));
            std::fs::OpenOptions::new().create(true).append(true).open(dir.join("raw.bin"))?.write_all(&rec)?;
        }

        if self.opts.lpips {
            // record: u32 res, then prediction and ground truth as interleaved RGB8
            self.lpips_data.extend_from_slice(&(res as u32).to_le_bytes());
            for img in [&comp, &gt.rgb] {
                for i in 0..hw {
                    for c in 0..3 {
                        self.lpips_data.push((img[c * hw + i].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                    }
                }
            }
        }
        Ok(m)
    }
}

/// Squared Euclidean distance of every pixel to the nearest set pixel (Felzenszwalb, rows then columns).
fn edt(mask: &[bool], n: usize) -> Vec<f64> {
    let mut d: Vec<f64> = mask.iter().map(|&m| if m { 0.0 } else { 1e12 }).collect();
    let (mut f, mut v, mut z) = (vec![0.0f64; n], vec![0usize; n], vec![0.0f64; n + 1]);
    for pass in 0..2 {
        for line in 0..n {
            let at = |i: usize| if pass == 0 { line * n + i } else { i * n + line };
            for i in 0..n {
                f[i] = d[at(i)];
            }
            let mut k = 0;
            v[0] = 0;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            for q in 1..n {
                let cross = |p: usize| ((f[q] + (q * q) as f64) - (f[p] + (p * p) as f64)) / (2.0 * q as f64 - 2.0 * p as f64);
                let mut x = cross(v[k]);
                while x <= z[k] {
                    k -= 1;
                    x = cross(v[k]);
                }
                k += 1;
                v[k] = q;
                z[k] = x;
                z[k + 1] = f64::INFINITY;
            }
            k = 0;
            for q in 0..n {
                while z[k + 1] < q as f64 {
                    k += 1;
                }
                let dx = q as f64 - v[k] as f64;
                d[at(q)] = dx * dx + f[v[k]];
            }
        }
    }
    d
}

/// The curve-model entries of the metric row; every other entry stays NaN.
fn line_metrics(pred: &[bool], gt: &[bool], n: usize) -> [f64; NQ] {
    let mut m = [f64::NAN; NQ];
    let (np, ng) = (pred.iter().filter(|x| **x).count(), gt.iter().filter(|x| **x).count());
    if ng == 0 {
        return m; // nothing to compare against
    }
    if np == 0 {
        (m[CURVE_Q], m[CURVE_Q + 1], m[CURVE_Q + 3]) = (0.0, 0.0, 0.0);
        return m;
    }
    let unit = n as f64 / 256.0;
    let near = |from: &[bool], to: Vec<f64>| -> Vec<f64> {
        let mut v: Vec<f64> = from.iter().zip(to).filter(|(f, _)| **f).map(|(_, d)| d.sqrt() / unit).collect();
        v.sort_by(f64::total_cmp);
        v
    };
    let (p, g) = (near(pred, edt(gt, n)), near(gt, edt(pred, n)));
    let within = |v: &[f64], tol: f64| v.iter().filter(|d| **d <= tol).count() as f64 / v.len() as f64;
    let f1 = |a: f64, b: f64| if a + b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let q95 = |v: &[f64]| v[((v.len() - 1) as f64 * 0.95).round() as usize];
    m[CURVE_Q] = f1(within(&p, 1.0), within(&g, 1.0));
    m[CURVE_Q + 1] = f1(within(&p, 2.0), within(&g, 2.0));
    m[CURVE_Q + 2] = within(&p, 2.0);
    m[CURVE_Q + 3] = within(&g, 2.0);
    m[CURVE_Q + 4] = 0.5 * (mean(&p) + mean(&g));
    m[CURVE_Q + 5] = q95(&p).max(q95(&g));
    m
}

struct Gt {
    rgb: Vec<f32>,
    nrm: Vec<f32>,
    depth: Vec<f32>,
    mask: Vec<bool>,
}

/// The central `rel` part of source view `t`, supersampled down to `res` (the same framing as the compose kernel).
fn ground_truth(s: &mut Session, t: usize, rel: f32, res: usize) -> Result<Gt> {
    let (nrm16, dep16) = s.pipe.dl_view_gt(t)?;
    let a: &HostAsset = &s.host;
    let w = s.pipe.src_res;
    let hws = w * w;
    let nch = a.raw.len() / (a.n * hws);
    let base = &a.raw[t * nch * hws..];
    let ss = (w as f32 * rel / res as f32).ceil().max(1.0) as usize;
    let hw = res * res;
    let mut g = Gt { rgb: vec![0.0; 3 * hw], nrm: vec![0.0; 3 * hw], depth: vec![0.0; hw], mask: vec![false; hw] };
    let src = |l: f32| (((l * 2.0 - 1.0) * rel + 1.0) * w as f32 - 1.0) * 0.5;
    let clamp = |v: f32| (v.max(0.0) as usize).min(w - 1);
    for y in 0..res {
        for x in 0..res {
            let p = y * res + x;
            let (mut fg, mut d, mut n) = (0usize, 0.0f32, [0.0f32; 3]);
            for j in 0..ss {
                for i in 0..ss {
                    let tx = src((x as f32 + (i as f32 + 0.5) / ss as f32) / res as f32);
                    let ty = src((y as f32 + (j as f32 + 0.5) / ss as f32) / res as f32);
                    let (ax, ay) = (tx - tx.floor(), ty - ty.floor());
                    let (x0, x1, y0, y1) = (clamp(tx.floor()), clamp(tx.floor() + 1.0), clamp(ty.floor()), clamp(ty.floor() + 1.0));
                    for c in 0..3 {
                        let v = |xx: usize, yy: usize| base[c * hws + yy * w + xx] as f32 / 255.0;
                        let top = v(x0, y0) + (v(x1, y0) - v(x0, y0)) * ax;
                        let bot = v(x0, y1) + (v(x1, y1) - v(x0, y1)) * ax;
                        g.rgb[c * hw + p] += (top + (bot - top) * ay) / (ss * ss) as f32;
                    }
                    let q = clamp((ty + 0.5).floor()) * w + clamp((tx + 0.5).floor());
                    let z = f16::from_bits(dep16[q]).to_f32();
                    if z > 0.0 {
                        fg += 1;
                        d += z;
                        for c in 0..3 {
                            n[c] += f16::from_bits(nrm16[c * hws + q]).to_f32();
                        }
                    }
                }
            }
            if fg * 2 > ss * ss {
                g.mask[p] = true;
                g.depth[p] = d / fg as f32;
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
                for c in 0..3 {
                    g.nrm[c * hw + p] = n[c] / len;
                }
            }
        }
    }
    Ok(g)
}

/// Mean SSIM over the three channels (11 x 11 Gaussian window, sigma 1.5, data range 1).
fn ssim(a: &[f32], b: &[f32], res: usize) -> f64 {
    if res < 11 {
        return f64::NAN;
    }
    let mut k: Vec<f64> = (0..11).map(|i| (-((i as f64 - 5.0).powi(2)) / 4.5).exp()).collect();
    let sum: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    let out = res - 10;
    let blur = |v: &[f64]| -> Vec<f64> {
        let mut h = vec![0.0; res * out];
        for y in 0..res {
            for x in 0..out {
                h[y * out + x] = (0..11).map(|i| k[i] * v[y * res + x + i]).sum();
            }
        }
        let mut r = vec![0.0; out * out];
        for y in 0..out {
            for x in 0..out {
                r[y * out + x] = (0..11).map(|i| k[i] * h[(y + i) * out + x]).sum();
            }
        }
        r
    };
    let (c1, c2) = (0.01f64 * 0.01, 0.03f64 * 0.03);
    let hw = res * res;
    let mut total = 0.0;
    for c in 0..3 {
        let x: Vec<f64> = a[c * hw..(c + 1) * hw].iter().map(|&v| v as f64).collect();
        let y: Vec<f64> = b[c * hw..(c + 1) * hw].iter().map(|&v| v as f64).collect();
        let xx: Vec<f64> = x.iter().map(|v| v * v).collect();
        let yy: Vec<f64> = y.iter().map(|v| v * v).collect();
        let xy: Vec<f64> = x.iter().zip(&y).map(|(p, q)| p * q).collect();
        let (mx, my, sxx, syy, sxy) = (blur(&x), blur(&y), blur(&xx), blur(&yy), blur(&xy));
        total += (0..out * out)
            .map(|i| {
                let (vx, vy, cov) = (sxx[i] - mx[i] * mx[i], syy[i] - my[i] * my[i], sxy[i] - mx[i] * my[i]);
                ((2.0 * mx[i] * my[i] + c1) * (2.0 * cov + c2)) / ((mx[i] * mx[i] + my[i] * my[i] + c1) * (vx + vy + c2))
            })
            .sum::<f64>()
            / (out * out) as f64;
    }
    total / 3.0
}

/// [core, rim, halo, gain] like the training script's glow diagnostics (luminance = channel mean).
fn glow(rgb: &[f32], gt: &Gt, res: usize) -> [f64; 4] {
    let hw = res * res;
    let lum = |v: &[f32], i: usize| (v[i] + v[hw + i] + v[2 * hw + i]) as f64 / 3.0;
    let (mut core, mut rim, mut halo) = ((0.0, 0usize), (0.0, 0usize), (0.0, 0usize));
    let (mut sp, mut sp2, mut st, mut st2, mut n) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize);
    for y in 0..res as isize {
        for x in 0..res as isize {
            let i = (y * res as isize + x) as usize;
            let around = |r: isize| {
                (-r..=r).flat_map(move |dy| (-r..=r).map(move |dx| (dx, dy))).filter_map(move |(dx, dy)| {
                    let (u, v) = (x + dx, y + dy);
                    (u >= 0 && v >= 0 && u < res as isize && v < res as isize).then(|| ((v * res as isize + u) as usize, dx * dx + dy * dy))
                })
            };
            if gt.mask[i] {
                let (p, t) = (lum(rgb, i), lum(&gt.rgb, i));
                sp += p;
                sp2 += p * p;
                st += t;
                st2 += t * t;
                n += 1;
                let b = if around(3).any(|(j, _)| !gt.mask[j]) { &mut rim } else { &mut core };
                b.0 += p - t;
                b.1 += 1;
            } else if let Some((j, _)) = around(5).filter(|(j, _)| gt.mask[*j]).min_by_key(|(_, d)| *d) {
                halo.0 += lum(rgb, i) - lum(&gt.rgb, j);
                halo.1 += 1;
            }
        }
    }
    let avg = |v: (f64, usize)| if v.1 == 0 { f64::NAN } else { v.0 / v.1 as f64 };
    let gain = if n == 0 {
        f64::NAN
    } else {
        let sd = |s: f64, s2: f64| (s2 / n as f64 - (s / n as f64).powi(2)).max(0.0).sqrt();
        sd(sp, sp2) / sd(st, st2).max(1e-4)
    };
    [avg(core), avg(rim), avg(halo), gain]
}

/// Throughput, latency percentiles, per-stage GPU time and GPU memory at the current resolution.
fn performance(s: &mut Session, fp: &FrameParams, frames: usize) -> Result<Vec<(String, String)>> {
    let frames = frames.max(10);
    s.pipe.set_display(DispCfg { cols: 1, rows: 1, tile: s.pipe.res.max(64) as u32, smooth: false })?;
    for i in 0..30 {
        s.pipe.submit(fp, i & 1)?;
        s.pipe.wait(i & 1)?;
    }
    // pipelined like the viewer: submit N, wait for N-1
    let (mut wall, mut gpu) = (Vec::with_capacity(frames), Vec::with_capacity(frames));
    let t0 = Instant::now();
    let mut last = t0;
    for i in 0..frames {
        s.pipe.submit(fp, i & 1)?;
        if i > 0 {
            gpu.push(s.pipe.wait((i - 1) & 1)?.gpu_ms as f64);
            wall.push(last.elapsed().as_secs_f64() * 1e3);
            last = Instant::now();
        }
    }
    s.pipe.wait((frames - 1) & 1)?;
    let total = t0.elapsed().as_secs_f64();
    // single frame latency: submit and wait with nothing else in flight
    let mut lat = Vec::new();
    for i in 0..50 {
        let t = Instant::now();
        s.pipe.submit(fp, i & 1)?;
        s.pipe.wait(i & 1)?;
        lat.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let dist = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
        format!("mean {:.3} | p50 {:.3} | p95 {:.3} | p99 {:.3}", v.iter().sum::<f64>() / v.len() as f64, q(0.5), q(0.95), q(0.99))
    };
    let mut out = vec![
        ("Throughput (FPS)".to_string(), format!("{:.0}", frames as f64 / total)),
        ("Frame time, wall (ms)".to_string(), dist(&mut wall)),
        ("Frame time, GPU (ms)".to_string(), dist(&mut gpu)),
        ("Latency, one frame (ms)".to_string(), dist(&mut lat)),
    ];
    for (name, ms) in s.pipe.profile_stages(fp, 100)? {
        out.push((format!("Stage: {name} (ms)"), format!("{ms:.3}")));
    }
    if s.pipe.sharpen_available() {
        out.push(("Sharpening (Fu9 outline)".to_string(), if s.pipe.sharpen_on() { format!("on, output {}px", s.pipe.out_res()) } else { "off".to_string() }));
    }
    if let Some(name) = unr_gpu::device_name() {
        out.push(("GPU".to_string(), name));
    }
    let trt = crate::trt::version();
    if trt > 0 {
        out.push(("TensorRT".to_string(), format!("{}.{}.{}", trt / 10000, (trt / 100) % 100, trt % 100)));
    }
    let smi = std::process::Command::new("nvidia-smi").args(["--query-gpu=memory.used,memory.total", "--format=csv,noheader"]).output();
    if let Ok(o) = smi {
        if let Some(line) = String::from_utf8_lossy(&o.stdout).lines().next() {
            out.push(("GPU memory, whole device (used, total)".to_string(), line.trim().to_string()));
        }
    }
    Ok(out)
}

/// Mean and standard deviation of metric `q` at resolution `res`, ignoring missing values.
pub fn stats(rows: &[Row], res: usize, q: usize) -> Option<(f64, f64)> {
    let v: Vec<f64> = rows.iter().filter(|r| r.res == res).map(|r| r.m[q]).filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / v.len() as f64;
    Some((mean, var.sqrt()))
}

pub fn set_lpips(rows: &mut [Row], values: &[f64]) {
    for (r, v) in rows.iter_mut().zip(values) {
        r.m[LPIPS] = *v;
    }
}

/// A properly named checkpoint: `<model>_s<steps>k_a<n>_r<n>.pt` where `<model>` is `co<digit>[name]` (`co1`, `co1impostor`,
/// `co2texgeo`, `co3signature`) or `fu<digits>` (`fu7`, `fu8`), e.g. `co1impostor_s50k_a60_r2.pt` or `fu8_s50k_a60_r2.pt`.
/// Working checkpoints (`ckpt_last.pt`, `epoch000.pt`, `ckpt_best.pt`) and loose names (`s50k_a60_r2.pt`, `u_s50k_a60_r1.pt`) do not match.
pub fn is_release_name(path: &Path) -> bool {
    let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else { return false };
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let parts: Vec<&str> = stem.split('_').collect();
    let &[model, s, a, r] = parts.as_slice() else { return false };
    let model_ok = if let Some(rest) = model.strip_prefix("co") {
        let n = rest.bytes().take_while(u8::is_ascii_digit).count();
        n > 0 && rest[n..].bytes().all(|b| b.is_ascii_lowercase())
    } else if let Some(rest) = model.strip_prefix("fu") {
        digits(rest)
    } else {
        false
    };
    model_ok
        && s.strip_prefix('s').and_then(|x| x.strip_suffix('k')).map_or(false, digits)
        && a.strip_prefix('a').map_or(false, digits)
        && r.strip_prefix('r').map_or(false, digits)
}

/// `(model family, revision)` of a properly named checkpoint: `co1_s50k_a60_r3.pt` is `("co1_s50k_a60", 3)`.
pub fn revision_of(path: &Path) -> Option<(String, u64)> {
    if !is_release_name(path) {
        return None;
    }
    let stem = path.file_stem()?.to_str()?;
    let (family, r) = stem.rsplit_once('_')?;
    Some((family.to_string(), r.strip_prefix('r')?.parse().ok()?))
}

/// File name (without extension) for a checkpoint: `<run folder>_<file stem>`, because most runs call theirs `ckpt_best.pt`.
pub fn export_stem(ckpt: &str) -> String {
    let mut parts = ckpt.rsplit(['/', '\\']);
    let file = parts.next().unwrap_or("");
    let file = file.rsplit_once('.').map_or(file, |(s, _)| s);
    let name = match parts.next() {
        Some(folder) if !folder.is_empty() => format!("{folder}_{file}"),
        _ => file.to_string(),
    };
    let name: String = name.chars().map(|c| if c.is_alphanumeric() || "-_.".contains(c) { c } else { '_' }).collect();
    if name.is_empty() { "model".into() } else { name }
}

pub fn export_exists(dir: &Path, stem: &str) -> bool {
    dir.join(format!("{stem}.csv")).exists() || dir.join(format!("{stem}_summary.txt")).exists()
}

/// The first of `<stem>_2`, `<stem>_3`, ... that is not taken.
pub fn free_stem(dir: &Path, stem: &str) -> String {
    (2..).map(|i| format!("{stem}_{i}")).find(|s| !export_exists(dir, s)).unwrap_or_else(|| stem.to_string())
}

/// Writes <stem>.csv (one line per view) and <stem>_summary.txt, replacing existing files; returns the CSV path.
pub fn export(dir: &Path, stem: &str, model: &str, rows: &[Row], perf: &[Perf]) -> Result<PathBuf> {
    std::fs::create_dir_all(dir)?;
    let csv = dir.join(format!("{stem}.csv"));
    let mut f = std::fs::File::create(&csv)?;
    writeln!(f, "res,asset,view,{}", QUALITY.map(|q| q.0).join(","))?;
    for r in rows {
        let vals: Vec<String> = r.m.iter().map(|x| if x.is_finite() { format!("{x:.6}") } else { String::new() }).collect();
        writeln!(f, "{},{},{},{}", r.res, r.asset, r.view, vals.join(","))?;
    }
    let mut f = std::fs::File::create(dir.join(format!("{stem}_summary.txt")))?;
    writeln!(f, "{model}")?;
    for p in perf {
        writeln!(f, "\n== {} px ==", p.res)?;
        for (q, (_, label)) in QUALITY.iter().enumerate() {
            if let Some((mean, sd)) = stats(rows, p.res, q) {
                writeln!(f, "{label}: {mean:.4} (sd {sd:.4})")?;
            }
        }
        for (k, v) in &p.lines {
            writeln!(f, "{k}: {v}")?;
        }
    }
    Ok(csv)
}
