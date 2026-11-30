//! A procedural test object rendered on the CPU: a textured, lit sphere of radius 1 at the origin. Used by `dlss-selftest` to feed
//! DLSS with a scene whose ground truth is known exactly (colour, alpha, view-space depth, motion), independent of the neural
//! network. Pure code, platform independent, unit-tested (including that the motion vectors really describe the image motion).
use super::math::{motion_vector, Cam, Conv};

pub struct Frame {
    pub res: usize,
    /// straight (non-premultiplied) RGB per pixel, 3 floats
    pub rgb: Vec<f32>,
    pub alpha: Vec<f32>,
    /// Streamline view-space depth (distance along the camera's forward axis); 0 where nothing was hit
    pub z: Vec<f32>,
}

fn shade(p: [f64; 3]) -> [f32; 3] {
    let u = p[1].atan2(p[0]);
    let v = p[2].clamp(-1.0, 1.0).acos();
    let k = std::f64::consts::PI / 6.0;
    let check = ((u / k).floor() as i64 + (v / k).floor() as i64).rem_euclid(2) == 0;
    let (a, b) = if check { ([0.90, 0.35, 0.20], [0.20, 0.50, 0.90]) } else { ([0.20, 0.50, 0.90], [0.90, 0.35, 0.20]) };
    let detail = 0.5 + 0.5 * (40.0 * u).sin() * (40.0 * v).sin(); // fine structure: what upscaling has to recover
    let l = {
        let n = (0.5f64 * 0.5 + 0.3 * 0.3 + 0.8 * 0.8).sqrt();
        [0.5 / n, 0.3 / n, 0.8 / n]
    };
    let lambert = (p[0] * l[0] + p[1] * l[1] + p[2] * l[2]).max(0.0);
    let lit = 0.25 + 0.75 * lambert;
    let mut out = [0f32; 3];
    for i in 0..3 {
        let base = if detail > 0.5 { a[i] } else { b[i] };
        out[i] = ((0.85 * base + 0.15 * detail) * lit).clamp(0.0, 1.0) as f32;
    }
    out
}

/// ray (camera `cam`, continuous sample position `sx`,`sy` on a `res` grid) against the unit sphere:
/// returns (surface point, view z) when hit
fn trace(cam: &Cam, res: f64, sx: f64, sy: f64) -> Option<([f64; 3], f64)> {
    let (nx, ny) = (sx / res * 2.0 - 1.0, 1.0 - sy / res * 2.0);
    let (r, u, f) = (cam.right(), cam.up(), cam.fwd());
    let mut d = [0f64; 3];
    for i in 0..3 {
        d[i] = f[i] + nx * cam.ht * r[i] + ny * cam.ht * u[i];
    }
    let dl = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    d = d.map(|x| x / dl);
    let o = cam.pos;
    let b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2];
    let c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - 1.0;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let t = -b - disc.sqrt();
    if t <= 0.0 {
        return None;
    }
    let p = [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
    let z = (p[0] - o[0]) * f[0] + (p[1] - o[1]) * f[1] + (p[2] - o[2]) * f[2];
    Some((p, z))
}

/// one sample per pixel at pixel centre + `jitter` (render pixels), exactly like the neural renderer's jittered target camera
pub fn render(cam: &Cam, res: usize, jitter: (f32, f32)) -> Frame {
    let mut f = Frame { res, rgb: vec![0.0; res * res * 3], alpha: vec![0.0; res * res], z: vec![0.0; res * res] };
    for py in 0..res {
        for px in 0..res {
            let (sx, sy) = (px as f64 + 0.5 + jitter.0 as f64, py as f64 + 0.5 + jitter.1 as f64);
            if let Some((p, z)) = trace(cam, res as f64, sx, sy) {
                let i = py * res + px;
                f.rgb[i * 3..i * 3 + 3].copy_from_slice(&shade(p));
                f.alpha[i] = 1.0;
                f.z[i] = z as f32;
            }
        }
    }
    f
}

/// anti-aliased ground truth (n x n samples per pixel, no jitter): returns (premultiplied rgb, coverage)
pub fn render_gt(cam: &Cam, res: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut rgb = vec![0.0; res * res * 3];
    let mut a = vec![0.0; res * res];
    for py in 0..res {
        for px in 0..res {
            let (mut acc, mut cov) = ([0f32; 3], 0f32);
            for sy in 0..n {
                for sx in 0..n {
                    let (x, y) = (px as f64 + (sx as f64 + 0.5) / n as f64, py as f64 + (sy as f64 + 0.5) / n as f64);
                    if let Some((p, _)) = trace(cam, res as f64, x, y) {
                        let c = shade(p);
                        for k in 0..3 {
                            acc[k] += c[k];
                        }
                        cov += 1.0;
                    }
                }
            }
            let i = py * res + px;
            let inv = 1.0 / (n * n) as f32;
            for k in 0..3 {
                rgb[i * 3 + k] = acc[k] * inv; // premultiplied: sum of covered colours / samples
            }
            a[i] = cov * inv;
        }
    }
    (rgb, a)
}

/// motion vectors (pixels on the render grid) of the pixels of `cur`, jitter excluded: previous - current by `conv`
pub fn motion_vectors(cur: &Cam, prev: &Cam, f: &Frame, conv: &Conv) -> Vec<[f32; 2]> {
    let res = f.res as f64;
    (0..f.res * f.res)
        .map(|i| {
            if f.alpha[i] == 0.0 {
                return [0.0, 0.0];
            }
            let (px, py) = ((i % f.res) as f64 + 0.5, (i / f.res) as f64 + 0.5);
            let (dx, dy) = motion_vector(cur, res, prev, res, px, py, f.z[i] as f64, conv);
            [dx as f32, dy as f32]
        })
        .collect()
}

/// camera orbiting the sphere (radius `r`, azimuth `az`, elevation `el`), looking at the origin, world up = +Z
pub fn orbit(r: f64, az: f64, el: f64, ht: f64) -> Cam {
    let pos = [r * el.cos() * az.cos(), r * el.cos() * az.sin(), r * el.sin()];
    let f = [-pos[0] / r, -pos[1] / r, -pos[2] / r];
    let up = [0.0, 0.0, 1.0];
    let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let norm = |a: [f64; 3]| {
        let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / n, a[1] / n, a[2] / n]
    };
    let rt = norm(cross(f, up));
    let u = cross(rt, f);
    let z = [-f[0], -f[1], -f[2]];
    Cam { pos, rot: [rt[0], u[0], z[0], rt[1], u[1], z[1], rt[2], u[2], z[2]], ht }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bilinear(f: &Frame, x: f64, y: f64) -> Option<[f32; 3]> {
        // sample pixel-centre data at continuous coords (x, y)
        let (gx, gy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (gx.floor(), gy.floor());
        let (fx, fy) = ((gx - x0) as f32, (gy - y0) as f32);
        let mut out = [0f32; 3];
        let mut wsum = 0.0;
        for (dx, dy, w) in [(0, 0, (1.0 - fx) * (1.0 - fy)), (1, 0, fx * (1.0 - fy)), (0, 1, (1.0 - fx) * fy), (1, 1, fx * fy)] {
            let (ix, iy) = (x0 as i64 + dx, y0 as i64 + dy);
            if ix < 0 || iy < 0 || ix >= f.res as i64 || iy >= f.res as i64 {
                return None;
            }
            let i = iy as usize * f.res + ix as usize;
            if f.alpha[i] == 0.0 {
                return None;
            }
            for k in 0..3 {
                out[k] += w * f.rgb[i * 3 + k];
            }
            wsum += w;
        }
        let _ = wsum;
        Some(out)
    }

    #[test]
    fn sphere_is_where_it_should_be() {
        let cam = orbit(2.5, 0.3, 0.2, 0.46);
        let f = render(&cam, 128, (0.0, 0.0));
        let c = 64 * 128 + 64;
        assert_eq!(f.alpha[c], 1.0);
        assert!((f.z[c] as f64 - 1.5).abs() < 0.02, "centre pixel hits the near pole at distance 2.5 - 1: {}", f.z[c]);
        assert_eq!(f.alpha[0], 0.0, "corner sees background");
        let covered = f.alpha.iter().filter(|a| **a > 0.0).count() as f64 / (128.0 * 128.0);
        assert!((0.6..0.8).contains(&covered), "a unit sphere at distance 2.5, half-tangent 0.46 fills about pi*(0.436/0.46)^2/4 = 71% of the frame: {covered}");
    }

    #[test]
    fn jitter_moves_the_samples_not_the_object() {
        let cam = orbit(2.5, 0.3, 0.2, 0.46);
        let a = render(&cam, 64, (0.0, 0.0));
        let b = render(&cam, 64, (0.4, -0.3));
        assert!(a.z.iter().zip(&b.z).any(|(x, y)| (x - y).abs() > 1e-4), "a shifted sampling grid changes the samples");
        // away from the silhouette (where depth changes steeply) the surface barely moves: compare the median
        let mut d: Vec<f32> = a.z.iter().zip(&b.z).filter(|(x, y)| **x > 0.0 && **y > 0.0).map(|(x, y)| (x - y).abs()).collect();
        d.sort_by(|p, q| p.partial_cmp(q).unwrap());
        assert!(d[d.len() / 2] < 0.02, "median depth change {}", d[d.len() / 2]);
    }

    #[test]
    fn motion_vectors_describe_the_image_motion() {
        let (cur, prev) = (orbit(2.5, 0.40, 0.2, 0.46), orbit(2.5, 0.37, 0.2, 0.46));
        let res = 192;
        let (fc, fp) = (render(&cur, res, (0.0, 0.0)), render(&prev, res, (0.0, 0.0)));
        let mv = motion_vectors(&cur, &prev, &fc, &Conv::default());
        let (mut e_warp, mut e_id, mut n) = (0.0f64, 0.0f64, 0);
        for i in 0..res * res {
            if fc.alpha[i] == 0.0 {
                continue;
            }
            let (px, py) = ((i % res) as f64 + 0.5, (i / res) as f64 + 0.5);
            let w = bilinear(&fp, px + mv[i][0] as f64, py + mv[i][1] as f64);
            let id = bilinear(&fp, px, py);
            if let (Some(w), Some(id)) = (w, id) {
                for k in 0..3 {
                    e_warp += (w[k] - fc.rgb[i * 3 + k]).abs() as f64;
                    e_id += (id[k] - fc.rgb[i * 3 + k]).abs() as f64;
                }
                n += 1;
            }
        }
        assert!(n > 2000, "enough overlapping pixels: {n}");
        let (e_warp, e_id) = (e_warp / n as f64, e_id / n as f64);
        assert!(e_warp < 0.5 * e_id, "following the vectors must explain the motion: warped {e_warp:.4} vs not moved {e_id:.4}");
        // and the flipped convention must NOT
        let mvf = motion_vectors(&cur, &prev, &fc, &Conv { mv_prev_minus_cur: false, ..Conv::default() });
        let mut e_flip = 0.0f64;
        let mut m = 0;
        for i in 0..res * res {
            if fc.alpha[i] == 0.0 {
                continue;
            }
            let (px, py) = ((i % res) as f64 + 0.5, (i / res) as f64 + 0.5);
            if let Some(w) = bilinear(&fp, px + mvf[i][0] as f64, py + mvf[i][1] as f64) {
                for k in 0..3 {
                    e_flip += (w[k] - fc.rgb[i * 3 + k]).abs() as f64;
                }
                m += 1;
            }
        }
        assert!(m > 0 && e_flip / m as f64 > 1.5 * e_warp, "flipped sign is clearly worse: {} vs {e_warp}", e_flip / m as f64);
    }

    #[test]
    fn ground_truth_has_soft_edges() {
        let cam = orbit(2.5, 0.3, 0.2, 0.46);
        let (_, a) = render_gt(&cam, 64, 3);
        assert!(a.iter().any(|v| *v > 0.0 && *v < 1.0), "anti-aliased silhouette");
    }
}
