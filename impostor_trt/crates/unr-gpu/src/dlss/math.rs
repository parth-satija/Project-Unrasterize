//! Camera / jitter / motion-vector math for DLSS (pure, platform independent, unit-tested).
//!
//! Our camera: `rot` is row-major with COLUMNS = camera x (right), y (up), z (backwards) axes in world, `world = rot * cam + pos`,
//! the frame spans +-`ht` in tangent units on a square `res` x `res` grid, pixel (0,0) top-left (see kernels.cu).
//! Streamline's "view space" is the left-handed D3D one with +z FORWARD (sl_matrix_helpers.h builds cameraViewToWorld from
//! right / up / forward / position rows) and all its matrices are ROW-VECTOR matrices (`v' = v * M`). `sl_view` converts.
//!
//! Two conventions Streamline's public docs do not spell out are isolated in `Conv` so they can be flipped without touching code
//! (and are the first thing to check if the DLSS output shimmers or smears):
//!   * `mv_prev_minus_cur`: motion vector = previous pixel position - current one (the usual DLSS/FSR convention)
//!   * `jitter_sign`: sign of the jitter offset handed to Streamline relative to the shift applied to the camera
use super::abi::*;

#[derive(Clone, Copy, Debug)]
pub struct Conv {
    pub mv_prev_minus_cur: bool,
    pub jitter_sign: f32,
}
impl Default for Conv {
    fn default() -> Self {
        Self { mv_prev_minus_cur: true, jitter_sign: 1.0 }
    }
}

/// van der Corput / Halton radical inverse (index >= 1)
pub fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f64, 0.0f64);
    while i > 0 {
        f /= base as f64;
        r += f * (i % base) as f64;
        i /= base;
    }
    r as f32
}

/// NVIDIA's recommendation: 8 * (output / render)^2 phases, at least 8
pub fn jitter_phases(render_w: u32, out_w: u32) -> u32 {
    let s = out_w as f64 / render_w.max(1) as f64;
    ((8.0 * s * s).round() as u32).max(8)
}

/// sub-pixel offset in [-0.5, 0.5) (render pixels) for `frame`
pub fn jitter(frame: u32, phases: u32) -> (f32, f32) {
    let i = frame % phases.max(1) + 1;
    (halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

#[derive(Clone, Copy, Debug)]
pub struct Cam {
    pub pos: [f64; 3],
    /// row-major, columns = camera axes in world
    pub rot: [f64; 9],
    /// half-extent of the frame in tangent units
    pub ht: f64,
}
impl Cam {
    pub fn right(&self) -> [f64; 3] {
        [self.rot[0], self.rot[3], self.rot[6]]
    }
    pub fn up(&self) -> [f64; 3] {
        [self.rot[1], self.rot[4], self.rot[7]]
    }
    pub fn fwd(&self) -> [f64; 3] {
        [-self.rot[2], -self.rot[5], -self.rot[8]]
    }
    /// world point -> Streamline view space (x right, y up, z forward)
    pub fn sl_view(&self, w: [f64; 3]) -> [f64; 3] {
        let d = [w[0] - self.pos[0], w[1] - self.pos[1], w[2] - self.pos[2]];
        let dot = |a: [f64; 3]| a[0] * d[0] + a[1] * d[1] + a[2] * d[2];
        [dot(self.right()), dot(self.up()), dot(self.fwd())]
    }
    /// Streamline view point -> world
    pub fn sl_world(&self, v: [f64; 3]) -> [f64; 3] {
        let (r, u, f) = (self.right(), self.up(), self.fwd());
        [0, 1, 2].map(|i| self.pos[i] + r[i] * v[0] + u[i] * v[1] + f[i] * v[2])
    }
}

pub type M4 = [[f64; 4]; 4];

pub fn mat_mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            r[i][j] = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

/// general 4x4 inverse (Gauss-Jordan, partial pivoting)
pub fn mat_inv(m: &M4) -> M4 {
    let mut a = *m;
    let mut inv = [[0.0; 4]; 4];
    for i in 0..4 {
        inv[i][i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().partial_cmp(&a[y][c].abs()).unwrap()).unwrap();
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        if d.abs() < 1e-300 {
            return [[f64::NAN; 4]; 4];
        }
        for j in 0..4 {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                for j in 0..4 {
                    a[r][j] -= f * a[c][j];
                    inv[r][j] -= f * inv[c][j];
                }
            }
        }
    }
    inv
}

/// Row-vector D3D left-handed perspective for a square frame of half-extent `ht`, depth range [0, 1] (not inverted):
/// clip = [x y z 1] * M  ->  x/ht, y/ht, z*f/(f-n) - n*f/(f-n), w = z
pub fn view_to_clip(ht: f64, near: f64, far: f64) -> M4 {
    let q = far / (far - near);
    [[1.0 / ht, 0.0, 0.0, 0.0], [0.0, 1.0 / ht, 0.0, 0.0], [0.0, 0.0, q, 1.0], [0.0, 0.0, -near * q, 0.0]]
}

/// hardware depth value for a view-space z (the value DLSS reads from the depth texture)
pub fn depth_ndc(z: f64, near: f64, far: f64) -> f64 {
    far * (z - near) / ((far - near) * z)
}

/// cameraViewToWorld as Streamline builds it (rows: right, up, forward, position)
pub fn view_to_world(c: &Cam) -> M4 {
    let (r, u, f) = (c.right(), c.up(), c.fwd());
    [[r[0], r[1], r[2], 0.0], [u[0], u[1], u[2], 0.0], [f[0], f[1], f[2], 0.0], [c.pos[0], c.pos[1], c.pos[2], 1.0]]
}

/// pixel position (continuous, pixel centres at +0.5) of a view-space point on a `res` grid, plus no jitter
pub fn project_px(ht: f64, res: f64, v: [f64; 3]) -> (f64, f64) {
    let (nx, ny) = (v[0] / (v[2] * ht), v[1] / (v[2] * ht));
    ((nx * 0.5 + 0.5) * res, (1.0 - (ny * 0.5 + 0.5)) * res)
}

/// The surface seen at pixel (px, py) (continuous coords) with view-space depth `z` in `cur`, seen from `prev`:
/// returns the motion vector in pixels of the (cur_res, cur.ht) grid scale `prev_res` for the previous frame.
/// `world` is static (objects do not move in the scenes we render; only the camera does).
pub fn motion_vector(cur: &Cam, cur_res: f64, prev: &Cam, prev_res: f64, px: f64, py: f64, z: f64, conv: &Conv) -> (f64, f64) {
    let (nx, ny) = ((px / cur_res) * 2.0 - 1.0, 1.0 - (py / cur_res) * 2.0);
    let v = [nx * cur.ht * z, ny * cur.ht * z, z];
    let w = cur.sl_world(v);
    let pv = prev.sl_view(w);
    let (qx, qy) = project_px(prev.ht, prev_res, pv);
    // express in current-grid pixels so one `mvecScale = 1/cur_res` serves both
    let k = cur_res / prev_res;
    let (dx, dy) = (qx * k - px, qy * k - py);
    if conv.mv_prev_minus_cur { (dx, dy) } else { (-dx, -dy) }
}

/// The `sl::Constants` for one frame of one viewport. `res` = render resolution (square). `reset` = history is invalid.
pub fn build_constants(cur: &Cam, prev: &Cam, res: u32, near: f64, far: f64, jit: (f32, f32), reset: bool, conv: &Conv) -> Constants {
    let rows = |m: &M4| Float4x4::from_rows(m.map(|r| r.map(|x| x as f32)));
    let p_cur = view_to_clip(cur.ht, near, far);
    let p_prev = view_to_clip(prev.ht, near, far);
    let clip_to_view = mat_inv(&p_cur);
    let clip_to_prev = mat_mul(&mat_mul(&mat_mul(&clip_to_view, &view_to_world(cur)), &mat_inv(&view_to_world(prev))), &p_prev);
    let mut c = Constants::new();
    c.camera_view_to_clip = rows(&p_cur);
    c.clip_to_camera_view = rows(&clip_to_view);
    c.clip_to_lens_clip = Float4x4::from_rows([[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]);
    c.clip_to_prev_clip = rows(&clip_to_prev);
    c.prev_clip_to_clip = rows(&mat_inv(&clip_to_prev));
    c.jitter_offset = Float2::new(jit.0 * conv.jitter_sign, jit.1 * conv.jitter_sign);
    c.mvec_scale = Float2::new(1.0 / res as f32, 1.0 / res as f32);
    c.camera_pinhole_offset = Float2::new(0.0, 0.0);
    let f3 = |v: [f64; 3]| Float3::new(v[0] as f32, v[1] as f32, v[2] as f32);
    c.camera_pos = f3(cur.pos);
    c.camera_up = f3(cur.up());
    c.camera_right = f3(cur.right());
    c.camera_fwd = f3(cur.fwd());
    c.camera_near = near as f32;
    c.camera_far = far as f32;
    c.camera_fov = (2.0 * cur.ht.atan()) as f32;
    c.camera_aspect_ratio = 1.0;
    c.motion_vectors_invalid_value = -f32::MAX; // unused: our vectors are complete
    c.depth_inverted = B_FALSE;
    c.camera_motion_included = B_TRUE; // the kernel writes camera + object motion
    c.motion_vectors3_d = B_FALSE;
    c.reset = boolean(reset);
    c.orthographic_projection = B_FALSE;
    c.motion_vectors_dilated = B_FALSE;
    c.motion_vectors_jittered = B_FALSE;
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cam_at(pos: [f64; 3], ht: f64) -> Cam {
        // look at the origin from `pos`, world up = +Z (same construction as geom::camera_axes)
        let f = {
            let n = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2]).sqrt();
            [-pos[0] / n, -pos[1] / n, -pos[2] / n]
        };
        let up = [0.0, 0.0, 1.0];
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let norm = |a: [f64; 3]| {
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
            [a[0] / n, a[1] / n, a[2] / n]
        };
        let r = norm(cross(f, up));
        let u = cross(r, f);
        let z = [-f[0], -f[1], -f[2]];
        Cam { pos, rot: [r[0], u[0], z[0], r[1], u[1], z[1], r[2], u[2], z[2]], ht }
    }

    #[test]
    fn halton_known_values() {
        assert_eq!([1, 2, 3, 4].map(|i| halton(i, 2)), [0.5, 0.25, 0.75, 0.125]);
        assert!((halton(1, 3) - 1.0 / 3.0).abs() < 1e-7 && (halton(2, 3) - 2.0 / 3.0).abs() < 1e-7 && (halton(3, 3) - 1.0 / 9.0).abs() < 1e-7);
    }
    #[test]
    fn jitter_phase_count_and_range() {
        assert_eq!(jitter_phases(256, 256), 8);
        assert_eq!(jitter_phases(256, 768), 72); // 8 * 3^2
        for f in 0..200 {
            let (x, y) = jitter(f, 72);
            assert!((-0.5..0.5).contains(&x) && (-0.5..0.5).contains(&y));
        }
        assert_eq!(jitter(0, 8), jitter(8, 8)); // the sequence repeats
    }
    #[test]
    fn depth_maps_near_to_zero_and_far_to_one() {
        assert!(depth_ndc(0.1, 0.1, 50.0).abs() < 1e-12);
        assert!((depth_ndc(50.0, 0.1, 50.0) - 1.0).abs() < 1e-12);
        let m = view_to_clip(0.5, 0.1, 50.0);
        let z = 3.0;
        let clip_z = z * m[2][2] + m[3][2];
        assert!((clip_z / (z * m[2][3]) - depth_ndc(z, 0.1, 50.0)).abs() < 1e-12);
    }
    #[test]
    fn view_space_roundtrip_and_orientation() {
        let c = cam_at([2.0, 1.0, 0.5], 0.4);
        let w = [0.3, -0.2, 0.1];
        let v = c.sl_view(w);
        let back = c.sl_world(v);
        for i in 0..3 {
            assert!((back[i] - w[i]).abs() < 1e-12);
        }
        assert!(v[2] > 0.0, "the origin is in front of a camera looking at it");
        let o = c.sl_view([0.0; 3]);
        assert!(o[0].abs() < 1e-12 && o[1].abs() < 1e-12, "the look-at point projects to the centre");
    }
    #[test]
    fn no_camera_motion_gives_zero_vectors() {
        let c = cam_at([2.5, 0.0, 0.3], 0.46);
        let (dx, dy) = motion_vector(&c, 256.0, &c, 256.0, 100.5, 60.5, 2.4, &Conv::default());
        assert!(dx.abs() < 1e-9 && dy.abs() < 1e-9);
    }
    #[test]
    fn orbit_motion_matches_direct_reprojection() {
        let (cur, prev) = (cam_at([2.5, 0.2, 0.3], 0.46), cam_at([2.45, 0.0, 0.3], 0.46));
        let (px, py, z) = (140.5, 90.5, 2.2);
        let (dx, dy) = motion_vector(&cur, 256.0, &prev, 256.0, px, py, z, &Conv::default());
        // independent route: pixel -> world -> previous pixel
        let (nx, ny) = (px / 256.0 * 2.0 - 1.0, 1.0 - py / 256.0 * 2.0);
        let w = cur.sl_world([nx * cur.ht * z, ny * cur.ht * z, z]);
        let (qx, qy) = project_px(prev.ht, 256.0, prev.sl_view(w));
        assert!((dx - (qx - px)).abs() < 1e-9 && (dy - (qy - py)).abs() < 1e-9);
        assert!(dx.abs() > 0.1, "a camera that moved must produce a non-zero vector");
        let flipped = motion_vector(&cur, 256.0, &prev, 256.0, px, py, z, &Conv { mv_prev_minus_cur: false, ..Conv::default() });
        assert!((flipped.0 + dx).abs() < 1e-9 && (flipped.1 + dy).abs() < 1e-9);
    }
    #[test]
    fn clip_to_prev_clip_agrees_with_the_pixel_route() {
        // the matrix Streamline gets must move a current clip-space point exactly where `motion_vector` says it went
        let (cur, prev) = (cam_at([2.5, 0.2, 0.3], 0.46), cam_at([2.45, 0.0, 0.3], 0.46));
        let c = build_constants(&cur, &prev, 256, 0.05, 20.0, (0.0, 0.0), false, &Conv::default());
        let m = c.clip_to_prev_clip.row;
        let (px, py, z) = (140.5f64, 90.5f64, 2.2f64);
        let (nx, ny) = (px / 256.0 * 2.0 - 1.0, 1.0 - py / 256.0 * 2.0);
        let q = depth_ndc(z, 0.05, 20.0);
        let v = [nx as f32, ny as f32, q as f32, 1.0];
        let row = |i: usize| [m[i].x, m[i].y, m[i].z, m[i].w];
        let mut o = [0f32; 4];
        for j in 0..4 {
            o[j] = v[0] * row(0)[j] + v[1] * row(1)[j] + v[2] * row(2)[j] + v[3] * row(3)[j];
        }
        let (ox, oy) = ((o[0] / o[3]) as f64, (o[1] / o[3]) as f64);
        let (qx, qy) = ((ox * 0.5 + 0.5) * 256.0, (1.0 - (oy * 0.5 + 0.5)) * 256.0);
        let (dx, dy) = motion_vector(&cur, 256.0, &prev, 256.0, px, py, z, &Conv::default());
        assert!((qx - (px + dx)).abs() < 2e-2 && (qy - (py + dy)).abs() < 2e-2, "({qx},{qy}) vs ({},{})", px + dx, py + dy);
    }
    #[test]
    fn constants_are_fully_specified() {
        let c0 = cam_at([2.5, 0.0, 0.3], 0.46);
        let c = build_constants(&c0, &c0, 256, 0.05, 20.0, (0.25, -0.25), true, &Conv::default());
        assert_eq!(c.reset, B_TRUE);
        assert_eq!(c.camera_motion_included, B_TRUE);
        assert_ne!(c.depth_inverted, B_INVALID);
        assert_ne!(c.motion_vectors3_d, B_INVALID);
        assert!((c.mvec_scale.x - 1.0 / 256.0).abs() < 1e-9);
        assert_eq!((c.jitter_offset.x, c.jitter_offset.y), (0.25, -0.25));
        assert!(c.camera_near != INVALID_FLOAT && c.camera_far != INVALID_FLOAT && c.camera_fov != INVALID_FLOAT);
    }
}
