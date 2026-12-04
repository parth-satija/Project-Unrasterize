//! Camera maths and view selection: a Rust port of the numpy parts of train_neural_impostor.py / view_impostor_3d.py.
//!
//! The Python code uses scipy's ConvexHull of the unit camera directions (= spherical Delaunay triangulation). For the
//! few hundred views an asset has, an exhaustive "empty half-space" test with early exit is exact, dependency free and
//! takes milliseconds, so that is what is used here.
use std::collections::HashMap;

pub type V3 = [f64; 3];

pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// Z-up spherical coordinates, as view_impostor_3d.azel_to_dir.
pub fn azel_to_dir(az_deg: f64, el_deg: f64) -> V3 {
    let (a, e) = (az_deg.to_radians(), el_deg.to_radians());
    [e.cos() * a.cos(), e.cos() * a.sin(), e.sin()]
}

/// Row-major 3x3 rotation, columns = camera x/y/z axes in world (Blender convention: looks down -Z, +Y toward world up).
pub fn camera_axes(fwd: V3) -> [f64; 9] {
    let f = scale(fwd, 1.0 / norm(fwd));
    let z = scale(f, -1.0);
    let up = [0.0, 0.0, 1.0];
    let zu = dot(z, up);
    let mut y = [up[0] - zu * z[0], up[1] - zu * z[1], up[2] - zu * z[2]];
    let ny = norm(y).max(1e-9);
    y = scale(y, 1.0 / ny);
    let x = cross(y, z);
    let mut r = [0.0; 9];
    for i in 0..3 {
        r[i * 3] = x[i];
        r[i * 3 + 1] = y[i];
        r[i * 3 + 2] = z[i];
    }
    r
}

fn inv3(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let c0 = cross(m[1], m[2]);
    let det = dot(m[0], c0);
    if det.abs() < 1e-12 {
        return None;
    }
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    // inverse = adj / det, with adj columns = cross products of the other two rows
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        r[i] = [c0[i] / det, c1[i] / det, c2[i] / det];
    }
    Some(r)
}

#[derive(Clone, Copy, Debug)]
pub struct Selection {
    pub idx: [usize; 6],
    pub bary: [f32; 6],
    pub valid: [bool; 6],
}

pub struct Selector {
    faces: Vec<[usize; 3]>,
    inv: Vec<[[f64; 3]; 3]>,
    /// neighbour face across the edge opposite vertex j
    nbr: Vec<[Option<usize>; 3]>,
    /// local index -> caller's index (identity unless built over a subset)
    map: Vec<usize>,
}

impl Selector {
    /// `dirs`: unit directions. `map[i]` is the index reported for dirs[i].
    pub fn new(dirs: &[V3], map: Vec<usize>) -> Result<Self, String> {
        let n = dirs.len();
        if n < 4 {
            return Err(format!("need at least 4 views, got {n}"));
        }
        let mut faces = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                for k in j + 1..n {
                    let (a, b, c) = (dirs[i], dirs[j], dirs[k]);
                    let nrm = cross(sub(b, a), sub(c, a));
                    let nn = norm(nrm);
                    if nn < 1e-12 {
                        continue;
                    }
                    let nrm = scale(nrm, 1.0 / nn);
                    let s = dot(nrm, a);
                    if s.abs() < 1e-9 {
                        continue;
                    }
                    let sg = s.signum();
                    let s = s.abs();
                    let mut ok = true;
                    for (m, d) in dirs.iter().enumerate() {
                        if m == i || m == j || m == k {
                            continue;
                        }
                        if sg * dot(nrm, *d) > s + 1e-9 {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        faces.push([i, j, k]);
                    }
                }
            }
        }
        let mut kept = Vec::new();
        let mut inv = Vec::new();
        for f in faces {
            if let Some(m) = inv3([dirs[f[0]], dirs[f[1]], dirs[f[2]]]) {
                kept.push(f);
                inv.push(m);
            }
        }
        if kept.is_empty() {
            return Err("no hull faces found (degenerate view set)".into());
        }
        let mut edges: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
        for (s, f) in kept.iter().enumerate() {
            for j in 0..3 {
                let (a, b) = (f[(j + 1) % 3], f[(j + 2) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push(s);
            }
        }
        let nbr = kept
            .iter()
            .enumerate()
            .map(|(s, f)| {
                let mut r = [None; 3];
                for j in 0..3 {
                    let (a, b) = (f[(j + 1) % 3], f[(j + 2) % 3]);
                    r[j] = edges[&(a.min(b), a.max(b))].iter().copied().find(|&o| o != s);
                }
                r
            })
            .collect();
        Ok(Self { faces: kept, inv, nbr, map })
    }

    pub fn n_faces(&self) -> usize {
        self.faces.len()
    }

    /// Triangle containing q (+ the 3 opposite vertices when k == 6), like ViewSelector.select.
    pub fn select(&self, q: V3, k: usize) -> Selection {
        let mut best = (f64::NEG_INFINITY, 0usize, [0.0f64; 3]);
        for (s, m) in self.inv.iter().enumerate() {
            let mut w = [0.0; 3];
            for c in 0..3 {
                w[c] = q[0] * m[0][c] + q[1] * m[1][c] + q[2] * m[2][c];
            }
            let mn = w[0].min(w[1]).min(w[2]);
            if mn > best.0 {
                best = (mn, s, w);
            }
        }
        let (_, s, w) = best;
        let tri = self.faces[s];
        let bw = [w[0].max(0.0), w[1].max(0.0), w[2].max(0.0)];
        let sum = (bw[0] + bw[1] + bw[2]).max(1e-9);
        let mut sel = Selection { idx: [self.map[tri[0]]; 6], bary: [0.0; 6], valid: [false; 6] };
        for c in 0..3 {
            sel.idx[c] = self.map[tri[c]];
            sel.bary[c] = (bw[c] / sum) as f32;
            sel.valid[c] = true;
        }
        if k == 6 {
            for j in 0..3 {
                if let Some(nb) = self.nbr[s][j] {
                    let extra: Vec<usize> = self.faces[nb].iter().copied().filter(|v| !tri.contains(v)).collect();
                    if extra.len() == 1 && !sel.idx[..3 + j].contains(&self.map[extra[0]]) {
                        sel.idx[3 + j] = self.map[extra[0]];
                        sel.valid[3 + j] = true;
                    }
                }
            }
        }
        sel
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fib(n: usize) -> Vec<V3> {
        let ga = std::f64::consts::PI * (3.0 - 5f64.sqrt());
        (0..n)
            .map(|i| {
                let z = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
                let r = (1.0 - z * z).sqrt();
                [r * (ga * i as f64).cos(), r * (ga * i as f64).sin(), z]
            })
            .collect()
    }

    #[test]
    fn hull_is_a_closed_triangulation() {
        for n in [24usize, 60, 100] {
            let s = Selector::new(&fib(n), (0..n).collect()).unwrap();
            assert_eq!(s.n_faces(), 2 * n - 4, "Euler: a sphere triangulation has 2n-4 faces");
        }
    }

    #[test]
    fn selection_reconstructs_the_query() {
        let d = fib(80);
        let s = Selector::new(&d, (0..80).collect()).unwrap();
        for (az, el) in [(10.0, 5.0), (200.0, -40.0), (95.0, 80.0), (-120.0, 30.0)] {
            let q = azel_to_dir(az, el);
            let sel = s.select(q, 6);
            let sum: f32 = sel.bary[..3].iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
            let mut r = [0.0; 3];
            for c in 0..3 {
                for i in 0..3 {
                    r[i] += sel.bary[c] as f64 * d[sel.idx[c]][i];
                }
            }
            let rn = norm(r);
            assert!(dot(scale(r, 1.0 / rn), q) > 0.999, "barycentric blend must point at q");
            assert!(sel.valid[..3].iter().all(|v| *v));
            let used: Vec<usize> = (0..6).filter(|&i| sel.valid[i]).map(|i| sel.idx[i]).collect();
            let mut u = used.clone();
            u.sort();
            u.dedup();
            assert_eq!(u.len(), used.len(), "no duplicate source views");
        }
    }

    #[test]
    fn camera_axes_is_orthonormal_and_looks_at_origin() {
        let q = azel_to_dir(40.0, 25.0);
        let r = camera_axes(scale(q, -1.0));
        for a in 0..3 {
            for b in 0..3 {
                let d: f64 = (0..3).map(|i| r[i * 3 + a] * r[i * 3 + b]).sum();
                assert!((d - if a == b { 1.0 } else { 0.0 }).abs() < 1e-12);
            }
        }
        // camera z axis (column 2) points from the object to the camera
        assert!((0..3).map(|i| r[i * 3 + 2] * q[i]).sum::<f64>() > 0.999999);
    }
}
