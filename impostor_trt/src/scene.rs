//! Scene mode, CPU side: a first-person player walking through a world of placed assets and light blocks.
//!
//! Nothing is rasterised. Every placed asset is drawn by the same neural impostor the orbit viewer uses (CUDA warp of the
//! K nearest source views + TensorRT network), once per visible object per frame:
//!
//!   * an object's local frame is the asset's own frame (origin = the point all dataset cameras look at, units of R);
//!     a placed object is (position, yaw, scale) in a Z-up world measured in metres (1 R = `scale` metres);
//!   * the "sprite camera" sits exactly at the player's eye (so the result re-projects onto the screen with a pure rotation,
//!     no parallax error) and looks at the object's origin. Its pose, expressed in the object's local frame, is the target
//!     camera of the unchanged warp / network. Far objects use a virtual camera at <= DIST_MAX R (the range the models
//!     are happy with) and the sprite is zoomed back to its true size;
//!   * the network's rgb / normal / alpha / depth are composited into the first-person image with a z-buffer and lit by the
//!     light blocks using the network's own normals (kernels.cu `k_sprite`).
//!
//! This file holds the world (objects, lights, player), collision, picking, and the per-frame planning that turns the world
//! into a `SceneFrame` for `pipeline::scene_gpu`.
use crate::asset::{Bounds, HostAsset};
use crate::geom::{camera_axes, dot, norm, scale as vscale, sub, V3};
use crate::pipeline::scene_gpu::{
    ObjDraw, SceneFrame, LIGHT_STRIDE, MAX_LIGHTS, MAX_OBJ, OBJ_STRIDE, SP_AMBIENT, SP_CAM_POS, SP_CAM_ROT, SP_FOG, SP_H, SP_LIGHTS,
    SP_NLIGHT, SP_OBJ, SP_TH_H, SP_TH_V, SP_W,
};
use crate::pipeline::FrameParams;
use crate::session::{DIST_MAX, DIST_MIN, DIST_TRAIN};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

pub const EYE_HEIGHT: f64 = 1.7;
pub const PLAYER_RADIUS: f64 = 0.3;
pub const PLAYER_HEIGHT: f64 = 1.8;
pub const WALK_SPEED: f64 = 3.2;
pub const SPRINT_SPEED: f64 = 6.5;
pub const GRAVITY: f64 = 20.0;
pub const JUMP_SPEED: f64 = 6.5;
/// edge length of a light block in metres
pub const LIGHT_SIZE: f64 = 0.4;
/// how far you can place things
pub const REACH: f64 = 12.0;
/// how far you can aim at (remove) things
pub const PICK_REACH: f64 = 16.0;
pub const MAX_DRAW_DIST: f64 = 120.0;
pub const SNAP_STEP: f64 = 0.5;
pub const MAX_LIGHT_BLOCKS: usize = 64;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Placed {
    pub asset: String,
    /// world position of the asset's local origin (the object is stood on the floor when placed)
    pub pos: V3,
    /// rotation about Z, radians
    pub yaw: f64,
    /// metres per R
    pub scale: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LightBlock {
    /// centre of the cube
    pub pos: V3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

/// The first-person player: a vertical capsule (circle in plan) with an eye 1.7 m above the feet.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Player {
    /// feet
    pub pos: V3,
    /// radians, 0 = looking along +X, counter-clockwise
    pub yaw: f64,
    pub pitch: f64,
    #[serde(skip)]
    pub vz: f64,
    #[serde(skip)]
    pub on_ground: bool,
}

impl Default for Player {
    fn default() -> Self {
        Self { pos: [0.0, -7.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, pitch: 0.0, vz: 0.0, on_ground: true }
    }
}

impl Player {
    pub fn eye(&self) -> V3 {
        [self.pos[0], self.pos[1], self.pos[2] + EYE_HEIGHT]
    }
    pub fn forward(&self) -> V3 {
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        [cp * self.yaw.cos(), cp * self.yaw.sin(), sp]
    }
}

/// What is saved to the scene file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Scene {
    pub objects: Vec<Placed>,
    pub lights: Vec<LightBlock>,
    pub player: Player,
    pub fov_deg: f64,
    /// 1 = the assets as trained, lower = darker (night), light blocks add on top
    pub ambient: f32,
    pub fog: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self { objects: Vec::new(), lights: Vec::new(), player: Player::default(), fov_deg: 75.0, ambient: 1.0, fog: 0.008 }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Item {
    Light,
    Asset(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    Object(usize),
    Light(usize),
}

/// What the crosshair points at.
#[derive(Clone, Debug, Default)]
pub struct Aim {
    /// floor point where the selected item would be placed
    pub target: Option<V3>,
    pub valid: bool,
    pub hit: Option<Hit>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoveInput {
    pub fwd: f64,
    pub strafe: f64,
    pub sprint: bool,
    pub jump: bool,
}

pub struct SceneState {
    pub scene: Scene,
    /// every asset that can currently be drawn: metadata + view selector (the pixels live in VRAM)
    pub hosts: HashMap<String, HostAsset>,
    pub item: Item,
    /// most recently selected assets (hotbar slots 2..)
    pub recent: Vec<String>,
    /// placement ghost
    pub yaw: f64,
    pub scale: f64,
    pub light_height: f64,
    pub light_color: [f32; 3],
    pub light_intensity: f32,
    pub light_range: f32,
    pub snap: bool,
    pub aim: Aim,
    pub msg: Option<(String, Instant)>,
}

pub struct BuildParams {
    pub w: u32,
    pub h: u32,
    pub h_full: f64,
    pub k: usize,
    pub multires: bool,
    /// the pipeline's current target resolution (the fallback when `res_list` is empty)
    pub res: usize,
    pub src_res: usize,
    /// target resolutions an object may use, ascending (LOD ladder). One entry = every object runs at that resolution.
    pub res_list: Vec<usize>,
    /// network pixels per screen pixel of the sprite: 1 = sharp 1:1, < 1 faster / softer, > 1 oversampled
    pub lod_scale: f64,
}

pub struct CamView {
    pub pos: V3,
    /// row-major, columns = camera x / y / z axes in world
    pub rot: [f64; 9],
    pub th_h: f64,
    pub th_v: f64,
}

pub struct ObjView {
    /// sprite camera position in the object's local frame (R units)
    pub tpos: V3,
    pub trot: [f64; 9],
    /// sprite camera axes in world space
    pub rs: [f64; 9],
    /// unit vector object -> camera in the local frame (view selection)
    pub dir: V3,
    pub ht: f64,
    /// D / D' (true over virtual camera distance)
    pub zoom_inv: f64,
    /// D - D' in R units
    pub dshift: f64,
    pub rect: [i32; 4],
    /// largest side (screen pixels) of the sprite frame, NOT clipped to the screen (infinite when a corner is behind the eye).
    /// A big object that is mostly off screen still needs the full network resolution.
    pub span_px: f64,
    /// scene z-depth of the object's origin
    pub depth: f64,
}

/// LOD: the smallest allowed resolution that gives about one network pixel per screen pixel of the sprite frame (`scale` > 1
/// oversamples, < 1 trades sharpness for speed). `list` is ascending and its last entry is the cap.
pub fn pick_res(list: &[usize], span_px: f64, scale: f64, fallback: usize) -> usize {
    let Some(&top) = list.last() else { return fallback };
    let need = span_px * scale;
    list.iter().copied().find(|r| *r as f64 >= need).unwrap_or(top)
}

fn rz_inv(c: f64, s: f64, v: V3) -> V3 {
    [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]
}

/// Plans one object: sprite camera, sprite extent and the screen rectangle it can cover. `None` = not visible.
pub fn object_view(cam: &CamView, w: u32, h: u32, pos: V3, yaw: f64, scale: f64, b: &Bounds, half_ext: f64, h_full: f64, multires: bool) -> Option<ObjView> {
    let d = sub(pos, cam.pos);
    let dist = norm(d);
    if !(dist > 1e-3) || dist > MAX_DRAW_DIST {
        return None;
    }
    let fwd = [-cam.rot[2], -cam.rot[5], -cam.rot[8]];
    let depth = dot(d, fwd);
    if depth + b.rad * scale < 0.05 {
        return None; // entirely behind the camera
    }
    let mut aim = vscale(d, 1.0 / dist);
    if aim[2].abs() > 0.99995 {
        aim[0] += 1e-3;
    }
    let rs = camera_axes(aim);
    let (c, s) = (yaw.cos(), yaw.sin());
    let tpos_true = rz_inv(c, s, vscale(d, -1.0 / scale)); // (eye - origin) / scale in the local frame
    let dist_r = norm(tpos_true);
    let dprime = dist_r.clamp(DIST_MIN, DIST_MAX);
    let zeta = dprime / dist_r;
    let tpos = vscale(tpos_true, zeta);
    let mut trot = [0.0; 9];
    for j in 0..3 {
        let l = rz_inv(c, s, [rs[j], rs[3 + j], rs[6 + j]]);
        for i in 0..3 {
            trot[i * 3 + j] = l[i];
        }
    }
    let dir = vscale(tpos_true, 1.0 / dist_r);
    let ht = if multires { (half_ext * DIST_TRAIN / dprime * 1.04).clamp(1e-3, h_full) } else { h_full };

    // screen rectangle of the sprite frame (its corners are real tangents +-ht * zeta around the sprite axis)
    let (wf, hf) = (w as f64, h as f64);
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut full = false;
    for &(sx, sy) in &[(-1.0f64, -1.0f64), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let v = [sx * ht * zeta, sy * ht * zeta, -1.0];
        let wd = [0usize, 1, 2].map(|i| rs[i * 3] * v[0] + rs[i * 3 + 1] * v[1] + rs[i * 3 + 2] * v[2]);
        let u = [0usize, 1, 2].map(|j| cam.rot[j] * wd[0] + cam.rot[3 + j] * wd[1] + cam.rot[6 + j] * wd[2]);
        let nz = -u[2];
        if nz <= 1e-3 {
            full = true;
            break;
        }
        let px = (u[0] / nz / cam.th_h * 0.5 + 0.5) * wf;
        let py = (0.5 - u[1] / nz / cam.th_v * 0.5) * hf;
        x0 = x0.min(px);
        y0 = y0.min(py);
        x1 = x1.max(px);
        y1 = y1.max(py);
    }
    let span_px = if full { f64::INFINITY } else { (x1 - x0).max(y1 - y0) };
    let rect = if full {
        [0, 0, w as i32, h as i32]
    } else {
        let r = [x0.floor() as i64 - 2, y0.floor() as i64 - 2, x1.ceil() as i64 + 2, y1.ceil() as i64 + 2];
        let r = [r[0].clamp(0, w as i64), r[1].clamp(0, h as i64), r[2].clamp(0, w as i64), r[3].clamp(0, h as i64)];
        if r[2] <= r[0] || r[3] <= r[1] {
            return None; // off screen: skip the whole network run
        }
        [r[0] as i32, r[1] as i32, r[2] as i32, r[3] as i32]
    };
    Some(ObjView { tpos, trot, rs, dir, ht, zoom_inv: dist_r / dprime, dshift: dist_r - dprime, rect, span_px, depth })
}

fn ray_cylinder(o: V3, d: V3, c: [f64; 2], r: f64, z0: f64, z1: f64) -> Option<f64> {
    let mut best: Option<f64> = None;
    let mut take = |t: f64| {
        if t > 0.0 && best.map_or(true, |b| t < b) {
            best = Some(t);
        }
    };
    let (ox, oy) = (o[0] - c[0], o[1] - c[1]);
    let a = d[0] * d[0] + d[1] * d[1];
    if a > 1e-12 {
        let b = 2.0 * (ox * d[0] + oy * d[1]);
        let cc = ox * ox + oy * oy - r * r;
        let disc = b * b - 4.0 * a * cc;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            for t in [(-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)] {
                let z = o[2] + t * d[2];
                if t > 0.0 && z >= z0 && z <= z1 {
                    take(t);
                    break;
                }
            }
        }
    }
    if d[2].abs() > 1e-12 {
        for zc in [z0, z1] {
            let t = (zc - o[2]) / d[2];
            if t > 0.0 {
                let (x, y) = (o[0] + t * d[0] - c[0], o[1] + t * d[1] - c[1]);
                if x * x + y * y <= r * r {
                    take(t);
                }
            }
        }
    }
    best
}

fn ray_box(o: V3, d: V3, c: V3, h: f64) -> Option<f64> {
    let (mut tmin, mut tmax) = (f64::NEG_INFINITY, f64::INFINITY);
    for a in 0..3 {
        if d[a].abs() < 1e-12 {
            if (o[a] - c[a]).abs() > h {
                return None;
            }
            continue;
        }
        let inv = 1.0 / d[a];
        let (t1, t2) = ((c[a] - h - o[a]) * inv, (c[a] + h - o[a]) * inv);
        tmin = tmin.max(t1.min(t2));
        tmax = tmax.min(t1.max(t2));
    }
    if tmin <= tmax && tmax > 0.0 {
        Some(tmin.max(0.0))
    } else {
        None
    }
}

fn dist2(a: V3, b: V3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

impl SceneState {
    pub fn new() -> Self {
        Self {
            scene: Scene::default(),
            hosts: HashMap::new(),
            item: Item::Asset(String::new()),
            recent: Vec::new(),
            yaw: 0.0,
            scale: 1.0,
            light_height: 1.6,
            light_color: [1.0, 0.82, 0.55],
            light_intensity: 1.2,
            light_range: 12.0,
            snap: false,
            aim: Aim::default(),
            msg: None,
        }
    }

    pub fn say(&mut self, m: impl Into<String>) {
        self.msg = Some((m.into(), Instant::now()));
    }

    pub fn bounds(&self, name: &str) -> Bounds {
        self.hosts.get(name).map(|h| h.bounds).unwrap_or(Bounds { zmin: -1.0, zmax: 1.0, rad_xy: 1.0, rad: 1.15 })
    }

    /// collision / footprint radius (metres) of an asset at a given scale
    pub fn footprint(&self, name: &str, scale: f64) -> f64 {
        (self.bounds(name).rad_xy * 0.95).max(0.9) * scale
    }

    pub fn select(&mut self, item: Item) {
        if let Item::Asset(n) = &item {
            self.recent.retain(|x| x != n);
            self.recent.insert(0, n.clone());
            self.recent.truncate(8);
        }
        self.item = item;
    }

    /// slot 1 = light block, slots 2.. = the most recently used assets
    pub fn hotbar(&self) -> Vec<Item> {
        let mut v = vec![Item::Light];
        v.extend(self.recent.iter().cloned().map(Item::Asset));
        v
    }

    pub fn names_used(&self) -> Vec<String> {
        let mut v: Vec<String> = self.scene.objects.iter().map(|o| o.asset.clone()).collect();
        v.sort();
        v.dedup();
        v
    }

    pub fn camera(&self, aspect: f64) -> CamView {
        let p = &self.scene.player;
        let th_v = (self.scene.fov_deg.to_radians() * 0.5).tan();
        CamView { pos: p.eye(), rot: camera_axes(p.forward()), th_h: th_v * aspect, th_v }
    }

    fn push_out(&self, pos: &mut V3) {
        for o in &self.scene.objects {
            let r = self.footprint(&o.asset, o.scale) + PLAYER_RADIUS;
            let (dx, dy) = (pos[0] - o.pos[0], pos[1] - o.pos[1]);
            let d2 = dx * dx + dy * dy;
            if d2 < r * r {
                let d = d2.sqrt();
                if d > 1e-6 {
                    pos[0] = o.pos[0] + dx / d * r;
                    pos[1] = o.pos[1] + dy / d * r;
                } else {
                    pos[0] = o.pos[0] + r;
                }
            }
        }
        let half = LIGHT_SIZE / 2.0;
        for l in &self.scene.lights {
            if pos[2] < l.pos[2] + half && pos[2] + PLAYER_HEIGHT > l.pos[2] - half {
                let r = half * 1.2 + PLAYER_RADIUS;
                let (dx, dy) = (pos[0] - l.pos[0], pos[1] - l.pos[1]);
                let d2 = dx * dx + dy * dy;
                if d2 < r * r {
                    let d = d2.sqrt();
                    if d > 1e-6 {
                        pos[0] = l.pos[0] + dx / d * r;
                        pos[1] = l.pos[1] + dy / d * r;
                    } else {
                        pos[0] = l.pos[0] + r;
                    }
                }
            }
        }
    }

    /// Walks / jumps the player for `dt` seconds, colliding with placed objects and light blocks.
    pub fn step(&mut self, mv: MoveInput, dt: f64) {
        let mut pl = self.scene.player.clone();
        let (cy, sy) = (pl.yaw.cos(), pl.yaw.sin());
        let mut wish = [cy * mv.fwd + sy * mv.strafe, sy * mv.fwd - cy * mv.strafe];
        let len = (wish[0] * wish[0] + wish[1] * wish[1]).sqrt();
        if len > 1.0 {
            wish[0] /= len;
            wish[1] /= len;
        }
        let speed = if mv.sprint { SPRINT_SPEED } else { WALK_SPEED };
        let (dx, dy) = (wish[0] * speed * dt, wish[1] * speed * dt);
        let steps = ((dx.hypot(dy) / 0.15).ceil() as usize).clamp(1, 16);
        for _ in 0..steps {
            pl.pos[0] += dx / steps as f64;
            pl.pos[1] += dy / steps as f64;
            self.push_out(&mut pl.pos);
        }
        if mv.jump && pl.on_ground {
            pl.vz = JUMP_SPEED;
            pl.on_ground = false;
        }
        pl.vz -= GRAVITY * dt;
        pl.pos[2] += pl.vz * dt;
        if pl.pos[2] <= 0.0 {
            pl.pos[2] = 0.0;
            pl.vz = 0.0;
            pl.on_ground = true;
        }
        self.scene.player = pl;
    }

    /// Recomputes what the crosshair points at and whether the selected item fits at the floor point it targets.
    pub fn update_aim(&mut self) {
        let eye = self.scene.player.eye();
        let d = self.scene.player.forward();
        let mut best: Option<(f64, Hit)> = None;
        for (i, o) in self.scene.objects.iter().enumerate() {
            let b = self.bounds(&o.asset);
            let r = (b.rad_xy * 0.9 * o.scale).max(0.15);
            let z0 = o.pos[2] + b.zmin * o.scale;
            let z1 = o.pos[2] + b.zmax * o.scale;
            if let Some(t) = ray_cylinder(eye, d, [o.pos[0], o.pos[1]], r, z0, z1) {
                if t <= PICK_REACH && best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, Hit::Object(i)));
                }
            }
        }
        for (i, l) in self.scene.lights.iter().enumerate() {
            if let Some(t) = ray_box(eye, d, l.pos, LIGHT_SIZE * 0.5) {
                if t <= PICK_REACH && best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, Hit::Light(i)));
                }
            }
        }
        let mut target = None;
        if d[2] < -1e-4 {
            let t = -eye[2] / d[2];
            if t > 0.3 && t <= REACH {
                let (mut x, mut y) = (eye[0] + t * d[0], eye[1] + t * d[1]);
                if self.snap {
                    x = (x / SNAP_STEP).round() * SNAP_STEP;
                    y = (y / SNAP_STEP).round() * SNAP_STEP;
                }
                target = Some([x, y, 0.0]);
            }
        }
        let mut valid = false;
        if let Some(t) = target {
            let foot = match &self.item {
                Item::Light => LIGHT_SIZE * 0.7,
                Item::Asset(n) => self.footprint(n, self.scale),
            };
            valid = self.scene.objects.iter().all(|o| dist2(t, o.pos) >= (foot + self.footprint(&o.asset, o.scale)) * 0.8)
                && self.scene.lights.iter().all(|l| dist2(t, l.pos) >= foot + LIGHT_SIZE * 0.5)
                && dist2(t, self.scene.player.pos) >= foot * 0.9 + PLAYER_RADIUS;
        }
        self.aim = Aim { target, valid, hit: best.map(|b| b.1) };
    }

    /// Places the selected item at the crosshair's floor point.
    pub fn place(&mut self) {
        let Some(t) = self.aim.target else {
            self.say("Aim at the floor (within 12 m) to place");
            return;
        };
        if !self.aim.valid {
            self.say("Can't place here: too close to another object or to you");
            return;
        }
        match self.item.clone() {
            Item::Light => {
                if self.scene.lights.len() >= MAX_LIGHT_BLOCKS {
                    self.say("Too many light blocks");
                    return;
                }
                self.scene.lights.push(LightBlock { pos: [t[0], t[1], self.light_height], color: self.light_color, intensity: self.light_intensity, range: self.light_range });
            }
            Item::Asset(name) => {
                if !self.hosts.contains_key(&name) {
                    self.say("That asset is not loaded yet");
                    return;
                }
                let b = self.bounds(&name);
                self.scene.objects.push(Placed { asset: name, pos: [t[0], t[1], -b.zmin * self.scale], yaw: self.yaw, scale: self.scale });
            }
        }
    }

    pub fn remove_aimed(&mut self) {
        match self.aim.hit {
            Some(Hit::Object(i)) if i < self.scene.objects.len() => {
                self.scene.objects.remove(i);
            }
            Some(Hit::Light(i)) if i < self.scene.lights.len() => {
                self.scene.lights.remove(i);
            }
            _ => {}
        }
        self.aim.hit = None;
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(&self.scene)?).with_context(|| format!("writing {}", path.display()))
    }

    /// Replaces the scene with the one in `path`; returns the assets it needs.
    pub fn load(&mut self, path: &Path) -> Result<Vec<String>> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        self.scene = serde_json::from_slice(&b).with_context(|| format!("parsing {}", path.display()))?;
        self.aim = Aim::default();
        Ok(self.names_used())
    }

    /// Turns the world into the GPU work for one frame: scene header, lights, and every visible object (far to near).
    pub fn build_frame(&self, bp: &BuildParams) -> SceneFrame {
        let (w, h) = (bp.w, bp.h);
        let cam = self.camera(w as f64 / h as f64);
        let sc = &self.scene;

        let mut head = vec![0f32; SP_OBJ];
        for i in 0..3 {
            head[SP_CAM_POS + i] = cam.pos[i] as f32;
        }
        for i in 0..9 {
            head[SP_CAM_ROT + i] = cam.rot[i] as f32;
        }
        head[SP_TH_H] = cam.th_h as f32;
        head[SP_TH_V] = cam.th_v as f32;
        head[SP_W] = w as f32;
        head[SP_H] = h as f32;
        head[SP_AMBIENT] = sc.ambient;
        head[SP_FOG] = sc.fog;

        // lights: the nearest ones (+ the placement ghost)
        struct L {
            pos: V3,
            color: [f32; 3],
            intensity: f32,
            range: f32,
            mode: f32,
            d: f64,
        }
        let ghost_light = matches!(self.item, Item::Light) && self.aim.target.is_some();
        let mut ls: Vec<L> = sc
            .lights
            .iter()
            .enumerate()
            .map(|(i, l)| L {
                pos: l.pos,
                color: l.color,
                intensity: l.intensity,
                range: l.range,
                mode: if self.aim.hit == Some(Hit::Light(i)) { 2.0 } else { 0.0 },
                d: norm(sub(l.pos, cam.pos)),
            })
            .collect();
        ls.sort_by(|a, b| a.d.partial_cmp(&b.d).unwrap_or(Ordering::Equal));
        ls.truncate(MAX_LIGHTS - ghost_light as usize);
        if let (true, Some(t)) = (ghost_light, self.aim.target) {
            ls.push(L { pos: [t[0], t[1], self.light_height], color: self.light_color, intensity: self.light_intensity, range: self.light_range, mode: 1.0, d: 0.0 });
        }
        for (i, l) in ls.iter().enumerate() {
            let o = SP_LIGHTS + i * LIGHT_STRIDE;
            for a in 0..3 {
                head[o + a] = l.pos[a] as f32;
                head[o + 4 + a] = l.color[a];
            }
            head[o + 3] = (LIGHT_SIZE / 2.0) as f32;
            head[o + 7] = l.intensity;
            head[o + 8] = l.range;
            head[o + 9] = l.mode;
        }
        head[SP_NLIGHT] = ls.len() as f32;

        // objects (+ the placement ghost)
        let ghost_placed = match (&self.item, self.aim.target) {
            (Item::Asset(n), Some(t)) if self.hosts.contains_key(n) => {
                let b = self.bounds(n);
                Some(Placed { asset: n.clone(), pos: [t[0], t[1], -b.zmin * self.scale], yaw: self.yaw, scale: self.scale })
            }
            _ => None,
        };
        let mut cands: Vec<(&Placed, [f32; 3], f32)> = Vec::new();
        for (i, o) in sc.objects.iter().enumerate() {
            let add = if self.aim.hit == Some(Hit::Object(i)) { [0.10, 0.10, 0.16] } else { [0.0; 3] };
            cands.push((o, add, 1.0));
        }
        if let Some(g) = &ghost_placed {
            cands.push((g, if self.aim.valid { [0.0, 0.04, 0.10] } else { [0.45, 0.0, 0.0] }, 0.55));
        }
        let mut draws: Vec<(f64, ObjDraw)> = Vec::new();
        for (o, add, alpha) in cands {
            let Some(host) = self.hosts.get(&o.asset) else { continue };
            let Some(v) = object_view(&cam, w, h, o.pos, o.yaw, o.scale, &host.bounds, host.half_ext, bp.h_full, bp.multires) else { continue };
            let sel = host.sel.select(v.dir, bp.k);
            let res_o = pick_res(&bp.res_list, v.span_px, bp.lod_scale, bp.res);
            let n = (2.0 * res_o as f64 * bp.h_full / (bp.src_res as f64 * v.ht)).ceil();
            let hole_iters = (n as usize).clamp(2, 12);
            let fp = FrameParams {
                tpos: [v.tpos[0] as f32, v.tpos[1] as f32, v.tpos[2] as f32],
                trot: v.trot.map(|x| x as f32),
                sel,
                view_t: 0,
                chan: 0,
                src: 0,
                ht: v.ht as f32,
                rel: (v.ht / bp.h_full) as f32,
            };
            let mut rec = [0f32; OBJ_STRIDE];
            rec[0] = v.ht as f32;
            rec[1] = o.scale as f32;
            rec[2] = o.yaw.cos() as f32;
            rec[3] = o.yaw.sin() as f32;
            for i in 0..9 {
                rec[4 + i] = v.rs[i] as f32;
            }
            rec[13] = alpha;
            rec[14..17].copy_from_slice(&add);
            rec[17] = v.zoom_inv as f32;
            rec[18] = v.dshift as f32;
            draws.push((v.depth, ObjDraw { asset: o.asset.clone(), fp, hole_iters, res: res_o, rect: v.rect, rec }));
        }
        draws.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal)); // far -> near
        if draws.len() > MAX_OBJ {
            let skip = draws.len() - MAX_OBJ;
            draws.drain(0..skip);
        }
        SceneFrame { w, h, head, objs: draws.into_iter().map(|d| d.1).collect() }
    }
}
