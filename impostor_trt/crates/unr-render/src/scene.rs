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
use unr_assets::asset::{Bounds, HostAsset};
use unr_math::geom::{camera_axes, dot, norm, scale as vscale, sub, Selection, V3};
use unr_gpu::pipeline::scene_gpu::{
    ObjDraw, SceneFrame, LIGHT_STRIDE, MAX_LIGHTS, MAX_OBJ, OBJ_STRIDE, SP_AMBIENT, SP_CAM_POS, SP_CAM_ROT, SP_FOG, SP_H, SP_LIGHTS,
    SP_NLIGHT, SP_OBJ, SP_TH_H, SP_TH_V, SP_W,
};
use unr_gpu::pipeline::FrameParams;
use unr_assets::{DIST_MAX, DIST_MIN, DIST_TRAIN};
use unr_world::components::{Camera, Collider, Controller, Environment, Light, NeuralSprite, PlayerRig, Transform};
use unr_world::legacy;
use unr_world::{Entity, World};
use anyhow::{Context, Result};
use std::cmp::Ordering;
use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

pub use unr_world::legacy::{EYE_HEIGHT, LIGHT_SIZE, PLAYER_HEIGHT, PLAYER_RADIUS};
pub const WALK_SPEED: f64 = 3.2;
pub const SPRINT_SPEED: f64 = 6.5;
pub const GRAVITY: f64 = 20.0;
pub const JUMP_SPEED: f64 = 6.5;
/// how far you can place things
pub const REACH: f64 = 12.0;
/// how far you can aim at (remove) things
pub const PICK_REACH: f64 = 16.0;
pub const MAX_DRAW_DIST: f64 = 120.0;
pub const SNAP_STEP: f64 = 0.5;
pub const MAX_LIGHT_BLOCKS: usize = 64;

pub use unr_world::legacy::{LightBlock, Placed, Scene};

/// The player as the renderer and the HUD see it: feet position, heading, pitch, and the eye (the camera entity's world position).
#[derive(Clone, Copy, Debug)]
pub struct PlayerPose {
    /// feet
    pub pos: V3,
    /// radians, 0 = looking along +X, counter-clockwise
    pub yaw: f64,
    pub pitch: f64,
    pub eye: V3,
}

impl PlayerPose {
    pub fn forward(&self) -> V3 {
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        [cp * self.yaw.cos(), cp * self.yaw.sin(), sp]
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum Item {
    Light,
    Asset(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    Object(Entity),
    Light(Entity),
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
    /// the world: objects, light blocks, the player and its camera are entities; ambient / fog are a resource.
    /// Every write goes through `World`, so `ecs.version()` says whether anything the renderer reads has changed.
    pub ecs: World,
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
    /// which object's network output sits in which GPU sprite slot
    pub sprites: SpriteCache,
    /// a cached sprite is reused while its virtual camera moved less than this many degrees (0 = only when exactly unchanged)
    pub sprite_tol_deg: f64,
    /// most network passes per frame for sprites that went stale or are new (0 = no limit); see `build_frame`
    pub sprite_budget: usize,
    /// max time one scene frame may take (ms, 0 = off). A CEILING, not a target: when a frame runs over, the number of network
    /// passes of the following frames is cut; short frames are never padded. Applies together with `sprite_budget` (the stricter
    /// of the two wins); see `adapt_pass_budget`
    pub frame_ms_target: f64,
    /// adaptive limit for the summed weight of the network passes of a frame (see `pass_weight`); steered by `adapt_pass_budget`
    pub pass_budget_w: f64,
    /// smoothed measured cost of a scene frame in ms (CPU work + waiting for the GPU), for the HUD
    pub work_ms: f64,
    /// settings of the random population (Populate in the scene panel)
    pub populate: PopulateCfg,
}

/// Small deterministic PRNG (splitmix64): `populate` has to be repeatable from a seed and needs nothing more than this.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// uniform in 0..n
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

/// One distance band of the random population: `count` objects, horizontal distance from the player in [min_m, max_m].
#[derive(Clone, Debug)]
pub struct Band {
    pub label: String,
    pub count: usize,
    pub min_m: f64,
    pub max_m: f64,
}

/// Settings of "populate the scene with random assets".
#[derive(Clone, Debug)]
pub struct PopulateCfg {
    pub bands: Vec<Band>,
    /// how many different assets to draw from (each costs VRAM: at most `MAX_RESIDENT` fit)
    pub variety: usize,
    /// random size factor in [1 - v, 1 + v] around the current scale slider
    pub size_var: f64,
    /// 360 = all around the player; less = a wedge centred on where the player looks now
    pub arc_deg: f64,
    /// remove the existing objects first (the player's light blocks always stay)
    pub clear_first: bool,
    /// 0 = a new arrangement every time, anything else repeats the same one
    pub seed: u64,
}

impl Default for PopulateCfg {
    fn default() -> Self {
        let band = |l: &str, count, min_m, max_m| Band { label: l.to_string(), count, min_m, max_m };
        Self {
            bands: vec![band("near", 5, 4.0, 10.0), band("medium", 10, 10.0, 25.0), band("distant", 50, 25.0, 60.0), band("very far", 100, 60.0, 115.0)],
            variety: 6,
            size_var: 0.25,
            arc_deg: 360.0,
            clear_first: true,
            seed: 0,
        }
    }
}

/// Sprite cache key of the placement ghost: it moves every frame, so it gets ONE entry (and one slot) of its own instead of a
/// new one per position.
pub const GHOST_KEY: u64 = 0x6768_6F73_7400_0001;

/// Relative cost of one network pass at sprite resolution `res`: a fixed part (kernel launches, TensorRT enqueue) plus a part
/// that grows with the pixel count. Only the ratios matter: `adapt_pass_budget` scales the budget to whatever the GPU manages.
fn pass_weight(res: usize) -> f64 {
    1.0 + (res as f64 / 64.0).powi(2)
}

/// Identity of a placed object for the sprite cache: asset + placement.
fn placed_key(o: &Placed) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    (&o.asset, o.pos[0].to_bits(), o.pos[1].to_bits(), o.pos[2].to_bits(), o.yaw.to_bits(), o.scale.to_bits()).hash(&mut h);
    h.finish()
}

/// Everything besides the object itself that decides what its network output looks like and how many pixels it has: when this
/// changes (model, LOD ladder, quality), every cached sprite is stale.
fn cache_cfg(bp: &BuildParams) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    (bp.h_full.to_bits(), bp.k, bp.multires, bp.res, bp.src_res, &bp.res_list, bp.lod_scale.to_bits()).hash(&mut h);
    h.finish()
}

/// What a cached sprite (an object's network output, kept in GPU sprite slot `slot`) was rendered from.
pub struct SpriteEntry {
    pub slot: usize,
    pub asset: String,
    /// the virtual sprite camera the network ran with (object-local frame, R units)
    pub tpos: [f32; 3],
    /// its crop (half extent in tangent units)
    pub ht: f32,
    /// the source views it blended
    pub sel: Selection,
    pub res: usize,
    pub last_used: u64,
}

impl SpriteEntry {
    /// Is this sprite still a faithful picture of the object for the current frame? Yes when it shows the same asset from the
    /// same source views, the virtual camera has not moved by more than `tol` (radians, relative to its distance: an angle
    /// for a sideways move, a ratio for a dolly) and it has enough, but not much more than enough, pixels (shrinking a sprite by
    /// more than 2x without mip-maps would alias, so it is re-rendered smaller).
    fn reusable(&self, asset: &str, tpos: [f32; 3], sel: &Selection, res: usize, tol: f64) -> bool {
        if self.asset != asset || self.res < res || self.res > res * 2 {
            return false;
        }
        for i in 0..6 {
            if self.sel.valid[i] != sel.valid[i] || (sel.valid[i] && self.sel.idx[i] != sel.idx[i]) {
                return false;
            }
        }
        let t0 = [self.tpos[0] as f64, self.tpos[1] as f64, self.tpos[2] as f64];
        let d = [tpos[0] as f64 - t0[0], tpos[1] as f64 - t0[1], tpos[2] as f64 - t0[2]];
        norm(d) <= tol * norm(t0)
    }

    /// `None` = still a faithful picture (`reusable`). `Some(u)` = stale: for a camera that moved, u is how many times over the
    /// tolerance it is; for any other reason (other source views, not enough pixels) a fixed 4. Used to decide which stale sprites
    /// get one of the few network passes of a frame.
    fn staleness(&self, tpos: [f32; 3], sel: &Selection, res: usize, tol: f64) -> Option<f64> {
        if self.reusable(&self.asset, tpos, sel, res, tol) {
            return None;
        }
        let t0 = [self.tpos[0] as f64, self.tpos[1] as f64, self.tpos[2] as f64];
        let d = [tpos[0] as f64 - t0[0], tpos[1] as f64 - t0[1], tpos[2] as f64 - t0[2]];
        let ratio = norm(d) / (norm(t0).max(1e-9) * tol.max(1e-3));
        Some(ratio.max(4.0))
    }
}

/// CPU-side bookkeeping of the GPU sprite slots (`pipeline::scene_gpu`): which object's network output sits in which slot, and
/// what it was rendered from. Turning your head, changing lights / fog / ambient, or the crosshair highlight changes nothing a
/// sprite depends on, so those frames only composite. Only objects whose sprite went stale run warp + network again.
pub struct SpriteCache {
    entries: HashMap<u64, SpriteEntry>,
    /// slot -> the key that owns it
    slots: [Option<u64>; MAX_OBJ],
    tick: u64,
    /// `cache_cfg` the entries were rendered under
    cfg: u64,
}

impl SpriteCache {
    pub fn new() -> Self {
        Self { entries: HashMap::new(), slots: [None; MAX_OBJ], tick: 0, cfg: 0 }
    }

    /// Forget every sprite of an asset (it was unloaded from VRAM).
    pub fn drop_asset(&mut self, name: &str) {
        let keys: Vec<u64> = self.entries.iter().filter(|(_, e)| e.asset == name).map(|(k, _)| *k).collect();
        for k in keys {
            if let Some(e) = self.entries.remove(&k) {
                if self.slots[e.slot] == Some(k) {
                    self.slots[e.slot] = None;
                }
            }
        }
    }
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
/// `over` = `(ht, dprime)` of an already rendered (cached) sprite: the sprite is then framed and scaled by ITS crop and virtual
/// camera distance instead of the ones this frame's distance would pick (the sprite camera pose is not used for reused sprites).
pub fn object_view(cam: &CamView, w: u32, h: u32, pos: V3, yaw: f64, scale: f64, b: &Bounds, half_ext: f64, h_full: f64, multires: bool, over: Option<(f64, f64)>) -> Option<ObjView> {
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
    let dprime = over.map_or_else(|| dist_r.clamp(DIST_MIN, DIST_MAX), |o| o.1);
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
    let ht = match over {
        Some(o) => o.0,
        None if multires => (half_ext * DIST_TRAIN / dprime * 1.04).clamp(1e-3, h_full),
        None => h_full,
    };

    // screen rectangle of the sprite frame (its corners are real tangents +-ht * zeta around the sprite axis)
    let (wf, hf) = (w as f64, h as f64);
    // camera-space corners of the sprite window: the rays at +-ht * zeta around the sprite axis
    let mut us = [[0.0f64; 3]; 4];
    for (k, &(sx, sy)) in [(-1.0f64, -1.0f64), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)].iter().enumerate() {
        let v = [sx * ht * zeta, sy * ht * zeta, -1.0];
        let wd = [0usize, 1, 2].map(|i| rs[i * 3] * v[0] + rs[i * 3 + 1] * v[1] + rs[i * 3 + 2] * v[2]);
        us[k] = [0usize, 1, 2].map(|j| cam.rot[j] * wd[0] + cam.rot[3 + j] * wd[1] + cam.rot[6 + j] * wd[2]);
    }
    const NEAR: f64 = 1e-3;
    let behind = us.iter().any(|u| -u[2] <= NEAR);
    // The window's outline clipped to the half-space in front of the eye. It is a convex polygon, so projecting its vertices gives
    // its exact footprint on the screen. (An object beside you has a window that reaches behind the eye plane although none of it
    // is on screen: that must cull it, not draw it full screen at the top resolution.)
    let mut poly: Vec<[f64; 3]> = Vec::with_capacity(8);
    if behind {
        let ring = [us[0], us[1], us[3], us[2]];
        for i in 0..4 {
            let (a, b) = (ring[i], ring[(i + 1) % 4]);
            let (na, nb) = (-a[2], -b[2]);
            if na > NEAR {
                poly.push(a);
            }
            if (na > NEAR) != (nb > NEAR) {
                let t = (NEAR - na) / (nb - na);
                poly.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), -NEAR]);
            }
        }
        if poly.is_empty() {
            return None; // entirely behind the eye
        }
    } else {
        poly.extend_from_slice(&us);
    }
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for u in &poly {
        let nz = -u[2];
        let px = ((u[0] / nz / cam.th_h * 0.5 + 0.5) * wf).clamp(-1e7, 1e7);
        let py = ((0.5 - u[1] / nz / cam.th_v * 0.5) * hf).clamp(-1e7, 1e7);
        x0 = x0.min(px);
        y0 = y0.min(py);
        x1 = x1.max(px);
        y1 = y1.max(py);
    }
    // a window that reaches behind the eye blows up on screen: it needs the full resolution (as before)
    let span_px = if behind { f64::INFINITY } else { (x1 - x0).max(y1 - y0) };
    let r = [x0.floor() as i64 - 2, y0.floor() as i64 - 2, x1.ceil() as i64 + 2, y1.ceil() as i64 + 2];
    let r = [r[0].clamp(0, w as i64), r[1].clamp(0, h as i64), r[2].clamp(0, w as i64), r[3].clamp(0, h as i64)];
    if r[2] <= r[0] || r[3] <= r[1] {
        return None; // off screen: skip the whole network run
    }
    let rect = [r[0] as i32, r[1] as i32, r[2] as i32, r[3] as i32];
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
            ecs: legacy::import(&Scene::default()),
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
            sprites: SpriteCache::new(),
            sprite_tol_deg: 0.5,
            sprite_budget: 8,
            frame_ms_target: 25.0,
            pass_budget_w: 16.0,
            work_ms: 0.0,
            populate: PopulateCfg::default(),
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
        let mut v: Vec<String> = self.ecs.query::<NeuralSprite>().map(|(_, s)| s.asset.clone()).collect();
        v.sort();
        v.dedup();
        v
    }

    // ---- the world, as the app sees it -------------------------------------------------------------------------------------------

    fn rig(&self) -> PlayerRig {
        *self.ecs.resource::<PlayerRig>().expect("the world always has a player rig")
    }

    /// Player pose from the entities: feet and heading from the body, pitch from the camera, and the eye = the camera entity's
    /// local position carried through the body's yaw (the camera is a child of the player).
    pub fn player(&self) -> PlayerPose {
        let rig = self.rig();
        let body = self.ecs.get::<Transform>(rig.player).copied().unwrap_or_default();
        let cam = self.ecs.get::<Transform>(rig.camera).copied().unwrap_or_default();
        let (cy, sy) = (body.yaw.cos(), body.yaw.sin());
        let o = cam.position;
        let eye = [body.position[0] + o[0] * cy - o[1] * sy, body.position[1] + o[0] * sy + o[1] * cy, body.position[2] + o[2]];
        PlayerPose { pos: body.position, yaw: body.yaw + cam.yaw, pitch: cam.pitch, eye }
    }

    /// Collision capsule (radius, height) of the player body.
    fn player_capsule(&self) -> (f64, f64) {
        match self.ecs.get::<Collider>(self.rig().player) {
            Some(Collider::Capsule { radius, height }) => (*radius, *height),
            _ => (PLAYER_RADIUS, PLAYER_HEIGHT),
        }
    }

    /// Turns the player: yaw on the body, pitch on the camera. Only a real change is recorded as a write.
    pub fn look(&mut self, dyaw: f64, dpitch: f64) {
        let rig = self.rig();
        self.ecs.modify::<Transform>(rig.player, |t| t.yaw = (t.yaw + dyaw).rem_euclid(std::f64::consts::TAU));
        self.ecs.modify::<Transform>(rig.camera, |t| t.pitch = (t.pitch + dpitch).clamp(-1.5, 1.5));
    }

    /// Back to the start position, heading and pitch.
    pub fn reset_player(&mut self) {
        let rig = self.rig();
        let d = legacy::Player::default();
        self.ecs.modify::<Transform>(rig.player, |t| {
            t.position = d.pos;
            t.yaw = d.yaw;
        });
        self.ecs.modify::<Transform>(rig.camera, |t| t.pitch = d.pitch);
        if let Some(c) = self.ecs.get_mut_quiet::<Controller>(rig.player) {
            *c = Controller { vz: d.vz, on_ground: d.on_ground };
        }
    }

    pub fn fov_deg(&self) -> f64 {
        self.ecs.get::<Camera>(self.rig().camera).map_or(Camera::default().fov_deg, |c| c.fov_deg)
    }

    pub fn set_fov_deg(&mut self, v: f64) {
        let cam = self.rig().camera;
        self.ecs.modify::<Camera>(cam, |c| c.fov_deg = v);
    }

    pub fn environment(&self) -> Environment {
        self.ecs.resource::<Environment>().copied().unwrap_or_default()
    }

    pub fn set_ambient(&mut self, v: f32) {
        self.ecs.modify_resource::<Environment>(|e| e.ambient = v);
    }

    pub fn set_fog(&mut self, v: f32) {
        self.ecs.modify_resource::<Environment>(|e| e.fog = v);
    }

    pub fn object_count(&self) -> usize {
        self.ecs.query::<NeuralSprite>().count()
    }

    pub fn light_count(&self) -> usize {
        self.ecs.query::<Light>().count()
    }

    /// Placed objects in spawn order.
    pub fn objects(&self) -> impl Iterator<Item = (Entity, Placed)> + '_ {
        self.ecs.query::<NeuralSprite>().filter_map(move |(e, s)| {
            let t = self.ecs.get::<Transform>(e)?;
            Some((e, Placed { asset: s.asset.clone(), pos: t.position, yaw: t.yaw, scale: t.scale }))
        })
    }

    /// Light blocks in spawn order: (entity, centre).
    pub fn light_positions(&self) -> impl Iterator<Item = (Entity, V3)> + '_ {
        self.light_parts().map(|(e, t, _)| (e, t.position))
    }

    fn light_parts(&self) -> impl Iterator<Item = (Entity, &Transform, &Light)> + '_ {
        self.ecs.query::<Light>().filter_map(move |(e, l)| Some((e, self.ecs.get::<Transform>(e)?, l)))
    }

    /// The asset name of an object entity (for the HUD).
    pub fn object_asset(&self, e: Entity) -> Option<String> {
        self.ecs.get::<NeuralSprite>(e).map(|s| s.asset.clone())
    }

    pub fn clear_objects(&mut self) {
        let all: Vec<Entity> = self.ecs.query::<NeuralSprite>().map(|(e, _)| e).collect();
        for e in all {
            self.ecs.despawn(e);
        }
    }

    pub fn clear_lights(&mut self) {
        let all: Vec<Entity> = self.ecs.query::<Light>().map(|(e, _)| e).collect();
        for e in all {
            self.ecs.despawn(e);
        }
    }

    pub fn camera(&self, aspect: f64) -> CamView {
        let p = self.player();
        let th_v = (self.fov_deg().to_radians() * 0.5).tan();
        CamView { pos: p.eye, rot: camera_axes(p.forward()), th_h: th_v * aspect, th_v }
    }

    fn push_out(&self, pos: &mut V3, radius: f64, height: f64) {
        for (e, s) in self.ecs.query::<NeuralSprite>() {
            if self.ecs.get::<Collider>(e) != Some(&Collider::FromAssetBounds) {
                continue;
            }
            let Some(t) = self.ecs.get::<Transform>(e) else { continue };
            let r = self.footprint(&s.asset, t.scale) + radius;
            let (dx, dy) = (pos[0] - t.position[0], pos[1] - t.position[1]);
            let d2 = dx * dx + dy * dy;
            if d2 < r * r {
                let d = d2.sqrt();
                if d > 1e-6 {
                    pos[0] = t.position[0] + dx / d * r;
                    pos[1] = t.position[1] + dy / d * r;
                } else {
                    pos[0] = t.position[0] + r;
                }
            }
        }
        for (_, t, l) in self.light_parts() {
            let half = l.size / 2.0;
            if pos[2] < t.position[2] + half && pos[2] + height > t.position[2] - half {
                let r = half * 1.2 + radius;
                let (dx, dy) = (pos[0] - t.position[0], pos[1] - t.position[1]);
                let d2 = dx * dx + dy * dy;
                if d2 < r * r {
                    let d = d2.sqrt();
                    if d > 1e-6 {
                        pos[0] = t.position[0] + dx / d * r;
                        pos[1] = t.position[1] + dy / d * r;
                    } else {
                        pos[0] = t.position[0] + r;
                    }
                }
            }
        }
    }

    /// Walks / jumps the player for `dt` seconds, colliding with placed objects and light blocks.
    pub fn step(&mut self, mv: MoveInput, dt: f64) {
        let rig = self.rig();
        let (Some(body), Some(ctl)) = (self.ecs.get::<Transform>(rig.player).copied(), self.ecs.get::<Controller>(rig.player).copied()) else { return };
        let (radius, height) = self.player_capsule();
        let (mut pos, yaw) = (body.position, body.yaw);
        let (mut vz, mut on_ground) = (ctl.vz, ctl.on_ground);
        let (cy, sy) = (yaw.cos(), yaw.sin());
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
            pos[0] += dx / steps as f64;
            pos[1] += dy / steps as f64;
            self.push_out(&mut pos, radius, height);
        }
        if mv.jump && on_ground {
            vz = JUMP_SPEED;
            on_ground = false;
        }
        vz -= GRAVITY * dt;
        pos[2] += vz * dt;
        if pos[2] <= 0.0 {
            pos[2] = 0.0;
            vz = 0.0;
            on_ground = true;
        }
        // Collision push-out can wobble in the last float bit while you stand still against an object. Only a move of at least
        // 1 um (far below anything visible) counts as a change of the pose, so that never makes the scene re-render.
        let q = |x: f64| (x * 1e6).round() as i64;
        if (0..3).any(|i| q(pos[i]) != q(body.position[i])) {
            if let Some(t) = self.ecs.get_mut::<Transform>(rig.player) {
                t.position = pos;
            }
        }
        // vertical speed / grounded flag are not read by the renderer: quiet write
        if let Some(c) = self.ecs.get_mut_quiet::<Controller>(rig.player) {
            c.vz = vz;
            c.on_ground = on_ground;
        }
    }

    /// Recomputes what the crosshair points at and whether the selected item fits at the floor point it targets.
    pub fn update_aim(&mut self) {
        let pl = self.player();
        let (eye, d) = (pl.eye, pl.forward());
        let mut best: Option<(f64, Hit)> = None;
        for (e, s) in self.ecs.query::<NeuralSprite>() {
            let Some(o) = self.ecs.get::<Transform>(e) else { continue };
            let b = self.bounds(&s.asset);
            let r = (b.rad_xy * 0.9 * o.scale).max(0.15);
            let z0 = o.position[2] + b.zmin * o.scale;
            let z1 = o.position[2] + b.zmax * o.scale;
            if let Some(t) = ray_cylinder(eye, d, [o.position[0], o.position[1]], r, z0, z1) {
                if t <= PICK_REACH && best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, Hit::Object(e)));
                }
            }
        }
        for (e, o, l) in self.light_parts() {
            if let Some(t) = ray_box(eye, d, o.position, l.size * 0.5) {
                if t <= PICK_REACH && best.map_or(true, |(bt, _)| t < bt) {
                    best = Some((t, Hit::Light(e)));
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
            valid = self.spot_free(t, foot);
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
                if self.light_count() >= MAX_LIGHT_BLOCKS {
                    self.say("Too many light blocks");
                    return;
                }
                let block = LightBlock { pos: [t[0], t[1], self.light_height], color: self.light_color, intensity: self.light_intensity, range: self.light_range };
                legacy::light_entity(&mut self.ecs, &block);
            }
            Item::Asset(name) => {
                if !self.hosts.contains_key(&name) {
                    self.say("That asset is not loaded yet");
                    return;
                }
                let b = self.bounds(&name);
                let placed = Placed { asset: name, pos: [t[0], t[1], -b.zmin * self.scale], yaw: self.yaw, scale: self.scale };
                legacy::object_entity(&mut self.ecs, &placed);
            }
        }
    }

    /// Is there room for something with footprint radius `foot` at floor point `t`? (other objects, light blocks, the player)
    fn spot_free(&self, t: V3, foot: f64) -> bool {
        let (player_radius, _) = self.player_capsule();
        self.ecs.query::<NeuralSprite>().all(|(e, s)| self.ecs.get::<Transform>(e).map_or(true, |o| dist2(t, o.position) >= (foot + self.footprint(&s.asset, o.scale)) * 0.8))
            && self.light_parts().all(|(_, o, l)| dist2(t, o.position) >= foot + l.size * 0.5)
            && dist2(t, self.player().pos) >= foot * 0.9 + player_radius
    }

    /// Scatters random objects around the player, band by band: a uniformly random spot in the band's distance ring (uniform per
    /// area, so a wide ring is not crowded near its inner edge), a random asset from `pool` (all must be resident), a random
    /// yaw and a size around the current scale. Spots that collide with something are retried; returns how many were placed.
    pub fn populate_objects(&mut self, cfg: &PopulateCfg, pool: &[String], rng: &mut Rng) -> usize {
        if pool.is_empty() {
            return 0;
        }
        let pl = self.player();
        let (eye, heading) = (pl.pos, pl.yaw);
        let half_arc = cfg.arc_deg.clamp(10.0, 360.0).to_radians() * 0.5;
        let mut placed = 0;
        for band in &cfg.bands {
            let lo = band.min_m.min(band.max_m).clamp(1.0, MAX_DRAW_DIST - 2.0);
            let hi = band.min_m.max(band.max_m).clamp(lo, MAX_DRAW_DIST - 1.0);
            for _ in 0..band.count {
                for _attempt in 0..60 {
                    let name = &pool[rng.below(pool.len())];
                    if !self.hosts.contains_key(name) {
                        continue;
                    }
                    let scale = (self.scale * (1.0 + cfg.size_var * (rng.f64() * 2.0 - 1.0))).clamp(0.05, 20.0);
                    let r = (lo * lo + rng.f64() * (hi * hi - lo * lo)).sqrt();
                    let a = heading + (rng.f64() * 2.0 - 1.0) * half_arc;
                    let t = [eye[0] + r * a.cos(), eye[1] + r * a.sin(), 0.0];
                    if !self.spot_free(t, self.footprint(name, scale)) {
                        continue;
                    }
                    let b = self.bounds(name);
                    let yaw = rng.f64() * std::f64::consts::TAU;
                    let placed_obj = Placed { asset: name.clone(), pos: [t[0], t[1], -b.zmin * scale], yaw, scale };
                    legacy::object_entity(&mut self.ecs, &placed_obj);
                    placed += 1;
                    break;
                }
            }
        }
        placed
    }

    pub fn remove_aimed(&mut self) {
        if let Some(Hit::Object(e) | Hit::Light(e)) = self.aim.hit {
            self.ecs.despawn(e);
        }
        self.aim.hit = None;
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        std::fs::write(path, serde_json::to_string_pretty(&legacy::export(&self.ecs))?).with_context(|| format!("writing {}", path.display()))
    }

    /// Replaces the scene with the one in `path`; returns the assets it needs.
    pub fn load(&mut self, path: &Path) -> Result<Vec<String>> {
        let b = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let scene: Scene = serde_json::from_slice(&b).with_context(|| format!("parsing {}", path.display()))?;
        let before = self.ecs.version();
        self.ecs = legacy::import(&scene);
        self.ecs.advance_version_to(before + 1); // a replaced world must never look unchanged to the fingerprint
        self.aim = Aim::default();
        Ok(self.names_used())
    }

    /// Hash of everything `build_frame` reads. The scene is only rendered when this changes.
    /// Everything in the world (player, camera, objects, light blocks, ambient / fog) is one write counter (`World::version`):
    /// only recorded writes move it, and the player pose is only written when it moved by at least 1 um, so collision wobble
    /// while you stand still never causes a redraw. The rest is editor state outside the world: the placement ghost, the crosshair
    /// (quantised like the pose) and which assets are resident.
    pub fn fingerprint(&self) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        fn nh(s: &str) -> u64 {
            let mut h = DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        }
        fn eh(e: Entity) -> u64 {
            let mut h = DefaultHasher::new();
            e.hash(&mut h);
            h.finish()
        }
        let b = |x: f64| x.to_bits();
        let b32 = |x: f32| x.to_bits() as u64;
        let q = |x: f64| ((x * 1e6).round() as i64) as u64;
        let mut v: Vec<u64> = Vec::with_capacity(48);
        v.extend([self.ecs.version(), self.ecs.len() as u64]);
        // placement ghost
        match &self.item {
            Item::Light => v.push(0),
            Item::Asset(n) => v.extend([1, nh(n), self.hosts.contains_key(n) as u64]),
        }
        v.extend([b(self.yaw), b(self.scale), b(self.light_height), b32(self.light_color[0]), b32(self.light_color[1]), b32(self.light_color[2]), b32(self.light_intensity), b32(self.light_range)]);
        // crosshair
        match self.aim.target {
            Some(t) => v.extend([1, q(t[0]), q(t[1]), q(t[2])]),
            None => v.push(0),
        }
        v.push(self.aim.valid as u64);
        match self.aim.hit {
            Some(Hit::Object(e)) => v.extend([1, eh(e)]),
            Some(Hit::Light(e)) => v.extend([2, eh(e)]),
            None => v.push(0),
        }
        // which assets are resident (order independent)
        let mut hx = 0u64;
        for k in self.hosts.keys() {
            hx ^= nh(k);
        }
        v.extend([hx, self.hosts.len() as u64]);
        let mut h = DefaultHasher::new();
        v.hash(&mut h);
        h.finish()
    }

    /// Feed back how long the last scene frame took (`work_ms`: the CPU work plus the wait for the GPU, not vsync or the UI).
    /// `frame_ms_target` is a CEILING: when a frame runs over it, the weight budget for network passes is cut in proportion to the
    /// overshoot (at most halved). It only grows back, slowly, while frames are comfortably short (under 70% of the ceiling) and
    /// sprites are waiting; it never pushes frames up toward the ceiling (how many passes a normal frame runs is `sprite_budget`'s
    /// job), so short frames stay short and the frame rate is not pinned at 1000 / ceiling. The fixed cost of a frame (floor, sky,
    /// compositing, the one pass every frame is allowed) cannot be cut this way: that is what the render scale is for.
    pub fn adapt_pass_budget(&mut self, work_ms: f64, deferred: usize) {
        self.work_ms = if self.work_ms == 0.0 { work_ms } else { 0.8 * self.work_ms + 0.2 * work_ms };
        let target = self.frame_ms_target;
        if target <= 0.0 {
            return;
        }
        if work_ms > target {
            let f = (target / work_ms).clamp(0.5, 0.95);
            self.pass_budget_w = (self.pass_budget_w * f).max(2.0);
        } else if deferred > 0 && work_ms < 0.7 * target {
            self.pass_budget_w = (self.pass_budget_w * 1.05 + 0.25).min(600.0);
        }
    }

    /// Call after `build_frame`'s frame was rendered successfully: records which sprites the GPU now holds (the ones that ran the
    /// network this frame) and forgets the ones whose slot was taken. `filled(slot)` = the GPU completed a network pass into it.
    pub fn commit_sprites(&mut self, frame: &SceneFrame, filled: impl Fn(usize) -> bool) {
        let c = &mut self.sprites;
        if frame.cache_cfg != c.cfg {
            c.entries.clear();
            c.slots = [None; MAX_OBJ];
            c.cfg = frame.cache_cfg;
        }
        c.tick += 1;
        let tick = c.tick;
        for o in &frame.objs {
            if o.reuse {
                if let Some(e) = c.entries.get_mut(&o.key) {
                    e.last_used = tick;
                }
                continue;
            }
            if o.slot >= MAX_OBJ || !filled(o.slot) {
                continue;
            }
            if let Some(old) = c.slots[o.slot] {
                if old != o.key {
                    c.entries.remove(&old); // another object's sprite was evicted from this slot
                }
            }
            if let Some(prev) = c.entries.get(&o.key).map(|e| e.slot) {
                if prev != o.slot {
                    c.slots[prev] = None;
                }
            }
            c.slots[o.slot] = Some(o.key);
            c.entries.insert(o.key, SpriteEntry { slot: o.slot, asset: o.asset.clone(), tpos: o.fp.tpos, ht: o.fp.ht, sel: o.fp.sel, res: o.res, last_used: tick });
        }
    }

    /// Turns the world into the GPU work for one frame: scene header, lights, and every visible object (far to near).
    pub fn build_frame(&self, bp: &BuildParams) -> SceneFrame {
        let (w, h) = (bp.w, bp.h);
        let cam = self.camera(w as f64 / h as f64);
        let env = self.environment();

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
        head[SP_AMBIENT] = env.ambient;
        head[SP_FOG] = env.fog;

        // lights: the nearest ones (+ the placement ghost)
        struct L {
            pos: V3,
            color: [f32; 3],
            intensity: f32,
            range: f32,
            mode: f32,
            d: f64,
            /// half the cube's edge in metres
            half: f32,
        }
        let ghost_light = matches!(self.item, Item::Light) && self.aim.target.is_some();
        let mut ls: Vec<L> = self
            .light_parts()
            .map(|(e, t, l)| L {
                pos: t.position,
                color: l.color,
                intensity: l.intensity,
                range: l.range,
                mode: if self.aim.hit == Some(Hit::Light(e)) { 2.0 } else { 0.0 },
                d: norm(sub(t.position, cam.pos)),
                half: (l.size / 2.0) as f32,
            })
            .collect();
        ls.sort_by(|a, b| a.d.partial_cmp(&b.d).unwrap_or(Ordering::Equal));
        ls.truncate(MAX_LIGHTS - ghost_light as usize);
        if let (true, Some(t)) = (ghost_light, self.aim.target) {
            ls.push(L { pos: [t[0], t[1], self.light_height], color: self.light_color, intensity: self.light_intensity, range: self.light_range, mode: 1.0, d: 0.0, half: (LIGHT_SIZE / 2.0) as f32 });
        }
        for (i, l) in ls.iter().enumerate() {
            let o = SP_LIGHTS + i * LIGHT_STRIDE;
            for a in 0..3 {
                head[o + a] = l.pos[a] as f32;
                head[o + 4 + a] = l.color[a];
            }
            head[o + 3] = l.half;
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
        let objs_placed: Vec<(Entity, Placed)> = self.objects().collect();
        let mut cands: Vec<(&Placed, [f32; 3], f32, u64)> = Vec::new();
        for (e, o) in &objs_placed {
            let add = if self.aim.hit == Some(Hit::Object(*e)) { [0.10, 0.10, 0.16] } else { [0.0; 3] };
            cands.push((o, add, 1.0, placed_key(o)));
        }
        if let Some(g) = &ghost_placed {
            cands.push((g, if self.aim.valid { [0.0, 0.04, 0.10] } else { [0.45, 0.0, 0.0] }, 0.55, GHOST_KEY));
        }
        let tol = self.sprite_tol_deg.max(0.0).to_radians();
        let cfg = cache_cfg(bp);
        let stale = cfg != self.sprites.cfg; // model / LOD settings changed: no cached sprite is valid
        // Pass 1: what does each visible object need? (cheap CPU maths; nothing is decided about the GPU yet)
        struct Pre<'a> {
            o: &'a Placed,
            host: &'a HostAsset,
            add: [f32; 3],
            alpha: f32,
            key: u64,
            v0: ObjView,
            sel: Selection,
            res_o: usize,
            /// the cached sprite of this very asset, if there is one
            entry: Option<&'a SpriteEntry>,
            /// None = the cached sprite is still good; Some(u) = stale by u (new objects: infinity)
            urgency: Option<f64>,
            /// give it a network pass this frame
            render: bool,
        }
        let mut pre: Vec<Pre> = Vec::new();
        for (o, add, alpha, key) in cands {
            let Some(host) = self.hosts.get(&o.asset) else { continue };
            let Some(v0) = object_view(&cam, w, h, o.pos, o.yaw, o.scale, &host.bounds, host.half_ext, bp.h_full, bp.multires, None) else { continue };
            let sel = host.sel.select(v0.dir, bp.k);
            let res_o = pick_res(&bp.res_list, v0.span_px, bp.lod_scale, bp.res);
            // Sprite cache: the network output only depends on the sprite camera (pose in the object's frame, which turning your
            // head does not change), the selected source views and the resolution. If the cached sprite still matches, skip the
            // network and composite it from its own crop / virtual distance (pure re-projection, so walking toward it just rescales it).
            let tp = [v0.tpos[0] as f32, v0.tpos[1] as f32, v0.tpos[2] as f32];
            let entry = if stale { None } else { self.sprites.entries.get(&key).filter(|e| e.asset == o.asset) };
            let urgency = match entry {
                Some(e) => e.staleness(tp, &sel, res_o, tol),
                None => Some(f64::INFINITY),
            };
            pre.push(Pre { o, host, add, alpha, key, v0, sel, res_o, entry, urgency, render: urgency.is_some() });
        }
        // Pass 2: the network-pass budget. Walking moves every object's sprite camera a little, so many sprites go stale in the
        // same frame, and turning brings new objects into view; re-rendering them all at once is what makes moving stutter. Only the
        // most important ones get a pass now: the placement ghost, then objects that have no sprite at all (biggest on screen first),
        // then stale ones by how far past the tolerance they are, weighted by their size on screen. The rest keep showing their
        // slightly older sprite (composited with the current camera) and get their turn in the next frames; new objects that did not
        // get a pass appear a few frames later.
        let timed = self.frame_ms_target > 0.0;
        let budget = if self.sprite_budget == 0 { usize::MAX } else { self.sprite_budget };
        let weight_cap = if timed { self.pass_budget_w } else { f64::INFINITY };
        let mut deferred = 0usize;
        let mut want: Vec<usize> = (0..pre.len()).filter(|&i| pre[i].render).collect();
        let total_w: f64 = want.iter().map(|&i| pass_weight(pre[i].res_o)).sum();
        if want.len() > budget || total_w > weight_cap {
            let score = |p: &Pre| -> f64 {
                let size = p.v0.span_px.min(2000.0);
                if p.key == GHOST_KEY {
                    1e18
                } else if p.entry.is_none() {
                    1e12 + size
                } else {
                    p.urgency.unwrap_or(0.0).min(1e6) * (size + 1.0)
                }
            };
            want.sort_by(|&a, &b| score(&pre[b]).partial_cmp(&score(&pre[a])).unwrap_or(Ordering::Equal));
            // take the most important passes while they fit the count and the cost budget (always at least one, so there is progress)
            let mut keep = 0usize;
            let mut acc = 0.0f64;
            for &i in &want {
                let wgt = pass_weight(pre[i].res_o);
                if keep >= budget || (keep > 0 && acc + wgt > weight_cap) {
                    break;
                }
                acc += wgt;
                keep += 1;
            }
            for &i in &want[keep..] {
                pre[i].render = false;
                deferred += 1;
            }
        }
        // Pass 3: the draw list
        let mut draws: Vec<(f64, ObjDraw)> = Vec::new();
        for p in pre {
            let (o, add, alpha, key, sel) = (p.o, p.add, p.alpha, p.key, p.sel);
            let span_px = p.v0.span_px;
            let (v, res_draw, reuse) = if p.render {
                (p.v0, p.res_o, false)
            } else {
                let Some(e) = p.entry else { continue }; // a new object without a pass yet: not drawn until it gets one
                let dp0 = norm([e.tpos[0] as f64, e.tpos[1] as f64, e.tpos[2] as f64]);
                match object_view(&cam, w, h, o.pos, o.yaw, o.scale, &p.host.bounds, p.host.half_ext, bp.h_full, bp.multires, Some((e.ht as f64, dp0))) {
                    Some(v) => (v, e.res, true),
                    None => continue,
                }
            };
            let n = (2.0 * res_draw as f64 * bp.h_full / (bp.src_res as f64 * v.ht)).ceil();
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
            draws.push((v.depth, ObjDraw { asset: o.asset.clone(), fp, hole_iters, res: res_draw, rect: v.rect, rec, slot: usize::MAX, reuse, key, span_px, sr: None }));
        }
        draws.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(Ordering::Equal)); // far -> near
        if draws.len() > MAX_OBJ {
            let skip = draws.len() - MAX_OBJ;
            draws.drain(0..skip);
        }
        let mut objs: Vec<ObjDraw> = draws.into_iter().map(|d| d.1).collect();
        // Sprite slots. A reused sprite keeps its slot; a stale one overwrites its own slot; a new one takes a free slot or, when
        // all are taken, the least recently used slot whose owner is not drawn this frame (there always is one: <= MAX_OBJ drawn).
        let in_use: std::collections::HashSet<u64> = objs.iter().map(|d| d.key).collect();
        let mut slots = if stale { [None; MAX_OBJ] } else { self.sprites.slots };
        for d in objs.iter_mut() {
            if d.reuse {
                d.slot = self.sprites.entries[&d.key].slot;
                continue;
            }
            let own = if stale { None } else { self.sprites.entries.get(&d.key).map(|e| e.slot) };
            let s = match own {
                Some(s) => s,
                None => match slots.iter().position(|x| x.is_none()) {
                    Some(s) => s,
                    None => slots
                        .iter()
                        .enumerate()
                        .filter_map(|(i, k)| {
                            let k = (*k)?;
                            if in_use.contains(&k) {
                                None
                            } else {
                                Some((self.sprites.entries.get(&k).map_or(0, |e| e.last_used), i))
                            }
                        })
                        .min()
                        .map_or(0, |m| m.1),
                },
            };
            slots[s] = Some(d.key);
            d.slot = s;
        }
        SceneFrame { w, h, head, objs, cache_cfg: cfg, deferred }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sel(a: usize) -> Selection {
        Selection { idx: [a, a + 1, a + 2, 0, 0, 0], bary: [0.4, 0.3, 0.3, 0.0, 0.0, 0.0], valid: [true, true, true, false, false, false] }
    }
    fn entry() -> SpriteEntry {
        SpriteEntry { slot: 0, asset: "a".into(), tpos: [0.0, -3.0, 0.0], ht: 0.4, sel: sel(1), res: 128, last_used: 0 }
    }

    #[test]
    fn identical_view_is_reused_even_with_zero_tolerance() {
        // turning the head leaves the eye (and so the sprite camera) untouched: bit-identical inputs must always hit
        assert!(entry().reusable("a", [0.0, -3.0, 0.0], &sel(1), 128, 0.0));
    }

    #[test]
    fn small_move_is_reused_big_move_is_not() {
        let tol = 0.5f64.to_radians();
        assert!(entry().reusable("a", [0.01, -3.0, 0.0], &sel(1), 128, tol)); // 0.19 deg
        assert!(!entry().reusable("a", [0.1, -3.0, 0.0], &sel(1), 128, tol)); // 1.9 deg
    }

    #[test]
    fn other_asset_views_or_resolution_are_not_reused() {
        let t = 1.0;
        assert!(!entry().reusable("b", [0.0, -3.0, 0.0], &sel(1), 128, t));
        assert!(!entry().reusable("a", [0.0, -3.0, 0.0], &sel(2), 128, t)); // other source views
        assert!(!entry().reusable("a", [0.0, -3.0, 0.0], &sel(1), 192, t)); // needs more pixels than were rendered
        assert!(!entry().reusable("a", [0.0, -3.0, 0.0], &sel(1), 48, t)); // cached sprite is more than 2x too big: would alias
        assert!(entry().reusable("a", [0.0, -3.0, 0.0], &sel(1), 96, t));
    }
}
