//! Scene mode, render side: turns a world of placed assets and light blocks into the GPU work of one frame.
//!
//! Nothing is rasterised. Every placed asset is drawn by the same neural impostor the orbit viewer uses (CUDA warp of the
//! K nearest source views + TensorRT network), once per visible object per frame:
//!
//!   * an object's local frame is the asset's own frame (origin = the point all dataset cameras look at, units of R);
//!     a placed object is (position, yaw, scale) in a Z-up world measured in metres (1 R = `scale` metres);
//!   * the "sprite camera" sits exactly at the eye of the ACTIVE CAMERA entity (so the result re-projects onto the screen with a
//!     pure rotation, no parallax error) and looks at the object's origin. Its pose, expressed in the object's local frame, is the
//!     target camera of the unchanged warp / network. Far objects use a virtual camera at <= DIST_MAX R (the range the models
//!     are happy with) and the sprite is zoomed back to its true size;
//!   * the network's rgb / normal / alpha / depth are composited into the first-person image with a z-buffer and lit by the
//!     light blocks using the network's own normals (kernels.cu `k_sprite`).
//!
//! What this file owns (`RenderState`): the resident assets, the sprite cache (which object's network output sits in which GPU
//! slot), the pass-budget governor, and `build_frame`, which reads the world and plans the frame. It does NOT own the world, the
//! player, the editor or any input: the camera is whatever `ActiveCamera` points at (a fixed default view when there is none), and
//! per-object look (highlight tint, translucency, cache key, pass priority) comes from each entity's `RenderPolicy`.
use anyhow::Result;
use std::cmp::Ordering;
use std::collections::HashMap;
use unr_assets::asset::{Bounds, HostAsset};
use unr_assets::{DIST_MAX, DIST_MIN, DIST_TRAIN};
use unr_gpu::pipeline::scene_gpu::{
    ObjDraw, SceneFrame, SrMode, LIGHT_STRIDE, MAX_LIGHTS, MAX_OBJ, OBJ_STRIDE, SP_AMBIENT, SP_CAM_POS, SP_CAM_ROT, SP_FOG, SP_H, SP_LIGHTS,
    SP_NLIGHT, SP_OBJ, SP_TH_H, SP_TH_V, SP_W,
};
use crate::graph::{Applied, PassRouting, DEFAULT_MODEL};
use unr_gpu::pipeline::FrameParams;
use unr_math::geom::{camera_axes, dot, norm, scale as vscale, sub, Selection, V3};
use unr_world::components::{Camera, Environment, Light, Lod, Name, NeuralSprite, RenderLayers, RenderPolicy, SrMode as PolicySr, Transform};
use unr_world::pose::{active_camera, world_pose, Pose};
use unr_world::spatial::{Extent, Extents};
use unr_world::World;

pub use unr_world::legacy::{LightBlock, Placed, Scene, EYE_HEIGHT, LIGHT_SIZE, PLAYER_HEIGHT, PLAYER_RADIUS};

/// objects farther than this (metres) are not drawn
pub const MAX_DRAW_DIST: f64 = 120.0;

/// The view used when the world has no camera: standing at the old player start looking along +Y.
pub const DEFAULT_VIEW: Pose = Pose { pos: [0.0, -7.0, EYE_HEIGHT], yaw: std::f64::consts::FRAC_PI_2, pitch: 0.0 };

/// The assets that can be drawn right now, as the spatial services and the scatter generators see them: their extents come from the
/// baked bounds, and "loaded" means "resident".
pub struct ResidentExtents<'a>(pub &'a HashMap<String, HostAsset>);

impl Extents for ResidentExtents<'_> {
    fn extent(&self, asset: &str) -> Extent {
        self.0.get(asset).map_or_else(Extent::default, |h| Extent { zmin: h.bounds.zmin, zmax: h.bounds.zmax, rad_xy: h.bounds.rad_xy, rad: h.bounds.rad })
    }

    fn loaded(&self, asset: &str) -> bool {
        self.0.contains_key(asset)
    }
}

impl unr_scene::AssetCatalog for ResidentExtents<'_> {
    fn bounds(&self, asset: &str) -> Option<Bounds> {
        self.0.get(asset).map(|h| h.bounds)
    }
}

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

impl Default for SpriteCache {
    fn default() -> Self {
        Self::new()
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
    /// the render layers this camera draws (`Camera::layers`)
    pub layers: RenderLayers,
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

/// Applies an object's own LOD policy to the resolution the ladder picked for it. `list` is the ascending ladder; the result is
/// always one of its entries (or `picked` when there is no ladder). A pin wins over everything, then max over min.
pub fn apply_lod(list: &[usize], picked: usize, lod: &Lod) -> usize {
    let (Some(&first), Some(&last)) = (list.first(), list.last()) else { return picked };
    let at_least = |want: usize| list.iter().copied().find(|r| *r >= want).unwrap_or(last);
    let at_most = |cap: usize| list.iter().copied().rev().find(|r| *r <= cap).unwrap_or(first);
    if let Some(pin) = lod.pin_res {
        return at_least(pin);
    }
    let mut r = picked;
    if let Some(lo) = lod.min_res {
        r = r.max(at_least(lo));
    }
    if let Some(hi) = lod.max_res {
        r = r.min(at_most(hi));
    }
    r
}

/// The render side's copy of an object's SR policy.
fn sr_of(m: PolicySr) -> SrMode {
    match m {
        PolicySr::Auto => SrMode::Auto,
        PolicySr::Off => SrMode::Off,
        PolicySr::Force => SrMode::Force,
    }
}

fn rz_inv(c: f64, s: f64, v: V3) -> V3 {
    [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]]
}

/// The camera of a world: the active camera entity's world pose, field of view and render layers, or `DEFAULT_VIEW` (75 degrees, every
/// layer) when the world has no camera. `aspect` = width / height.
pub fn camera_view(world: &World, aspect: f64) -> CamView {
    let (pose, fov_deg, layers) = active_camera(world)
        .and_then(|c| {
            let cam = world.get::<Camera>(c)?;
            Some((world_pose(world, c)?, cam.fov_deg, cam.layers))
        })
        .unwrap_or((DEFAULT_VIEW, Camera::default().fov_deg, RenderLayers::ALL));
    let th_v = (fov_deg.to_radians() * 0.5).tan();
    CamView { pos: pose.pos, rot: camera_axes(pose.forward()), th_h: th_v * aspect, th_v, layers }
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

/// The render side of scene mode: resident assets, the sprite cache and the pass-budget governor. The world it draws is passed to
/// `build_frame` / `fingerprint`; this struct never owns or edits it.
pub struct RenderState {
    /// every asset that can currently be drawn: metadata + view selector (the pixels live in VRAM)
    pub hosts: HashMap<String, HostAsset>,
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
    /// which passes of the active render graph can draw an object (`RenderPolicy::passes`); empty = no graph, nothing is filtered
    pub routing: PassRouting,
    /// most light blocks drawn / lighting per frame (the graph's `max-lights`, at most `MAX_LIGHTS`)
    pub max_lights: usize,
    /// only objects on one of these layers go through the sprite pass (the graph's `layers`)
    pub sprite_layers: RenderLayers,
    /// (min, max) hole-closing passes of a sprite (the graph's `lod hole-iters`)
    pub hole_iters: (usize, usize),
    /// models the renderer can draw with (`RenderPolicy::model`); one today
    pub models: Vec<String>,
    /// moves when any of the settings above change, so the scene is drawn again
    settings_rev: u64,
}

impl Default for RenderState {
    fn default() -> Self {
        Self::new()
    }
}

impl RenderState {
    pub fn new() -> Self {
        Self {
            hosts: HashMap::new(),
            sprites: SpriteCache::new(),
            sprite_tol_deg: 0.5,
            sprite_budget: 8,
            frame_ms_target: 25.0,
            pass_budget_w: 16.0,
            work_ms: 0.0,
            routing: PassRouting::default(),
            max_lights: MAX_LIGHTS,
            sprite_layers: RenderLayers::ALL,
            hole_iters: (2, 12),
            models: vec![DEFAULT_MODEL.to_string()],
            settings_rev: 0,
        }
    }

    /// Takes the pass routing of the active graph (the next frame is drawn again if it changed).
    pub fn set_routing(&mut self, r: PassRouting) {
        if r != self.routing {
            self.routing = r;
            self.settings_rev += 1;
        }
    }

    /// Takes the numbers a graph sets (`Graph::applied`): only the ones it mentions change. `lod_scale`, the ladder and the DLSS numbers
    /// belong to the session and are not handled here.
    pub fn apply(&mut self, a: &Applied) {
        let before = (self.sprite_tol_deg, self.sprite_budget, self.frame_ms_target, self.pass_budget_w, self.max_lights, self.sprite_layers, self.hole_iters);
        if let Some(v) = a.tolerance_deg {
            self.sprite_tol_deg = v;
        }
        if let Some(v) = a.max_passes {
            self.sprite_budget = v;
        }
        if let Some(v) = a.frame_ms {
            self.frame_ms_target = v;
        }
        if let Some(v) = a.initial_weight {
            self.pass_budget_w = v;
        }
        if let Some(v) = a.max_lights {
            self.max_lights = v.min(MAX_LIGHTS);
        }
        if let Some(v) = a.sprite_layers {
            self.sprite_layers = RenderLayers(v);
        }
        if a.hole_iters_min.is_some() || a.hole_iters_max.is_some() {
            let lo = a.hole_iters_min.unwrap_or(self.hole_iters.0);
            let hi = a.hole_iters_max.unwrap_or(self.hole_iters.1).max(lo);
            self.hole_iters = (lo, hi);
        }
        let after = (self.sprite_tol_deg, self.sprite_budget, self.frame_ms_target, self.pass_budget_w, self.max_lights, self.sprite_layers, self.hole_iters);
        if before != after {
            self.settings_rev += 1;
        }
    }

    /// What the world asks of the render graph and model set that they cannot give: a `RenderPolicy::passes` that names a pass the graph
    /// does not have, a `RenderPolicy::model` the renderer does not hold (such an object is not drawn). One line per entity.
    pub fn policy_problems(&self, world: &World) -> Vec<String> {
        let mut out = Vec::new();
        for (e, p) in world.query::<RenderPolicy>() {
            let who = world.get::<Name>(e).map_or_else(|| format!("{e:?}"), |n| format!("\"{}\"", n.0));
            for n in p.passes.names() {
                if !self.routing.knows(n) {
                    out.push(format!("{who}: RenderPolicy names the pass \"{n}\", which the render graph does not have"));
                }
            }
            if let Some(m) = p.model {
                if !self.models.iter().any(|x| x == m.name()) {
                    out.push(format!("{who}: RenderPolicy asks for the model \"{}\", which the renderer does not hold (it is not drawn; models: {})", m.name(), self.models.join(", ")));
                }
            }
        }
        out
    }

    /// The resident assets as spatial queries and scatter generators see them.
    pub fn extents(&self) -> ResidentExtents<'_> {
        ResidentExtents(&self.hosts)
    }

    pub fn bounds(&self, name: &str) -> Bounds {
        self.hosts.get(name).map(|h| h.bounds).unwrap_or(Bounds { zmin: -1.0, zmax: 1.0, rad_xy: 1.0, rad: 1.15 })
    }

    /// collision / footprint radius (metres) of an asset at a given scale
    pub fn footprint(&self, name: &str, scale: f64) -> f64 {
        (self.bounds(name).rad_xy * 0.95).max(0.9) * scale
    }

    /// Hash of everything `build_frame` reads. The scene is only rendered when this changes. Everything in the world (camera,
    /// objects, light blocks, per-object render policy, ambient / fog, the editor tool's resource) is one write counter
    /// (`World::version`): only recorded writes move it, and scripts only record real changes, so standing still never causes a
    /// redraw. The rest is render state outside the world: which assets are resident.
    pub fn fingerprint(&self, world: &World) -> u64 {
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};
        fn nh(s: &str) -> u64 {
            let mut h = DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        }
        let mut hx = 0u64; // order independent
        for k in self.hosts.keys() {
            hx ^= nh(k);
        }
        let mut h = DefaultHasher::new();
        [world.version(), world.len() as u64, hx, self.hosts.len() as u64, self.settings_rev].hash(&mut h);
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
    ///
    /// Reads from the world: the active camera (`Transform` through its parents, `Camera`), the `Environment`, every `Light` and
    /// every `NeuralSprite` with its `Transform`, and each one's `RenderPolicy` (highlight tint, alpha below 1 = the translucent
    /// preview, `slot_key` = one shared cache entry, `priority` above 0 = its network pass comes first, `visible` / `draw_distance`
    /// = whether it is drawn at all, `lod` = its resolution, `tolerance_deg` / `always_render` = how long its sprite is reused).
    pub fn build_frame(&self, world: &World, bp: &BuildParams) -> SceneFrame {
        let (w, h) = (bp.w, bp.h);
        let cam = camera_view(world, w as f64 / h as f64);
        let env = world.resource::<Environment>().copied().unwrap_or_default();
        let policy = |e| world.get::<RenderPolicy>(e).copied().unwrap_or_default();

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

        // lights: the nearest ones, then the translucent preview ones (always kept)
        struct L {
            pos: V3,
            color: [f32; 3],
            intensity: f32,
            range: f32,
            /// 0 = normal, 1 = translucent preview, 2 = highlighted
            mode: f32,
            d: f64,
            /// half the cube's edge in metres
            half: f32,
        }
        let (mut ls, mut previews): (Vec<L>, Vec<L>) = (Vec::new(), Vec::new());
        for (e, l) in world.query::<Light>() {
            let Some(t) = world.get::<Transform>(e) else { continue };
            let p = policy(e);
            if !p.visible || !cam.layers.intersects(p.layers) || !self.routing.admits_base(&p.passes) {
                continue; // hidden, or on no layer this camera draws: it neither shows nor lights
            }
            let preview = p.alpha < 1.0;
            let mode = if preview { 1.0 } else if p.tint_add != [0.0; 3] { 2.0 } else { 0.0 };
            let item = L { pos: t.position, color: l.color, intensity: l.intensity, range: l.range, mode, d: if preview { 0.0 } else { norm(sub(t.position, cam.pos)) }, half: (l.size / 2.0) as f32 };
            if preview { previews.push(item) } else { ls.push(item) }
        }
        ls.sort_by(|a, b| a.d.partial_cmp(&b.d).unwrap_or(Ordering::Equal));
        previews.truncate(self.max_lights.min(MAX_LIGHTS));
        ls.truncate(self.max_lights.min(MAX_LIGHTS) - previews.len());
        ls.extend(previews);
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

        // objects, in spawn order (the draw list is sorted by depth below)
        struct Cand {
            o: Placed,
            add: [f32; 3],
            alpha: f32,
            key: u64,
            priority: f32,
            pol: RenderPolicy,
        }
        let mut cands: Vec<Cand> = Vec::new();
        for (e, s) in world.query::<NeuralSprite>() {
            let Some(t) = world.get::<Transform>(e) else { continue };
            let o = Placed { asset: s.asset.clone(), pos: t.position, yaw: t.yaw, scale: t.scale };
            let mut p = policy(e);
            if !p.visible || !cam.layers.intersects(p.layers) || p.draw_distance.map_or(false, |d| norm(sub(t.position, cam.pos)) > d) {
                continue;
            }
            // the render graph decides which passes can draw it, and the model set which model
            if !self.sprite_layers.intersects(p.layers) || !self.routing.admits_sprite(&p.passes) || !self.routing.admits_composite(&p.passes) {
                continue;
            }
            if p.model.map_or(false, |m| !self.models.iter().any(|x| x == m.name())) {
                continue;
            }
            if !self.routing.admits_superres(&p.passes) {
                p.sr = PolicySr::Off;
            }
            let key = p.slot_key.unwrap_or_else(|| placed_key(&o));
            cands.push(Cand { o, add: p.tint_add, alpha: p.alpha, key, priority: p.priority, pol: p });
        }
        let tol = self.sprite_tol_deg.max(0.0).to_radians();
        let cfg = cache_cfg(bp);
        let cfg = if self.hole_iters == (2, 12) { cfg } else { cfg.wrapping_mul(31).wrapping_add((self.hole_iters.0 * 100 + self.hole_iters.1) as u64) };
        let stale = cfg != self.sprites.cfg; // model / LOD settings changed: no cached sprite is valid
        // Pass 1: what does each visible object need? (cheap CPU maths; nothing is decided about the GPU yet)
        struct Pre<'a> {
            o: &'a Placed,
            host: &'a HostAsset,
            add: [f32; 3],
            alpha: f32,
            key: u64,
            priority: f32,
            sr_mode: SrMode,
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
        for c in &cands {
            let (o, add, alpha, key) = (&c.o, c.add, c.alpha, c.key);
            let Some(host) = self.hosts.get(&o.asset) else { continue };
            let Some(v0) = object_view(&cam, w, h, o.pos, o.yaw, o.scale, &host.bounds, host.half_ext, bp.h_full, bp.multires, None) else { continue };
            let sel = host.sel.select(v0.dir, bp.k);
            let res_o = apply_lod(&bp.res_list, pick_res(&bp.res_list, v0.span_px, bp.lod_scale * c.pol.lod.bias as f64, bp.res), &c.pol.lod);
            // an object that is forced through DLSS is rendered at the highest native resolution (what the SR planner expects)
            let res_o = if c.pol.sr == PolicySr::Force { bp.res_list.last().copied().unwrap_or(res_o) } else { res_o };
            // Sprite cache: the network output only depends on the sprite camera (pose in the object's frame, which turning your
            // head does not change), the selected source views and the resolution. If the cached sprite still matches, skip the
            // network and composite it from its own crop / virtual distance (pure re-projection, so walking toward it just rescales it).
            let tp = [v0.tpos[0] as f32, v0.tpos[1] as f32, v0.tpos[2] as f32];
            let entry = if stale { None } else { self.sprites.entries.get(&key).filter(|e| e.asset == o.asset) };
            let tol_o = c.pol.tolerance_deg.map_or(tol, |d| d.max(0.0).to_radians());
            let urgency = match entry {
                _ if c.pol.always_render => Some(f64::INFINITY),
                Some(e) => e.staleness(tp, &sel, res_o, tol_o),
                None => Some(f64::INFINITY),
            };
            pre.push(Pre { o, host, add, alpha, key, priority: c.priority, sr_mode: sr_of(c.pol.sr), v0, sel, res_o, entry, urgency, render: urgency.is_some() });
        }
        // Pass 2: the network-pass budget. Walking moves every object's sprite camera a little, so many sprites go stale in the
        // same frame, and turning brings new objects into view; re-rendering them all at once is what makes moving stutter. Only the
        // most important ones get a pass now: objects whose policy asks for priority (the placement ghost), then objects that have no
        // sprite at all (biggest on screen first), then stale ones by how far past the tolerance they are, weighted by their size on
        // screen. The rest keep showing their slightly older sprite (composited with the current camera) and get their turn in the
        // next frames; new objects that did not get a pass appear a few frames later.
        let timed = self.frame_ms_target > 0.0;
        let budget = if self.sprite_budget == 0 { usize::MAX } else { self.sprite_budget };
        let weight_cap = if timed { self.pass_budget_w } else { f64::INFINITY };
        let mut deferred = 0usize;
        let mut want: Vec<usize> = (0..pre.len()).filter(|&i| pre[i].render).collect();
        let total_w: f64 = want.iter().map(|&i| pass_weight(pre[i].res_o)).sum();
        if want.len() > budget || total_w > weight_cap {
            let score = |p: &Pre| -> f64 {
                let size = p.v0.span_px.min(2000.0);
                if p.priority > 0.0 {
                    1e18 + p.priority as f64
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
            let hole_iters = (n as usize).clamp(self.hole_iters.0, self.hole_iters.1);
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
            draws.push((v.depth, ObjDraw { asset: o.asset.clone(), fp, hole_iters, res: res_draw, rect: v.rect, rec, slot: usize::MAX, reuse, key, span_px, sr: None, sr_mode: p.sr_mode }));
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

/// Keeps `anyhow` in the dependency list for the GPU-facing callers of this module (frame building itself cannot fail).
#[allow(dead_code)]
type FrameResult = Result<SceneFrame>;

#[cfg(test)]
mod tests {
    use super::*;
    use unr_world::components::ActiveCamera;

    fn sel(a: usize) -> Selection {
        Selection { idx: [a, a + 1, a + 2, 0, 0, 0], bary: [0.4, 0.3, 0.3, 0.0, 0.0, 0.0], valid: [true, true, true, false, false, false] }
    }
    fn entry() -> SpriteEntry {
        SpriteEntry { slot: 0, asset: "a".into(), tpos: [0.0, -3.0, 0.0], ht: 0.4, sel: sel(1), res: 128, last_used: 0 }
    }

    fn bp() -> BuildParams {
        BuildParams { w: 640, h: 360, h_full: (0.8f64 / 2.0).tan(), k: 3, multires: true, res: 128, src_res: 256, res_list: vec![32, 64, 128, 256], lod_scale: 1.0 }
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

    #[test]
    fn a_world_without_a_camera_is_drawn_from_the_default_view() {
        let w = World::new();
        let v = camera_view(&w, 16.0 / 9.0);
        assert_eq!(v.pos, DEFAULT_VIEW.pos);
        let f = RenderState::new().build_frame(&w, &bp());
        assert_eq!(f.head[SP_CAM_POS + 2], EYE_HEIGHT as f32);
    }

    #[test]
    fn the_view_follows_whichever_camera_is_active() {
        let mut w = World::new();
        let (a, b) = (w.spawn(), w.spawn());
        for (e, x) in [(a, 1.0), (b, 5.0)] {
            w.insert(e, Transform::at([x, 0.0, 2.0]));
            w.insert(e, Camera::default());
        }
        assert_eq!(camera_view(&w, 1.0).pos[0], 1.0, "no ActiveCamera: the first camera");
        w.insert_resource(ActiveCamera(b));
        assert_eq!(camera_view(&w, 1.0).pos[0], 5.0);
        w.despawn(b);
        assert_eq!(camera_view(&w, 1.0).pos[0], 1.0, "a dead active camera falls back to the first camera");
    }

    #[test]
    fn translucent_preview_lights_survive_the_light_cap_and_highlights_get_their_mode() {
        let mut w = World::new();
        for i in 0..(MAX_LIGHTS + 3) {
            let e = w.spawn();
            w.insert(e, Transform::at([i as f64, 3.0, 1.0]));
            w.insert(e, Light { size: 0.4, color: [1.0; 3], intensity: 1.0, range: 8.0 });
        }
        let first = w.query::<Light>().next().unwrap().0;
        w.insert(first, RenderPolicy { tint_add: [0.1, 0.1, 0.16], ..RenderPolicy::default() });
        let ghost = w.spawn();
        w.insert(ghost, Transform::at([50.0, 50.0, 1.6]));
        w.insert(ghost, Light { size: 0.4, color: [1.0; 3], intensity: 1.0, range: 8.0 });
        w.insert(ghost, RenderPolicy { alpha: 0.55, ..RenderPolicy::default() });
        let f = RenderState::new().build_frame(&w, &bp());
        let n = f.head[SP_NLIGHT] as usize;
        assert_eq!(n, MAX_LIGHTS);
        let mode = |i: usize| f.head[SP_LIGHTS + i * LIGHT_STRIDE + 9];
        assert_eq!(mode(n - 1), 1.0, "the preview is last and always kept, however far it is");
        assert!((0..n - 1).any(|i| mode(i) == 2.0), "the tinted light is drawn highlighted");
    }

    fn one_object(policy: RenderPolicy) -> (RenderState, World) {
        let mut st = RenderState::new();
        st.hosts.insert("a".into(), HostAsset::synthetic("a", 24, Bounds { zmin: -0.5, zmax: 0.5, rad_xy: 0.5, rad: 0.8 }, 0.5));
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, Transform::at([0.0, 5.0, 0.0])); // 12 m ahead of the default view
        w.insert(e, NeuralSprite { asset: "a".into() });
        w.insert(e, policy);
        (st, w)
    }

    #[test]
    fn lod_policy_picks_from_the_ladder() {
        let l = [32, 64, 128, 256];
        let none = Lod::default();
        assert_eq!(apply_lod(&l, 64, &none), 64);
        assert_eq!(apply_lod(&l, 64, &Lod { pin_res: Some(100), ..none }), 128);
        assert_eq!(apply_lod(&l, 64, &Lod { pin_res: Some(999), ..none }), 256);
        assert_eq!(apply_lod(&l, 32, &Lod { min_res: Some(100), ..none }), 128);
        assert_eq!(apply_lod(&l, 256, &Lod { max_res: Some(100), ..none }), 64);
        assert_eq!(apply_lod(&l, 256, &Lod { max_res: Some(10), ..none }), 32);
        assert_eq!(apply_lod(&l, 256, &Lod { min_res: Some(256), max_res: Some(64), ..none }), 64, "max wins over min");
        assert_eq!(apply_lod(&[], 77, &Lod { pin_res: Some(256), ..none }), 77, "no ladder: nothing to choose from");
    }

    #[test]
    fn policy_decides_whether_and_how_an_object_is_drawn() {
        let draw = |p: RenderPolicy| {
            let (st, w) = one_object(p);
            st.build_frame(&w, &bp()).objs
        };
        assert_eq!(draw(RenderPolicy::default()).len(), 1);
        assert!(draw(RenderPolicy { visible: false, ..RenderPolicy::default() }).is_empty());
        assert!(draw(RenderPolicy { draw_distance: Some(5.0), ..RenderPolicy::default() }).is_empty());
        assert_eq!(draw(RenderPolicy { draw_distance: Some(50.0), ..RenderPolicy::default() }).len(), 1);
        let pinned = draw(RenderPolicy { lod: Lod { pin_res: Some(256), ..Lod::default() }, ..RenderPolicy::default() });
        assert_eq!(pinned[0].res, 256);
        let capped = draw(RenderPolicy { lod: Lod { max_res: Some(32), ..Lod::default() }, ..RenderPolicy::default() });
        assert_eq!(capped[0].res, 32);
    }

    #[test]
    fn layers_decide_what_a_camera_draws_and_lights() {
        let (st, mut w2) = one_object(RenderPolicy { layers: RenderLayers(0b10), ..RenderPolicy::default() });
        let n = |st: &RenderState, w: &World| st.build_frame(w, &bp()).objs.len();
        assert_eq!(n(&st, &w2), 1, "no camera: every layer");
        // the same object seen through a camera that does not draw its layer
        let e = w2.spawn();
        w2.insert(e, Transform::at([0.0, -7.0, 1.7]));
        w2.insert(e, Camera { layers: RenderLayers(0b01), ..Camera::default() });
        w2.insert_resource(unr_world::components::ActiveCamera(e));
        assert_eq!(n(&st, &w2), 0);
        w2.insert(e, Camera { layers: RenderLayers(0b11), ..Camera::default() });
        assert_eq!(n(&st, &w2), 1);
        // a hidden light block neither shows nor lights
        let l = w2.spawn();
        w2.insert(l, Transform::at([0.0, 0.0, 1.0]));
        w2.insert(l, Light { size: 0.4, color: [1.0; 3], intensity: 1.0, range: 8.0 });
        assert_eq!(st.build_frame(&w2, &bp()).head[SP_NLIGHT], 1.0);
        w2.insert(l, RenderPolicy { visible: false, ..RenderPolicy::default() });
        assert_eq!(st.build_frame(&w2, &bp()).head[SP_NLIGHT], 0.0);
    }

    #[test]
    fn the_sr_policy_reaches_the_planner_and_force_renders_at_the_cap() {
        let draw = |m: PolicySr| {
            let (st, w) = one_object(RenderPolicy { sr: m, ..RenderPolicy::default() });
            st.build_frame(&w, &bp()).objs.remove(0)
        };
        assert_eq!(draw(PolicySr::Auto).sr_mode, SrMode::Auto);
        assert_eq!(draw(PolicySr::Off).sr_mode, SrMode::Off);
        let forced = draw(PolicySr::Force);
        assert_eq!((forced.sr_mode, forced.res), (SrMode::Force, 256));
    }

    #[test]
    fn always_render_defeats_the_sprite_cache() {
        let second_frame_reuses = |p: RenderPolicy| {
            let (mut st, w) = one_object(p);
            let f1 = st.build_frame(&w, &bp());
            assert!(!f1.objs[0].reuse);
            st.commit_sprites(&f1, |_| true);
            st.build_frame(&w, &bp()).objs[0].reuse
        };
        assert!(second_frame_reuses(RenderPolicy::default()));
        assert!(!second_frame_reuses(RenderPolicy { always_render: true, ..RenderPolicy::default() }));
    }
}
