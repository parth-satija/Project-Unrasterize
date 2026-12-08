//! `BuilderTool`: the editor tool as a script (phase 4e): aim, the placement ghost, place, remove, the hotbar, rotate / scale / snap.
//! It replaces the old native `update_aim`, `place`, `remove_aimed`, `hotbar`, `Item`, `Aim` and `Hit`, and `populate_objects`.
//!
//! What the tool is doing is public as the `BuilderState` resource, which is how the editor UI reads and edits it (the selected
//! item, the ghost's rotation and size, the light block settings, the crosshair target). The ghost and the aim highlight are
//! ordinary entities / components: the ghost is a `Transient` entity without layers whose `RenderPolicy` makes it translucent, the
//! highlight is a `tint_add` on the aimed entity. The renderer has no idea what a "ghost" is.
use crate::behavior::Behavior;
use crate::ctx::{Ctx, Event};
use crate::host::ScriptRegistry;
use serde::{Deserialize, Serialize};
pub use unr_scene::scatter::{Band, Rng};
use unr_world::components::{GHOST_SLOT_KEY, Layers, Light, Name, NeuralSprite, RenderPolicy, Transform, Transient};
use unr_world::legacy::{self, LightBlock, Placed, LIGHT_SIZE};
use unr_world::pose::{root_of, world_pose};
use unr_world::spatial::{Extent, Extents, LayerMask, Shape};
use unr_world::{Entity, World};

/// What the tool places.
#[derive(Clone, Debug, PartialEq)]
pub enum Item {
    /// a light block
    Light,
    /// a neural asset by name (empty = nothing chosen yet)
    Asset(String),
}

/// What the crosshair points at.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Aim {
    /// floor point where the selected item would be placed
    pub target: Option<[f64; 3]>,
    /// the item fits there
    pub valid: bool,
    /// the object or light block under the crosshair
    pub hit: Option<Entity>,
}

/// The public state of the tool (a world resource).
#[derive(Clone, Debug, PartialEq)]
pub struct BuilderState {
    /// the selected item
    pub item: Item,
    /// most recently selected assets (hotbar slots 2..)
    pub recent: Vec<String>,
    /// rotation of what is placed (radians)
    pub yaw: f64,
    /// size of what is placed (metres per R)
    pub scale: f64,
    /// height of a placed light block
    pub light_height: f64,
    /// colour of a placed light block
    pub light_color: [f32; 3],
    /// intensity of a placed light block
    pub light_intensity: f32,
    /// range of a placed light block
    pub light_range: f32,
    /// snap the target to a grid
    pub snap: bool,
    /// what the crosshair points at
    pub aim: Aim,
}

impl Default for BuilderState {
    fn default() -> Self {
        Self {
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
        }
    }
}

impl BuilderState {
    /// Selects an item; an asset goes to the front of the recent list.
    pub fn select(&mut self, item: Item) {
        if let Item::Asset(n) = &item {
            self.recent.retain(|x| x != n);
            self.recent.insert(0, n.clone());
            self.recent.truncate(8);
        }
        self.item = item;
    }

    /// Slot 1 = light block, slots 2.. = the most recently used assets.
    pub fn hotbar(&self) -> Vec<Item> {
        let mut v = vec![Item::Light];
        v.extend(self.recent.iter().cloned().map(Item::Asset));
        v
    }

    /// The state in `world` (the default one before the tool has started).
    pub fn read(world: &World) -> Self {
        world.resource::<BuilderState>().cloned().unwrap_or_default()
    }

    /// Stores the state; only a real change counts as a write (so the scene is not redrawn for nothing).
    pub fn write(world: &mut World, s: BuilderState) {
        if world.resource::<BuilderState>().is_none() {
            world.insert_resource(s);
        } else {
            world.modify_resource::<BuilderState>(|x| *x = s);
        }
    }
}

/// Parameters of `BuilderTool`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct BuilderParams {
    /// how far you can place things (m)
    pub reach: f64,
    /// how far you can aim at (remove) things (m)
    pub pick_reach: f64,
    /// grid of the snap option (m)
    pub snap_step: f64,
    /// most light blocks the tool places
    pub max_light_blocks: usize,
}

impl Default for BuilderParams {
    fn default() -> Self {
        Self { reach: 12.0, pick_reach: 16.0, snap_step: 0.5, max_light_blocks: 64 }
    }
}

const HIGHLIGHT: [f32; 3] = [0.10, 0.10, 0.16];
const GHOST_ALPHA: f32 = 0.55;

/// The editor tool.
pub struct BuilderTool {
    p: BuilderParams,
    ghost: Option<Entity>,
    ghost_item: Option<Item>,
    ghost_pending: bool,
    highlighted: Option<Entity>,
}

fn dist_floor(a: [f64; 3]) -> [f64; 3] {
    [a[0], a[1], 0.0]
}

impl Behavior for BuilderTool {
    type Params = BuilderParams;
    const NAME: &'static str = "BuilderTool";

    fn new(p: BuilderParams) -> Self {
        Self { p, ghost: None, ghost_item: None, ghost_pending: false, highlighted: None }
    }

    fn on_start(&mut self, ctx: &mut Ctx<'_>) {
        ctx.init_resource(BuilderState::default());
    }

    fn on_event(&mut self, _ctx: &mut Ctx<'_>, event: &Event) {
        if let Event::Spawned { tag: "builder_ghost", entity } = event {
            self.ghost = Some(*entity);
            self.ghost_pending = false;
        }
    }

    fn on_update(&mut self, ctx: &mut Ctx<'_>) {
        let Some(mut st) = ctx.resource::<BuilderState>().cloned() else { return };

        // ---- input (read first: `ctx` is needed mutably below)
        let input = ctx.input();
        let slot = (0..9).find(|n| input.just_pressed(&format!("slot_{}", n + 1)));
        let wheel = if input.wheel() > 0.5 { -1 } else if input.wheel() < -0.5 { 1 } else { 0 };
        let rot = input.just_pressed("rotate_right") as i32 - input.just_pressed("rotate_left") as i32;
        let scl = input.just_pressed("scale_up") as i32 - input.just_pressed("scale_down") as i32;
        let (toggle_snap, place, remove) = (input.just_pressed("snap"), input.just_pressed("place"), input.just_pressed("remove"));

        // ---- item selection, rotate, scale, snap
        let bar = st.hotbar();
        let cur = bar.iter().position(|x| *x == st.item).unwrap_or(0);
        let mut want: Option<Item> = slot.and_then(|n| bar.get(n).cloned());
        if wheel != 0 {
            let n = bar.len() as i32;
            want = Some(bar[((cur as i32 + wheel).rem_euclid(n)) as usize].clone());
        }
        if let Some(it) = want {
            if let Item::Asset(n) = &it {
                ctx.engine().assets().preload(n.clone());
            }
            st.select(it);
        }
        if rot != 0 {
            st.yaw = (st.yaw + rot as f64 * 15f64.to_radians()).rem_euclid(std::f64::consts::TAU);
        }
        if scl != 0 {
            if st.item == Item::Light {
                st.light_height = (st.light_height + 0.25 * scl as f64).clamp(0.2, 6.0);
            } else {
                st.scale = (st.scale * 1.1f64.powi(scl)).clamp(0.05, 20.0);
            }
        }
        if toggle_snap {
            st.snap = !st.snap;
        }

        // ---- aim (was update_aim)
        let spatial = ctx.spatial();
        if let Some(pose) = ctx.camera_pose() {
            let (eye, d) = (pose.pos, pose.forward());
            let hit = spatial.raycast(eye, d, self.p.pick_reach, LayerMask::PICKABLE).map(|h| h.entity);
            let target = spatial.ray_plane_z(eye, d, 0.0, self.p.reach).map(|mut t| {
                if st.snap {
                    t[0] = (t[0] / self.p.snap_step).round() * self.p.snap_step;
                    t[1] = (t[1] / self.p.snap_step).round() * self.p.snap_step;
                }
                dist_floor(t)
            });
            let valid = target.map_or(false, |t| {
                let foot = match &st.item {
                    Item::Light => LIGHT_SIZE * 0.7,
                    Item::Asset(n) => spatial.extent(n).footprint(st.scale),
                };
                spatial.overlap(Shape::Cylinder { radius: foot, z0: 0.0, z1: 2.0 }, t, LayerMask::ALL).is_empty()
            });
            st.aim = Aim { target, valid, hit };
        } else {
            st.aim = Aim::default();
        }

        // ---- place / remove
        if place {
            match st.aim.target {
                None => ctx.engine().say("Aim at the floor (within 12 m) to place"),
                Some(_) if !st.aim.valid => ctx.engine().say("Can't place here: too close to another object or to you"),
                Some(t) => match st.item.clone() {
                    Item::Light => {
                        let lights = ctx.world().query::<Light>().filter(|(e, _)| !ctx.world().has::<Transient>(*e)).count();
                        if lights >= self.p.max_light_blocks {
                            ctx.engine().say("Too many light blocks");
                        } else {
                            let block = LightBlock { pos: [t[0], t[1], st.light_height], color: st.light_color, intensity: st.light_intensity, range: st.light_range };
                            ctx.apply(move |w| {
                                legacy::light_entity(w, &block);
                            });
                        }
                    }
                    Item::Asset(name) => {
                        if name.is_empty() || !spatial.loaded(&name) {
                            ctx.engine().say("That asset is not loaded yet");
                        } else {
                            let b = spatial.extent(&name);
                            let placed = Placed { asset: name, pos: [t[0], t[1], -b.zmin * st.scale], yaw: st.yaw, scale: st.scale };
                            ctx.apply(move |w| {
                                legacy::object_entity(w, &placed);
                            });
                        }
                    }
                },
            }
        }
        if remove {
            if let Some(h) = st.aim.hit.take() {
                ctx.despawn(h);
            }
        }

        // ---- aim highlight: a tint on the aimed entity (only the tint: the rest of its policy may be authored, see `set_highlight`)
        if st.aim.hit != self.highlighted {
            if let Some(old) = self.highlighted {
                ctx.apply(move |w| set_highlight(w, old, false));
            }
            if let Some(h) = st.aim.hit {
                ctx.apply(move |w| set_highlight(w, h, true));
            }
            self.highlighted = st.aim.hit;
        }

        // ---- placement ghost
        let show = st.aim.target.filter(|_| match &st.item {
            Item::Light => true,
            Item::Asset(n) => !n.is_empty() && spatial.loaded(n),
        });
        match show {
            None => {
                if let Some(g) = self.ghost.take() {
                    ctx.despawn(g);
                    self.ghost_item = None;
                }
            }
            Some(t) => {
                if self.ghost.is_some() && self.ghost_item.as_ref() != Some(&st.item) {
                    ctx.despawn(self.ghost.take().unwrap());
                }
                match self.ghost {
                    Some(g) => self.update_ghost(ctx, g, t, &st, spatial.extent(match &st.item {
                        Item::Asset(n) => n,
                        Item::Light => "",
                    })),
                    None if !self.ghost_pending => {
                        self.ghost_pending = true;
                        self.ghost_item = Some(st.item.clone());
                        let (item, s2) = (st.item.clone(), st.clone());
                        let ext = match &item {
                            Item::Asset(n) => spatial.extent(n),
                            Item::Light => Extent::default(),
                        };
                        ctx.spawn_with(Some("builder_ghost"), move |w, e| {
                            w.insert(e, Name("ghost".into()));
                            w.insert(e, Layers(LayerMask::NONE));
                            w.insert(e, Transient);
                            fill_ghost(w, e, &item, t, &s2, ext);
                        });
                    }
                    None => {}
                }
            }
        }

        ctx.edit_resource::<BuilderState>(move |s| *s = st);
    }
}

/// Turns the aim highlight of `e` on or off by changing only `RenderPolicy::tint_add`. The policy also holds authored settings (lod,
/// visibility, ...) that a scene file saves, so the highlight must never replace or reset the whole component.
fn set_highlight(w: &mut World, e: Entity, on: bool) {
    let tint = if on { HIGHLIGHT } else { [0.0; 3] };
    if w.has::<RenderPolicy>(e) {
        w.modify::<RenderPolicy>(e, move |p| p.tint_add = tint);
    } else if on {
        w.insert(e, RenderPolicy { tint_add: tint, ..RenderPolicy::default() });
    }
}

fn ghost_policy(item: &Item, valid: bool) -> RenderPolicy {
    match item {
        Item::Light => RenderPolicy { alpha: GHOST_ALPHA, ..RenderPolicy::default() },
        Item::Asset(_) => RenderPolicy {
            alpha: GHOST_ALPHA,
            tint_add: if valid { [0.0, 0.04, 0.10] } else { [0.45, 0.0, 0.0] },
            priority: 1.0,
            slot_key: Some(GHOST_SLOT_KEY),
            ..RenderPolicy::default()
        },
    }
}

fn fill_ghost(w: &mut World, e: Entity, item: &Item, t: [f64; 3], st: &BuilderState, ext: Extent) {
    match item {
        Item::Light => {
            w.insert(e, Transform::at([t[0], t[1], st.light_height]));
            w.insert(e, Light { size: LIGHT_SIZE, color: st.light_color, intensity: st.light_intensity, range: st.light_range });
        }
        Item::Asset(name) => {
            w.insert(e, Transform { position: [t[0], t[1], -ext.zmin * st.scale], yaw: st.yaw, pitch: 0.0, scale: st.scale });
            w.insert(e, NeuralSprite { asset: name.clone() });
        }
    }
    w.insert(e, ghost_policy(item, st.aim.valid));
}

impl BuilderTool {
    fn update_ghost(&self, ctx: &mut Ctx<'_>, g: Entity, t: [f64; 3], st: &BuilderState, ext: Extent) {
        match &st.item {
            Item::Light => {
                let pos = [t[0], t[1], st.light_height];
                ctx.edit::<Transform>(g, move |tr| tr.position = pos);
                ctx.set(g, Light { size: LIGHT_SIZE, color: st.light_color, intensity: st.light_intensity, range: st.light_range });
            }
            Item::Asset(_) => {
                let (pos, yaw, scale) = ([t[0], t[1], -ext.zmin * st.scale], st.yaw, st.scale);
                ctx.edit::<Transform>(g, move |tr| {
                    tr.position = pos;
                    tr.yaw = yaw;
                    tr.scale = scale;
                });
            }
        }
        ctx.set(g, ghost_policy(&st.item, st.aim.valid));
    }
}

/// Registers the script.
pub fn register(reg: &mut ScriptRegistry) {
    reg.add::<BuilderTool>();
}

// ---- populate (was SceneState::populate_objects) ----------------------------------------------------------------------------------

/// Settings of "populate the scene with random assets".
#[derive(Clone, Debug)]
pub struct PopulateCfg {
    /// distance rings with a count each
    pub bands: Vec<Band>,
    /// how many different assets to draw from (each costs VRAM)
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

/// Scatters random objects around the viewer, band by band: a uniformly random spot in the band's distance ring, a random asset from
/// `pool` (all must be resident), a random yaw and a size around `base_scale`. Spots that collide with something are retried.
/// Returns how many were placed. This is an editor action on the world (the GUI's Populate button), not a per-frame script.
pub fn populate_objects(world: &mut World, ext: &dyn Extents, cfg: &PopulateCfg, base_scale: f64, pool: &[String], rng: &mut Rng) -> usize {
    use unr_scene::scatter::{self, Field, Params, PoolItem};
    use unr_world::components::{ActiveCamera, Collider};
    if pool.is_empty() {
        return 0;
    }
    let cam = world.resource::<ActiveCamera>().map(|a| a.0);
    let view = cam.and_then(|c| world_pose(world, c));
    let body = cam.map(|c| root_of(world, c));
    let body_pos = body.and_then(|b| world.get::<Transform>(b)).map_or([0.0; 3], |t| t.position);
    let player_radius = match body.and_then(|b| world.get::<Collider>(b)) {
        Some(Collider::Capsule { radius, .. }) => *radius,
        _ => legacy::PLAYER_RADIUS,
    };
    let mut field = Field { center: body_pos, heading: view.map_or(0.0, |v| v.yaw), ..Field::default() };
    for (e, s) in world.query::<NeuralSprite>() {
        if world.has::<Transient>(e) {
            continue;
        }
        if let Some(o) = world.get::<Transform>(e) {
            field.objects.push((o.position, ext.extent(&s.asset).footprint(o.scale)));
        }
    }
    for (e, l) in world.query::<Light>() {
        if world.has::<Transient>(e) {
            continue;
        }
        if let Some(o) = world.get::<Transform>(e) {
            field.lights.push((o.position, l.size * 0.5));
        }
    }
    field.avoid.push((body_pos, player_radius));
    let items: Vec<PoolItem> = pool
        .iter()
        .map(|n| PoolItem {
            bounds: ext.loaded(n).then(|| {
                let x = ext.extent(n);
                unr_assets::asset::Bounds { zmin: x.zmin, zmax: x.zmax, rad_xy: x.rad_xy, rad: x.rad }
            }),
        })
        .collect();
    let params = Params { bands: cfg.bands.clone(), size_variation: cfg.size_var, arc_deg: cfg.arc_deg, base_scale };
    let placed = scatter::place(&params, &items, &mut field, rng);
    for p in &placed {
        legacy::object_entity(world, &Placed { asset: pool[p.item].clone(), pos: p.position, yaw: p.yaw, scale: p.scale });
    }
    placed.len()
}

/// Removes every object (sprite entity) except run-time ones.
pub fn clear_objects(world: &mut World) {
    let all: Vec<Entity> = world.query::<NeuralSprite>().map(|(e, _)| e).filter(|e| !world.has::<Transient>(*e)).collect();
    for e in all {
        world.despawn(e);
    }
}

/// Removes every light block except run-time ones.
pub fn clear_lights(world: &mut World) {
    let all: Vec<Entity> = world.query::<Light>().map(|(e, _)| e).filter(|e| !world.has::<Transient>(*e)).collect();
    for e in all {
        world.despawn(e);
    }
}
