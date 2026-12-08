//! Spatial services (phase 4a): what any script needs to ask the world about space. `raycast`, `ray_plane_z`, `move_character` and
//! `overlap` are the old `ray_cylinder` / `ray_box` / `push_out` / `spot_free` of `scene.rs`, moved here with the same arithmetic, so a
//! recorded walk through a scene gives the same positions (`unr-runtime/tests/player_trajectory.rs`).
//!
//! The world knows nothing about assets, so the extent of an asset (its height range and footprint) comes from an `Extents`
//! provider the caller hands in; the renderer's resident assets are one, `DefaultExtents` is another.
//!
//! Who takes part in which query is decided by layers (`LayerMask`). An entity can carry a `Layers` component; without one its layers
//! follow from what it is (`layers_of`): a sprite is pickable, and solid when it has a collider; a light block is both; a capsule
//! collider is an actor. Give an entity `Layers(LayerMask::NONE)` and it is invisible to every query (the placement ghost does).
use crate::components::{Collider, Layers, Light, NeuralSprite, Transform};
use crate::{Entity, World};
use unr_math::geom::V3;

/// A set of spatial layers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct LayerMask(pub u32);

impl LayerMask {
    /// no layer: invisible to every query
    pub const NONE: LayerMask = LayerMask(0);
    /// blocks characters (`move_character`)
    pub const SOLID: LayerMask = LayerMask(1);
    /// can be aimed at (`raycast`)
    pub const PICKABLE: LayerMask = LayerMask(2);
    /// characters themselves (capsule colliders): counted by `overlap`, never push anyone out
    pub const ACTOR: LayerMask = LayerMask(4);
    /// every layer
    pub const ALL: LayerMask = LayerMask(7);

    /// Do the two sets share a layer?
    pub fn intersects(self, other: LayerMask) -> bool {
        self.0 & other.0 != 0
    }
}

impl std::ops::BitOr for LayerMask {
    type Output = LayerMask;
    fn bitor(self, o: LayerMask) -> LayerMask {
        LayerMask(self.0 | o.0)
    }
}

/// The layers an entity is in: its `Layers` component, else derived from what it is.
pub fn layers_of(world: &World, e: Entity) -> LayerMask {
    if let Some(l) = world.get::<Layers>(e) {
        return l.0;
    }
    let mut m = LayerMask::NONE;
    let col = world.get::<Collider>(e);
    if world.has::<NeuralSprite>(e) {
        m = m | LayerMask::PICKABLE;
        if matches!(col, Some(Collider::FromAssetBounds | Collider::Cylinder { .. } | Collider::Box { .. })) {
            m = m | LayerMask::SOLID;
        }
    }
    if world.has::<Light>(e) {
        m = m | LayerMask::PICKABLE | LayerMask::SOLID;
    }
    if matches!(col, Some(Collider::Capsule { .. })) {
        m = m | LayerMask::ACTOR;
    }
    m
}

/// How far an asset reaches, in the asset's own units (R): heights relative to its origin and its footprint radius.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Extent {
    /// lowest point (negative: below the origin)
    pub zmin: f64,
    /// highest point
    pub zmax: f64,
    /// footprint radius in plan
    pub rad_xy: f64,
    /// bounding sphere radius
    pub rad: f64,
}

impl Default for Extent {
    /// What an asset without known bounds is assumed to be (the old `SceneState::bounds` fallback).
    fn default() -> Self {
        Self { zmin: -1.0, zmax: 1.0, rad_xy: 1.0, rad: 1.15 }
    }
}

impl Extent {
    /// Collision / placement footprint radius in metres at `scale` metres per R.
    pub fn footprint(&self, scale: f64) -> f64 {
        (self.rad_xy * 0.95).max(0.9) * scale
    }
}

/// Where the extents of assets come from.
pub trait Extents {
    /// The extent of `asset` (a default one when it is unknown).
    fn extent(&self, asset: &str) -> Extent;
    /// Can this asset be drawn right now (is it resident)? The placement tool refuses to place one that cannot.
    fn loaded(&self, _asset: &str) -> bool {
        true
    }
}

/// Every asset has the default extent and counts as loaded. For tests and tools without a renderer.
pub struct DefaultExtents;

impl Extents for DefaultExtents {
    fn extent(&self, _asset: &str) -> Extent {
        Extent::default()
    }
}

/// A shape to move or test.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// vertical capsule; the position is the feet
    Capsule {
        /// radius in plan
        radius: f64,
        /// total height
        height: f64,
    },
    /// vertical cylinder with a z range relative to the position
    Cylinder {
        /// radius in plan
        radius: f64,
        /// bottom
        z0: f64,
        /// top
        z1: f64,
    },
    /// axis-aligned cube centred on the position
    Box {
        /// half the edge
        half: f64,
    },
}

impl Shape {
    fn radius_height(self) -> (f64, f64) {
        match self {
            Shape::Capsule { radius, height } => (radius, height),
            Shape::Cylinder { radius, z0, z1 } => (radius, (z1 - z0).max(0.0)),
            Shape::Box { half } => (half, half * 2.0),
        }
    }
}

/// What a ray hit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// the entity
    pub entity: Entity,
    /// distance along the ray (the direction is not normalised: in units of its length)
    pub t: f64,
    /// where
    pub point: V3,
}

/// Where a moved character ended up.
#[derive(Clone, Debug, PartialEq)]
pub struct MoveResult {
    /// the new position
    pub pos: V3,
    /// the solids that pushed it, in the order they were met
    pub touched: Vec<Entity>,
}

/// First hit of a ray with a vertical cylinder (side or caps), `None` when it misses or the hit is behind the origin.
pub fn ray_cylinder(o: V3, d: V3, c: [f64; 2], r: f64, z0: f64, z1: f64) -> Option<f64> {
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

/// First hit of a ray with an axis-aligned cube of half-edge `h` centred on `c`.
pub fn ray_box(o: V3, d: V3, c: V3, h: f64) -> Option<f64> {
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

/// One thing a character is pushed out of: a circle in plan, optionally only within a z range.
struct Solid {
    e: Entity,
    c: [f64; 2],
    r: f64,
    z: Option<(f64, f64)>,
}

/// Read-only spatial queries over a world.
#[derive(Clone, Copy)]
pub struct Spatial<'w> {
    world: &'w World,
    ext: &'w dyn Extents,
}

impl<'w> Spatial<'w> {
    /// Queries over `world`; `ext` says how far assets reach.
    pub fn new(world: &'w World, ext: &'w dyn Extents) -> Self {
        Self { world, ext }
    }

    /// The extent of an asset.
    pub fn extent(&self, asset: &str) -> Extent {
        self.ext.extent(asset)
    }

    /// Can this asset be drawn right now?
    pub fn loaded(&self, asset: &str) -> bool {
        self.ext.loaded(asset)
    }

    /// Footprint radius (metres) of a sprite entity at its scale.
    pub fn footprint(&self, e: Entity) -> Option<f64> {
        let s = self.world.get::<NeuralSprite>(e)?;
        let t = self.world.get::<Transform>(e)?;
        Some(self.ext.extent(&s.asset).footprint(t.scale))
    }

    /// The nearest entity in `mask` that the ray `origin + t * dir` hits within `max`. Sprites are tested as vertical cylinders over
    /// their extent, light blocks and box colliders as cubes, explicit cylinder colliders as cylinders. Sprites come before light
    /// blocks, so on an exact tie the sprite wins (as it always did).
    pub fn raycast(&self, origin: V3, dir: V3, max: f64, mask: LayerMask) -> Option<RayHit> {
        let w = self.world;
        let mut best: Option<(f64, Entity)> = None;
        let mut take = |t: f64, e: Entity| {
            if t <= max && best.map_or(true, |(bt, _)| t < bt) {
                best = Some((t, e));
            }
        };
        for (e, s) in w.query::<NeuralSprite>() {
            if !layers_of(w, e).intersects(mask) {
                continue;
            }
            let Some(o) = w.get::<Transform>(e) else { continue };
            let b = self.ext.extent(&s.asset);
            let r = (b.rad_xy * 0.9 * o.scale).max(0.15);
            let z0 = o.position[2] + b.zmin * o.scale;
            let z1 = o.position[2] + b.zmax * o.scale;
            if let Some(t) = ray_cylinder(origin, dir, [o.position[0], o.position[1]], r, z0, z1) {
                take(t, e);
            }
        }
        for &e in w.entities() {
            if w.has::<NeuralSprite>(e) || !layers_of(w, e).intersects(mask) {
                continue;
            }
            let Some(o) = w.get::<Transform>(e) else { continue };
            let t = if let Some(l) = w.get::<Light>(e) {
                ray_box(origin, dir, o.position, l.size * 0.5)
            } else {
                match w.get::<Collider>(e) {
                    Some(Collider::Box { half }) => ray_box(origin, dir, o.position, *half),
                    Some(Collider::Cylinder { radius, z0, z1 }) => ray_cylinder(origin, dir, [o.position[0], o.position[1]], *radius, o.position[2] + z0, o.position[2] + z1),
                    _ => None,
                }
            };
            if let Some(t) = t {
                take(t, e);
            }
        }
        best.map(|(t, entity)| RayHit { entity, t, point: [origin[0] + dir[0] * t, origin[1] + dir[1] * t, origin[2] + dir[2] * t] })
    }

    /// Where the ray meets the horizontal plane at height `z`, if that is more than 0.3 ahead and within `max`.
    pub fn ray_plane_z(&self, origin: V3, dir: V3, z: f64, max: f64) -> Option<V3> {
        if dir[2].abs() < 1e-4 {
            return None;
        }
        let t = (z - origin[2]) / dir[2];
        (t > 0.3 && t <= max).then(|| [origin[0] + t * dir[0], origin[1] + t * dir[1], z])
    }

    /// What blocks a character: sprites with a collider first (in spawn order), then light blocks and box colliders.
    fn solids(&self, mask: LayerMask) -> Vec<Solid> {
        let w = self.world;
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for &e in w.entities() {
            if !layers_of(w, e).intersects(mask) {
                continue;
            }
            let Some(t) = w.get::<Transform>(e) else { continue };
            let c = [t.position[0], t.position[1]];
            if let Some(l) = w.get::<Light>(e) {
                let half = l.size / 2.0;
                second.push(Solid { e, c, r: half * 1.2, z: Some((t.position[2] - half, t.position[2] + half)) });
                continue;
            }
            match w.get::<Collider>(e) {
                Some(Collider::FromAssetBounds) => {
                    if let Some(r) = self.footprint(e) {
                        first.push(Solid { e, c, r, z: None });
                    }
                }
                Some(Collider::Cylinder { radius, z0, z1 }) => first.push(Solid { e, c, r: *radius, z: Some((t.position[2] + z0, t.position[2] + z1)) }),
                Some(Collider::Box { half }) => second.push(Solid { e, c, r: half * 1.2, z: Some((t.position[2] - half, t.position[2] + half)) }),
                _ => {}
            }
        }
        first.extend(second);
        first
    }

    /// Moves a character by `delta`, pushing it out of the solids in `mask` (use `LayerMask::SOLID`). The horizontal part is
    /// sub-stepped (about every 15 cm) so it cannot tunnel through a solid; the vertical part is added afterwards and is NOT
    /// checked against anything: the floor and gravity belong to the caller.
    pub fn move_character(&self, shape: Shape, from: V3, delta: V3, mask: LayerMask) -> MoveResult {
        let (radius, height) = shape.radius_height();
        let solids = self.solids(mask);
        let (dx, dy) = (delta[0], delta[1]);
        let steps = ((dx.hypot(dy) / 0.15).ceil() as usize).clamp(1, 16);
        let mut pos = from;
        let mut touched = Vec::new();
        for _ in 0..steps {
            pos[0] += dx / steps as f64;
            pos[1] += dy / steps as f64;
            for s in &solids {
                if let Some((lo, hi)) = s.z {
                    if !(pos[2] < hi && pos[2] + height > lo) {
                        continue;
                    }
                }
                let r = s.r + radius;
                let (ex, ey) = (pos[0] - s.c[0], pos[1] - s.c[1]);
                let d2 = ex * ex + ey * ey;
                if d2 < r * r {
                    let d = d2.sqrt();
                    if d > 1e-6 {
                        pos[0] = s.c[0] + ex / d * r;
                        pos[1] = s.c[1] + ey / d * r;
                    } else {
                        pos[0] = s.c[0] + r;
                    }
                    if !touched.contains(&s.e) {
                        touched.push(s.e);
                    }
                }
            }
        }
        pos[2] += delta[2];
        MoveResult { pos, touched }
    }

    /// The entities in `mask` that a thing of this shape standing at `at` would be too close to, in spawn order. This is the
    /// placement rule of the editor (`spot_free`), so the clearances are the legacy ones: a sprite counts with 0.8 of the summed
    /// radii, a light block with its half edge, an actor (the player) with 0.9 of the shape's radius. Only the plan position is
    /// compared; the shape's height does not matter.
    pub fn overlap(&self, shape: Shape, at: V3, mask: LayerMask) -> Vec<Entity> {
        let w = self.world;
        let (foot, _) = shape.radius_height();
        let mut out = Vec::new();
        for &e in w.entities() {
            if !layers_of(w, e).intersects(mask) {
                continue;
            }
            let Some(t) = w.get::<Transform>(e) else { continue };
            let d = dist2(at, t.position);
            let hit = if let Some(fp) = self.footprint(e) {
                d < (foot + fp) * 0.8
            } else if let Some(l) = w.get::<Light>(e) {
                d < foot + l.size * 0.5
            } else {
                match w.get::<Collider>(e) {
                    Some(Collider::Capsule { radius, .. }) => d < foot * 0.9 + radius,
                    Some(Collider::Cylinder { radius, .. }) => d < foot + radius,
                    Some(Collider::Box { half }) => d < foot + half,
                    _ => false,
                }
            };
            if hit {
                out.push(e);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::Transient;

    fn oak_at(w: &mut World, p: V3) -> Entity {
        let e = w.spawn();
        w.insert(e, Transform::at(p));
        w.insert(e, NeuralSprite { asset: "oak".into() });
        w.insert(e, Collider::FromAssetBounds);
        e
    }

    #[test]
    fn a_ray_hits_the_nearest_object_and_skips_entities_without_layers() {
        let mut w = World::new();
        let near = oak_at(&mut w, [0.0, 5.0, 1.0]);
        let ghost = oak_at(&mut w, [0.0, 4.0, 1.0]);
        w.insert(ghost, Layers(LayerMask::NONE));
        w.insert(ghost, Transient);
        let sp = Spatial::new(&w, &DefaultExtents);
        let hit = sp.raycast([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 16.0, LayerMask::PICKABLE).unwrap();
        assert_eq!(hit.entity, near, "the invisible ghost in front is ignored");
        assert!((hit.t - 4.1).abs() < 1e-9, "cylinder of radius 0.9 around y = 5: {}", hit.t);
        assert!(sp.raycast([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 3.0, LayerMask::PICKABLE).is_none(), "out of reach");
    }

    #[test]
    fn light_blocks_are_hit_as_cubes() {
        let mut w = World::new();
        let l = w.spawn();
        w.insert(l, Transform::at([0.0, 4.0, 1.0]));
        w.insert(l, Light { size: 0.4, color: [1.0; 3], intensity: 1.0, range: 5.0 });
        let sp = Spatial::new(&w, &DefaultExtents);
        let hit = sp.raycast([0.0, 0.0, 1.0], [0.0, 1.0, 0.0], 16.0, LayerMask::PICKABLE).unwrap();
        assert_eq!(hit.entity, l);
        assert!((hit.t - 3.8).abs() < 1e-9);
    }

    #[test]
    fn the_floor_plane_needs_a_downward_ray_within_reach() {
        let w = World::new();
        let sp = Spatial::new(&w, &DefaultExtents);
        let p = sp.ray_plane_z([1.0, 2.0, 1.7], [0.0, 1.0, -1.0], 0.0, 12.0).unwrap();
        assert!((p[0] - 1.0).abs() < 1e-12 && (p[1] - 3.7).abs() < 1e-12 && p[2] == 0.0);
        assert!(sp.ray_plane_z([0.0, 0.0, 1.7], [0.0, 1.0, 0.0], 0.0, 12.0).is_none(), "level ray");
        assert!(sp.ray_plane_z([0.0, 0.0, 1.7], [0.0, 1.0, 1.0], 0.0, 12.0).is_none(), "upward ray");
        assert!(sp.ray_plane_z([0.0, 0.0, 1.7], [0.0, 0.01, -1.0], 0.0, 1.0).is_none(), "too far");
    }

    #[test]
    fn a_character_is_pushed_out_of_a_solid_and_slides_along_it() {
        let mut w = World::new();
        let rock = oak_at(&mut w, [0.0, 5.0, 0.0]);
        let sp = Spatial::new(&w, &DefaultExtents);
        let shape = Shape::Capsule { radius: 0.3, height: 1.8 };
        let m = sp.move_character(shape, [0.0, 2.0, 0.0], [0.0, 3.0, 0.5], LayerMask::SOLID);
        assert!((m.pos[1] - (5.0 - (0.95 + 0.3))).abs() < 1e-9 && m.pos[0].abs() < 1e-12, "{:?}", m.pos);
        assert_eq!(m.pos[2], 0.5, "the vertical part is just added");
        assert_eq!(m.touched, vec![rock]);
        let free = sp.move_character(shape, [3.0, 0.0, 0.0], [1.0, 0.0, 0.0], LayerMask::SOLID);
        assert!((free.pos[0] - 4.0).abs() < 1e-9 && free.pos[1] == 0.0 && free.pos[2] == 0.0, "{:?}", free.pos);
        assert!(free.touched.is_empty());
    }

    #[test]
    fn light_blocks_only_block_within_their_height() {
        let mut w = World::new();
        let l = w.spawn();
        w.insert(l, Transform::at([0.0, 1.0, 5.0]));
        w.insert(l, Light { size: 0.4, color: [1.0; 3], intensity: 1.0, range: 5.0 });
        let sp = Spatial::new(&w, &DefaultExtents);
        let shape = Shape::Capsule { radius: 0.3, height: 1.8 };
        let low = sp.move_character(shape, [0.0, 0.0, 0.0], [0.0, 1.0, 0.0], LayerMask::SOLID);
        let open = (low.pos[1] - 1.0).abs() < 1e-9 && low.pos[0] == 0.0 && low.pos[2] == 0.0 && low.touched.is_empty();
        assert!(open, "a light block far above the head is no obstacle: {:?}", low.pos);
        let high = sp.move_character(shape, [0.0, 0.0, 4.5], [0.0, 1.0, 0.0], LayerMask::SOLID);
        assert!(high.pos[1] < 1.0, "{:?}", high.pos);
    }

    #[test]
    fn overlap_uses_the_placement_clearances_and_ignores_the_ghost() {
        let mut w = World::new();
        let oak = oak_at(&mut w, [0.0, 5.0, 0.0]);
        let ghost = oak_at(&mut w, [0.0, 9.0, 0.0]);
        w.insert(ghost, Layers(LayerMask::NONE));
        let player = w.spawn();
        w.insert(player, Transform::at([0.0, 0.0, 0.0]));
        w.insert(player, Collider::Capsule { radius: 0.3, height: 1.8 });
        let sp = Spatial::new(&w, &DefaultExtents);
        let s = Shape::Cylinder { radius: 0.5, z0: 0.0, z1: 2.0 };
        assert_eq!(sp.overlap(s, [0.0, 5.5, 0.0], LayerMask::ALL), vec![oak], "0.5 < (0.5 + 0.95) * 0.8");
        assert!(sp.overlap(s, [0.0, 9.0, 0.0], LayerMask::ALL).is_empty(), "the ghost does not block");
        assert_eq!(sp.overlap(s, [0.0, 0.5, 0.0], LayerMask::ALL), vec![player], "too close to the player");
        assert!(sp.overlap(s, [0.0, 0.5, 0.0], LayerMask::SOLID).is_empty());
    }
}
