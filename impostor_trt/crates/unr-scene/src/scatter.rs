//! Deterministic scatter: the generator behind `scatter "woods" seed=42 { ... }` and the editor's Populate button.
//!
//! Ported from `SceneState::populate_objects` with the same draw order from the `Rng`, so a seed gives the arrangement the old code
//! gave. The difference: the seed is always honoured (0 is just a seed); "random per run" is the caller's decision, and the seed
//! it picks should be written down.
use crate::text;
use std::collections::HashMap;
use unr_assets::asset::Bounds;
use unr_math::geom::V3;
use unr_world::{Tree, Value};

/// Furthest distance a scatter band may reach. Mirrors the renderer's draw distance (`MAX_DRAW_DIST`).
pub const DRAW_DIST: f64 = 120.0;

/// Small deterministic PRNG (splitmix64).
pub struct Rng(u64);

impl Rng {
    /// A generator from a seed.
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    /// The next 64 random bits.
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in 0..n.
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = self.below(i + 1);
            v.swap(i, j);
        }
    }
}

/// One distance band: `count` objects, horizontal distance from the centre in [min_m, max_m].
#[derive(Clone, Debug, PartialEq)]
pub struct Band {
    /// label (`near`)
    pub label: String,
    /// how many to place
    pub count: usize,
    /// inner radius in metres
    pub min_m: f64,
    /// outer radius in metres
    pub max_m: f64,
}

/// A scatter generator as written in a scene file.
#[derive(Clone, Debug, PartialEq)]
pub struct ScatterSpec {
    /// the generator's name (`woods`); instances it makes are called `<name>_0001`, ...
    pub name: String,
    /// the seed
    pub seed: u64,
    /// prefabs to draw from
    pub prefabs: Vec<String>,
    /// entities carrying one of these tags (or called so) are kept clear
    pub avoid_tags: Vec<String>,
    /// the distance bands
    pub bands: Vec<Band>,
    /// random size factor in [1 - v, 1 + v]
    pub size_variation: f64,
    /// 360 = all around the centre, less = a wedge in front of it
    pub arc_deg: f64,
    /// name of the entity the bands are measured from (default `player`; none = world origin)
    pub around: Option<String>,
    /// base scale (metres per R) the variation is applied to
    pub base_scale: f64,
}

impl ScatterSpec {
    /// An empty generator.
    pub fn new(name: &str) -> Self {
        Self { name: name.into(), seed: 0, prefabs: Vec::new(), avoid_tags: Vec::new(), bands: Vec::new(), size_variation: 0.25, arc_deg: 360.0, around: None, base_scale: 1.0 }
    }

    /// From the `scatter` node's tree.
    pub fn from_tree(t: &Tree) -> Result<Self, String> {
        let name = t.args.first().and_then(|v| v.str()).ok_or("scatter: needs a name, `scatter \"woods\" seed=42 { ... }`")?;
        let mut s = ScatterSpec::new(name);
        for (k, v) in &t.props {
            match (k.as_str(), v.int()) {
                ("seed", Some(i)) if (0..=u64::MAX as i128).contains(&i) => s.seed = i as u64,
                ("seed", _) => return Err("scatter: `seed` must be a whole number from 0 to 2^64-1".into()),
                _ => return Err(format!("scatter: unknown property `{k}`")),
            }
        }
        let one = |c: &Tree, what: &str| -> Result<f64, String> { c.args.first().and_then(|v| v.num()).ok_or(format!("scatter: `{what}` needs a number")) };
        for (n, c) in &t.children {
            match n.as_str() {
                "prefab" => s.prefabs.push(c.args.first().and_then(|v| v.str()).ok_or("scatter: `prefab` needs a name")?.to_string()),
                "avoid" => s.avoid_tags.push(c.prop_value("tag").and_then(|v| v.str()).ok_or("scatter: `avoid` needs tag=\"...\"")?.to_string()),
                "size-variation" => s.size_variation = one(c, "size-variation")?,
                "arc" => s.arc_deg = c.args.first().and_then(|v| v.angle_deg()).ok_or("scatter: `arc` needs an angle")?,
                "scale" => s.base_scale = one(c, "scale")?,
                "around" => s.around = Some(c.args.first().and_then(|v| v.str()).ok_or("scatter: `around` needs an entity name")?.to_string()),
                "band" => {
                    let label = c.args.first().and_then(|v| v.str()).unwrap_or("band").to_string();
                    let count = c.prop_value("count").and_then(|v| v.int()).filter(|i| *i >= 0).ok_or(format!("scatter: band \"{label}\" needs count=N"))? as usize;
                    let d = c.child_tree("distance").ok_or(format!("scatter: band \"{label}\" needs `distance min max`"))?;
                    let nums: Vec<f64> = d.args.iter().filter_map(|v| v.num()).collect();
                    if nums.len() != 2 || d.args.len() != 2 {
                        return Err(format!("scatter: band \"{label}\": `distance` takes two numbers"));
                    }
                    s.bands.push(Band { label, count, min_m: nums[0], max_m: nums[1] });
                }
                other => return Err(format!("scatter: unknown field `{other}` (known: prefab, avoid, band, size-variation, arc, around, scale)")),
            }
        }
        if s.prefabs.is_empty() {
            return Err(format!("scatter \"{}\": at least one `prefab` is required", s.name));
        }
        Ok(s)
    }

    /// To the `scatter` node's tree (fields at their default are left out).
    pub fn to_tree(&self) -> Tree {
        let mut t = Tree::new().arg(self.name.as_str()).prop("seed", Value::Int(self.seed as i128));
        for p in &self.prefabs {
            t = t.field("prefab", [Value::from(p.as_str())]);
        }
        for a in &self.avoid_tags {
            t = t.child("avoid", Tree::new().prop("tag", a.as_str()));
        }
        if let Some(a) = &self.around {
            t = t.field("around", [Value::from(a.as_str())]);
        }
        for b in &self.bands {
            t = t.child("band", Tree::new().arg(b.label.as_str()).prop("count", Value::Int(b.count as i128)).field("distance", [Value::Float(b.min_m), Value::Float(b.max_m)]));
        }
        t = t.field("size-variation", [Value::Float(self.size_variation)]);
        if self.arc_deg != 360.0 {
            t = t.field("arc", [Value::deg(self.arc_deg)]);
        }
        if self.base_scale != 1.0 {
            t = t.field("scale", [Value::Float(self.base_scale)]);
        }
        t
    }

    /// The text of the node.
    pub fn to_text(&self, level: usize, unit: &str) -> Result<String, String> {
        text::node("scatter", &self.to_tree(), level, unit, true)
    }
}

/// What the scatter needs to know about assets.
pub trait AssetCatalog {
    /// Extent of an asset; `None` = not available (the scatter skips it, as the old code skipped assets that were not resident).
    fn bounds(&self, asset: &str) -> Option<Bounds>;
    /// Does the asset exist at all (for `scene validate`)?
    fn exists(&self, _asset: &str) -> bool {
        true
    }
}

/// Every asset exists and has the extent `SceneState::bounds` falls back to. For tools that have no assets at hand: positions made
/// with it are NOT the ones the app would make with the real bounds.
pub struct DefaultCatalog;

impl AssetCatalog for DefaultCatalog {
    fn bounds(&self, _: &str) -> Option<Bounds> {
        Some(Bounds { zmin: -1.0, zmax: 1.0, rad_xy: 1.0, rad: 1.15 })
    }
}

/// Assets with known extents (tests, the app).
impl AssetCatalog for HashMap<String, Bounds> {
    fn bounds(&self, asset: &str) -> Option<Bounds> {
        self.get(asset).copied()
    }
    fn exists(&self, asset: &str) -> bool {
        self.contains_key(asset)
    }
}

/// Collision / footprint radius (metres) of an asset at a given scale.
pub fn footprint(b: &Bounds, scale: f64) -> f64 {
    (b.rad_xy * 0.95).max(0.9) * scale
}

fn dist2(a: V3, b: V3) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt()
}

/// What is already in the world, as the scatter sees it. Spots the scatter fills are added to it, so later spots keep clear of them.
#[derive(Clone, Debug, Default)]
pub struct Field {
    /// placed objects: (position, footprint radius)
    pub objects: Vec<(V3, f64)>,
    /// light blocks: (centre, half the edge)
    pub lights: Vec<(V3, f64)>,
    /// entities to keep clear (the player): (position, radius)
    pub avoid: Vec<(V3, f64)>,
    /// centre of the bands (the player's feet)
    pub center: V3,
    /// heading in radians the arc is centred on
    pub heading: f64,
}

impl Field {
    /// Is there room for something with footprint `foot` at floor point `t`?
    pub fn is_free(&self, t: V3, foot: f64) -> bool {
        self.objects.iter().all(|(p, f)| dist2(t, *p) >= (foot + f) * 0.8)
            && self.lights.iter().all(|(p, half)| dist2(t, *p) >= foot + half)
            && self.avoid.iter().all(|(p, r)| dist2(t, *p) >= foot * 0.9 + r)
    }
}

/// One thing the scatter may place.
#[derive(Clone, Debug)]
pub struct PoolItem {
    /// extent of its asset; `None` = cannot be placed now
    pub bounds: Option<Bounds>,
}

/// The numbers of a scatter run.
#[derive(Clone, Debug)]
pub struct Params {
    /// distance bands
    pub bands: Vec<Band>,
    /// random size factor in [1 - v, 1 + v]
    pub size_variation: f64,
    /// arc in degrees
    pub arc_deg: f64,
    /// base scale
    pub base_scale: f64,
}

impl From<&ScatterSpec> for Params {
    fn from(s: &ScatterSpec) -> Self {
        Params { bands: s.bands.clone(), size_variation: s.size_variation, arc_deg: s.arc_deg, base_scale: s.base_scale }
    }
}

/// One placed object.
#[derive(Clone, Debug, PartialEq)]
pub struct Placement {
    /// index into the pool
    pub item: usize,
    /// position of the asset's local origin (stood on the floor)
    pub position: V3,
    /// rotation about Z, radians
    pub yaw: f64,
    /// metres per R
    pub scale: f64,
}

/// Scatters objects band by band: a uniformly random spot in the band's ring (uniform per area), a random item, a random yaw and a
/// size around the base scale. Spots that collide with something are retried (60 times); returns what was placed, in order.
pub fn place(p: &Params, pool: &[PoolItem], field: &mut Field, rng: &mut Rng) -> Vec<Placement> {
    let mut out = Vec::new();
    if pool.is_empty() {
        return out;
    }
    let half_arc = p.arc_deg.clamp(10.0, 360.0).to_radians() * 0.5;
    for band in &p.bands {
        let lo = band.min_m.min(band.max_m).clamp(1.0, DRAW_DIST - 2.0);
        let hi = band.min_m.max(band.max_m).clamp(lo, DRAW_DIST - 1.0);
        for _ in 0..band.count {
            for _attempt in 0..60 {
                let item = rng.below(pool.len());
                let Some(b) = pool[item].bounds else { continue };
                let scale = (p.base_scale * (1.0 + p.size_variation * (rng.f64() * 2.0 - 1.0))).clamp(0.05, 20.0);
                let r = (lo * lo + rng.f64() * (hi * hi - lo * lo)).sqrt();
                let a = field.heading + (rng.f64() * 2.0 - 1.0) * half_arc;
                let t = [field.center[0] + r * a.cos(), field.center[1] + r * a.sin(), 0.0];
                let foot = footprint(&b, scale);
                if !field.is_free(t, foot) {
                    continue;
                }
                let yaw = rng.f64() * std::f64::consts::TAU;
                field.objects.push((t, foot));
                out.push(Placement { item, position: [t[0], t[1], -b.zmin * scale], yaw, scale });
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool() -> Vec<PoolItem> {
        vec![PoolItem { bounds: Some(Bounds { zmin: -0.9, zmax: 1.1, rad_xy: 0.8, rad: 1.3 }) }, PoolItem { bounds: Some(Bounds { zmin: -0.5, zmax: 0.5, rad_xy: 0.6, rad: 0.8 }) }]
    }
    fn params() -> Params {
        Params { bands: vec![Band { label: "near".into(), count: 5, min_m: 4.0, max_m: 10.0 }, Band { label: "far".into(), count: 10, min_m: 10.0, max_m: 25.0 }], size_variation: 0.25, arc_deg: 360.0, base_scale: 1.0 }
    }

    #[test]
    fn the_same_seed_gives_the_same_arrangement() {
        let run = |seed| place(&params(), &pool(), &mut Field { center: [0.0, -7.0, 0.0], ..Default::default() }, &mut Rng::new(seed));
        assert_eq!(run(42), run(42));
        assert_ne!(run(42), run(43));
        assert_eq!(run(0).len(), 15, "seed 0 is an ordinary seed");
    }

    #[test]
    fn placed_objects_keep_clear_of_each_other_and_of_the_player() {
        let mut f = Field { center: [0.0, 0.0, 0.0], avoid: vec![([0.0, 0.0, 0.0], 0.3)], ..Default::default() };
        let got = place(&params(), &pool(), &mut f, &mut Rng::new(7));
        for (i, a) in got.iter().enumerate() {
            let d0 = dist2(a.position, [0.0; 3]);
            assert!((4.0..=25.0).contains(&d0), "{d0}");
            for b in &got[..i] {
                assert!(dist2(a.position, b.position) > 1.0);
            }
        }
    }

    #[test]
    fn items_without_bounds_are_never_placed() {
        let mut p = pool();
        p[0].bounds = None;
        let got = place(&params(), &p, &mut Field::default(), &mut Rng::new(1));
        assert!(got.iter().all(|g| g.item == 1));
    }

    #[test]
    fn a_spec_survives_the_tree() {
        let mut s = ScatterSpec::new("woods");
        s.seed = 42;
        s.prefabs = vec!["oak".into(), "pine".into()];
        s.avoid_tags = vec!["player".into()];
        s.bands = params().bands;
        s.arc_deg = 120.0;
        assert_eq!(ScatterSpec::from_tree(&s.to_tree()).unwrap(), s);
        assert!(ScatterSpec::from_tree(&Tree::new().arg("x")).unwrap_err().contains("prefab"));
    }
}
