//! Component registry: maps a component name to functions that read it out of, and write it into, a `World` as a neutral `Tree`.
//!
//! This is what lets a scene file mention a component by name without the world knowing the file format, and without the
//! scene crate knowing the component types: `unr-scene` converts `Tree` <-> KDL, `unr-world` converts `Tree` <-> components.
//! A game crate registers its own component with `Registry::register(ComponentDef::typed::<MyComp>(..))` and scene files may
//! then use it.
//!
//! Conventions of the built-in components (doc 02): vectors are multiple arguments, bare angles are DEGREES (writers always
//! annotate: `(deg)30` / `(rad)0.52`), colours are three linear floats or an `"#rrggbb"` sRGB string, unknown fields are an error.
//! `read` returns a *canonical* tree (fields at their default are left out), so two trees are equal exactly when the
//! components are; `Registry::normalize_component` brings any tree to that form.
use crate::components::{Camera, Collider, Environment, Light, Lod, ModelRef, NeuralSprite, PassFilter, RenderLayers, RenderPolicy, SrMode, Tags, Transform};
use crate::legacy::LIGHT_SIZE;
use crate::value::{Tree, Value};
use crate::{Component, Entity, World};
use std::sync::Arc;

type ReadFn = Arc<dyn Fn(&World, Entity) -> Option<Tree> + Send + Sync>;
type WriteFn = Arc<dyn Fn(&mut World, Entity, &Tree) -> Result<(), String> + Send + Sync>;
type RemoveFn = Arc<dyn Fn(&mut World, Entity) + Send + Sync>;
type ReadResFn = Arc<dyn Fn(&World) -> Option<Tree> + Send + Sync>;
type WriteResFn = Arc<dyn Fn(&mut World, &Tree) -> Result<(), String> + Send + Sync>;

/// How one component type is read from / written to a `World` as a `Tree`.
#[derive(Clone)]
pub struct ComponentDef {
    /// the name used in scene files (`Transform`)
    pub name: String,
    read: ReadFn,
    write: WriteFn,
    remove: RemoveFn,
}

impl ComponentDef {
    /// A definition for a plain component type from two conversion functions. `to_tree` may return `None` for a value that has
    /// nothing to say (an empty `Tags`).
    pub fn typed<T: Component + Clone>(name: &str, to_tree: fn(&T) -> Option<Tree>, from_tree: fn(&Tree) -> Result<T, String>) -> Self {
        Self {
            name: name.to_string(),
            read: Arc::new(move |w, e| w.get::<T>(e).and_then(to_tree)),
            write: Arc::new(move |w, e, t| {
                let v = from_tree(t)?;
                w.insert(e, v);
                Ok(())
            }),
            remove: Arc::new(|w, e| {
                w.remove::<T>(e);
            }),
        }
    }

    /// The component of `e` as a tree (`None` = the entity has none).
    pub fn read(&self, w: &World, e: Entity) -> Option<Tree> {
        (self.read)(w, e)
    }

    /// Builds the component from `tree` and puts it on `e` (replacing one that is there).
    pub fn write(&self, w: &mut World, e: Entity, tree: &Tree) -> Result<(), String> {
        (self.write)(w, e, tree)
    }

    /// Removes the component from `e`.
    pub fn remove(&self, w: &mut World, e: Entity) {
        (self.remove)(w, e)
    }
}

/// Like `ComponentDef`, for a global resource (`Environment`).
#[derive(Clone)]
pub struct ResourceDef {
    /// the node name in scene files (`environment`)
    pub name: String,
    read: ReadResFn,
    write: WriteResFn,
}

impl ResourceDef {
    /// A definition for a resource type.
    pub fn typed<R: Component + Clone>(name: &str, to_tree: fn(&R) -> Option<Tree>, from_tree: fn(&Tree) -> Result<R, String>) -> Self {
        Self {
            name: name.to_string(),
            read: Arc::new(move |w| w.resource::<R>().and_then(to_tree)),
            write: Arc::new(move |w, t| {
                let v = from_tree(t)?;
                w.insert_resource(v);
                Ok(())
            }),
        }
    }

    /// The resource as a tree.
    pub fn read(&self, w: &World) -> Option<Tree> {
        (self.read)(w)
    }

    /// Builds the resource from `tree` and stores it.
    pub fn write(&self, w: &mut World, tree: &Tree) -> Result<(), String> {
        (self.write)(w, tree)
    }
}

/// All components and resources a scene file may name.
#[derive(Clone, Default)]
pub struct Registry {
    components: Vec<ComponentDef>,
    resources: Vec<ResourceDef>,
}

impl Registry {
    /// The engine's own components: `Transform`, `Tags`, `NeuralSprite`, `Collider`, `Light`, `Camera`, `RenderPolicy` (its authored
    /// part), and the `environment`
    /// resource. (`Name`, `Children` and `Script` are structure, handled by the scene crate.) Registration order is also the order
    /// components are written in a new entity.
    pub fn builtin() -> Self {
        let mut r = Registry::default();
        r.register(ComponentDef::typed::<Transform>("Transform", |t| Some(transform_tree(t)), transform_from_tree));
        r.register(ComponentDef::typed::<Tags>("Tags", tags_tree, tags_from_tree));
        r.register(ComponentDef::typed::<NeuralSprite>("NeuralSprite", |s| Some(sprite_tree(s)), sprite_from_tree));
        r.register(ComponentDef::typed::<Collider>("Collider", |c| Some(collider_tree(c)), collider_from_tree));
        r.register(ComponentDef::typed::<Light>("Light", |l| Some(light_tree(l)), light_from_tree));
        r.register(ComponentDef::typed::<Camera>("Camera", |c| Some(camera_tree(c)), camera_from_tree));
        r.register(ComponentDef::typed::<RenderPolicy>("RenderPolicy", render_policy_tree, render_policy_from_tree));
        r.register_resource(ResourceDef::typed::<Environment>("environment", |e| Some(environment_tree(e)), environment_from_tree));
        r
    }

    /// Adds a component (replaces one of the same name).
    pub fn register(&mut self, def: ComponentDef) {
        self.components.retain(|c| c.name != def.name);
        self.components.push(def);
    }

    /// Adds a resource (replaces one of the same name).
    pub fn register_resource(&mut self, def: ResourceDef) {
        self.resources.retain(|c| c.name != def.name);
        self.resources.push(def);
    }

    /// Every component, in registration order.
    pub fn components(&self) -> &[ComponentDef] {
        &self.components
    }

    /// The component called `name`.
    pub fn component(&self, name: &str) -> Option<&ComponentDef> {
        self.components.iter().find(|c| c.name == name)
    }

    /// The resource called `name`.
    pub fn resource(&self, name: &str) -> Option<&ResourceDef> {
        self.resources.iter().find(|c| c.name == name)
    }

    /// The canonical form of a component tree: written into a scratch world and read back. Two trees describe the same component
    /// exactly when their normal forms are equal.
    pub fn normalize_component(&self, name: &str, tree: &Tree) -> Result<Tree, String> {
        let def = self.component(name).ok_or_else(|| format!("unknown component `{name}`"))?;
        let mut w = World::new();
        let e = w.spawn();
        def.write(&mut w, e, tree)?;
        Ok(def.read(&w, e).unwrap_or_default())
    }

    /// `normalize_component` for a resource.
    pub fn normalize_resource(&self, name: &str, tree: &Tree) -> Result<Tree, String> {
        let def = self.resource(name).ok_or_else(|| format!("unknown resource `{name}`"))?;
        let mut w = World::new();
        def.write(&mut w, tree)?;
        Ok(def.read(&w).unwrap_or_default())
    }
}

// ---- field access with good error messages ---------------------------------------------------------------------------------------

/// Typed access to the fields of a tree; every error names the component and the field.
pub struct Fields<'a> {
    tree: &'a Tree,
    what: &'a str,
}

impl<'a> Fields<'a> {
    /// `what` is the component name used in messages.
    pub fn new(what: &'a str, tree: &'a Tree) -> Self {
        Self { tree, what }
    }

    /// Fails on any property or child that is not in `allowed`.
    pub fn only(&self, allowed: &[&str]) -> Result<(), String> {
        for n in self.tree.field_names() {
            if !allowed.contains(&n) {
                return Err(format!("{}: unknown field `{n}` (known: {})", self.what, allowed.join(", ")));
            }
        }
        Ok(())
    }

    fn one(&self, k: &str) -> Result<Option<&'a Value>, String> {
        match self.tree.values(k) {
            None => Ok(None),
            Some(v) if v.len() == 1 => Ok(Some(v[0])),
            Some(v) => Err(format!("{}: field `{k}` takes one value, got {}", self.what, v.len())),
        }
    }

    /// A number, or `default` when the field is absent.
    pub fn f64(&self, k: &str, default: f64) -> Result<f64, String> {
        match self.one(k)? {
            None => Ok(default),
            Some(v) => v.num().ok_or_else(|| format!("{}: field `{k}` must be a number, got {v}", self.what)),
        }
    }

    /// A number as `f32`.
    pub fn f32(&self, k: &str, default: f32) -> Result<f32, String> {
        Ok(self.f64(k, default as f64)? as f32)
    }

    /// An angle in radians (bare numbers are degrees).
    pub fn angle_rad(&self, k: &str, default: f64) -> Result<f64, String> {
        match self.one(k)? {
            None => Ok(default),
            Some(v) => v.angle_rad().ok_or_else(|| format!("{}: field `{k}` must be an angle like `(deg)30`, got {v}", self.what)),
        }
    }

    /// An angle in degrees (bare numbers are degrees).
    pub fn angle_deg(&self, k: &str, default: f64) -> Result<f64, String> {
        match self.one(k)? {
            None => Ok(default),
            Some(v) => v.angle_deg().ok_or_else(|| format!("{}: field `{k}` must be an angle like `(deg)75`, got {v}", self.what)),
        }
    }

    /// A string, if present.
    pub fn string(&self, k: &str) -> Result<Option<&'a str>, String> {
        match self.one(k)? {
            None => Ok(None),
            Some(v) => v.str().map(Some).ok_or_else(|| format!("{}: field `{k}` must be a string, got {v}", self.what)),
        }
    }

    /// A boolean, or `default`.
    pub fn bool(&self, k: &str, default: bool) -> Result<bool, String> {
        match self.one(k)? {
            None => Ok(default),
            Some(v) => v.bool().ok_or_else(|| format!("{}: field `{k}` must be #true or #false, got {v}", self.what)),
        }
    }

    /// Three numbers.
    pub fn vec3(&self, k: &str, default: [f64; 3]) -> Result<[f64; 3], String> {
        let Some(v) = self.tree.values(k) else { return Ok(default) };
        if v.len() != 3 {
            return Err(format!("{}: field `{k}` needs 3 numbers, got {}", self.what, v.len()));
        }
        let mut o = [0.0; 3];
        for (i, x) in v.iter().enumerate() {
            o[i] = x.num().ok_or_else(|| format!("{}: field `{k}` must be numbers, got {x}", self.what))?;
        }
        Ok(o)
    }

    /// A colour: three linear floats or an `"#rrggbb"` string (sRGB).
    pub fn color(&self, k: &str, default: [f32; 3]) -> Result<[f32; 3], String> {
        let Some(v) = self.tree.values(k) else { return Ok(default) };
        if v.len() == 1 {
            if let Some(s) = v[0].str() {
                return hex_color(s).ok_or_else(|| format!("{}: field `{k}`: `{s}` is not a colour like \"#ffcc88\"", self.what));
            }
        }
        let o = self.vec3(k, [0.0; 3])?;
        Ok([o[0] as f32, o[1] as f32, o[2] as f32])
    }
}

fn hex_color(s: &str) -> Option<[f32; 3]> {
    let h = s.strip_prefix('#')?;
    if h.len() != 6 || !h.is_ascii() {
        return None;
    }
    let ch = |i: usize| u8::from_str_radix(&h[i..i + 2], 16).ok().map(|b| b as f32 / 255.0);
    let lin = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
    Some([lin(ch(0)?), lin(ch(2)?), lin(ch(4)?)])
}

fn no_args(what: &str, t: &Tree) -> Result<(), String> {
    if t.args.is_empty() {
        Ok(())
    } else {
        Err(format!("{what}: takes no positional values, got {}", t.args.len()))
    }
}

fn kind_arg<'a>(what: &str, t: &'a Tree, allowed: &[&str]) -> Result<Option<&'a str>, String> {
    match t.args.as_slice() {
        [] => Ok(None),
        [v] => match v.str() {
            Some(s) if allowed.contains(&s) => Ok(Some(s)),
            _ => Err(format!("{what}: kind must be one of {} (got {v})", allowed.iter().map(|a| format!("\"{a}\"")).collect::<Vec<_>>().join(", "))),
        },
        a => Err(format!("{what}: takes one kind argument, got {}", a.len())),
    }
}

fn floats(v: &[f64]) -> Vec<Value> {
    v.iter().map(|x| Value::Float(*x)).collect()
}

// ---- the built-in components -----------------------------------------------------------------------------------------------------

/// `Transform` -> tree. Yaw / pitch / scale are left out at their default (zero bits / one).
pub fn transform_tree(t: &Transform) -> Tree {
    let mut tr = Tree::new().field("position", floats(&t.position));
    if t.yaw.to_bits() != 0 {
        tr = tr.field("yaw", [Value::angle_from_rad(t.yaw)]);
    }
    if t.pitch.to_bits() != 0 {
        tr = tr.field("pitch", [Value::angle_from_rad(t.pitch)]);
    }
    if t.scale != 1.0 {
        tr = tr.field("scale", [Value::Float(t.scale)]);
    }
    tr
}

/// tree -> `Transform`
pub fn transform_from_tree(t: &Tree) -> Result<Transform, String> {
    let f = Fields::new("Transform", t);
    no_args("Transform", t)?;
    f.only(&["position", "yaw", "pitch", "scale"])?;
    Ok(Transform { position: f.vec3("position", [0.0; 3])?, yaw: f.angle_rad("yaw", 0.0)?, pitch: f.angle_rad("pitch", 0.0)?, scale: f.f64("scale", 1.0)? })
}

/// `Tags` -> tree (`None` when empty)
pub fn tags_tree(t: &Tags) -> Option<Tree> {
    (!t.0.is_empty()).then(|| Tree::of(t.0.iter().map(|s| Value::Str(s.clone()))))
}

/// tree -> `Tags`
pub fn tags_from_tree(t: &Tree) -> Result<Tags, String> {
    Fields::new("Tags", t).only(&[])?;
    let mut v = Vec::new();
    for a in &t.args {
        v.push(a.str().ok_or_else(|| format!("Tags: tags are strings, got {a}"))?.to_string());
    }
    Ok(Tags(v))
}

/// `NeuralSprite` -> tree
pub fn sprite_tree(s: &NeuralSprite) -> Tree {
    Tree::new().prop("asset", s.asset.as_str())
}

/// tree -> `NeuralSprite`
pub fn sprite_from_tree(t: &Tree) -> Result<NeuralSprite, String> {
    let f = Fields::new("NeuralSprite", t);
    no_args("NeuralSprite", t)?;
    f.only(&["asset"])?;
    Ok(NeuralSprite { asset: f.string("asset")?.ok_or("NeuralSprite: `asset` is required")?.to_string() })
}

/// `Light` -> tree
pub fn light_tree(l: &Light) -> Tree {
    Tree::new()
        .arg("cube")
        .prop("size", l.size)
        .field("color", l.color.iter().map(|c| Value::f32(*c)))
        .field("intensity", [Value::f32(l.intensity)])
        .field("range", [Value::f32(l.range)])
}

/// tree -> `Light`
pub fn light_from_tree(t: &Tree) -> Result<Light, String> {
    let f = Fields::new("Light", t);
    kind_arg("Light", t, &["cube"])?;
    f.only(&["size", "color", "intensity", "range"])?;
    Ok(Light { size: f.f64("size", LIGHT_SIZE)?, color: f.color("color", [1.0, 0.82, 0.55])?, intensity: f.f32("intensity", 1.2)?, range: f.f32("range", 12.0)? })
}

/// `Camera` -> tree
pub fn camera_tree(c: &Camera) -> Tree {
    let t = Tree::new().arg("perspective").prop("fov", Value::deg(c.fov_deg)).prop("near", c.near).prop("far", c.far);
    if c.layers == RenderLayers::ALL {
        t
    } else {
        t.prop("layers", Value::Int(c.layers.0 as i128))
    }
}

/// The `layers` field (a bit mask, every layer when absent).
fn layers_field(f: &Fields) -> Result<RenderLayers, String> {
    if f.tree.values("layers").is_none() {
        return Ok(RenderLayers::ALL);
    }
    let x = f.f64("layers", 0.0)?;
    if x < 0.0 || x.fract() != 0.0 || x > u32::MAX as f64 {
        return Err(format!("{}: field `layers` is a bit mask (a whole number from 0 to {}), got {x}", f.what, u32::MAX));
    }
    Ok(RenderLayers(x as u32))
}

/// tree -> `Camera`
pub fn camera_from_tree(t: &Tree) -> Result<Camera, String> {
    let f = Fields::new("Camera", t);
    kind_arg("Camera", t, &["perspective"])?;
    f.only(&["fov", "near", "far", "layers"])?;
    let d = Camera::default();
    Ok(Camera { fov_deg: f.angle_deg("fov", d.fov_deg)?, near: f.f64("near", d.near)?, far: f.f64("far", d.far)?, layers: layers_field(&f)? })
}

/// `RenderPolicy` -> tree: only the AUTHORED part (`visible`, `draw-distance`, `lod`, `tolerance`, `always-render`, `layers`, `sr`,
/// `passes`, `model`), and
/// only what differs from the default. The run-time look (aim highlight tint, ghost alpha, priority, cache key) belongs to scripts and
/// is never written, so saving while something is highlighted writes nothing for it. `None` when nothing authored is set.
///
/// `passes` is a child whose first value is `"only"` or `"except"`, followed by the pass names: `passes "except" "superres"`.
pub fn render_policy_tree(p: &RenderPolicy) -> Option<Tree> {
    let mut t = Tree::new();
    let mut any = false;
    if !p.visible {
        t = t.prop("visible", false);
        any = true;
    }
    if let Some(d) = p.draw_distance {
        t = t.prop("draw-distance", d);
        any = true;
    }
    if let Some(d) = p.tolerance_deg {
        t = t.prop("tolerance", Value::deg(d));
        any = true;
    }
    if p.always_render {
        t = t.prop("always-render", true);
        any = true;
    }
    if p.layers != RenderLayers::ALL {
        t = t.prop("layers", Value::Int(p.layers.0 as i128));
        any = true;
    }
    if let Some(m) = p.model {
        t = t.prop("model", m.name());
        any = true;
    }
    let listed = |mode: &str, names: &[&str]| std::iter::once(Value::from(mode)).chain(names.iter().map(|n| Value::from(*n))).collect::<Vec<Value>>();
    match p.passes {
        PassFilter::All => {}
        PassFilter::Only(n) => {
            t = t.field("passes", listed("only", n));
            any = true;
        }
        PassFilter::Except(n) => {
            t = t.field("passes", listed("except", n));
            any = true;
        }
    }
    match p.sr {
        SrMode::Auto => {}
        SrMode::Off => {
            t = t.prop("sr", "off");
            any = true;
        }
        SrMode::Force => {
            t = t.prop("sr", "force");
            any = true;
        }
    }
    if p.lod != Lod::default() {
        let mut l = Tree::new();
        if p.lod.bias != 1.0 {
            l = l.prop("bias", Value::f32(p.lod.bias));
        }
        for (k, v) in [("min-res", p.lod.min_res), ("max-res", p.lod.max_res), ("pin-res", p.lod.pin_res)] {
            if let Some(r) = v {
                l = l.prop(k, Value::Int(r as i128));
            }
        }
        t = t.child("lod", l);
        any = true;
    }
    any.then_some(t)
}

/// A whole number of pixels, if the field is there.
fn opt_pixels(f: &Fields, k: &str) -> Result<Option<usize>, String> {
    if f.tree.values(k).is_none() {
        return Ok(None);
    }
    let x = f.f64(k, 0.0)?;
    if x >= 1.0 && x.fract() == 0.0 && x <= 65536.0 {
        Ok(Some(x as usize))
    } else {
        Err(format!("{}: field `{k}` must be a whole number of pixels, got {x}", f.what))
    }
}

/// The `passes` field: absent = every pass; else `"only"` / `"except"` followed by pass names.
fn passes_field(f: &Fields) -> Result<PassFilter, String> {
    let Some(v) = f.tree.values("passes") else { return Ok(PassFilter::All) };
    let mut it = v.into_iter();
    let mode = it.next().and_then(|m| m.str()).ok_or("RenderPolicy: `passes` starts with \"only\" or \"except\", then the pass names")?;
    let mut names: Vec<&str> = Vec::new();
    for n in it {
        names.push(n.str().ok_or_else(|| format!("RenderPolicy: pass names in `passes` are strings, got {n}"))?);
    }
    match mode {
        "only" => Ok(PassFilter::only(&names)),
        "except" => Ok(PassFilter::except(&names)),
        o => Err(format!("RenderPolicy: `passes` must start with \"only\" or \"except\", got \"{o}\"")),
    }
}

/// tree -> `RenderPolicy` (the authored fields; everything else is the default)
pub fn render_policy_from_tree(t: &Tree) -> Result<RenderPolicy, String> {
    let f = Fields::new("RenderPolicy", t);
    no_args("RenderPolicy", t)?;
    f.only(&["visible", "draw-distance", "tolerance", "always-render", "layers", "sr", "lod", "passes", "model"])?;
    let draw_distance = if t.values("draw-distance").is_some() { Some(f.f64("draw-distance", 0.0)?) } else { None };
    if matches!(draw_distance, Some(d) if !(d > 0.0)) {
        return Err("RenderPolicy: `draw-distance` must be above 0 metres".into());
    }
    let tolerance_deg = if t.values("tolerance").is_some() { Some(f.angle_deg("tolerance", 0.0)?) } else { None };
    let sr = match f.string("sr")? {
        None | Some("auto") => SrMode::Auto,
        Some("off") => SrMode::Off,
        Some("force") => SrMode::Force,
        Some(o) => return Err(format!("RenderPolicy: `sr` must be \"auto\", \"off\" or \"force\", got \"{o}\"")),
    };
    let lod = match t.child_tree("lod") {
        None => Lod::default(),
        Some(lt) => {
            let lf = Fields::new("RenderPolicy lod", lt);
            no_args("RenderPolicy lod", lt)?;
            lf.only(&["bias", "min-res", "max-res", "pin-res"])?;
            let bias = lf.f32("bias", 1.0)?;
            if !(bias > 0.0) {
                return Err("RenderPolicy lod: `bias` must be above 0".into());
            }
            Lod { bias, min_res: opt_pixels(&lf, "min-res")?, max_res: opt_pixels(&lf, "max-res")?, pin_res: opt_pixels(&lf, "pin-res")? }
        }
    };
    let model = match f.string("model")? {
        None => None,
        Some("") => return Err("RenderPolicy: `model` must name a model".into()),
        Some(m) => Some(ModelRef::new(m)),
    };
    Ok(RenderPolicy {
        visible: f.bool("visible", true)?,
        draw_distance,
        lod,
        tolerance_deg,
        always_render: f.bool("always-render", false)?,
        layers: layers_field(&f)?,
        sr,
        passes: passes_field(&f)?,
        model,
        ..RenderPolicy::default()
    })
}

/// `Collider` -> tree
pub fn collider_tree(c: &Collider) -> Tree {
    match *c {
        Collider::FromAssetBounds => Tree::new().arg("cylinder").prop("from-asset-bounds", true),
        Collider::Capsule { radius, height } => Tree::new().arg("capsule").prop("radius", radius).prop("height", height),
        Collider::Box { half } => Tree::new().arg("box").prop("half", half),
        Collider::Cylinder { radius, z0, z1 } => Tree::new().arg("cylinder").prop("radius", radius).prop("z0", z0).prop("z1", z1),
    }
}

/// tree -> `Collider`
pub fn collider_from_tree(t: &Tree) -> Result<Collider, String> {
    let f = Fields::new("Collider", t);
    let kind = kind_arg("Collider", t, &["cylinder", "capsule", "box"])?.ok_or("Collider: a shape is required (\"cylinder\", \"capsule\" or \"box\")")?;
    match kind {
        "capsule" => {
            f.only(&["radius", "height"])?;
            Ok(Collider::Capsule { radius: f.f64("radius", 0.3)?, height: f.f64("height", 1.8)? })
        }
        "box" => {
            f.only(&["half"])?;
            Ok(Collider::Box { half: f.f64("half", 0.5)? })
        }
        _ => {
            f.only(&["from-asset-bounds", "radius", "z0", "z1"])?;
            if f.bool("from-asset-bounds", false)? {
                if t.field_names().any(|n| n != "from-asset-bounds") {
                    return Err("Collider: `from-asset-bounds` cannot be combined with an explicit radius / z0 / z1".into());
                }
                Ok(Collider::FromAssetBounds)
            } else {
                Ok(Collider::Cylinder { radius: f.f64("radius", 0.5)?, z0: f.f64("z0", 0.0)?, z1: f.f64("z1", 1.0)? })
            }
        }
    }
}

/// `Environment` -> tree
pub fn environment_tree(e: &Environment) -> Tree {
    Tree::new().field("ambient", [Value::f32(e.ambient)]).child("fog", Tree::new().prop("density", Value::f32(e.fog)))
}

/// tree -> `Environment`. `sky` and `floor` are accepted (they are in the format) but the renderer still draws its fixed sky and
/// floor, so they are ignored.
pub fn environment_from_tree(t: &Tree) -> Result<Environment, String> {
    let f = Fields::new("environment", t);
    no_args("environment", t)?;
    f.only(&["ambient", "fog", "sky", "floor"])?;
    let d = Environment::default();
    let fog = match t.child_tree("fog") {
        None => d.fog,
        Some(ft) => Fields::new("environment fog", ft).f32("density", ft.args.first().and_then(|v| v.num()).map_or(d.fog, |x| x as f32))?,
    };
    Ok(Environment { ambient: f.f32("ambient", d.ambient)?, fog })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_world() -> (World, Entity) {
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, Transform { position: [1.5, -2.0, 0.25], yaw: 1.45, pitch: 0.05, scale: 1.2 });
        w.insert(e, Light { size: 0.4, color: [1.0, 0.8, 0.5], intensity: 1.25, range: 9.0 });
        w.insert(e, Camera { fov_deg: 70.0, near: 0.05, far: 120.0, layers: RenderLayers(0b101) });
        w.insert(
            e,
            RenderPolicy {
                visible: false,
                draw_distance: Some(80.0),
                lod: Lod { bias: 1.5, min_res: Some(64), max_res: Some(256), pin_res: None },
                tolerance_deg: Some(0.25),
                always_render: true,
                layers: RenderLayers(0b11),
                sr: SrMode::Force,
                passes: PassFilter::except(&["superres", "debug"]),
                model: Some(ModelRef::new("default")),
                ..RenderPolicy::default()
            },
        );
        w.insert(e, Collider::Capsule { radius: 0.3, height: 1.8 });
        w.insert(e, NeuralSprite { asset: "oak_12".into() });
        w.insert(e, Tags(vec!["tree".into(), "static".into()]));
        (w, e)
    }

    #[test]
    fn every_builtin_reads_back_what_it_wrote() {
        let reg = Registry::builtin();
        let (w, e) = sample_world();
        let mut w2 = World::new();
        let e2 = w2.spawn();
        for def in reg.components() {
            let t = def.read(&w, e).unwrap_or_else(|| panic!("{} missing", def.name));
            def.write(&mut w2, e2, &t).unwrap();
            assert_eq!(def.read(&w2, e2), Some(t), "{}", def.name);
        }
        assert_eq!(w.get::<Transform>(e), w2.get::<Transform>(e2));
        assert_eq!(w.get::<Light>(e), w2.get::<Light>(e2));
        assert_eq!(w.get::<Camera>(e), w2.get::<Camera>(e2));
        assert_eq!(w.get::<RenderPolicy>(e), w2.get::<RenderPolicy>(e2));
    }

    #[test]
    fn pass_filters_and_models_round_trip_and_compare_by_meaning() {
        // the order and repeats of the names do not matter: equal sets are equal filters
        assert_eq!(PassFilter::only(&["b", "a", "a"]), PassFilter::only(&["a", "b"]));
        assert_ne!(PassFilter::only(&["a"]), PassFilter::except(&["a"]));
        assert!(PassFilter::except(&["superres"]).allows("sprites") && !PassFilter::except(&["superres"]).allows("superres"));
        assert!(PassFilter::only(&["sprites"]).allows("sprites") && !PassFilter::only(&["sprites"]).allows("composite"));
        assert!(PassFilter::All.allows("anything"));
        for p in [
            RenderPolicy { passes: PassFilter::except(&["superres"]), ..RenderPolicy::default() },
            RenderPolicy { passes: PassFilter::only(&["sprites", "composite"]), model: Some(ModelRef::new("hi")), ..RenderPolicy::default() },
        ] {
            let t = render_policy_tree(&p).unwrap();
            assert_eq!(render_policy_from_tree(&t).unwrap(), p);
        }
        let reg = Registry::builtin();
        let e = reg.normalize_component("RenderPolicy", &Tree::new().field("passes", [Value::from("sometimes"), Value::from("x")])).unwrap_err();
        assert!(e.contains("passes") && e.contains("except"), "{e}");
        let e = reg.normalize_component("RenderPolicy", &Tree::new().field("passes", [Value::from("only"), Value::Int(3)])).unwrap_err();
        assert!(e.contains("strings"), "{e}");
        let e = reg.normalize_component("RenderPolicy", &Tree::new().prop("model", "")).unwrap_err();
        assert!(e.contains("model"), "{e}");
    }

    #[test]
    fn only_the_authored_part_of_a_render_policy_is_saved() {
        // the aim highlight, the ghost's look and the cache key are run-time state of scripts: they never reach a scene file
        let look = RenderPolicy { tint_add: [0.1, 0.1, 0.16], alpha: 0.55, priority: 1.0, slot_key: Some(7), ..RenderPolicy::default() };
        assert_eq!(render_policy_tree(&look), None);
        assert_eq!(render_policy_tree(&RenderPolicy::default()), None);
        // authored settings are saved, and a tint on top of them is simply left out
        let authored = RenderPolicy { draw_distance: Some(40.0), sr: SrMode::Off, ..RenderPolicy::default() };
        let tinted = RenderPolicy { tint_add: [0.1, 0.1, 0.16], ..authored };
        assert_eq!(render_policy_tree(&tinted), render_policy_tree(&authored));
        let back = render_policy_from_tree(&render_policy_tree(&authored).unwrap()).unwrap();
        assert_eq!(back, authored);
    }

    #[test]
    fn render_policy_errors_name_the_field() {
        let reg = Registry::builtin();
        let e = reg.normalize_component("RenderPolicy", &Tree::new().prop("sr", "always")).unwrap_err();
        assert!(e.contains("sr") && e.contains("force"), "{e}");
        let e = reg.normalize_component("RenderPolicy", &Tree::new().prop("draw-distance", -3.0)).unwrap_err();
        assert!(e.contains("draw-distance"), "{e}");
        let e = reg.normalize_component("RenderPolicy", &Tree::new().child("lod", Tree::new().prop("pin-res", 96.5))).unwrap_err();
        assert!(e.contains("pin-res") && e.contains("whole number"), "{e}");
        let e = reg.normalize_component("RenderPolicy", &Tree::new().prop("alpha", 0.5)).unwrap_err();
        assert!(e.contains("alpha") && e.contains("known"), "{e}");
    }

    #[test]
    fn a_camera_without_layers_writes_none() {
        assert!(camera_tree(&Camera::default()).values("layers").is_none());
        let c = Camera { layers: RenderLayers(6), ..Camera::default() };
        assert_eq!(camera_from_tree(&camera_tree(&c)).unwrap(), c);
    }

    #[test]
    fn normalize_makes_different_spellings_equal() {
        let reg = Registry::builtin();
        let a = Tree::new().field("position", [Value::Int(1), Value::Int(2), Value::Int(3)]).field("yaw", [Value::Typed("deg".into(), Box::new(Value::Int(0)))]);
        let b = Tree::new().field("position", [Value::Float(1.0), Value::Float(2.0), Value::Float(3.0)]).field("scale", [Value::Int(1)]);
        assert_eq!(reg.normalize_component("Transform", &a).unwrap(), reg.normalize_component("Transform", &b).unwrap());
    }

    #[test]
    fn errors_name_the_component_and_field() {
        let reg = Registry::builtin();
        let bad = Tree::new().field("colour", [Value::Float(1.0)]);
        let e = reg.normalize_component("Light", &bad).unwrap_err();
        assert!(e.contains("Light") && e.contains("colour") && e.contains("known"), "{e}");
        let e = reg.normalize_component("Collider", &Tree::new().arg("box").prop("half", "wide")).unwrap_err();
        assert!(e.contains("half") && e.contains("number"), "{e}");
    }

    #[test]
    fn colours_accept_hex_and_linear() {
        let reg = Registry::builtin();
        let hex = Tree::new().arg("cube").field("color", [Value::from("#ffffff")]);
        let lin = Tree::new().arg("cube").field("color", [Value::Float(1.0), Value::Float(1.0), Value::Float(1.0)]);
        assert_eq!(reg.normalize_component("Light", &hex).unwrap(), reg.normalize_component("Light", &lin).unwrap());
    }

    #[test]
    fn collider_shapes_round_trip() {
        let reg = Registry::builtin();
        for c in [Collider::FromAssetBounds, Collider::Capsule { radius: 0.3, height: 1.8 }, Collider::Box { half: 0.24 }, Collider::Cylinder { radius: 0.5, z0: -1.0, z1: 2.0 }] {
            let t = collider_tree(&c);
            assert_eq!(collider_from_tree(&t).unwrap(), c);
            assert!(reg.normalize_component("Collider", &t).is_ok());
        }
    }

    #[test]
    fn environment_reads_the_documented_fog_form() {
        let t = Tree::new().field("ambient", [Value::Float(0.6)]).child("fog", Tree::new().prop("density", 0.008)).child("sky", Tree::of([Value::from("gradient")]));
        let e = environment_from_tree(&t).unwrap();
        assert_eq!((e.ambient, e.fog), (0.6, 0.008));
    }
}
