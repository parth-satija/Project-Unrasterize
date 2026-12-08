//! `SceneBuilder`: builds a `SceneDoc` from code. The importer, tests and (later) scripts use it instead of writing text by hand.
//!
//! ```ignore
//! let mut b = SceneBuilder::new("forest");
//! b.environment(0.6, 0.008);
//! b.prefab("oak").sprite("oak_12").tag("tree").collider(Collider::FromAssetBounds).done();
//! b.instance("oak").named("oak_01").at([4.0, 12.5, 0.0]).yaw_deg(30.0).done();
//! let text = b.finish().to_text()?;
//! ```
use crate::doc::*;
use crate::scatter::ScatterSpec;
use unr_world::components::{Camera, Collider, Environment, Light, NeuralSprite, ScriptData, Transform};
use unr_world::registry as r;
use unr_world::{Tree, Value};

/// Builds a document.
pub struct SceneBuilder {
    doc: SceneDoc,
    next_uid: u64,
}

fn comp(name: &str, tree: Tree) -> CompDef {
    CompDef { name: name.into(), tree, src: Src::NONE }
}

fn add_tag(comps: &mut Vec<CompDef>, tag: &str) {
    match comps.iter_mut().find(|c| c.name == "Tags") {
        Some(c) => c.tree.args.push(Value::from(tag)),
        None => comps.push(comp("Tags", Tree::of([Value::from(tag)]))),
    }
}

impl SceneBuilder {
    /// An empty scene.
    pub fn new(name: &str) -> Self {
        Self { doc: SceneDoc::new(name), next_uid: 1 }
    }

    /// Sets the environment.
    pub fn environment(&mut self, ambient: f32, fog: f32) -> &mut Self {
        self.doc.environment = Some((r::environment_tree(&Environment { ambient, fog }), Src::NONE));
        self
    }

    /// `render-graph "path"`.
    pub fn render_graph(&mut self, path: &str) -> &mut Self {
        self.doc.render_graph = Some(RenderGraph::Path(path.into()));
        self
    }

    /// Adds a scatter generator.
    pub fn scatter(&mut self, spec: ScatterSpec) -> &mut Self {
        self.doc.generators.push(spec);
        self
    }

    /// Starts a prefab.
    pub fn prefab(&mut self, name: &str) -> PrefabBuilder<'_> {
        PrefabBuilder { b: self, def: PrefabDef { name: name.into(), extends: None, comps: Vec::new(), scripts: Vec::new(), src: Src::NONE } }
    }

    /// Starts an explicit entity.
    pub fn entity(&mut self, name: &str) -> EntityBuilder<'_> {
        EntityBuilder {
            b: self,
            def: EntityDef { name: name.into(), uid: None, comps: Vec::new(), scripts: Vec::new(), children: Vec::new(), src: Src::NONE, origin: Origin::Root },
            transform: None,
        }
    }

    /// Starts an instance of a prefab.
    pub fn instance(&mut self, prefab: &str) -> InstanceBuilder<'_> {
        InstanceBuilder { b: self, def: InstanceDef { prefab: prefab.into(), name: None, uid: None, overrides: Vec::new(), scripts: Vec::new(), src: Src::NONE, origin: Origin::Root }, pos: None, yaw: None, scale: None }
    }

    /// The document so far.
    pub fn doc(&self) -> &SceneDoc {
        &self.doc
    }

    /// The finished document.
    pub fn finish(self) -> SceneDoc {
        self.doc
    }

    fn take_uid(&mut self, given: Option<u64>) -> u64 {
        let u = given.unwrap_or(self.next_uid);
        self.next_uid = self.next_uid.max(u + 1);
        u
    }
}

/// Builds a `prefab`.
pub struct PrefabBuilder<'a> {
    b: &'a mut SceneBuilder,
    def: PrefabDef,
}

impl<'a> PrefabBuilder<'a> {
    /// `extends "base"`
    pub fn extends(mut self, base: &str) -> Self {
        self.def.extends = Some(base.into());
        self
    }
    /// `NeuralSprite asset=..`
    pub fn sprite(mut self, asset: &str) -> Self {
        self.def.comps.push(comp("NeuralSprite", r::sprite_tree(&NeuralSprite { asset: asset.into() })));
        self
    }
    /// A tag.
    pub fn tag(mut self, t: &str) -> Self {
        add_tag(&mut self.def.comps, t);
        self
    }
    /// `Collider`
    pub fn collider(mut self, c: Collider) -> Self {
        self.def.comps.push(comp("Collider", r::collider_tree(&c)));
        self
    }
    /// `Light`
    pub fn light(mut self, l: Light) -> Self {
        self.def.comps.push(comp("Light", r::light_tree(&l)));
        self
    }
    /// Any component by name.
    pub fn component(mut self, name: &str, t: Tree) -> Self {
        self.def.comps.push(comp(name, t));
        self
    }
    /// A script node with opaque parameters.
    pub fn script(mut self, name: &str, params: Tree) -> Self {
        self.def.scripts.push(ScriptData { name: name.into(), params });
        self
    }
    /// Adds the prefab.
    pub fn done(self) {
        self.b.doc.prefabs.push(self.def);
    }
}

/// Builds an `entity`.
pub struct EntityBuilder<'a> {
    b: &'a mut SceneBuilder,
    def: EntityDef,
    transform: Option<Transform>,
}

impl<'a> EntityBuilder<'a> {
    /// Fixes the uid (default: the next free one).
    pub fn uid(mut self, u: u64) -> Self {
        self.def.uid = Some(u);
        self
    }
    fn tf(&mut self) -> &mut Transform {
        self.transform.get_or_insert_with(Transform::default)
    }
    /// Position.
    pub fn at(mut self, p: [f64; 3]) -> Self {
        self.tf().position = p;
        self
    }
    /// Yaw in radians.
    pub fn yaw(mut self, rad: f64) -> Self {
        self.tf().yaw = rad;
        self
    }
    /// Yaw in degrees.
    pub fn yaw_deg(self, deg: f64) -> Self {
        self.yaw(deg.to_radians())
    }
    /// Pitch in radians.
    pub fn pitch(mut self, rad: f64) -> Self {
        self.tf().pitch = rad;
        self
    }
    /// Uniform scale.
    pub fn scale(mut self, s: f64) -> Self {
        self.tf().scale = s;
        self
    }
    /// The whole transform.
    pub fn transform(mut self, t: Transform) -> Self {
        self.transform = Some(t);
        self
    }
    /// `NeuralSprite`
    pub fn sprite(mut self, asset: &str) -> Self {
        self.def.comps.push(comp("NeuralSprite", r::sprite_tree(&NeuralSprite { asset: asset.into() })));
        self
    }
    /// `Light`
    pub fn light(mut self, l: Light) -> Self {
        self.def.comps.push(comp("Light", r::light_tree(&l)));
        self
    }
    /// `Camera`
    pub fn camera(mut self, c: Camera) -> Self {
        self.def.comps.push(comp("Camera", r::camera_tree(&c)));
        self
    }
    /// `Collider`
    pub fn collider(mut self, c: Collider) -> Self {
        self.def.comps.push(comp("Collider", r::collider_tree(&c)));
        self
    }
    /// A tag.
    pub fn tag(mut self, t: &str) -> Self {
        add_tag(&mut self.def.comps, t);
        self
    }
    /// Any component by name.
    pub fn component(mut self, name: &str, t: Tree) -> Self {
        self.def.comps.push(comp(name, t));
        self
    }
    /// A script node with opaque parameters.
    pub fn script(mut self, name: &str, params: Tree) -> Self {
        self.def.scripts.push(ScriptData { name: name.into(), params });
        self
    }
    /// `Children ref="name"`
    pub fn child(mut self, name: &str) -> Self {
        self.def.children.push((ChildRef::Name(name.into()), Src::NONE));
        self
    }
    /// Adds the entity; returns its uid.
    pub fn done(mut self) -> u64 {
        if let Some(t) = self.transform {
            self.def.comps.insert(0, comp("Transform", r::transform_tree(&t)));
        }
        let u = self.b.take_uid(self.def.uid);
        self.def.uid = Some(u);
        self.b.doc.items.push(Item::Entity(self.def));
        u
    }
}

/// Builds an `instance`.
pub struct InstanceBuilder<'a> {
    b: &'a mut SceneBuilder,
    def: InstanceDef,
    pos: Option<[f64; 3]>,
    yaw: Option<f64>,
    scale: Option<f64>,
}

impl<'a> InstanceBuilder<'a> {
    /// `name=`
    pub fn named(mut self, n: &str) -> Self {
        self.def.name = Some(n.into());
        self
    }
    /// Fixes the uid.
    pub fn uid(mut self, u: u64) -> Self {
        self.def.uid = Some(u);
        self
    }
    /// Overrides the position.
    pub fn at(mut self, p: [f64; 3]) -> Self {
        self.pos = Some(p);
        self
    }
    /// Overrides the yaw (radians).
    pub fn yaw(mut self, rad: f64) -> Self {
        self.yaw = Some(rad);
        self
    }
    /// Overrides the yaw (degrees).
    pub fn yaw_deg(self, deg: f64) -> Self {
        self.yaw(deg.to_radians())
    }
    /// Overrides the scale.
    pub fn scale(mut self, s: f64) -> Self {
        self.scale = Some(s);
        self
    }
    /// Overrides (or adds) a component.
    pub fn component(mut self, name: &str, t: Tree) -> Self {
        self.def.overrides.push(comp(name, t));
        self
    }
    /// Adds the instance; returns its uid.
    pub fn done(mut self) -> u64 {
        let mut t = Tree::new();
        if let Some(p) = self.pos {
            t = t.field("position", p.iter().map(|x| Value::Float(*x)));
        }
        if let Some(y) = self.yaw {
            t = t.field("yaw", [Value::angle_from_rad(y)]);
        }
        if let Some(s) = self.scale {
            t = t.field("scale", [Value::Float(s)]);
        }
        if !t.is_empty() {
            self.def.overrides.insert(0, comp("Transform", t));
        }
        let u = self.b.take_uid(self.def.uid);
        self.def.uid = Some(u);
        self.b.doc.items.push(Item::Instance(self.def));
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unr_world::Registry;

    #[test]
    fn a_built_scene_writes_loads_and_reads_back() {
        let reg = Registry::builtin();
        let mut b = SceneBuilder::new("t");
        b.environment(0.6, 0.008);
        b.prefab("oak").sprite("oak_12").tag("tree").collider(Collider::FromAssetBounds).done();
        let cam = b.entity("main_camera").at([0.0, 0.0, 1.7]).camera(Camera::default()).done();
        let pl = b.entity("player").at([0.0, -7.0, 0.0]).yaw_deg(90.0).collider(Collider::Capsule { radius: 0.3, height: 1.8 }).child("main_camera").done();
        b.instance("oak").named("oak_01").at([4.0, 12.5, 0.0]).yaw_deg(30.0).scale(1.2).done();
        assert_eq!((cam, pl), (1, 2));
        let text = b.finish().to_text().unwrap();
        let doc = crate::parse::parse(text.clone(), None).unwrap();
        let w = doc.instantiate(&reg, false).unwrap().world;
        let oak = w.query::<NeuralSprite>().next().unwrap().0;
        assert_eq!(w.get::<Transform>(oak).unwrap().position, [4.0, 12.5, 0.0]);
        assert_eq!(w.get::<Transform>(oak).unwrap().scale, 1.2);
        assert!(text.contains("yaw (deg)90.0"), "{text}");
    }
}
