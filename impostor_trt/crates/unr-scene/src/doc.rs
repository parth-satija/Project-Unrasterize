//! The in-memory scene document (`SceneDoc`): what a `.uscn` file says, as data. The reader fills it from KDL, the builder from code,
//! `instantiate` turns it into a `World`, `to_text` writes it.
use crate::error::SceneError;
use crate::scatter::{self, AssetCatalog, ScatterSpec};
use crate::text;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use unr_world::components::{Children, Name, NeuralSprite, Opaque, Scripts, ScriptData, Tags, Transform};
use unr_world::legacy;
use unr_world::{Entity, Registry, Tree, Uid, Value, World};

/// The format version this engine writes and reads (`format N` in the file).
pub const FORMAT_VERSION: i128 = 1;

/// A position in a source file (`file` indexes `SceneDoc::sources`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Src {
    /// index into the sources, `usize::MAX` = not from a file
    pub file: usize,
    /// byte offset of the node
    pub offset: usize,
}

impl Src {
    /// Not from a file (builder, importer).
    pub const NONE: Src = Src { file: usize::MAX, offset: 0 };
}

/// One source file that contributed to the document.
#[derive(Clone, Debug)]
pub struct Source {
    /// where it was read from
    pub path: Option<PathBuf>,
    /// its text
    pub text: String,
}

/// Where an item came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// the file that was opened
    Root,
    /// an `include`d file (read-only: never written back)
    Included,
}

/// A component node: its name and content.
#[derive(Clone, Debug, PartialEq)]
pub struct CompDef {
    /// component name
    pub name: String,
    /// content
    pub tree: Tree,
    /// where it was written
    pub src: Src,
}

/// How an entity names a child.
#[derive(Clone, Debug, PartialEq)]
pub enum ChildRef {
    /// `Children ref="name"`
    Name(String),
    /// `Children uid=0x..`
    Uid(u64),
}

/// An `entity` node.
#[derive(Clone, Debug)]
pub struct EntityDef {
    /// unique name
    pub name: String,
    /// stable id, if the file gives one
    pub uid: Option<u64>,
    /// components
    pub comps: Vec<CompDef>,
    /// scripts (opaque)
    pub scripts: Vec<ScriptData>,
    /// children
    pub children: Vec<(ChildRef, Src)>,
    /// where it was written
    pub src: Src,
    /// which file it is from
    pub origin: Origin,
}

/// An `instance` node: a prefab plus overrides.
#[derive(Clone, Debug)]
pub struct InstanceDef {
    /// the prefab
    pub prefab: String,
    /// `name=`; default `<prefab>_<n>`
    pub name: Option<String>,
    /// stable id
    pub uid: Option<u64>,
    /// field-level overrides, per component
    pub overrides: Vec<CompDef>,
    /// script overrides (by script name)
    pub scripts: Vec<ScriptData>,
    /// where it was written
    pub src: Src,
    /// which file it is from
    pub origin: Origin,
}

/// A `prefab` node.
#[derive(Clone, Debug)]
pub struct PrefabDef {
    /// name
    pub name: String,
    /// `extends "other"`
    pub extends: Option<String>,
    /// components
    pub comps: Vec<CompDef>,
    /// scripts
    pub scripts: Vec<ScriptData>,
    /// where it was written
    pub src: Src,
}

/// `entity` or `instance`, in document order.
#[derive(Clone, Debug)]
pub enum Item {
    /// an explicit entity
    Entity(EntityDef),
    /// a prefab instance
    Instance(InstanceDef),
}

impl Item {
    /// the uid written in the file
    pub fn uid(&self) -> Option<u64> {
        match self {
            Item::Entity(e) => e.uid,
            Item::Instance(i) => i.uid,
        }
    }
    /// which file it is from
    pub fn origin(&self) -> Origin {
        match self {
            Item::Entity(e) => e.origin,
            Item::Instance(i) => i.origin,
        }
    }
    /// where it was written
    pub fn src(&self) -> Src {
        match self {
            Item::Entity(e) => e.src,
            Item::Instance(i) => i.src,
        }
    }
}

/// The render graph a scene names. Kept as data until the graph exists (phase 5).
#[derive(Clone, Debug, PartialEq)]
pub enum RenderGraph {
    /// `render-graph "graphs/default.ugraph"`
    Path(String),
    /// `render-graph { ... }`
    Inline(Tree),
}

/// A whole scene file as data.
#[derive(Clone, Debug)]
pub struct SceneDoc {
    /// the scene's name
    pub name: String,
    /// `format N`
    pub format: i128,
    /// the `environment` node
    pub environment: Option<(Tree, Src)>,
    /// the render graph
    pub render_graph: Option<RenderGraph>,
    /// prefabs, own and included
    pub prefabs: Vec<PrefabDef>,
    /// entities and instances in order
    pub items: Vec<Item>,
    /// scatter generators (of the root file)
    pub generators: Vec<ScatterSpec>,
    /// paths of `include`s as written
    pub includes: Vec<String>,
    /// the files read (index 0 = the root file)
    pub sources: Vec<Source>,
    /// things loaded but not acted on
    pub warnings: Vec<String>,
}

/// An entity made from an item.
#[derive(Clone, Copy, Debug)]
pub struct Binding {
    /// index into `SceneDoc::items`
    pub item: usize,
    /// the entity's stable id (the file's, or one assigned at load)
    pub uid: Uid,
}

/// A world made from a document.
pub struct Instantiated {
    /// the entities
    pub world: World,
    /// item -> uid, one per item
    pub bindings: Vec<Binding>,
    /// non-fatal findings
    pub warnings: Vec<String>,
}

// by hand: `World` stores type-erased columns and has no `Debug`, so only its size is shown
impl std::fmt::Debug for Instantiated {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Instantiated").field("entities", &self.world.len()).field("bindings", &self.bindings).field("warnings", &self.warnings).finish()
    }
}

/// Components and scripts of a prefab after `extends` and overrides are applied.
#[derive(Clone, Debug, Default)]
pub struct Resolved {
    /// components
    pub comps: Vec<CompDef>,
    /// scripts
    pub scripts: Vec<ScriptData>,
}

/// Overrides laid over a base, component by component and field by field.
pub fn merge_comps(base: &[CompDef], over: &[CompDef]) -> Result<Vec<CompDef>, (Src, String)> {
    let mut out = base.to_vec();
    for o in over {
        match out.iter_mut().find(|c| c.name == o.name) {
            Some(c) => c.tree = c.tree.merge_over(&o.tree).map_err(|e| (o.src, format!("{}: {e}", o.name)))?,
            None => out.push(o.clone()),
        }
    }
    Ok(out)
}

/// Script overrides: a script of the same name is merged, others are appended.
pub fn merge_scripts(base: &[ScriptData], over: &[ScriptData]) -> Result<Vec<ScriptData>, String> {
    let mut out = base.to_vec();
    for o in over {
        match out.iter_mut().find(|s| s.name == o.name) {
            Some(s) => s.params = s.params.merge_over(&o.params).map_err(|e| format!("Script \"{}\": {e}", o.name))?,
            None => out.push(o.clone()),
        }
    }
    Ok(out)
}

/// `Script "Name" k=v { ... }` as a tree.
pub fn script_tree(s: &ScriptData) -> Tree {
    let mut t = s.params.clone();
    t.args.insert(0, Value::Str(s.name.clone()));
    t
}

impl SceneDoc {
    /// An empty document.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.into(),
            format: FORMAT_VERSION,
            environment: None,
            render_graph: None,
            prefabs: Vec::new(),
            items: Vec::new(),
            generators: Vec::new(),
            includes: Vec::new(),
            sources: Vec::new(),
            warnings: Vec::new(),
        }
    }

    /// An error positioned at `src`.
    pub fn err(&self, src: Src, m: impl Into<String>) -> SceneError {
        match self.sources.get(src.file) {
            Some(s) => SceneError::at(s.path.clone(), &s.text, src.offset, m),
            None => SceneError::msg(m),
        }
    }

    /// The prefab called `name` after resolving `extends` (cycles are an error).
    pub fn resolve_prefab(&self, name: &str) -> Result<Resolved, (Src, String)> {
        self.resolve_inner(name, &mut Vec::new())
    }

    fn resolve_inner(&self, name: &str, stack: &mut Vec<String>) -> Result<Resolved, (Src, String)> {
        let p = self.prefabs.iter().find(|p| p.name == name).ok_or_else(|| (Src::NONE, format!("unknown prefab \"{name}\"")))?;
        if stack.iter().any(|s| s == name) {
            return Err((p.src, format!("prefab \"{name}\" extends itself ({})", stack.join(" -> "))));
        }
        stack.push(name.to_string());
        let mut r = match &p.extends {
            Some(b) => self.resolve_inner(b, stack).map_err(|(s, e)| (if s == Src::NONE { p.src } else { s }, e))?,
            None => Resolved::default(),
        };
        stack.pop();
        r.comps = merge_comps(&r.comps, &p.comps)?;
        r.scripts = merge_scripts(&r.scripts, &p.scripts).map_err(|e| (p.src, e))?;
        Ok(r)
    }

    /// The resolved content of item `i` (an entity as written; an instance = its prefab with the overrides applied).
    pub fn resolve_item(&self, i: usize) -> Result<Resolved, (Src, String)> {
        match &self.items[i] {
            Item::Entity(e) => Ok(Resolved { comps: e.comps.clone(), scripts: e.scripts.clone() }),
            Item::Instance(n) => {
                let base = self.resolve_prefab(&n.prefab).map_err(|(s, e)| (if s == Src::NONE { n.src } else { s }, e))?;
                Ok(Resolved { comps: merge_comps(&base.comps, &n.overrides)?, scripts: merge_scripts(&base.scripts, &n.scripts).map_err(|e| (n.src, e))? })
            }
        }
    }

    /// Makes the world. Strict by default: an unknown component is an error with its line and column; `lenient` keeps it as opaque
    /// data instead. Entities without a `uid` get ids above every id the file gives, in document order.
    pub fn instantiate(&self, reg: &Registry, lenient: bool) -> Result<Instantiated, SceneError> {
        let mut world = World::new();
        let mut warnings = self.warnings.clone();
        if let Some((tree, src)) = &self.environment {
            let def = reg.resource("environment").ok_or_else(|| SceneError::msg("the registry has no `environment`"))?;
            def.write(&mut world, tree).map_err(|e| self.err(*src, e))?;
            if tree.child_tree("sky").is_some() || tree.child_tree("floor").is_some() {
                warnings.push("environment: `sky` / `floor` are read but the renderer draws its fixed sky and floor".into());
            }
        }
        let mut seen: HashSet<u64> = HashSet::new();
        for it in &self.items {
            if let Some(u) = it.uid() {
                if !seen.insert(u) {
                    return Err(self.err(it.src(), format!("uid 0x{u:04x} is used twice")));
                }
            }
        }
        let mut next = seen.iter().max().map_or(1, |m| m + 1);
        let mut names: HashMap<String, Entity> = HashMap::new();
        let mut per_prefab: HashMap<String, usize> = HashMap::new();
        let mut bindings = Vec::new();
        let mut pending: Vec<(Entity, ChildRef, Src)> = Vec::new();
        for (i, it) in self.items.iter().enumerate() {
            let res = self.resolve_item(i).map_err(|(s, e)| self.err(if s == Src::NONE { it.src() } else { s }, e))?;
            let (name, children): (String, &[(ChildRef, Src)]) = match it {
                Item::Entity(e) => (e.name.clone(), &e.children),
                Item::Instance(n) => (
                    match &n.name {
                        Some(x) => x.clone(),
                        None => loop {
                            let c = per_prefab.entry(n.prefab.clone()).or_insert(0);
                            *c += 1;
                            let cand = format!("{}_{:02}", n.prefab, c);
                            if !names.contains_key(&cand) && !self.items.iter().any(|o| matches!(o, Item::Instance(x) if x.name.as_deref() == Some(cand.as_str())) || matches!(o, Item::Entity(x) if x.name == cand)) {
                                break cand;
                            }
                        },
                    },
                    &[],
                ),
            };
            if names.contains_key(&name) {
                return Err(self.err(it.src(), format!("the name \"{name}\" is used twice (names must be unique in a scene)")));
            }
            let uid = Uid(it.uid().unwrap_or_else(|| {
                next += 1;
                next - 1
            }));
            let e = spawn_entity(&mut world, reg, lenient, &name, uid, &res.comps, &res.scripts, &mut warnings).map_err(|(s, m)| self.err(if s == Src::NONE { it.src() } else { s }, m))?;
            for (c, s) in children {
                pending.push((e, c.clone(), *s));
            }
            names.insert(name, e);
            bindings.push(Binding { item: i, uid });
        }
        for (parent, c, src) in pending {
            let child = match &c {
                ChildRef::Name(n) => names.get(n).copied().ok_or_else(|| self.err(src, format!("Children: no entity called \"{n}\"")))?,
                ChildRef::Uid(u) => world.find_uid(Uid(*u)).ok_or_else(|| self.err(src, format!("Children: no entity with uid 0x{u:04x}")))?,
            };
            if !world.set_parent(child, parent) {
                return Err(self.err(src, "Children: this would make an entity its own ancestor"));
            }
        }
        legacy::adopt_rig(&mut world);
        Ok(Instantiated { world, bindings, warnings })
    }

    /// Runs the scatter generators into `world` (after all explicit entities, so `avoid` sees them). Returns what was made.
    pub fn run_generators(&self, world: &mut World, reg: &Registry, catalog: &dyn AssetCatalog, lenient: bool) -> Result<Vec<Generated>, SceneError> {
        let mut made = Vec::new();
        let mut taken: HashSet<String> = world.query::<Name>().map(|(_, n)| n.0.clone()).collect();
        for (gi, spec) in self.generators.iter().enumerate() {
            let mut pool_defs: Vec<Resolved> = Vec::new();
            let mut pool: Vec<scatter::PoolItem> = Vec::new();
            for p in &spec.prefabs {
                let r = self.resolve_prefab(p).map_err(|(s, e)| self.err(s, format!("scatter \"{}\": {e}", spec.name)))?;
                let asset = r.comps.iter().find(|c| c.name == "NeuralSprite").and_then(|c| c.tree.first("asset")).and_then(|v| v.str()).ok_or_else(|| SceneError::msg(format!("scatter \"{}\": prefab \"{p}\" has no NeuralSprite", spec.name)))?.to_string();
                pool.push(scatter::PoolItem { bounds: catalog.bounds(&asset) });
                pool_defs.push(r);
            }
            let mut field = field_of(world, catalog, spec.around.as_deref().or(Some("player")), &spec.avoid_tags);
            let placed = scatter::place(&spec.into(), &pool, &mut field, &mut scatter::Rng::new(spec.seed));
            for (n, pl) in placed.iter().enumerate() {
                let mut name = format!("{}_{:04}", spec.name, n + 1);
                while taken.contains(&name) {
                    name.push('_');
                }
                taken.insert(name.clone());
                let over = CompDef {
                    name: "Transform".into(),
                    tree: Tree::new().field("position", pl.position.iter().map(|x| Value::Float(*x))).field("yaw", [Value::angle_from_rad(pl.yaw)]).field("scale", [Value::Float(pl.scale)]),
                    src: Src::NONE,
                };
                let r = &pool_defs[pl.item];
                let comps = merge_comps(&r.comps, &[over]).map_err(|(s, e)| self.err(s, e))?;
                let mut warn = Vec::new();
                let uid = Uid(world.entities().iter().filter_map(|e| world.uid(*e)).map(|u| u.0).max().unwrap_or(0) + 1);
                let e = spawn_entity(world, reg, lenient, &name, uid, &comps, &r.scripts, &mut warn).map_err(|(s, m)| self.err(s, m))?;
                made.push(Generated { generator: gi, entity: e, uid, name, prefab: spec.prefabs[pl.item].clone(), placement: pl.clone() });
            }
        }
        Ok(made)
    }

    /// The assets the scatter generators will need (resident them before `run_generators`).
    pub fn generator_assets(&self) -> Vec<String> {
        let mut v: Vec<String> = Vec::new();
        for g in &self.generators {
            for p in &g.prefabs {
                if let Ok(r) = self.resolve_prefab(p) {
                    if let Some(a) = r.comps.iter().find(|c| c.name == "NeuralSprite").and_then(|c| c.tree.first("asset")).and_then(|x| x.str()) {
                        if !v.iter().any(|x| x == a) {
                            v.push(a.to_string());
                        }
                    }
                }
            }
        }
        v
    }

    /// The canonical text of the document (own content only: included items are not repeated, the `include` lines are).
    pub fn to_text(&self) -> Result<String, String> {
        let unit = "  ";
        let mut out = format!("scene {} {{\n{unit}format {}\n", text::quote(&self.name), self.format);
        let add = |s: String, out: &mut String| {
            out.push_str(unit);
            out.push_str(&s);
            out.push('\n');
        };
        for i in &self.includes {
            add(format!("include {}", text::quote(i)), &mut out);
        }
        if let Some((t, _)) = &self.environment {
            add(text::node("environment", t, 1, unit, true)?, &mut out);
        }
        match &self.render_graph {
            Some(RenderGraph::Path(p)) => add(format!("render-graph {}", text::quote(p)), &mut out),
            Some(RenderGraph::Inline(t)) => add(text::node("render-graph", t, 1, unit, true)?, &mut out),
            None => {}
        }
        for p in &self.prefabs {
            if !p.comps.is_empty() || !p.scripts.is_empty() || p.extends.is_some() {
                out.push('\n');
            }
            add(text::node("prefab", &prefab_tree(p), 1, unit, true)?, &mut out);
        }
        for it in &self.items {
            if it.origin() == Origin::Included {
                continue;
            }
            out.push('\n');
            let (kind, t) = match it {
                Item::Entity(e) => ("entity", entity_tree(e)),
                Item::Instance(i) => ("instance", instance_tree(i)),
            };
            add(text::node(kind, &t, 1, unit, true)?, &mut out);
        }
        for g in &self.generators {
            out.push('\n');
            add(g.to_text(1, unit)?, &mut out);
        }
        out.push_str("}\n");
        Ok(out)
    }

    /// A document that describes `world` (every entity, in spawn order, with its uid). Names are made unique.
    pub fn from_world(world: &World, reg: &Registry, name: &str) -> Result<SceneDoc, String> {
        let mut doc = SceneDoc::new(name);
        if let Some(def) = reg.resource("environment") {
            if let Some(t) = def.read(world) {
                doc.environment = Some((t, Src::NONE));
            }
        }
        let names = entity_names(world, &HashSet::new());
        for &e in world.entities() {
            if world.has::<unr_world::components::Transient>(e) {
                continue;
            }
            doc.items.push(Item::Entity(entity_def(world, reg, e, &names)));
        }
        Ok(doc)
    }
}

/// What a scatter generator made.
#[derive(Clone, Debug)]
pub struct Generated {
    /// index into `SceneDoc::generators`
    pub generator: usize,
    /// the entity
    pub entity: Entity,
    /// its id
    pub uid: Uid,
    /// its name
    pub name: String,
    /// the prefab it is an instance of
    pub prefab: String,
    /// where, how turned, how big
    pub placement: scatter::Placement,
}

/// Obstacles and centre of a scatter, read from the world.
pub fn field_of(world: &World, catalog: &dyn AssetCatalog, around: Option<&str>, avoid_tags: &[String]) -> scatter::Field {
    use unr_world::components::{Collider, Light};
    let mut f = scatter::Field::default();
    for (e, s) in world.query::<NeuralSprite>() {
        if let (Some(t), Some(b)) = (world.get::<Transform>(e), catalog.bounds(&s.asset)) {
            f.objects.push((t.position, scatter::footprint(&b, t.scale)));
        }
    }
    for (e, l) in world.query::<Light>() {
        if let Some(t) = world.get::<Transform>(e) {
            f.lights.push((t.position, l.size * 0.5));
        }
    }
    let radius = |e: Entity| match world.get::<Collider>(e) {
        Some(Collider::Capsule { radius, .. }) => *radius,
        _ => legacy::PLAYER_RADIUS,
    };
    if let Some(a) = around.and_then(|n| world.query::<Name>().find(|(_, x)| x.0 == n).map(|(e, _)| e)) {
        if let Some(t) = world.get::<Transform>(a) {
            f.center = t.position;
            f.heading = t.yaw;
            f.avoid.push((t.position, radius(a)));
        }
    }
    for (e, tags) in world.query::<Tags>() {
        if avoid_tags.iter().any(|a| tags.0.contains(a)) {
            if let Some(t) = world.get::<Transform>(e) {
                f.avoid.push((t.position, radius(e)));
            }
        }
    }
    f
}

/// Creates one entity from component trees. Errors carry the position of the offending component.
pub fn spawn_entity(world: &mut World, reg: &Registry, lenient: bool, name: &str, uid: Uid, comps: &[CompDef], scripts: &[ScriptData], warnings: &mut Vec<String>) -> Result<Entity, (Src, String)> {
    let e = world.spawn_with_uid(uid);
    world.insert(e, Name(name.to_string()));
    let mut opaque: Vec<(String, Tree)> = Vec::new();
    for c in comps {
        match reg.component(&c.name) {
            Some(def) => def.write(world, e, &c.tree).map_err(|m| (c.src, m))?,
            None if lenient => {
                warnings.push(format!("{name}: unknown component `{}` kept as opaque data", c.name));
                opaque.push((c.name.clone(), c.tree.clone()));
            }
            None => {
                let known: Vec<&str> = reg.components().iter().map(|d| d.name.as_str()).collect();
                return Err((c.src, format!("unknown component `{}` (registered: {}; `--lenient` keeps unknown components as data)", c.name, known.join(", "))));
            }
        }
    }
    if !opaque.is_empty() {
        world.insert(e, Opaque(opaque));
    }
    if !scripts.is_empty() {
        world.insert(e, Scripts(scripts.to_vec()));
    }
    Ok(e)
}

/// Unique names for the entities of a world: the `Name` it has, made unique with `_2`, `_3`, ... when taken (also against `taken`).
pub fn entity_names(world: &World, taken: &HashSet<String>) -> HashMap<Entity, String> {
    let mut used = taken.clone();
    let mut out = HashMap::new();
    for &e in world.entities() {
        let base = world.get::<Name>(e).map(|n| n.0.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| "entity".to_string());
        let mut n = base.clone();
        let mut k = 2;
        while used.contains(&n) {
            n = format!("{base}_{k}");
            k += 1;
        }
        used.insert(n.clone());
        out.insert(e, n);
    }
    out
}

/// The explicit entity node that describes entity `e` (every registered component it has, its scripts, its children).
pub fn entity_def(world: &World, reg: &Registry, e: Entity, names: &HashMap<Entity, String>) -> EntityDef {
    let mut comps: Vec<CompDef> = reg.components().iter().filter_map(|d| d.read(world, e).map(|t| CompDef { name: d.name.clone(), tree: t, src: Src::NONE })).collect();
    if let Some(o) = world.get::<Opaque>(e) {
        for (n, t) in &o.0 {
            comps.push(CompDef { name: n.clone(), tree: t.clone(), src: Src::NONE });
        }
    }
    let children = world.get::<Children>(e).map(|c| c.0.iter().filter_map(|k| names.get(k).map(|n| (ChildRef::Name(n.clone()), Src::NONE))).collect()).unwrap_or_default();
    EntityDef {
        name: names.get(&e).cloned().unwrap_or_else(|| "entity".into()),
        uid: world.uid(e).map(|u| u.0),
        comps,
        scripts: world.get::<Scripts>(e).map(|s| s.0.clone()).unwrap_or_default(),
        children,
        src: Src::NONE,
        origin: Origin::Root,
    }
}

fn children_tree(t: &mut Tree, comps: &[CompDef], scripts: &[ScriptData]) {
    for c in comps {
        t.children.push((c.name.clone(), c.tree.clone()));
    }
    for s in scripts {
        t.children.push(("Script".into(), script_tree(s)));
    }
}

/// The `entity` node as a tree.
pub fn entity_tree(e: &EntityDef) -> Tree {
    let mut t = Tree::new().arg(e.name.as_str());
    if let Some(u) = e.uid {
        t = t.prop("uid", Value::Int(u as i128));
    }
    let mut comps = e.comps.clone();
    // structure first: components, then children refs, then scripts (the order of the doc's examples)
    children_tree(&mut t, &comps.drain(..).collect::<Vec<_>>(), &[]);
    for (c, _) in &e.children {
        t.children.push(("Children".into(), match c {
            ChildRef::Name(n) => Tree::new().prop("ref", n.as_str()),
            ChildRef::Uid(u) => Tree::new().prop("uid", Value::Int(*u as i128)),
        }));
    }
    children_tree(&mut t, &[], &e.scripts);
    t
}

/// The `instance` node as a tree.
pub fn instance_tree(i: &InstanceDef) -> Tree {
    let mut t = Tree::new().arg(i.prefab.as_str());
    if let Some(n) = &i.name {
        t = t.prop("name", n.as_str());
    }
    if let Some(u) = i.uid {
        t = t.prop("uid", Value::Int(u as i128));
    }
    children_tree(&mut t, &i.overrides, &i.scripts);
    t
}

/// The `prefab` node as a tree.
pub fn prefab_tree(p: &PrefabDef) -> Tree {
    let mut t = Tree::new().arg(p.name.as_str());
    if let Some(b) = &p.extends {
        t = t.field("extends", [Value::from(b.as_str())]);
    }
    children_tree(&mut t, &p.comps, &p.scripts);
    t
}

#[cfg(test)]
mod tests {
    use super::*;
    use unr_world::components::Light;

    fn comp(n: &str, t: Tree) -> CompDef {
        CompDef { name: n.into(), tree: t, src: Src::NONE }
    }

    fn doc() -> SceneDoc {
        let reg = Registry::builtin();
        let mut d = SceneDoc::new("t");
        let sprite = reg.normalize_component("NeuralSprite", &Tree::new().prop("asset", "oak_12")).unwrap();
        d.prefabs.push(PrefabDef { name: "oak".into(), extends: None, comps: vec![comp("NeuralSprite", sprite), comp("Tags", Tree::of([Value::from("tree")]))], scripts: vec![], src: Src::NONE });
        d.prefabs.push(PrefabDef { name: "tall".into(), extends: Some("oak".into()), comps: vec![comp("Tags", Tree::of([Value::from("+tall")]))], scripts: vec![], src: Src::NONE });
        let over = comp("Transform", Tree::new().field("position", [Value::Float(1.0), Value::Float(2.0), Value::Float(3.0)]));
        d.items.push(Item::Instance(InstanceDef { prefab: "tall".into(), name: None, uid: Some(5), overrides: vec![over], scripts: vec![], src: Src::NONE, origin: Origin::Root }));
        d.items.push(Item::Entity(EntityDef { name: "lamp".into(), uid: None, comps: vec![comp("Light", Tree::new().arg("cube"))], scripts: vec![], children: vec![], src: Src::NONE, origin: Origin::Root }));
        d
    }

    #[test]
    fn instances_resolve_prefab_chains_and_overrides() {
        let r = Registry::builtin();
        let inst = doc().instantiate(&r, false).unwrap();
        let w = &inst.world;
        let e = w.find_uid(Uid(5)).unwrap();
        assert_eq!(w.get::<Tags>(e).unwrap().0, ["tree", "tall"]);
        assert_eq!(w.get::<Transform>(e).unwrap().position, [1.0, 2.0, 3.0]);
        assert_eq!(w.get::<Name>(e).unwrap().0, "tall_01");
        let lamp = w.query::<Light>().next().unwrap().0;
        assert_eq!(w.uid(lamp), Some(Uid(6)), "ids given by the file are never reused");
    }

    #[test]
    fn extends_cycles_and_unknown_components_are_errors() {
        let r = Registry::builtin();
        let mut d = doc();
        d.prefabs[0].extends = Some("tall".into());
        assert!(d.instantiate(&r, false).unwrap_err().message.contains("extends itself"));
        let mut d = doc();
        d.prefabs[0].comps.push(comp("Wobble", Tree::new()));
        assert!(d.instantiate(&r, false).unwrap_err().message.contains("unknown component `Wobble`"));
        assert!(d.instantiate(&r, true).is_ok());
    }

    #[test]
    fn duplicate_names_and_uids_are_errors() {
        let r = Registry::builtin();
        let mut d = doc();
        d.items.push(d.items[1].clone());
        assert!(d.instantiate(&r, false).unwrap_err().message.contains("used twice"));
    }

    #[test]
    fn text_names_the_document_in_the_documented_style() {
        let t = doc().to_text().unwrap();
        assert!(t.starts_with("scene \"t\" {\n  format 1\n"), "{t}");
        assert!(t.contains("  instance \"tall\" uid=0x0005 {\n    Transform { position 1.0 2.0 3.0 }\n  }"), "{t}");
        assert!(t.contains("prefab \"tall\" {\n    extends \"oak\"\n    Tags \"+tall\"\n  }"), "{t}");
    }
}
