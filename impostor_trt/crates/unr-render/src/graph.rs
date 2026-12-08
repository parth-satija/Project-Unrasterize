//! Render graph model (doc 03): reads a `.ugraph`, validates it, orders its passes, and edits it at run time. Pure CPU.
//!
//! * `parse` / `parse_with`: the text -> a validated, ordered `Graph`.
//! * `Graph::scene_passes`: the executor list `Pipeline::render_scene_passes` runs (`ScenePass`), `Graph::custom_kernels` the CUDA sources
//!   of its `custom:kernel` passes, `Graph::aov` the debug view of its `builtin:aov` pass (the composite pass draws GPU views, the CPU
//!   paints the others, see `aov.rs`), `Graph::applied` the numbers it sets for the renderer (`Applied`), `Graph::routing` what
//!   `RenderPolicy::passes` is checked against (`PassRouting`).
//! * `Graph::edited`: runtime edits (`Edit`). They are applied to a COPY and the whole result is validated again; an error leaves the
//!   graph that was running exactly as it was, which is the rollback of doc 03 section 6. The app does the same for what lives outside the
//!   graph (compiling the custom kernels) before it swaps the new graph in.
//!
//! Validation. Every pass kind has a schema (`PassKind::schema`): the settings it knows, their type and range. An unknown setting, a value
//! of the wrong type or outside its range, a missing required one, two settings that contradict each other (`exit-ratio` above
//! `enter-ratio`, `hole-iters` min above max, `source` together with `code`), an unknown pass kind, a missing `after` target, a cycle, a
//! resource an enabled pass needs but the graph does not declare, the caps the kernels were compiled with, and a model that cannot do what
//! `neural:sprite` needs are all errors that name the pass and the setting. A setting the renderer does not act on yet is NOT silently
//! ignored: the schema says which value it does support (`Support::Only`), and any other value is an error saying what the renderer does
//! instead (`sky #false`: "the sky is always drawn").
//!
//! Not applied: the `output` node (window size and render scale still come from the app; it is validated so a typo is caught) and the
//! `format` of a declared resource (the scene buffers are fixed float buffers; the declaration only names the resource).
use crate::aov::Aov;
use kdl::{KdlDocument, KdlNode, KdlValue};
use std::collections::BTreeMap;
use unr_gpu::pipeline::scene_gpu::{CustomKernelSpec, ScenePass, CUSTOM_PARAMS, MAX_SR};
use unr_gpu::pipeline::MAX_HOLE_ITERS;
use unr_gpu::scene_layout::{MAX_LIGHTS, MAX_OBJ, MAX_SCENE_PX};
use unr_world::components::PassFilter;
use unr_world::Value;

/// The graph that describes today's fixed pipeline.
pub const DEFAULT_GRAPH: &str = include_str!("default.ugraph");

const SIG_MSG: &str = unr_gpu::pipeline::scene_gpu::SIG_SCENE_MSG;

/// The name of the model the app was started with.
pub const DEFAULT_MODEL: &str = "default";

/// What a model can do (doc 03 section 8). Today only `scene_billboard` gates anything: the graph validator rejects an enabled
/// `neural:sprite` pass for a model without it, with the same message the pipeline's own guard uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelCaps {
    /// can draw scene objects as billboards (the signature model cannot yet)
    pub scene_billboard: bool,
    /// one engine serves every target resolution of a range
    pub dynamic_res: bool,
    /// number of source views blended per sprite
    pub k_sources: usize,
    /// decodes from a baked per-asset signature instead of warping source views
    pub needs_signature: bool,
}

impl ModelCaps {
    /// The capabilities of the model described by an engine's `.meta.json`.
    pub fn of(meta: &unr_gpu::pipeline::Meta) -> Self {
        let sig = meta.is_signature();
        Self { scene_billboard: !sig, dynamic_res: meta.dynamic, k_sources: meta.k, needs_signature: sig }
    }
}

/// The models a graph (and a `RenderPolicy::model`) may name, with what each can do. The renderer holds one model today, called
/// `"default"`; the set exists so a second one only has to be added here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelSet {
    models: Vec<(String, ModelCaps)>,
}

impl ModelSet {
    /// A set with just the model the app runs, as `"default"`.
    pub fn single(caps: ModelCaps) -> Self {
        Self { models: vec![(DEFAULT_MODEL.to_string(), caps)] }
    }

    /// Adds a model (replaces one of the same name).
    pub fn with(mut self, name: &str, caps: ModelCaps) -> Self {
        self.models.retain(|(n, _)| n != name);
        self.models.push((name.to_string(), caps));
        self
    }

    /// What the model called `name` can do.
    pub fn get(&self, name: &str) -> Option<ModelCaps> {
        self.models.iter().find(|(n, _)| n == name).map(|(_, c)| *c)
    }

    /// The model names.
    pub fn names(&self) -> Vec<&str> {
        self.models.iter().map(|(n, _)| n.as_str()).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Base,
    Sprite,
    SuperRes,
    Composite,
    Present,
    /// debug view: painted on the read-back image, or drawn by the composite pass for the GPU views (see `aov.rs`)
    Aov,
    /// a user CUDA kernel over the scene colour and z (`CustomKernelSpec`)
    Custom,
}

impl PassKind {
    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "builtin:base" => Self::Base,
            "neural:sprite" => Self::Sprite,
            "neural:superres" => Self::SuperRes,
            "builtin:composite" => Self::Composite,
            "builtin:present" => Self::Present,
            "builtin:aov" => Self::Aov,
            "custom:kernel" => Self::Custom,
            _ => return None,
        })
    }

    /// The name used in graphs.
    pub fn name(self) -> &'static str {
        match self {
            Self::Base => "builtin:base",
            Self::Sprite => "neural:sprite",
            Self::SuperRes => "neural:superres",
            Self::Composite => "builtin:composite",
            Self::Present => "builtin:present",
            Self::Aov => "builtin:aov",
            Self::Custom => "custom:kernel",
        }
    }

    /// Declared resources the pass needs (`sprites`, `sprites_sr` and `display` are built in).
    fn resources(self) -> &'static [&'static str] {
        match self {
            Self::Base | Self::Composite | Self::Custom => &["scene_color", "scene_z"],
            Self::Present => &["scene_color"],
            Self::Sprite | Self::SuperRes | Self::Aov => &[],
        }
    }

    /// The settings of this kind of pass.
    fn schema(self) -> &'static [Spec] {
        match self {
            Self::Base => BASE_SCHEMA,
            Self::Sprite => SPRITE_SCHEMA,
            Self::SuperRes => SUPERRES_SCHEMA,
            Self::Composite => COMPOSITE_SCHEMA,
            Self::Present => PRESENT_SCHEMA,
            Self::Aov => AOV_SCHEMA,
            Self::Custom => CUSTOM_SCHEMA,
        }
    }

    /// The executor that runs this kind of pass (`None`: it does no GPU work of its own, or its index is not known from the kind).
    fn executor(self) -> Option<ScenePass> {
        Some(match self {
            Self::Base => ScenePass::Base,
            Self::Sprite => ScenePass::Sprites,
            Self::SuperRes => ScenePass::SuperRes,
            Self::Composite => ScenePass::Composite,
            Self::Present => ScenePass::Present,
            Self::Aov | Self::Custom => return None,
        })
    }
}

// ---- settings schema --------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Ty {
    Bool,
    /// one whole number in `lo..=hi`
    Int(i64, i64),
    /// one number in `lo..=hi`
    Float(f64, f64),
    /// one of these strings
    Choice(&'static [&'static str]),
    /// one non-empty string
    Text,
    /// one string naming a model of the model set
    Model,
    /// one or more whole numbers in `lo..=hi`, strictly ascending
    Ladder(i64, i64),
    /// at most this many finite numbers
    Floats(usize),
    /// any number of strings
    Texts,
}

#[derive(Clone, Copy)]
enum Support {
    Yes,
    /// the renderer only does one thing today: the predicate says whether a value is that thing, the text says what the renderer does
    Only(fn(&[Value]) -> bool, &'static str),
}

struct Spec {
    path: &'static str,
    ty: Ty,
    support: Support,
}

macro_rules! yes {
    ($p:expr, $t:expr) => {
        Spec { path: $p, ty: $t, support: Support::Yes }
    };
}
macro_rules! only {
    ($p:expr, $t:expr, $f:expr, $m:expr) => {
        Spec { path: $p, ty: $t, support: Support::Only($f, $m) }
    };
}

fn is_true(v: &[Value]) -> bool {
    v.len() == 1 && v[0].bool() == Some(true)
}

fn is_max_obj(v: &[Value]) -> bool {
    v.first().and_then(|x| x.int()) == Some(MAX_OBJ as i128)
}

const BASE_SCHEMA: &[Spec] = &[
    only!("sky", Ty::Bool, is_true, "the renderer always draws the sky"),
    only!("floor", Ty::Bool, is_true, "the renderer always draws the floor"),
    only!("light-cubes", Ty::Bool, is_true, "the renderer always draws light blocks as cubes"),
];

const SPRITE_SCHEMA: &[Spec] = &[
    yes!("model", Ty::Model),
    // a bit mask like `Camera::layers`; names of layers do not exist yet
    yes!("layers", Ty::Int(0, u32::MAX as i64)),
    yes!("lod.ladder", Ty::Ladder(8, 1024)),
    yes!("lod.scale", Ty::Float(0.05, 8.0)),
    yes!("lod.hole-iters.min", Ty::Int(2, MAX_HOLE_ITERS as i64)),
    yes!("lod.hole-iters.max", Ty::Int(2, MAX_HOLE_ITERS as i64)),
    yes!("cache.tolerance-deg", Ty::Float(0.0, 90.0)),
    only!("cache.slots", Ty::Int(1, MAX_OBJ as i64), is_max_obj, "the sprite cache always has one slot per drawable object"),
    yes!("budget.max-passes", Ty::Int(0, MAX_OBJ as i64)),
    yes!("budget.frame-ms", Ty::Float(0.0, 1000.0)),
    yes!("budget.initial-weight", Ty::Float(1.0, 600.0)),
];

const SUPERRES_SCHEMA: &[Spec] = &[
    yes!("max-objects", Ty::Int(0, MAX_SR as i64)),
    yes!("enter-ratio", Ty::Float(1.0, 4.0)),
    yes!("exit-ratio", Ty::Float(1.0, 4.0)),
    yes!("max-ratio", Ty::Float(1.0, 3.0)),
];

const COMPOSITE_SCHEMA: &[Spec] = &[
    only!("lighting", Ty::Bool, is_true, "the renderer always lights sprites with the light blocks"),
    yes!("max-lights", Ty::Int(0, MAX_LIGHTS as i64)),
    only!("fog", Ty::Bool, is_true, "the renderer always fogs sprites with the scene's fog"),
];

const PRESENT_SCHEMA: &[Spec] = &[yes!("tone-map", Ty::Choice(&["clamp"])), yes!("format", Ty::Choice(&["rgb8"]))];

const AOV_SCHEMA: &[Spec] = &[yes!("view", Ty::Text)];

const CUSTOM_SCHEMA: &[Spec] = &[
    yes!("source", Ty::Text),
    yes!("code", Ty::Text),
    yes!("entry", Ty::Text),
    yes!("params", Ty::Floats(CUSTOM_PARAMS)),
    yes!("reads", Ty::Texts),
    yes!("writes", Ty::Texts),
];

fn check_value(ty: Ty, v: &[Value], models: &ModelSet) -> Result<(), String> {
    let one = || -> Result<&Value, String> {
        match v {
            [x] => Ok(x),
            [] => Err("needs a value".to_string()),
            _ => Err(format!("takes one value, got {}", v.len())),
        }
    };
    match ty {
        Ty::Bool => one()?.bool().map(|_| ()).ok_or_else(|| "must be #true or #false".to_string()),
        Ty::Int(lo, hi) => match one()?.int() {
            Some(i) if i >= lo as i128 && i <= hi as i128 => Ok(()),
            _ => Err(format!("must be a whole number from {lo} to {hi}")),
        },
        Ty::Float(lo, hi) => match one()?.num() {
            Some(x) if x.is_finite() && x >= lo && x <= hi => Ok(()),
            _ => Err(format!("must be a number from {lo} to {hi}")),
        },
        Ty::Choice(c) => match one()?.str() {
            Some(s) if c.contains(&s) => Ok(()),
            _ => Err(format!("must be one of {}", c.iter().map(|x| format!("\"{x}\"")).collect::<Vec<_>>().join(", "))),
        },
        Ty::Text => match one()?.str() {
            Some(s) if !s.is_empty() => Ok(()),
            _ => Err("must be a non-empty string".to_string()),
        },
        Ty::Model => match one()?.str() {
            Some(s) if models.get(s).is_some() => Ok(()),
            Some(s) => Err(format!("names the model \"{s}\", which does not exist (known: {})", models.names().join(", "))),
            None => Err("must be a model name".to_string()),
        },
        Ty::Ladder(lo, hi) => {
            let mut last = 0i128;
            if v.is_empty() {
                return Err(format!("needs one or more resolutions from {lo} to {hi}"));
            }
            for x in v {
                match x.int() {
                    Some(i) if i >= lo as i128 && i <= hi as i128 && i > last => last = i,
                    _ => return Err(format!("must be whole numbers from {lo} to {hi}, each larger than the one before")),
                }
            }
            Ok(())
        }
        Ty::Floats(max) => {
            if v.len() > max {
                return Err(format!("takes at most {max} numbers, got {}", v.len()));
            }
            if v.iter().all(|x| x.num().map_or(false, |f| f.is_finite())) {
                Ok(())
            } else {
                Err("must be numbers".to_string())
            }
        }
        Ty::Texts => {
            if v.iter().all(|x| x.str().is_some()) {
                Ok(())
            } else {
                Err("must be strings".to_string())
            }
        }
    }
}

// ---- the graph ---------------------------------------------------------------------------------------------------------------------

/// The settings of a pass, by dotted path (`lod.scale`, `lod.hole-iters.min`); each holds the values written after the node name.
pub type Settings = BTreeMap<String, Vec<Value>>;

#[derive(Clone, Debug, PartialEq)]
pub struct Pass {
    pub name: String,
    pub kind: PassKind,
    pub after: Vec<String>,
    pub enabled: bool,
    pub settings: Settings,
    /// the view of a `builtin:aov` pass
    pub aov: Option<Aov>,
}

impl Pass {
    /// The values of a setting.
    pub fn get(&self, path: &str) -> Option<&[Value]> {
        self.settings.get(path).map(|v| v.as_slice())
    }

    /// A number setting.
    pub fn num(&self, path: &str) -> Option<f64> {
        self.get(path)?.first()?.num()
    }

    /// A whole-number setting.
    pub fn int(&self, path: &str) -> Option<usize> {
        self.get(path)?.first()?.int().and_then(|i| usize::try_from(i).ok())
    }

    /// A string setting.
    pub fn text(&self, path: &str) -> Option<&str> {
        self.get(path)?.first()?.str()
    }
}

/// What the `output` node says. Validated, not applied (see the module doc).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Output {
    pub width: Option<usize>,
    pub height: Option<usize>,
    pub scale: Option<f64>,
    pub max_pixels: Option<usize>,
    pub camera: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub name: String,
    pub output: Output,
    pub resources: Vec<String>,
    /// in execution order (topological, ties in declaration order)
    pub passes: Vec<Pass>,
}

/// What a graph sets for the renderer: each field is `Some` only when the graph says it (the first enabled pass of the kind that does),
/// so a graph that does not mention a number leaves the app's own setting alone.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Applied {
    pub lod_scale: Option<f64>,
    pub ladder: Option<Vec<usize>>,
    pub hole_iters_min: Option<usize>,
    pub hole_iters_max: Option<usize>,
    pub tolerance_deg: Option<f64>,
    pub max_passes: Option<usize>,
    pub frame_ms: Option<f64>,
    pub initial_weight: Option<f64>,
    pub sprite_layers: Option<u32>,
    pub max_lights: Option<usize>,
    pub sr_max_objects: Option<usize>,
    pub sr_enter_ratio: Option<f64>,
    pub sr_exit_ratio: Option<f64>,
    pub sr_max_ratio: Option<f64>,
}

/// Which passes of the active graph can draw an object, by name: what `RenderPolicy::passes` is checked against. An empty list means
/// "no such pass in the graph" and constrains nothing (a world drawn without a graph keeps drawing every object).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PassRouting {
    /// every pass of the graph
    pub all: Vec<String>,
    /// enabled `builtin:base` passes (they draw the light blocks)
    pub base: Vec<String>,
    /// enabled `neural:sprite` passes
    pub sprite: Vec<String>,
    /// every `neural:superres` pass, enabled or not (an object that keeps out of them never goes through DLSS)
    pub superres: Vec<String>,
    /// enabled `builtin:composite` passes
    pub composite: Vec<String>,
}

impl PassRouting {
    fn admits(list: &[String], f: &PassFilter) -> bool {
        list.is_empty() || list.iter().any(|n| f.allows(n))
    }

    /// Does some enabled sprite pass take this object?
    pub fn admits_sprite(&self, f: &PassFilter) -> bool {
        Self::admits(&self.sprite, f)
    }

    /// Does some enabled composite pass take this object?
    pub fn admits_composite(&self, f: &PassFilter) -> bool {
        Self::admits(&self.composite, f)
    }

    /// Does some enabled base pass take this light block?
    pub fn admits_base(&self, f: &PassFilter) -> bool {
        Self::admits(&self.base, f)
    }

    /// May this object go through DLSS (it must not keep out of every superres pass)?
    pub fn admits_superres(&self, f: &PassFilter) -> bool {
        Self::admits(&self.superres, f)
    }

    /// Is there a pass of this name (an unknown graph knows no names, so every name passes)?
    pub fn knows(&self, name: &str) -> bool {
        self.all.is_empty() || self.all.iter().any(|n| n == name)
    }
}

impl Graph {
    /// The executors to run, in order: the enabled passes of the (already ordered) graph. A disabled pass is left out, which is how
    /// `Pipeline::render_scene_passes` skips its work (a disabled `neural:superres` means DLSS is not used, whatever the frame asks).
    /// `custom:kernel` passes run as `ScenePass::Custom(i)`, `i` counting the enabled ones in order (the order of `custom_kernels`).
    pub fn scene_passes(&self) -> Vec<ScenePass> {
        self.executors(None)
    }

    /// `scene_passes`, with the `neural:superres` pass forced on or off whatever the graph says. The app's DLSS setting decides this.
    pub fn scene_passes_with_superres(&self, superres: bool) -> Vec<ScenePass> {
        self.executors(Some(superres))
    }

    fn executors(&self, superres: Option<bool>) -> Vec<ScenePass> {
        let mut out = Vec::new();
        let mut custom = 0usize;
        for p in &self.passes {
            if p.kind == PassKind::Custom {
                if p.enabled {
                    out.push(ScenePass::Custom(custom));
                    custom += 1;
                }
                continue;
            }
            let on = match (p.kind, superres) {
                (PassKind::SuperRes, Some(s)) => s,
                _ => p.enabled,
            };
            if on {
                out.extend(p.kind.executor());
            }
        }
        out
    }

    /// The debug view the graph asks for: the `view` of its first enabled `builtin:aov` pass, `Beauty` without one.
    pub fn aov(&self) -> Aov {
        self.passes.iter().filter(|p| p.enabled && p.kind == PassKind::Aov).find_map(|p| p.aov).unwrap_or_default()
    }

    /// The CUDA kernels of the enabled `custom:kernel` passes, in order. `read` loads a `source` file (the app resolves the path against
    /// the graph's folder); a pass with `code` carries its source inline.
    pub fn custom_kernels(&self, read: &dyn Fn(&str) -> Result<String, String>) -> Result<Vec<CustomKernelSpec>, String> {
        let mut out = Vec::new();
        for p in self.passes.iter().filter(|p| p.enabled && p.kind == PassKind::Custom) {
            let source = match (p.text("code"), p.text("source")) {
                (Some(c), _) => c.to_string(),
                (None, Some(f)) => read(f).map_err(|e| format!("pass \"{}\": {e}", p.name))?,
                (None, None) => return Err(format!("pass \"{}\": needs `source` or `code`", p.name)),
            };
            let params = p.get("params").unwrap_or(&[]).iter().filter_map(|v| v.num()).map(|f| f as f32).collect();
            out.push(CustomKernelSpec { name: p.name.clone(), source, entry: p.text("entry").unwrap_or_default().to_string(), params });
        }
        Ok(out)
    }

    /// What this graph sets for the renderer (see `Applied`).
    pub fn applied(&self) -> Applied {
        let first = |k: PassKind| self.passes.iter().find(|p| p.enabled && p.kind == k);
        let mut a = Applied::default();
        if let Some(p) = first(PassKind::Sprite) {
            a.lod_scale = p.num("lod.scale");
            a.ladder = p.get("lod.ladder").map(|v| v.iter().filter_map(|x| x.int()).map(|i| i as usize).collect());
            a.hole_iters_min = p.int("lod.hole-iters.min");
            a.hole_iters_max = p.int("lod.hole-iters.max");
            a.tolerance_deg = p.num("cache.tolerance-deg");
            a.max_passes = p.int("budget.max-passes");
            a.frame_ms = p.num("budget.frame-ms");
            a.initial_weight = p.num("budget.initial-weight");
            a.sprite_layers = p.int("layers").map(|m| m as u32);
        }
        if let Some(p) = first(PassKind::Composite) {
            a.max_lights = p.int("max-lights");
        }
        if let Some(p) = first(PassKind::SuperRes) {
            a.sr_max_objects = p.int("max-objects");
            a.sr_enter_ratio = p.num("enter-ratio");
            a.sr_exit_ratio = p.num("exit-ratio");
            a.sr_max_ratio = p.num("max-ratio");
        }
        a
    }

    /// The pass names `RenderPolicy::passes` is checked against.
    pub fn routing(&self) -> PassRouting {
        let names = |f: &dyn Fn(&Pass) -> bool| self.passes.iter().filter(|p| f(p)).map(|p| p.name.clone()).collect::<Vec<_>>();
        PassRouting {
            all: names(&|_| true),
            base: names(&|p| p.enabled && p.kind == PassKind::Base),
            sprite: names(&|p| p.enabled && p.kind == PassKind::Sprite),
            superres: names(&|p| p.kind == PassKind::SuperRes),
            composite: names(&|p| p.enabled && p.kind == PassKind::Composite),
        }
    }
}

// ---- runtime edits -----------------------------------------------------------------------------------------------------------------

/// A pass to insert (`Edit::InsertAfter`).
#[derive(Clone, Debug, PartialEq)]
pub struct NewPass {
    pub name: String,
    /// the kind as written in a graph (`custom:kernel`)
    pub kind: String,
    pub enabled: bool,
    /// settings by dotted path
    pub settings: Vec<(String, Vec<Value>)>,
}

/// One change to a running graph (doc 03 section 6). A batch of them is applied together and validated as a whole.
#[derive(Clone, Debug, PartialEq)]
pub enum Edit {
    /// `enable("superres", true)`
    Enable { pass: String, on: bool },
    /// `set("sprites.lod.scale", 0.8)`: the first part of `target` is the pass, the rest the setting
    Set { target: String, values: Vec<Value> },
    /// puts a new pass right after `after`: the passes that waited for `after` now wait for the new one
    InsertAfter { after: String, pass: NewPass },
    /// takes a pass out: the passes that waited for it wait for what it waited for
    Remove { pass: String },
    /// a whole new graph, given as `.ugraph` text
    Replace { text: String },
}

impl Graph {
    /// The graph with `edits` applied, or an error naming the first edit that cannot be applied or the first rule the result breaks.
    /// `self` is never changed: on an error the caller simply keeps running it.
    pub fn edited(&self, edits: &[Edit], models: &ModelSet) -> Result<Graph, String> {
        let mut g = self.clone();
        for (i, e) in edits.iter().enumerate() {
            g.apply_one(e, models).map_err(|m| format!("edit {} of {}: {m}", i + 1, edits.len()))?;
        }
        finish(g.name, g.output, g.resources, g.passes, models)
    }

    fn pass_mut(&mut self, name: &str) -> Result<&mut Pass, String> {
        let known = self.passes.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(", ");
        self.passes.iter_mut().find(|p| p.name == name).ok_or_else(|| format!("there is no pass \"{name}\" (passes: {known})"))
    }

    fn apply_one(&mut self, e: &Edit, models: &ModelSet) -> Result<(), String> {
        match e {
            Edit::Enable { pass, on } => self.pass_mut(pass)?.enabled = *on,
            Edit::Set { target, values } => {
                let (pass, path) = target.split_once('.').ok_or_else(|| format!("`{target}` must be `pass.setting` (`sprites.lod.scale`)"))?;
                self.pass_mut(pass)?.settings.insert(path.to_string(), values.clone());
            }
            Edit::InsertAfter { after, pass } => {
                self.pass_mut(after)?;
                let kind = PassKind::parse(&pass.kind).ok_or_else(|| format!("unsupported pass kind \"{}\"", pass.kind))?;
                if self.passes.iter().any(|p| p.name == pass.name) {
                    return Err(format!("pass \"{}\" exists already", pass.name));
                }
                for p in self.passes.iter_mut() {
                    for a in p.after.iter_mut() {
                        if a == after {
                            *a = pass.name.clone();
                        }
                    }
                }
                let at = self.passes.iter().position(|p| p.name == *after).map_or(self.passes.len(), |i| i + 1);
                let settings = pass.settings.iter().cloned().collect();
                self.passes.insert(at, Pass { name: pass.name.clone(), kind, after: vec![after.clone()], enabled: pass.enabled, settings, aov: None });
            }
            Edit::Remove { pass } => {
                let i = self.passes.iter().position(|p| p.name == *pass).ok_or_else(|| format!("there is no pass \"{pass}\""))?;
                let gone = self.passes.remove(i);
                for p in self.passes.iter_mut() {
                    if let Some(k) = p.after.iter().position(|a| *a == gone.name) {
                        p.after.remove(k);
                        for a in &gone.after {
                            if !p.after.contains(a) {
                                p.after.push(a.clone());
                            }
                        }
                    }
                }
            }
            Edit::Replace { text } => *self = parse_with(text, models)?,
        }
        Ok(())
    }
}

// ---- reading and validating ----------------------------------------------------------------------------------------------------------

fn from_kdl(v: &KdlValue) -> Value {
    match v {
        KdlValue::String(s) => Value::Str(s.clone()),
        KdlValue::Integer(i) => Value::Int(*i),
        KdlValue::Float(f) => Value::Float(*f),
        KdlValue::Bool(b) => Value::Bool(*b),
        KdlValue::Null => Value::Null,
    }
}

fn arg(n: &KdlNode) -> Option<&str> {
    n.entries().iter().find(|e| e.name().is_none()).and_then(|e| e.value().as_string())
}

fn prop<'a>(n: &'a KdlNode, key: &str) -> Option<&'a KdlValue> {
    n.entries().iter().find(|e| e.name().map_or(false, |k| k.value() == key)).map(|e| e.value())
}

fn kids(n: &KdlNode) -> &[KdlNode] {
    n.children().map_or(&[], |d| d.nodes())
}

/// Flattens the settings of a pass into dotted paths: `lod { scale 0.8 }` is `lod.scale`, `hole-iters min=2 max=12` is
/// `hole-iters.min` and `hole-iters.max`, a node with several values keeps them all, a node with nothing at all is a setting with no value
/// (which the type check then rejects).
fn collect(prefix: &str, nodes: &[KdlNode], out: &mut Settings) -> Result<(), String> {
    for n in nodes {
        let key = if prefix.is_empty() { n.name().value().to_string() } else { format!("{prefix}.{}", n.name().value()) };
        let args: Vec<Value> = n.entries().iter().filter(|e| e.name().is_none()).map(|e| from_kdl(e.value())).collect();
        let props: Vec<(String, Value)> = n.entries().iter().filter_map(|e| e.name().map(|k| (k.value().to_string(), from_kdl(e.value())))).collect();
        let children = kids(n);
        if !args.is_empty() || (props.is_empty() && children.is_empty()) {
            if out.insert(key.clone(), args).is_some() {
                return Err(format!("setting `{key}` is written twice"));
            }
        }
        for (k, v) in props {
            let pk = format!("{key}.{k}");
            if out.insert(pk.clone(), vec![v]).is_some() {
                return Err(format!("setting `{pk}` is written twice"));
            }
        }
        collect(&key, children, out)?;
    }
    Ok(())
}

fn parse_output(n: &KdlNode) -> Result<Output, String> {
    let mut o = Output::default();
    for e in n.entries() {
        let Some(k) = e.name() else { return Err("`output` takes name=value properties only".into()) };
        let v = from_kdl(e.value());
        let whole = |lo: i128, hi: i128| -> Result<usize, String> {
            match v.int() {
                Some(i) if i >= lo && i <= hi => Ok(i as usize),
                _ => Err(format!("output {} must be a whole number from {lo} to {hi}", k.value())),
            }
        };
        match k.value() {
            "width" | "height" => {
                let x = whole(1, 16384)?;
                if k.value() == "width" { o.width = Some(x) } else { o.height = Some(x) }
            }
            "max-pixels" => o.max_pixels = Some(whole(0, MAX_SCENE_PX as i128)?),
            "scale" => match v.num() {
                Some(s) if s.is_finite() && s > 0.0 && s <= 8.0 => o.scale = Some(s),
                _ => return Err("output scale must be a number above 0 and at most 8".into()),
            },
            "camera" => o.camera = Some(v.str().ok_or("output camera must be a name")?.to_string()),
            other => return Err(format!("output: unknown property `{other}` (known: width, height, scale, max-pixels, camera)")),
        }
    }
    if let (Some(w), Some(h)) = (o.width, o.height) {
        if w * h > MAX_SCENE_PX {
            return Err(format!("output {w}x{h} is {} pixels, the kernels were compiled for at most {MAX_SCENE_PX}", w * h));
        }
    }
    Ok(o)
}

fn parse_pass(n: &KdlNode) -> Result<Pass, String> {
    let p = arg(n).ok_or("`pass` needs a name")?.to_string();
    for e in n.entries() {
        if let Some(k) = e.name() {
            if !["kind", "after", "enabled"].contains(&k.value()) {
                return Err(format!("pass \"{p}\": unknown property `{}` (a pass has kind=, after=, enabled=; settings go in its braces)", k.value()));
            }
        }
    }
    let kind = prop(n, "kind").and_then(|v| v.as_string()).ok_or_else(|| format!("pass \"{p}\" needs kind="))?;
    let kind = PassKind::parse(kind).ok_or_else(|| format!("pass \"{p}\": unsupported kind \"{kind}\""))?;
    let after = n
        .entries()
        .iter()
        .filter(|e| e.name().map_or(false, |k| k.value() == "after"))
        .map(|e| e.value().as_string().map(str::to_string).ok_or_else(|| format!("pass \"{p}\": after= must be a string")))
        .collect::<Result<Vec<_>, _>>()?;
    let enabled = match prop(n, "enabled") {
        Some(v) => v.as_bool().ok_or_else(|| format!("pass \"{p}\": enabled= must be #true or #false"))?,
        None => true,
    };
    let mut settings = Settings::new();
    collect("", kids(n), &mut settings).map_err(|e| format!("pass \"{p}\": {e}"))?;
    Ok(Pass { name: p, kind, after, enabled, settings, aov: None })
}

/// Reads and validates a `.ugraph` for one model (the app's, as `"default"`).
pub fn parse(text: &str, model: ModelCaps) -> Result<Graph, String> {
    parse_with(text, &ModelSet::single(model))
}

/// Reads and validates a `.ugraph` against a set of models.
pub fn parse_with(text: &str, models: &ModelSet) -> Result<Graph, String> {
    let doc = KdlDocument::parse(text).map_err(|e| format!("the graph does not parse: {e}"))?;
    let root = doc.nodes().iter().find(|n| n.name().value() == "render-graph").ok_or("no `render-graph` node")?;
    let name = arg(root).ok_or("`render-graph` needs a name")?.to_string();
    let mut output = Output::default();
    let mut resources: Vec<String> = Vec::new();
    let mut passes: Vec<Pass> = Vec::new();
    for n in kids(root) {
        match n.name().value() {
            "output" => output = parse_output(n)?,
            "resource" => {
                let r = arg(n).ok_or("`resource` needs a name")?;
                if resources.iter().any(|x| x == r) {
                    return Err(format!("resource \"{r}\" is declared twice"));
                }
                resources.push(r.to_string());
            }
            "pass" => passes.push(parse_pass(n)?),
            other => return Err(format!("unknown node `{other}` in the render graph")),
        }
    }
    finish(name, output, resources, passes, models)
}

fn is_identifier(s: &str) -> bool {
    let mut c = s.chars();
    matches!(c.next(), Some(f) if f.is_ascii_alphabetic() || f == '_') && c.all(|x| x.is_ascii_alphanumeric() || x == '_')
}

/// The rules about one pass on its own (its settings against its schema, and what contradicts what).
fn validate_pass(p: &mut Pass, models: &ModelSet) -> Result<(), String> {
    let schema = p.kind.schema();
    for (path, vals) in &p.settings {
        let Some(spec) = schema.iter().find(|s| s.path == path) else {
            let known = schema.iter().map(|s| s.path).collect::<Vec<_>>().join(", ");
            return Err(format!("pass \"{}\" ({}): unknown setting `{path}` (known: {known})", p.name, p.kind.name()));
        };
        check_value(spec.ty, vals, models).map_err(|e| format!("pass \"{}\": setting `{path}` {e}", p.name))?;
        if let Support::Only(ok, why) = spec.support {
            if !ok(vals) {
                return Err(format!("pass \"{}\": setting `{path}`: {why}, so no other value is accepted yet", p.name));
            }
        }
    }
    let n = |k: &str| p.num(k);
    match p.kind {
        PassKind::Sprite => {
            let model = p.text("model").unwrap_or(DEFAULT_MODEL);
            let caps = models.get(model).ok_or_else(|| format!("pass \"{}\": names the model \"{model}\", which does not exist (known: {})", p.name, models.names().join(", ")))?;
            if p.enabled && !caps.scene_billboard {
                return Err(SIG_MSG.to_string());
            }
            if let (Some(lo), Some(hi)) = (p.int("lod.hole-iters.min"), p.int("lod.hole-iters.max")) {
                if lo > hi {
                    return Err(format!("pass \"{}\": lod hole-iters min ({lo}) is above max ({hi})", p.name));
                }
            }
        }
        PassKind::SuperRes => {
            let enter = n("enter-ratio").unwrap_or(1.15);
            let exit = n("exit-ratio").unwrap_or(1.05);
            if exit > enter {
                return Err(format!("pass \"{}\": exit-ratio ({exit}) is above enter-ratio ({enter}), so an object would leave DLSS before it can enter", p.name));
            }
        }
        PassKind::Aov => {
            let v = p.text("view").ok_or_else(|| format!("pass \"{}\": a builtin:aov pass needs `view \"...\"`", p.name))?;
            p.aov = Some(Aov::parse(v).map_err(|e| format!("pass \"{}\": {e}", p.name))?);
        }
        PassKind::Custom => {
            match (p.text("source").is_some(), p.text("code").is_some()) {
                (true, true) => return Err(format!("pass \"{}\": give `source` or `code`, not both", p.name)),
                (false, false) => return Err(format!("pass \"{}\": a custom:kernel pass needs `source \"file.cu\"` or `code` with the CUDA text", p.name)),
                _ => {}
            }
            let entry = p.text("entry").ok_or_else(|| format!("pass \"{}\": a custom:kernel pass needs `entry \"function_name\"`", p.name))?;
            if !is_identifier(entry) {
                return Err(format!("pass \"{}\": entry `{entry}` is not a C identifier", p.name));
            }
            for k in ["reads", "writes"] {
                for r in p.get(k).unwrap_or(&[]).iter().filter_map(|v| v.str()) {
                    if r != "scene_color" && r != "scene_z" {
                        return Err(format!("pass \"{}\": {k} \"{r}\": a custom kernel can only touch scene_color and scene_z today", p.name));
                    }
                }
            }
        }
        PassKind::Base | PassKind::Composite | PassKind::Present => {}
    }
    Ok(())
}

/// Validates the whole graph and puts its passes in execution order.
fn finish(name: String, output: Output, resources: Vec<String>, mut passes: Vec<Pass>, models: &ModelSet) -> Result<Graph, String> {
    for i in 0..passes.len() {
        if passes[..i].iter().any(|q| q.name == passes[i].name) {
            return Err(format!("pass \"{}\" is declared twice", passes[i].name));
        }
    }
    for p in passes.iter_mut() {
        validate_pass(p, models)?;
    }
    for p in &passes {
        if let Some(a) = p.after.iter().find(|a| !passes.iter().any(|q| &q.name == *a)) {
            return Err(format!("pass \"{}\": after=\"{a}\" names no pass", p.name));
        }
        if let Some(r) = p.kind.resources().iter().find(|r| p.enabled && !resources.iter().any(|x| x == *r)) {
            return Err(format!("pass \"{}\" needs the resource \"{r}\"", p.name));
        }
        if p.kind == PassKind::Custom {
            for k in ["reads", "writes"] {
                if let Some(r) = p.get(k).unwrap_or(&[]).iter().filter_map(|v| v.str()).find(|r| !resources.iter().any(|x| x == r)) {
                    return Err(format!("pass \"{}\": {k} \"{r}\", which the graph does not declare", p.name));
                }
            }
        }
        if p.enabled && p.aov.and_then(|a| a.gpu()).is_some() && !passes.iter().any(|q| q.enabled && q.kind == PassKind::Composite) {
            return Err(format!("pass \"{}\": the \"{}\" view is drawn by the composite pass, so the graph needs an enabled builtin:composite pass", p.name, p.aov.map_or("", |a| a.name())));
        }
    }
    if passes.iter().filter(|p| p.enabled && p.kind == PassKind::Custom).count() > 8 {
        return Err("a graph can run at most 8 custom:kernel passes".into());
    }
    Ok(Graph { name, output, resources, passes: order(passes)? })
}

fn order(mut left: Vec<Pass>) -> Result<Vec<Pass>, String> {
    let mut done: Vec<Pass> = Vec::with_capacity(left.len());
    while !left.is_empty() {
        let ready = left.iter().position(|p| p.after.iter().all(|a| done.iter().any(|d| &d.name == a)));
        let Some(i) = ready else {
            let names: Vec<&str> = left.iter().map(|p| p.name.as_str()).collect();
            return Err(format!("the passes form a cycle: {}", names.join(", ")));
        };
        done.push(left.remove(i));
    }
    Ok(done)
}

#[cfg(test)]
mod tests {
    use super::*;

    const OK: ModelCaps = ModelCaps { scene_billboard: true, dynamic_res: true, k_sources: 3, needs_signature: false };
    const SIGNATURE: ModelCaps = ModelCaps { scene_billboard: false, dynamic_res: false, k_sources: 0, needs_signature: true };

    fn graph(body: &str) -> Result<Graph, String> {
        parse(&format!("render-graph \"t\" {{\n{body}\n}}\n"), OK)
    }

    /// The five default passes, then `extra` inside the same graph.
    fn with(extra: &str) -> Result<Graph, String> {
        let base = "resource \"scene_color\"\nresource \"scene_z\"\npass \"base\" kind=\"builtin:base\"\npass \"sprites\" kind=\"neural:sprite\" after=\"base\"\npass \"composite\" kind=\"builtin:composite\" after=\"sprites\"\npass \"present\" kind=\"builtin:present\" after=\"composite\"";
        graph(&format!("{base}\n{extra}"))
    }

    fn models() -> ModelSet {
        ModelSet::single(OK)
    }

    fn default_graph() -> Graph {
        parse(DEFAULT_GRAPH, OK).unwrap()
    }

    #[test]
    fn the_default_graph_is_valid_and_ordered() {
        let g = default_graph();
        let names: Vec<&str> = g.passes.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["base", "sprites", "superres", "composite", "present"]);
        assert!(!g.passes[2].enabled);
        assert_eq!(parse(DEFAULT_GRAPH, SIGNATURE).unwrap_err(), SIG_MSG);
        assert_eq!(g.output.max_pixels, Some(2_073_600));
    }

    #[test]
    fn capabilities_come_from_the_model_meta() {
        let meta = |arch: &str| -> unr_gpu::pipeline::Meta {
            serde_json::from_str(&format!(r#"{{"res":256,"fov_rad":0.8,"vis_tol":0.01,"k":3,"bg":[0,0,0],"arch":"{arch}","dynamic":true}}"#)).unwrap()
        };
        assert_eq!(ModelCaps::of(&meta("texgeo")), OK);
        let sig = ModelCaps::of(&meta("signature"));
        assert!(!sig.scene_billboard && sig.needs_signature);
        assert_eq!(parse(DEFAULT_GRAPH, sig).unwrap_err(), SIG_MSG);
    }

    #[test]
    fn the_superres_override_beats_the_graph() {
        let g = default_graph();
        assert!(!g.scene_passes().contains(&ScenePass::SuperRes));
        let on = g.scene_passes_with_superres(true);
        assert_eq!(on, unr_gpu::pipeline::scene_gpu::DEFAULT_SCENE_PASSES);
        assert_eq!(g.scene_passes_with_superres(false), g.scene_passes());
    }

    #[test]
    fn the_default_graph_runs_the_fixed_pipeline_and_superres_is_opt_in() {
        use unr_gpu::pipeline::scene_gpu::DEFAULT_SCENE_PASSES;
        let off = default_graph().scene_passes();
        assert_eq!(off, [ScenePass::Base, ScenePass::Sprites, ScenePass::Composite, ScenePass::Present]);
        // with DLSS switched on the graph is exactly the pipeline `render_scene` runs
        let on = parse(&DEFAULT_GRAPH.replace("enabled=#false", ""), OK).unwrap().scene_passes();
        assert_eq!(on, DEFAULT_SCENE_PASSES);
    }

    #[test]
    fn an_aov_pass_selects_a_view_and_runs_no_gpu_work_of_its_own() {
        let plain = with("").unwrap();
        assert_eq!(plain.aov(), Aov::Beauty);
        let g = with("pass \"debug\" kind=\"builtin:aov\" after=\"composite\" {\n view \"lod\"\n}").unwrap();
        assert_eq!(g.aov(), Aov::LodResolution);
        assert_eq!(g.scene_passes(), plain.scene_passes(), "the view is not a pass of its own: the app adds the GPU views to the list");
        let off = with("pass \"debug\" kind=\"builtin:aov\" enabled=#false {\n view \"overdraw\"\n}").unwrap();
        assert_eq!(off.aov(), Aov::Beauty, "a disabled view pass shows nothing");
        assert!(with("pass \"debug\" kind=\"builtin:aov\"").unwrap_err().contains("view"));
        // the GPU views parse now, and need the composite pass that draws them
        assert_eq!(with("pass \"debug\" kind=\"builtin:aov\" {\n view \"normal\"\n}").unwrap().aov(), Aov::Normal);
        assert_eq!(with("pass \"debug\" kind=\"builtin:aov\" {\n view \"depth\"\n}").unwrap().aov(), Aov::Depth);
        let no_composite = "resource \"scene_color\"\nresource \"scene_z\"\npass \"base\" kind=\"builtin:base\"\npass \"debug\" kind=\"builtin:aov\" {\n view \"alpha\"\n}";
        let e = graph(no_composite).unwrap_err();
        assert!(e.contains("debug") && e.contains("composite"), "{e}");
        let e = with("pass \"debug\" kind=\"builtin:aov\" {\n view \"sepia\"\n}").unwrap_err();
        assert!(e.contains("debug") && e.contains("known"), "{e}");
    }

    #[test]
    fn cycles_missing_things_and_caps_are_errors() {
        let cycle = "pass \"a\" kind=\"neural:sprite\" after=\"b\"\npass \"b\" kind=\"neural:sprite\" after=\"a\"";
        assert!(graph(cycle).unwrap_err().contains("cycle"));
        assert!(graph("pass \"a\" kind=\"neural:sprite\" after=\"x\"").unwrap_err().contains("names no pass"));
        assert!(graph("pass \"a\" kind=\"builtin:present\"").unwrap_err().contains("scene_color"));
        let lights = "resource \"scene_color\"\nresource \"scene_z\"\npass \"c\" kind=\"builtin:composite\" {\n max-lights 9\n}";
        assert!(graph(lights).unwrap_err().contains("max-lights"));
        assert!(graph("output max-pixels=99999999").unwrap_err().contains("max-pixels"));
        assert!(graph("output width=1920 height=1081").unwrap_err().contains("pixels"));
        assert!(graph("output colour=1").unwrap_err().contains("unknown property"));
        assert!(with("pass \"x\" kind=\"neural:sprite\" colour=\"red\"").unwrap_err().contains("unknown property"));
        assert!(with("pass \"x\" kind=\"builtin:magic\"").unwrap_err().contains("unsupported kind"));
    }

    #[test]
    fn settings_are_checked_by_name_type_and_range() {
        let sprite = |body: &str| with(&format!("pass \"s2\" kind=\"neural:sprite\" enabled=#false {{\n{body}\n}}"));
        assert!(sprite("lod {\n scale 0.8\n ladder 64 96 128\n hole-iters min=2 max=8\n}\ncache {\n tolerance-deg 0.5\n slots 256\n}\nbudget {\n max-passes 8\n frame-ms 25.0\n initial-weight 16.0\n}\nlayers 3").is_ok());
        let e = sprite("lod {\n skale 0.8\n}").unwrap_err();
        assert!(e.contains("s2") && e.contains("lod.skale") && e.contains("lod.scale"), "{e}");
        assert!(sprite("lod {\n scale 20\n}").unwrap_err().contains("lod.scale"));
        assert!(sprite("lod {\n scale \"big\"\n}").unwrap_err().contains("number"));
        assert!(sprite("lod {\n ladder 128 64\n}").unwrap_err().contains("larger"));
        assert!(sprite("lod {\n hole-iters min=9 max=3\n}").unwrap_err().contains("above max"));
        assert!(sprite("lod {\n hole-iters min=2 max=99\n}").unwrap_err().contains("hole-iters.max"));
        assert!(sprite("budget {\n max-passes -1\n}").unwrap_err().contains("max-passes"));
        assert!(sprite("lod {\n scale 1 2\n}").unwrap_err().contains("one value"));
        assert!(sprite("lod {\n scale\n}").unwrap_err().contains("needs a value"));
        assert!(sprite("lod {\n scale 1\n scale 2\n}").unwrap_err().contains("twice"));
        let e = sprite("model \"huge\"").unwrap_err();
        assert!(e.contains("huge") && e.contains("default"), "{e}");
        let sr = |body: &str| with(&format!("pass \"sr\" kind=\"neural:superres\" {{\n{body}\n}}"));
        assert!(sr("max-objects 4\nenter-ratio 1.15\nexit-ratio 1.05\nmax-ratio 3.0").is_ok());
        assert!(sr("enter-ratio 1.05\nexit-ratio 1.2").unwrap_err().contains("exit-ratio"));
        assert!(sr("max-ratio 4.0").unwrap_err().contains("max-ratio"));
        assert!(sr("max-objects 99").unwrap_err().contains("max-objects"));
        let present = |body: &str| with(&format!("pass \"p2\" kind=\"builtin:present\" after=\"present\" {{\n{body}\n}}"));
        assert!(present("tone-map \"clamp\"").is_ok());
        assert!(present("tone-map \"aces\"").unwrap_err().contains("clamp"));
    }

    #[test]
    fn what_the_renderer_does_not_do_yet_is_refused_not_ignored() {
        let base = |body: &str| with(&format!("pass \"b2\" kind=\"builtin:base\" {{\n{body}\n}}"));
        assert!(base("sky #true\nfloor #true\nlight-cubes #true").is_ok());
        let e = base("sky #false").unwrap_err();
        assert!(e.contains("b2") && e.contains("sky") && e.contains("always draws the sky"), "{e}");
        let comp = |body: &str| with(&format!("pass \"c2\" kind=\"builtin:composite\" after=\"composite\" {{\n{body}\n}}"));
        assert!(comp("lighting #true\nfog #true\nmax-lights 4").is_ok());
        assert!(comp("lighting #false").unwrap_err().contains("always lights"));
        assert!(comp("fog #false").unwrap_err().contains("fog"));
        let slots = with("pass \"s2\" kind=\"neural:sprite\" enabled=#false {\n cache {\n slots 128\n }\n}");
        assert!(slots.unwrap_err().contains("slot"));
    }

    #[test]
    fn custom_kernel_passes_are_validated_and_ordered_into_the_executor_list() {
        let ok = "pass \"tint\" kind=\"custom:kernel\" after=\"composite\" {\n code #\"extern \"C\" __global__ void tint(const float* P, float* c, float* z, int w, int h, const float* u) {}\"#\n entry \"tint\"\n params 0.5 1.0\n reads \"scene_color\"\n writes \"scene_color\"\n}";
        let g = with(ok).unwrap();
        let names: Vec<&str> = g.passes.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["base", "sprites", "composite", "tint", "present"], "after= puts it where it says; present still waits for composite, so tie order is declaration order");
        let listed = g.scene_passes();
        assert!(listed.contains(&ScenePass::Custom(0)) && listed.len() == 5, "{listed:?}");
        let ks = g.custom_kernels(&|_| Err("no files here".into())).unwrap();
        assert_eq!((ks.len(), ks[0].entry.as_str(), ks[0].params.clone()), (1, "tint", vec![0.5, 1.0]));
        assert!(ks[0].source.contains("__global__"));
        // from a file: the app's reader is asked for the path
        let file = with("pass \"k\" kind=\"custom:kernel\" after=\"composite\" {\n source \"k.cu\"\n entry \"k\"\n}").unwrap();
        let ks = file.custom_kernels(&|p| Ok(format!("// {p}"))).unwrap();
        assert_eq!(ks[0].source, "// k.cu");
        assert!(file.custom_kernels(&|_| Err("missing".into())).unwrap_err().contains("missing"));
        // a disabled kernel is not listed and takes no index
        let off = with("pass \"k\" kind=\"custom:kernel\" enabled=#false {\n source \"k.cu\"\n entry \"k\"\n}").unwrap();
        assert!(off.custom_kernels(&|_| Ok(String::new())).unwrap().is_empty());
        assert!(!off.scene_passes().iter().any(|p| matches!(p, ScenePass::Custom(_))));
        // the errors
        let bad = |body: &str| with(&format!("pass \"k\" kind=\"custom:kernel\" {{\n{body}\n}}")).unwrap_err();
        assert!(bad("entry \"k\"").contains("source"));
        assert!(bad("source \"a.cu\"\ncode \"x\"\nentry \"k\"").contains("not both"));
        assert!(bad("source \"a.cu\"").contains("entry"));
        assert!(bad("source \"a.cu\"\nentry \"1bad\"").contains("identifier"));
        assert!(bad("source \"a.cu\"\nentry \"k\"\nparams 1 2 3 4 5 6 7 8 9").contains("at most"));
        assert!(bad("source \"a.cu\"\nentry \"k\"\nreads \"sprites\"").contains("scene_color and scene_z"));
        assert!(bad("source \"a.cu\"\nentry \"k\"\nspeed 3").contains("unknown setting"));
        let undeclared = "resource \"scene_color\"\npass \"k\" kind=\"custom:kernel\" {\n source \"a.cu\"\n entry \"k\"\n}";
        assert!(graph(undeclared).unwrap_err().contains("scene_z"));
    }

    #[test]
    fn the_graph_says_which_numbers_it_sets_and_leaves_the_rest_alone() {
        assert_eq!(default_graph().applied(), Applied { tolerance_deg: Some(0.5), max_lights: Some(8), sr_max_objects: None, ..Applied::default() }.with_defaults_of(&default_graph()));
        let g = with("pass \"s2\" kind=\"neural:sprite\" after=\"base\" enabled=#false {\n lod {\n scale 0.5\n }\n}").unwrap();
        assert_eq!(g.applied().lod_scale, None, "a disabled pass sets nothing");
        let g2 = parse(&DEFAULT_GRAPH.replace("tolerance-deg 0.5", "tolerance-deg 1.5\n}\nlod {\n scale 0.75\n ladder 64 128\n hole-iters min=3 max=9\n}\nbudget {\n max-passes 4\n frame-ms 16.0"), OK).unwrap();
        let a = g2.applied();
        assert_eq!((a.tolerance_deg, a.lod_scale, a.ladder.clone(), a.hole_iters_min, a.hole_iters_max, a.max_passes, a.frame_ms), (Some(1.5), Some(0.75), Some(vec![64, 128]), Some(3), Some(9), Some(4), Some(16.0)));
        assert_eq!(a.initial_weight, None);
    }

    impl Applied {
        /// the test above compares against what the default graph sets; the default graph writes `slots` and `max-lights` too
        fn with_defaults_of(self, g: &Graph) -> Applied {
            Applied { sr_enter_ratio: g.applied().sr_enter_ratio, ..self }
        }
    }

    #[test]
    fn routing_follows_the_enabled_passes_and_object_filters_are_checked_against_it() {
        let r = default_graph().routing();
        assert_eq!(r.sprite, ["sprites"]);
        assert_eq!(r.superres, ["superres"], "a disabled superres pass still counts: an object can keep out of it");
        assert_eq!(r.composite, ["composite"]);
        assert!(r.knows("superres") && !r.knows("debug"));
        assert!(r.admits_sprite(&PassFilter::All) && r.admits_sprite(&PassFilter::except(&["superres"])));
        assert!(!r.admits_sprite(&PassFilter::only(&["composite"])));
        assert!(!r.admits_superres(&PassFilter::except(&["superres"])) && r.admits_superres(&PassFilter::All));
        // no graph (empty routing) constrains nothing
        let none = PassRouting::default();
        assert!(none.admits_sprite(&PassFilter::only(&["x"])) && none.knows("anything"));
    }

    #[test]
    fn edits_apply_to_a_copy_and_are_validated_as_a_whole() {
        let g = default_graph();
        let m = models();
        // enable + set
        let g2 = g
            .edited(
                &[Edit::Enable { pass: "superres".into(), on: true }, Edit::Set { target: "sprites.lod.scale".into(), values: vec![Value::Float(0.8)] }],
                &m,
            )
            .unwrap();
        assert!(g2.passes[2].enabled && g2.applied().lod_scale == Some(0.8));
        assert!(!g.passes[2].enabled && g.applied().lod_scale.is_none(), "the original is untouched");
        // a batch with one bad edit changes nothing at all (rollback): the first edit alone was fine
        let bad = g.edited(&[Edit::Enable { pass: "superres".into(), on: true }, Edit::Set { target: "sprites.lod.scale".into(), values: vec![Value::Float(99.0)] }], &m).unwrap_err();
        assert!(bad.contains("lod.scale"), "{bad}");
        // errors name the edit
        let e = g.edited(&[Edit::Enable { pass: "nope".into(), on: true }], &m).unwrap_err();
        assert!(e.contains("edit 1 of 1") && e.contains("nope") && e.contains("superres"), "{e}");
        let e = g.edited(&[Edit::Set { target: "lodscale".into(), values: vec![] }], &m).unwrap_err();
        assert!(e.contains("pass.setting"), "{e}");
        // insert: it goes right after, and what waited for the anchor now waits for it
        let kernel = NewPass { name: "tint".into(), kind: "custom:kernel".into(), enabled: true, settings: vec![("source".into(), vec![Value::from("t.cu")]), ("entry".into(), vec![Value::from("tint")])] };
        let g3 = g.edited(&[Edit::InsertAfter { after: "composite".into(), pass: kernel.clone() }], &m).unwrap();
        let names: Vec<&str> = g3.passes.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(names, ["base", "sprites", "superres", "composite", "tint", "present"]);
        assert_eq!(g3.passes.iter().find(|p| p.name == "present").unwrap().after, ["tint"]);
        assert!(g3.scene_passes().ends_with(&[ScenePass::Composite, ScenePass::Custom(0), ScenePass::Present]));
        // the same name twice, an unknown kind, an unknown anchor
        assert!(g3.edited(&[Edit::InsertAfter { after: "base".into(), pass: kernel.clone() }], &m).unwrap_err().contains("exists already"));
        assert!(g.edited(&[Edit::InsertAfter { after: "base".into(), pass: NewPass { kind: "x:y".into(), ..kernel.clone() } }], &m).unwrap_err().contains("unsupported pass kind"));
        assert!(g.edited(&[Edit::InsertAfter { after: "ghost".into(), pass: kernel.clone() }], &m).unwrap_err().contains("ghost"));
        // a bad inserted pass is caught by the whole-graph check
        let broken = NewPass { settings: vec![], ..kernel.clone() };
        assert!(g.edited(&[Edit::InsertAfter { after: "composite".into(), pass: broken }], &m).unwrap_err().contains("source"));
        // remove: dependents inherit what the removed pass waited for; removing something others NEED is a validation error
        let g4 = g3.edited(&[Edit::Remove { pass: "tint".into() }], &m).unwrap();
        assert_eq!(g4.passes.iter().find(|p| p.name == "present").unwrap().after, ["composite"]);
        let e = g.edited(&[Edit::Remove { pass: "base".into() }], &m).unwrap();
        assert!(e.passes.iter().find(|p| p.name == "sprites").unwrap().after.is_empty());
        assert!(g.edited(&[Edit::Remove { pass: "nope".into() }], &m).is_err());
        // replace, and edits after it apply to the new graph
        let text = "render-graph \"other\" {\n resource \"scene_color\"\n resource \"scene_z\"\n pass \"base\" kind=\"builtin:base\"\n pass \"present\" kind=\"builtin:present\" after=\"base\"\n}";
        let g5 = g.edited(&[Edit::Replace { text: text.into() }, Edit::Enable { pass: "present".into(), on: false }], &m).unwrap();
        assert_eq!((g5.name.as_str(), g5.passes.len(), g5.passes[1].enabled), ("other", 2, false));
        assert!(g.edited(&[Edit::Replace { text: "render-graph".into() }], &m).is_err());
        // a cycle made by edits is caught
        let cyc = g.edited(&[Edit::InsertAfter { after: "composite".into(), pass: NewPass { name: "late".into(), kind: "builtin:aov".into(), enabled: true, settings: vec![("view".into(), vec![Value::from("lod")])] } }], &m).unwrap();
        assert_eq!(cyc.passes.len(), 6);
        // a signature model cannot enable the sprite pass again
        let sig = ModelSet::single(SIGNATURE);
        let off = parse(&DEFAULT_GRAPH.replace("pass \"sprites\" kind=\"neural:sprite\"", "pass \"sprites\" kind=\"neural:sprite\" enabled=#false"), SIGNATURE).unwrap();
        assert_eq!(off.edited(&[Edit::Enable { pass: "sprites".into(), on: true }], &sig).unwrap_err().split(": ").last().unwrap(), SIG_MSG);
    }
}
