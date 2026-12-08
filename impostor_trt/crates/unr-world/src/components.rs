//! Built-in components and resources. Plain data, `Clone + PartialEq` so `World::modify` can skip writes that change nothing.
use crate::spatial::LayerMask;
use crate::Entity;
use std::sync::Mutex;
use unr_math::geom::V3;

/// Display / lookup name. Not required to be unique.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Name(pub String);

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Tags(pub Vec<String>);

/// Local transform (relative to the parent, or to the world without one). Z up. Rotation is yaw about Z; `pitch` is only used by
/// cameras. Both are radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub position: V3,
    pub yaw: f64,
    pub pitch: f64,
    pub scale: f64,
}

impl Transform {
    pub fn at(position: V3) -> Self {
        Self { position, yaw: 0.0, pitch: 0.0, scale: 1.0 }
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::at([0.0; 3])
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parent(pub Entity);

#[derive(Clone, Debug, PartialEq, Default)]
pub struct Children(pub Vec<Entity>);

/// A neural impostor, drawn by the renderer from the baked asset of this name.
#[derive(Clone, Debug, PartialEq)]
pub struct NeuralSprite {
    pub asset: String,
}

/// A light block: a small cube that emits light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    /// edge length of the cube in metres
    pub size: f64,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

/// Which render layers something is on (an entity's `RenderPolicy::layers`) or sees (a camera's `Camera::layers`). An entity is drawn
/// for a camera when the two masks share a layer. Not the spatial `LayerMask` (that one decides who takes part in raycasts and
/// collisions): hiding an entity from a camera must not make it unpickable, and the placement ghost is unpickable but visible.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RenderLayers(pub u32);

impl RenderLayers {
    /// every layer (the default of both cameras and entities)
    pub const ALL: RenderLayers = RenderLayers(u32::MAX);
    /// no layer: no camera sees it
    pub const NONE: RenderLayers = RenderLayers(0);

    /// Do the two sets share a layer?
    pub fn intersects(self, other: RenderLayers) -> bool {
        self.0 & other.0 != 0
    }
}

impl Default for RenderLayers {
    fn default() -> Self {
        Self::ALL
    }
}

/// Whether an object may go through DLSS Super Resolution (`RenderPolicy::sr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SrMode {
    /// the planner decides: only an object that needs more pixels than the highest native resolution
    #[default]
    Auto,
    /// never
    Off,
    /// always, when DLSS is on: the object is rendered at the highest native resolution and upscaled (at least 1x, which is DLAA)
    Force,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fov_deg: f64,
    pub near: f64,
    pub far: f64,
    /// the render layers this camera draws
    pub layers: RenderLayers,
}

impl Default for Camera {
    fn default() -> Self {
        Self { fov_deg: 75.0, near: 0.05, far: 120.0, layers: RenderLayers::ALL }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Collider {
    /// the footprint comes from the baked asset's bounds and the entity's scale
    FromAssetBounds,
    /// vertical capsule, circle in plan; the transform position is the feet. Marks an actor (`LayerMask::ACTOR`).
    Capsule { radius: f64, height: f64 },
    /// axis-aligned cube centred on the transform position, `half` = half the edge. Blocks characters like a light block does.
    Box { half: f64 },
    /// vertical cylinder with explicit radius and z range (metres above the transform position). Blocks characters.
    Cylinder { radius: f64, z0: f64, z1: f64 },
}

/// One `Script` node of an entity. The parameters stay opaque data (`Tree`) in the world; the script host turns them into the
/// script's own parameter struct when it creates the instance.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptData {
    /// registered script name (`FirstPersonController`)
    pub name: String,
    /// everything written on / under the `Script` node, after the name
    pub params: crate::Tree,
}

/// The scripts of an entity, in file order (execution order is `Behavior::ORDER`, then registration order).
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Scripts(pub Vec<ScriptData>);

/// Components of a name the registry does not know, kept verbatim by a lenient load so a save writes them back.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Opaque(pub Vec<(String, crate::Tree)>);

/// Explicit spatial layers of an entity (see `spatial::layers_of` for the default). Not saved.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layers(pub LayerMask);

/// Marks an entity that exists only at run time (the placement ghost): a save never writes it and the editor does not count it.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Transient;

/// The sprite cache key of the placement ghost: it moves every frame, so it gets ONE entry (and one slot) of its own instead of a
/// new one per position. Scripts put it in `RenderPolicy::slot_key`.
pub const GHOST_SLOT_KEY: u64 = 0x6768_6F73_7400_0001;

/// Per-object LOD policy (part of `RenderPolicy`). The default changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lod {
    /// multiplies the global `lod_scale` for this object: network pixels per screen pixel, 1 = as everyone else, 2 = twice as sharp,
    /// 0.5 = half the resolution
    pub bias: f32,
    /// never go below the smallest ladder resolution that is at least this
    pub min_res: Option<usize>,
    /// never go above the largest ladder resolution that is at most this
    pub max_res: Option<usize>,
    /// always use the smallest ladder resolution that is at least this (wins over bias, min and max)
    pub pin_res: Option<usize>,
}

impl Default for Lod {
    fn default() -> Self {
        Self { bias: 1.0, min_res: None, max_res: None, pin_res: None }
    }
}

// ---- interned names -----------------------------------------------------------------------------------------------------------
//
// `RenderPolicy` is `Copy` (it is read with `.copied()` all over the engine and scripts), so the pass names of a `PassFilter` and the
// name of a `ModelRef` cannot be owned strings. They are interned instead: each distinct name (and each distinct SORTED set of names) is
// leaked once and shared, so equal values are equal pointers' worth of data and the leak is bounded by the number of distinct names
// a program ever mentions (a few dozen in practice, never per frame or per entity).

static NAMES: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());
static NAME_SETS: Mutex<Vec<&'static [&'static str]>> = Mutex::new(Vec::new());

fn intern_str(s: &str) -> &'static str {
    let mut v = NAMES.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(x) = v.iter().copied().find(|x| *x == s) {
        return x;
    }
    let leaked: &'static str = Box::leak(s.to_string().into_boxed_str());
    v.push(leaked);
    leaked
}

/// The sorted, de-duplicated set of `names`, interned.
fn intern_set(names: &[&str]) -> &'static [&'static str] {
    let mut sorted: Vec<&str> = names.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let items: Vec<&'static str> = sorted.iter().map(|n| intern_str(n)).collect();
    let mut sets = NAME_SETS.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(s) = sets.iter().copied().find(|s| s.len() == items.len() && s.iter().zip(items.iter()).all(|(a, b)| a == b)) {
        return s;
    }
    let leaked: &'static [&'static str] = Box::leak(items.into_boxed_slice());
    sets.push(leaked);
    leaked
}

/// Which passes of the render graph an object takes part in, by pass name (`RenderPolicy::passes`). Sets are sorted and unique, so two
/// filters that mean the same are equal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PassFilter {
    /// every pass (the default)
    #[default]
    All,
    /// only the passes of these names
    Only(&'static [&'static str]),
    /// every pass except the ones of these names (`Except(["superres"])` keeps an object on the plain sprite path)
    Except(&'static [&'static str]),
}

impl PassFilter {
    /// Only these passes.
    pub fn only<S: AsRef<str>>(names: &[S]) -> Self {
        let v: Vec<&str> = names.iter().map(|s| s.as_ref()).collect();
        PassFilter::Only(intern_set(&v))
    }

    /// Every pass but these.
    pub fn except<S: AsRef<str>>(names: &[S]) -> Self {
        let v: Vec<&str> = names.iter().map(|s| s.as_ref()).collect();
        PassFilter::Except(intern_set(&v))
    }

    /// Does an object with this filter take part in the pass called `pass`?
    pub fn allows(&self, pass: &str) -> bool {
        match self {
            PassFilter::All => true,
            PassFilter::Only(n) => n.iter().any(|x| *x == pass),
            PassFilter::Except(n) => !n.iter().any(|x| *x == pass),
        }
    }

    /// The pass names the filter mentions (empty for `All`).
    pub fn names(&self) -> &'static [&'static str] {
        match self {
            PassFilter::All => &[],
            PassFilter::Only(n) | PassFilter::Except(n) => n,
        }
    }
}

/// A model of the renderer's model set, by name (`RenderPolicy::model`). `"default"` is the model the app was started with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ModelRef(&'static str);

impl ModelRef {
    /// The model called `name`.
    pub fn new(name: &str) -> Self {
        ModelRef(intern_str(name))
    }

    /// Its name.
    pub fn name(&self) -> &'static str {
        self.0
    }
}

/// Per-object render parameters (doc 03 section 3). No component means the defaults, which is what every placed object had before.
/// Saved: only the authored part (`visible`, `draw_distance`, `lod`, `tolerance_deg`, `always_render`, `layers`, `sr`, `passes`, `model`;
/// see `registry::render_policy_tree`). The run-time look (tint, alpha, priority, cache key) belongs to scripts and is never written to a
/// scene file.
///
/// `passes` is checked against the active render graph by the renderer (`unr-render::scene::PassRouting`): an object that no enabled
/// `neural:sprite` / `builtin:composite` pass admits is not drawn, one that `neural:superres` does not admit never goes through DLSS.
/// `model` names a model of the model set; the renderer holds ONE model today (`"default"`), so an object that asks for another one is not
/// drawn and the load reports it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RenderPolicy {
    /// added to the colour when compositing (the aim highlight). On a light block, any non-zero tint draws it highlighted.
    pub tint_add: [f32; 3],
    /// opacity of the composite (the ghost is 0.55). On a light block, below 1 draws the translucent placement preview.
    pub alpha: f32,
    /// pass-budget priority: above 0, this object's sprite is rendered before every other
    pub priority: f32,
    /// share one sprite-cache entry (and GPU slot) under this key instead of one per placement
    pub slot_key: Option<u64>,
    /// false = not drawn at all (and not counted)
    pub visible: bool,
    /// not drawn farther than this many metres from the eye (the renderer's own limit, `MAX_DRAW_DIST`, still applies)
    pub draw_distance: Option<f64>,
    /// resolution policy, see `Lod`
    pub lod: Lod,
    /// reuse the cached sprite while its sprite camera moved less than this many degrees (None = the renderer's global tolerance)
    pub tolerance_deg: Option<f64>,
    /// run the network for this object every frame, whatever its cached sprite says
    pub always_render: bool,
    /// drawn only for cameras that share a layer with this (a light block that is hidden from a camera does not light for it either)
    pub layers: RenderLayers,
    /// DLSS Super Resolution for this object
    pub sr: SrMode,
    /// the passes of the render graph this object takes part in, by name
    pub passes: PassFilter,
    /// draw it with this model instead of the default one
    pub model: Option<ModelRef>,
}

impl Default for RenderPolicy {
    fn default() -> Self {
        Self {
            tint_add: [0.0; 3],
            alpha: 1.0,
            priority: 0.0,
            slot_key: None,
            visible: true,
            draw_distance: None,
            lod: Lod::default(),
            tolerance_deg: None,
            always_render: false,
            layers: RenderLayers::ALL,
            sr: SrMode::Auto,
            passes: PassFilter::All,
            model: None,
        }
    }
}

/// Scene-wide look (resource).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Environment {
    /// 1 = the assets as trained, lower = darker (night), light blocks add on top
    pub ambient: f32,
    pub fog: f32,
}

impl Default for Environment {
    fn default() -> Self {
        Self { ambient: 1.0, fog: 0.008 }
    }
}

/// The camera the renderer looks through (resource). Without one the renderer uses the first `Camera` entity, and without any
/// camera a fixed default view. Scripts change it with `ctx.engine().render().set_active_camera`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActiveCamera(pub Entity);
