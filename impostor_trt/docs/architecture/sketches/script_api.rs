//! SKETCH, not compiled. The public scripting surface: `use unr_script::prelude::*;`
//!
//! Design rules
//!  * A script is a Rust type implementing `Behavior`; its parameters are a serde struct that lives in the scene file.
//!  * Scripts see the world through `Ctx`. Reads are immediate. Anything that changes the world, the GPU or the engine
//!    configuration is recorded as a command and applied at the frame sync point (never mid-render).
//!  * Scripts never see CUDA / TensorRT types.

use serde::{de::DeserializeOwned, Serialize};

// ---------------------------------------------------------------- the trait ---------------------------------------------

pub trait Behavior: 'static {
    /// Serialisable parameters; this is exactly what the scene file stores under `Script "<NAME>" { ... }`.
    type Params: Serialize + DeserializeOwned + Default;

    /// Registered name used in scene files.
    const NAME: &'static str;

    fn new(params: Self::Params) -> Self
    where
        Self: Sized;

    /// Called once, after the whole scene is loaded (so `ctx.find(..)` works for any entity).
    fn on_start(&mut self, _ctx: &mut Ctx) {}
    /// Every frame, variable `ctx.time().dt()`.
    fn on_update(&mut self, _ctx: &mut Ctx) {}
    /// Fixed timestep (only called if `FIXED_HZ` is Some).
    fn on_fixed_update(&mut self, _ctx: &mut Ctx) {}
    /// After all `on_update`s and transform propagation (camera follow, HUD text).
    fn on_late_update(&mut self, _ctx: &mut Ctx) {}
    fn on_event(&mut self, _ctx: &mut Ctx, _event: &Event) {}
    fn on_destroy(&mut self, _ctx: &mut Ctx) {}

    const FIXED_HZ: Option<f32> = None;
    /// Lower runs first. Ties: registration order.
    const ORDER: i32 = 0;

    /// State carried over a hot reload (default: re-create from params; override to keep runtime state).
    fn save_state(&self) -> Option<serde_json::Value> { None }
    fn load_state(&mut self, _state: serde_json::Value) {}
}

// ------------------------------------------------------------------- Ctx ------------------------------------------------

pub struct Ctx<'a> { /* private */ _p: std::marker::PhantomData<&'a ()> }

impl<'a> Ctx<'a> {
    // identity
    pub fn entity(&self) -> Entity { todo!() }
    pub fn find(&self, name: &str) -> Option<Entity> { todo!() }
    pub fn with_tag(&self, tag: &str) -> impl Iterator<Item = Entity> + '_ { std::iter::empty() }

    // components (typed, immediate read; writes are recorded)
    pub fn get<C: Component>(&self, e: Entity) -> Option<&C> { todo!() }
    pub fn set<C: Component>(&mut self, e: Entity, c: C) { todo!() }
    pub fn edit<C: Component>(&mut self, e: Entity, f: impl FnOnce(&mut C)) { todo!() }

    // lifetime
    pub fn spawn(&mut self) -> EntityCommands<'_> { todo!() }
    pub fn spawn_prefab(&mut self, name: &str) -> EntityCommands<'_> { todo!() }
    pub fn despawn(&mut self, e: Entity) { todo!() }

    // services
    pub fn time(&self) -> &Time { todo!() }
    pub fn input(&self) -> &Input { todo!() }
    pub fn spatial(&self) -> &Spatial { todo!() }          // raycast / move_character / overlap
    pub fn rng(&mut self) -> &mut Rng { todo!() }
    pub fn debug(&mut self) -> &mut DebugDraw { todo!() }   // text, lines, gizmos
    pub fn send<E: 'static + Send>(&mut self, e: E) { todo!() }

    /// FULL runtime control of the engine (section below).
    pub fn engine(&mut self) -> &mut EngineControl { todo!() }
}

// ---------------------------------------------------------- engine services ---------------------------------------------

pub struct Spatial;
pub struct RayHit { pub entity: Entity, pub t: f64, pub point: V3 }
pub struct MoveResult { pub pos: V3, pub touched: Vec<Entity> }
pub enum Shape { Capsule { radius: f64, height: f64 }, Cylinder { radius: f64, z0: f64, z1: f64 }, Box { half: V3 } }

impl Spatial {
    pub fn raycast(&self, origin: V3, dir: V3, max: f64, mask: LayerMask) -> Option<RayHit> { todo!() }
    pub fn ray_plane_z(&self, origin: V3, dir: V3, z: f64, max: f64) -> Option<V3> { todo!() }
    /// Horizontal push-out against colliders (what `SceneState::push_out` does today), sub-stepped.
    pub fn move_character(&self, shape: Shape, from: V3, delta: V3, mask: LayerMask) -> MoveResult { todo!() }
    pub fn overlap(&self, shape: Shape, at: V3, mask: LayerMask) -> Vec<Entity> { todo!() }
    pub fn footprint(&self, e: Entity) -> Option<f64> { todo!() }
}

// -------------------------------------------------------------- EngineControl --------------------------------------------

pub struct EngineControl;

impl EngineControl {
    pub fn scene(&mut self) -> SceneControl { todo!() }       // load / save / reload / merge / clear
    pub fn render(&mut self) -> RenderControl { todo!() }     // graph, passes, AOV, resolution, vsync, capture
    pub fn models(&mut self) -> ModelControl { todo!() }      // list / load / unload / swap, async TensorRT build
    pub fn assets(&mut self) -> AssetControl { todo!() }      // resident set, VRAM budget, preload
    pub fn time(&mut self) -> TimeControl { todo!() }         // pause, time scale, single-step, fixed dt
    pub fn window(&mut self) -> WindowControl { todo!() }     // size, fullscreen, cursor grab, title
    pub fn scripts(&mut self) -> ScriptControl { todo!() }    // reload, enable/disable, attach/detach at runtime
    pub fn stats(&self) -> &EngineStats { todo!() }           // per-pass GPU ms, frame ms, passes run/deferred, VRAM
    pub fn console(&mut self) -> &mut Console { todo!() }     // cvars + commands
    pub fn quit(&mut self) { todo!() }
}

impl RenderControl {
    pub fn graph(&mut self) -> GraphEdit { todo!() }
    pub fn set_pass_enabled(&mut self, pass: &str, on: bool) { todo!() }
    pub fn set(&mut self, path: &str, v: impl Into<Value>) { todo!() }   // e.g. "sprites.lod.scale", 0.8
    pub fn set_active_camera(&mut self, cam: Entity) { todo!() }
    pub fn set_aov(&mut self, aov: Aov) { todo!() }
    pub fn set_render_scale(&mut self, s: f32) { todo!() }
    pub fn request_frame(&mut self) { todo!() }                 // force a render even if nothing changed
    pub fn capture(&mut self, what: Aov) -> Pending<Image> { todo!() }
    pub fn super_resolution(&mut self) -> SuperResControl { todo!() }
}

impl ModelControl {
    pub fn list(&self) -> Vec<ModelInfo> { todo!() }
    pub fn load(&mut self, engine_file: &str) -> Pending<ModelRef> { todo!() }
    pub fn build_engine(&mut self, onnx: &str, opts: BuildOpts) -> Pending<ModelRef> { todo!() } // minutes: async job
    pub fn set_default(&mut self, m: ModelRef) { todo!() }
}

// Opaque placeholders so the sketch reads on its own.
pub struct Entity; pub struct Event; pub struct Time; pub struct Input; pub struct Rng; pub struct DebugDraw; pub struct Console;
pub struct EntityCommands<'a>(&'a ()); pub struct SceneControl; pub struct RenderControl; pub struct ModelControl;
pub struct AssetControl; pub struct TimeControl; pub struct WindowControl; pub struct ScriptControl; pub struct EngineStats;
pub struct GraphEdit; pub struct SuperResControl; pub struct ModelInfo; pub struct BuildOpts; pub struct Image; pub struct Value;
pub struct Pending<T>(std::marker::PhantomData<T>);
pub enum Aov { Beauty, Normal, Depth, Alpha, SpriteSlot, LodResolution, Stale, Overdraw }
pub struct ModelRef; pub struct LayerMask; pub type V3 = [f64; 3];
pub trait Component: 'static + Serialize + DeserializeOwned + Default {}
pub mod prelude { /* re-exports of everything above */ }
