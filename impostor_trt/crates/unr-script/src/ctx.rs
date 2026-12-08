//! `Ctx`: what a script can reach (doc 04 section 4). Reads are immediate and see the world as it was at the start of the phase;
//! every write is RECORDED in a command buffer and applied at a sync point, so a half-applied world never reaches the renderer and
//! the order of writes is deterministic.
use crate::input::Input;
use unr_world::components::{Name, Tags};
use unr_world::pose::{world_pose, Pose};
use unr_world::spatial::Spatial;
use unr_world::{Component, Entity, World};

/// Frame timing.
#[derive(Clone, Copy, Debug, Default)]
pub struct Time {
    pub(crate) dt: f64,
    pub(crate) elapsed: f64,
    pub(crate) frame: u64,
}

impl Time {
    /// Seconds since the previous frame (the fixed step inside `on_fixed_update`).
    pub fn dt(&self) -> f64 {
        self.dt
    }
    /// Seconds since the engine started.
    pub fn elapsed(&self) -> f64 {
        self.elapsed
    }
    /// Frames run so far.
    pub fn frame(&self) -> u64 {
        self.frame
    }
    /// Moves the clock on by one frame of `dt` seconds.
    pub fn advance(&mut self, dt: f64) {
        self.dt = dt;
        self.elapsed += dt;
        self.frame += 1;
    }
}

/// Something that happened, delivered to `Behavior::on_event`.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// an entity a script asked for with `spawn_with(Some(tag), ..)` now exists
    Spawned {
        /// the tag the script gave
        tag: &'static str,
        /// the new entity
        entity: Entity,
    },
    /// a recorded engine command was invalid and dropped
    CommandRejected {
        /// the script that issued it
        script: &'static str,
        /// what it was
        command: String,
        /// why not
        reason: String,
    },
    /// a named signal from the app or another script (`"reset_player"`)
    Custom(String),
}

/// A request to the engine itself (applied by the runtime at the sync point).
#[derive(Clone, Debug, PartialEq)]
pub enum EngineCmd {
    /// render through this camera entity (validated at the sync point)
    SetActiveCamera(Entity),
    /// draw a frame even if nothing changed
    RequestFrame,
    /// make this asset resident (VRAM)
    PreloadAsset(String),
    /// show a short message in the HUD
    Say(String),
    /// capture / release the mouse
    GrabCursor(bool),
    /// show this debug view of the scene (`"lod"`, `"overdraw"`, ...; `"beauty"` = the normal picture). The name is checked by the
    /// renderer, which says so on the HUD when it is not a view it knows
    SetAov(String),
    /// shut down
    Quit,
}

pub(crate) enum Op {
    World(Box<dyn FnOnce(&mut World)>),
    Spawn { tag: Option<&'static str>, build: Box<dyn FnOnce(&mut World, Entity)> },
    Engine(EngineCmd),
}

/// The recorded writes of one phase, each with the index of the script instance that issued it.
#[derive(Default)]
pub struct Commands {
    pub(crate) ops: Vec<(usize, Op)>,
}

/// The view a script gets of the engine during one callback.
pub struct Ctx<'a> {
    pub(crate) world: &'a World,
    pub(crate) spatial: Spatial<'a>,
    pub(crate) input: &'a Input,
    pub(crate) time: &'a Time,
    pub(crate) me: Entity,
    pub(crate) idx: usize,
    pub(crate) cmds: &'a mut Commands,
}

impl<'a> Ctx<'a> {
    fn push(&mut self, op: Op) {
        self.cmds.ops.push((self.idx, op));
    }

    // ---- identity / lookup ---------------------------------------------------------------------------------------------------

    /// The entity this script is attached to.
    pub fn entity(&self) -> Entity {
        self.me
    }

    /// The whole world, read only.
    pub fn world(&self) -> &'a World {
        self.world
    }

    /// The first entity called `name`.
    pub fn find(&self, name: &str) -> Option<Entity> {
        self.world.query::<Name>().find(|(_, n)| n.0 == name).map(|(e, _)| e)
    }

    /// The entities carrying `tag`, in spawn order.
    pub fn with_tag<'b>(&'b self, tag: &'b str) -> impl Iterator<Item = Entity> + 'b {
        self.world.query::<Tags>().filter(move |(_, t)| t.0.iter().any(|x| x == tag)).map(|(e, _)| e)
    }

    // ---- components and resources --------------------------------------------------------------------------------------------

    /// Reads a component (immediate; the reference stays valid while you record writes).
    pub fn get<C: Component>(&self, e: Entity) -> Option<&'a C> {
        self.world.get::<C>(e)
    }

    /// Reads a resource.
    pub fn resource<R: Component>(&self) -> Option<&'a R> {
        self.world.resource::<R>()
    }

    /// Records: put `c` on `e` (nothing happens, and nothing counts as a change, when it already has exactly this value).
    pub fn set<C: Component + PartialEq>(&mut self, e: Entity, c: C) {
        self.push(Op::World(Box::new(move |w| {
            if w.get::<C>(e) != Some(&c) {
                w.insert(e, c);
            }
        })));
    }

    /// Records: change the component of `e` with `f` (only a real change counts as a write; no component, no effect).
    pub fn edit<C: Component + Clone + PartialEq>(&mut self, e: Entity, f: impl FnOnce(&mut C) + 'static) {
        self.push(Op::World(Box::new(move |w| {
            w.modify::<C>(e, f);
        })));
    }

    /// Records: take the component off `e`.
    pub fn remove<C: Component>(&mut self, e: Entity) {
        self.push(Op::World(Box::new(move |w| {
            w.remove::<C>(e);
        })));
    }

    /// Records: store the resource only if there is none yet.
    pub fn init_resource<R: Component>(&mut self, r: R) {
        self.push(Op::World(Box::new(move |w| {
            if w.resource::<R>().is_none() {
                w.insert_resource(r);
            }
        })));
    }

    /// Records: change the resource with `f` (only a real change counts as a write).
    pub fn edit_resource<R: Component + Clone + PartialEq>(&mut self, f: impl FnOnce(&mut R) + 'static) {
        self.push(Op::World(Box::new(move |w| {
            w.modify_resource::<R>(f);
        })));
    }

    /// Records: run any edit of the world at the sync point (the escape hatch: `legacy::object_entity`, scatter, ...).
    pub fn apply(&mut self, f: impl FnOnce(&mut World) + 'static) {
        self.push(Op::World(Box::new(f)));
    }

    // ---- lifetime ------------------------------------------------------------------------------------------------------------

    /// Records: create an entity and fill it with `build`. With a `tag`, the script gets `Event::Spawned { tag, entity }` right after
    /// the sync point (the entity does not exist yet inside this callback).
    pub fn spawn_with(&mut self, tag: Option<&'static str>, build: impl FnOnce(&mut World, Entity) + 'static) {
        self.push(Op::Spawn { tag, build: Box::new(build) });
    }

    /// Records: remove an entity and its children.
    pub fn despawn(&mut self, e: Entity) {
        self.push(Op::World(Box::new(move |w| {
            w.despawn(e);
        })));
    }

    // ---- services ------------------------------------------------------------------------------------------------------------

    /// Frame timing.
    pub fn time(&self) -> &'a Time {
        self.time
    }

    /// Input state.
    pub fn input(&self) -> &'a Input {
        self.input
    }

    /// Spatial queries: `raycast`, `ray_plane_z`, `move_character`, `overlap`.
    pub fn spatial(&self) -> Spatial<'a> {
        self.spatial
    }

    /// The camera the renderer looks through: the `ActiveCamera` if it is alive, else the first camera entity.
    pub fn active_camera(&self) -> Option<Entity> {
        unr_world::pose::active_camera(self.world)
    }

    /// World pose of the active camera.
    pub fn camera_pose(&self) -> Option<Pose> {
        world_pose(self.world, self.active_camera()?)
    }

    /// Requests to the engine (recorded).
    pub fn engine(&mut self) -> EngineControl<'_> {
        EngineControl { cmds: &mut *self.cmds, idx: self.idx }
    }
}

/// Engine control (the part of doc 04 section 5 that exists so far).
pub struct EngineControl<'c> {
    cmds: &'c mut Commands,
    idx: usize,
}

impl EngineControl<'_> {
    fn cmd(&mut self, c: EngineCmd) {
        self.cmds.ops.push((self.idx, Op::Engine(c)));
    }

    fn reborrow(&mut self) -> EngineControl<'_> {
        EngineControl { cmds: &mut *self.cmds, idx: self.idx }
    }

    /// Rendering.
    pub fn render(&mut self) -> RenderControl<'_> {
        RenderControl { e: self.reborrow() }
    }

    /// The window.
    pub fn window(&mut self) -> WindowControl<'_> {
        WindowControl { e: self.reborrow() }
    }

    /// Assets.
    pub fn assets(&mut self) -> AssetControl<'_> {
        AssetControl { e: self.reborrow() }
    }

    /// Shows a short message in the HUD.
    pub fn say(&mut self, msg: impl Into<String>) {
        self.cmd(EngineCmd::Say(msg.into()));
    }

    /// Shuts the app down.
    pub fn quit(&mut self) {
        self.cmd(EngineCmd::Quit);
    }
}

/// `engine().render()`
pub struct RenderControl<'c> {
    e: EngineControl<'c>,
}

impl RenderControl<'_> {
    /// Renders through this camera from the next frame (rejected with `Event::CommandRejected` if it has no `Camera`).
    pub fn set_active_camera(&mut self, cam: Entity) {
        self.e.cmd(EngineCmd::SetActiveCamera(cam));
    }

    /// Draws a frame even if nothing changed.
    pub fn request_frame(&mut self) {
        self.e.cmd(EngineCmd::RequestFrame);
    }

    /// Shows a debug view of the scene: `"lod"` (network resolution), `"stale"` (sprites re-rendered this frame), `"slot"`
    /// (sprite cache slots), `"overdraw"`; `"beauty"` goes back to the normal picture.
    pub fn set_aov(&mut self, view: impl Into<String>) {
        self.e.cmd(EngineCmd::SetAov(view.into()));
    }
}

/// `engine().window()`
pub struct WindowControl<'c> {
    e: EngineControl<'c>,
}

impl WindowControl<'_> {
    /// Captures or releases the mouse.
    pub fn grab_cursor(&mut self, on: bool) {
        self.e.cmd(EngineCmd::GrabCursor(on));
    }
}

/// `engine().assets()`
pub struct AssetControl<'c> {
    e: EngineControl<'c>,
}

impl AssetControl<'_> {
    /// Makes an asset resident so it can be drawn.
    pub fn preload(&mut self, asset: impl Into<String>) {
        self.e.cmd(EngineCmd::PreloadAsset(asset.into()));
    }
}
