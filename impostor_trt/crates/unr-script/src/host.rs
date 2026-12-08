//! The script host: the registry of script types, the live script instances, and the frame loop that runs their callbacks and applies
//! what they recorded (doc 04 sections 3, 6, 8).
//!
//! Panics: every callback runs under `catch_unwind`; a script that panics is switched off (its instance is kept but never called
//! again) and the panic is written to the host's log. That only works with `panic = "unwind"` in the release profile.
use crate::behavior::{Behavior, DynBehavior};
use crate::ctx::{Commands, Ctx, EngineCmd, Event, Op, Time};
use crate::input::Input;
use crate::params;
use std::collections::{HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use unr_world::components::{ActiveCamera, Camera, Scripts};
use unr_world::spatial::{Extents, Spatial};
use unr_world::{Entity, Tree, World};

type Make = Box<dyn Fn(&Tree) -> Result<Box<dyn DynBehavior>, String>>;

struct Entry {
    name: &'static str,
    order: i32,
    fixed_hz: Option<f32>,
    make: Make,
}

/// The script types a scene may name.
#[derive(Default)]
pub struct ScriptRegistry {
    entries: Vec<Entry>,
}

impl ScriptRegistry {
    /// An empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// A registry with the built-in scripts (`FirstPersonController`, `BuilderTool`, `IjklMover`).
    pub fn with_builtins() -> Self {
        let mut r = Self::new();
        crate::first_person::register(&mut r);
        crate::builder::register(&mut r);
        crate::ijkl_mover::register(&mut r);
        r
    }

    /// Registers a script type. Panics when the name is already taken: a duplicate name is a startup error.
    pub fn add<B: Behavior>(&mut self) -> &mut Self {
        assert!(!self.contains(B::NAME), "script \"{}\" is registered twice", B::NAME);
        self.entries.push(Entry {
            name: B::NAME,
            order: B::ORDER,
            fixed_hz: B::FIXED_HZ,
            make: Box::new(|t| {
                let p = params::from_tree::<B::Params>(t).map_err(|e| format!("Script \"{}\": {e}", B::NAME))?;
                Ok(Box::new(B::new(p)) as Box<dyn DynBehavior>)
            }),
        });
        self
    }

    /// Is a script of this name registered?
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// Checks a `Script` node's parameters without running anything (`scene validate`).
    pub fn validate(&self, name: &str, params: &Tree) -> Result<(), String> {
        let e = self.entries.iter().find(|e| e.name == name).ok_or_else(|| format!("Script \"{name}\" is not registered (known: {})", self.entries.iter().map(|e| e.name).collect::<Vec<_>>().join(", ")))?;
        (e.make)(params).map(|_| ())
    }
}

struct Instance {
    entity: Entity,
    name: &'static str,
    reg: usize,
    order: i32,
    fixed_dt: Option<f64>,
    accum: f64,
    b: Box<dyn DynBehavior>,
    started: bool,
    failed: bool,
}

enum Phase<'e> {
    Start,
    Update,
    Fixed,
    Late,
    Event(&'e Event),
}

/// Runs scripts.
pub struct ScriptHost {
    /// the script types
    pub registry: ScriptRegistry,
    inst: Vec<Instance>,
    scanned: HashSet<Entity>,
    scan_version: Option<u64>,
    pending: Vec<(usize, Event)>,
    log: Vec<String>,
}

fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into())
}

#[allow(clippy::too_many_arguments)]
fn invoke(inst: &mut Instance, idx: usize, w: &World, ext: &dyn Extents, input: &Input, time: &Time, cmds: &mut Commands, log: &mut Vec<String>, f: impl FnOnce(&mut dyn DynBehavior, &mut Ctx<'_>)) {
    if inst.failed {
        return;
    }
    let mut ctx = Ctx { world: w, spatial: Spatial::new(w, ext), input, time, me: inst.entity, idx, cmds };
    let b = &mut inst.b;
    if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(&mut **b, &mut ctx))) {
        inst.failed = true;
        log.push(format!("script \"{}\" panicked and was switched off: {}", inst.name, panic_text(p)));
    }
}

impl ScriptHost {
    /// A host with these script types.
    pub fn new(registry: ScriptRegistry) -> Self {
        Self { registry, inst: Vec::new(), scanned: HashSet::new(), scan_version: None, pending: Vec::new(), log: Vec::new() }
    }

    /// Forgets every instance (the world was replaced). Scripts of the new world are created at the next frame.
    pub fn clear(&mut self) {
        self.inst.clear();
        self.scanned.clear();
        self.scan_version = None;
        self.pending.clear();
    }

    /// Is a script of this name running (or about to)?
    pub fn has(&self, name: &str) -> bool {
        self.inst.iter().any(|i| i.name == name)
    }

    /// Messages since the last call: scripts that failed to start, panics.
    pub fn take_log(&mut self) -> Vec<String> {
        std::mem::take(&mut self.log)
    }

    fn make(&self, e: Entity, name: &str, params: &Tree) -> Result<Instance, String> {
        let ri = self.registry.entries.iter().position(|x| x.name == name).ok_or_else(|| format!("Script \"{name}\" is not registered, so it does not run"))?;
        let en = &self.registry.entries[ri];
        let b = (en.make)(params)?;
        Ok(Instance { entity: e, name: en.name, reg: ri, order: en.order, fixed_dt: en.fixed_hz.map(|h| 1.0 / h as f64), accum: 0.0, b, started: false, failed: false })
    }

    fn resort(&mut self, world: &World) {
        let pos: HashMap<Entity, usize> = world.entities().iter().enumerate().map(|(i, e)| (*e, i)).collect();
        self.inst.sort_by_key(|i| (i.order, i.reg, pos.get(&i.entity).copied().unwrap_or(usize::MAX)));
    }

    /// Attaches a script to an entity at run time (not written to the scene file).
    pub fn attach(&mut self, world: &World, e: Entity, name: &str, params: &Tree) -> Result<(), String> {
        let i = self.make(e, name, params)?;
        self.inst.push(i);
        self.resort(world);
        Ok(())
    }

    /// Creates the scripts of entities that appeared since the last frame.
    fn sync(&mut self, world: &World) {
        if self.scan_version == Some(world.version()) {
            return;
        }
        self.scan_version = Some(world.version());
        let mut added = false;
        for &e in world.entities() {
            if !self.scanned.insert(e) {
                continue;
            }
            let Some(s) = world.get::<Scripts>(e) else { continue };
            for sd in &s.0 {
                match self.make(e, &sd.name, &sd.params) {
                    Ok(i) => {
                        self.inst.push(i);
                        added = true;
                    }
                    Err(m) => self.log.push(m),
                }
            }
        }
        if added {
            self.resort(world);
        }
    }

    fn dispatch(&mut self, w: &World, input: &Input, time: &Time, ext: &dyn Extents, phase: &Phase<'_>, cmds: &mut Commands) {
        for i in 0..self.inst.len() {
            let inst = &mut self.inst[i];
            if inst.failed {
                continue;
            }
            match phase {
                Phase::Start => {
                    if inst.started {
                        continue;
                    }
                    inst.started = true;
                    invoke(inst, i, w, ext, input, time, cmds, &mut self.log, |b, c| b.on_start(c));
                }
                Phase::Update if inst.started => invoke(inst, i, w, ext, input, time, cmds, &mut self.log, |b, c| b.on_update(c)),
                Phase::Late if inst.started => invoke(inst, i, w, ext, input, time, cmds, &mut self.log, |b, c| b.on_late_update(c)),
                Phase::Event(ev) if inst.started => invoke(inst, i, w, ext, input, time, cmds, &mut self.log, |b, c| b.on_event(c, ev)),
                Phase::Fixed if inst.started => {
                    if let Some(step) = inst.fixed_dt {
                        inst.accum += time.dt;
                        let t = Time { dt: step, elapsed: time.elapsed, frame: time.frame };
                        let mut n = 0;
                        while inst.accum >= step && n < 8 {
                            invoke(inst, i, w, ext, input, &t, cmds, &mut self.log, |b, c| b.on_fixed_update(c));
                            inst.accum -= step;
                            n += 1;
                        }
                        if n == 8 {
                            inst.accum = 0.0;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// The sync point: applies the recorded writes in order, hands engine requests to `out`, then delivers the events that came out
    /// of it (a few rounds at most) and applies what those callbacks recorded.
    fn finish(&mut self, world: &mut World, cmds: Commands, input: &Input, time: &Time, ext: &dyn Extents, out: &mut Vec<EngineCmd>) {
        let mut cmds = cmds;
        for round in 0..5 {
            let mut events: Vec<(usize, Event)> = std::mem::take(&mut self.pending);
            for (idx, op) in cmds.ops.drain(..) {
                match op {
                    Op::World(f) => f(world),
                    Op::Spawn { tag, build } => {
                        let e = world.spawn();
                        build(world, e);
                        if let Some(t) = tag {
                            events.push((idx, Event::Spawned { tag: t, entity: e }));
                        }
                    }
                    Op::Engine(EngineCmd::SetActiveCamera(e)) => {
                        if world.is_alive(e) && world.has::<Camera>(e) {
                            if world.resource::<ActiveCamera>().map(|a| a.0) != Some(e) {
                                world.insert_resource(ActiveCamera(e));
                            }
                        } else if let Some(i) = self.inst.get(idx) {
                            events.push((idx, Event::CommandRejected { script: i.name, command: "set_active_camera".into(), reason: "the entity is gone or has no Camera".into() }));
                        }
                    }
                    Op::Engine(c) => out.push(c),
                }
            }
            if events.is_empty() {
                return;
            }
            if round == 4 {
                self.log.push("events keep causing events; the rest was dropped".into());
                return;
            }
            cmds = Commands::default();
            let w: &World = &*world;
            for (idx, ev) in events {
                if let Some(inst) = self.inst.get_mut(idx) {
                    invoke(inst, idx, w, ext, input, time, &mut cmds, &mut self.log, |b, c| b.on_event(c, &ev));
                }
            }
        }
    }

    /// One frame: reaps scripts of despawned entities, creates new ones, then `on_start`, broadcast events, `on_update` +
    /// `on_fixed_update` (one sync point), `on_late_update` (a second one). Returns the requests for the engine itself.
    pub fn frame(&mut self, world: &mut World, input: &Input, time: &Time, ext: &dyn Extents, broadcast: &[Event]) -> Vec<EngineCmd> {
        let mut out = Vec::new();
        // scripts of entities that are gone
        if self.inst.iter().any(|i| !world.is_alive(i.entity)) {
            let mut c = Commands::default();
            for i in 0..self.inst.len() {
                if !world.is_alive(self.inst[i].entity) && self.inst[i].started {
                    let inst = &mut self.inst[i];
                    invoke(inst, i, &*world, ext, input, time, &mut c, &mut self.log, |b, cx| b.on_destroy(cx));
                }
            }
            self.finish(world, c, input, time, ext, &mut out);
            self.inst.retain(|i| world.is_alive(i.entity));
        }
        self.sync(world);
        let mut c = Commands::default();
        self.dispatch(&*world, input, time, ext, &Phase::Start, &mut c);
        for ev in broadcast {
            self.dispatch(&*world, input, time, ext, &Phase::Event(ev), &mut c);
        }
        self.finish(world, c, input, time, ext, &mut out);
        let mut c = Commands::default();
        self.dispatch(&*world, input, time, ext, &Phase::Update, &mut c);
        self.dispatch(&*world, input, time, ext, &Phase::Fixed, &mut c);
        self.finish(world, c, input, time, ext, &mut out);
        let mut c = Commands::default();
        self.dispatch(&*world, input, time, ext, &Phase::Late, &mut c);
        self.finish(world, c, input, time, ext, &mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use std::cell::RefCell;
    use unr_world::components::{Name, ScriptData, Transform};
    use unr_world::spatial::DefaultExtents;

    thread_local! { static TRACE: RefCell<Vec<String>> = RefCell::new(Vec::new()); }
    fn trace(s: &str) {
        TRACE.with(|t| t.borrow_mut().push(s.to_string()));
    }

    #[derive(Serialize, Deserialize, Default)]
    #[serde(default, deny_unknown_fields)]
    struct P {
        tag: String,
    }

    struct Early(String);
    impl Behavior for Early {
        type Params = P;
        const NAME: &'static str = "Early";
        const ORDER: i32 = -1;
        fn new(p: P) -> Self {
            Early(p.tag)
        }
        fn on_start(&mut self, _c: &mut Ctx<'_>) {
            trace(&format!("start {}", self.0));
        }
        fn on_update(&mut self, c: &mut Ctx<'_>) {
            trace(&format!("update {}", self.0));
            let me = c.entity();
            c.edit::<Transform>(me, |t| t.position[0] += 1.0);
        }
        fn on_late_update(&mut self, c: &mut Ctx<'_>) {
            let x = c.get::<Transform>(c.entity()).map_or(-1.0, |t| t.position[0]);
            trace(&format!("late {} sees x={x}", self.0));
        }
    }

    struct Late(String);
    impl Behavior for Late {
        type Params = P;
        const NAME: &'static str = "Late";
        fn new(p: P) -> Self {
            Late(p.tag)
        }
        fn on_update(&mut self, c: &mut Ctx<'_>) {
            let x = c.get::<Transform>(c.entity()).map_or(-1.0, |t| t.position[0]);
            trace(&format!("update {} sees x={x}", self.0));
            if self.0 == "boom" {
                panic!("on purpose");
            }
        }
    }

    fn world_with(scripts: &[(&str, &str)]) -> World {
        let mut w = World::new();
        for (i, (script, tag)) in scripts.iter().enumerate() {
            let e = w.spawn();
            w.insert(e, Name(format!("e{i}")));
            w.insert(e, Transform::default());
            let params = Tree::new().prop("tag", *tag);
            w.insert(e, Scripts(vec![ScriptData { name: script.to_string(), params }]));
        }
        w
    }

    fn host() -> ScriptHost {
        let mut r = ScriptRegistry::new();
        r.add::<Early>().add::<Late>();
        ScriptHost::new(r)
    }

    #[test]
    fn order_reads_see_frame_start_and_writes_land_at_the_sync_point() {
        TRACE.with(|t| t.borrow_mut().clear());
        let mut w = world_with(&[("Late", "b"), ("Early", "a")]);
        let mut h = host();
        let (input, mut time) = (Input::default(), Time::default());
        time.advance(0.1);
        h.frame(&mut w, &input, &time, &DefaultExtents, &[]);
        let t = TRACE.with(|t| t.borrow().clone());
        // ORDER -1 first, even though its entity comes second; the Late script (entity 0) does not see the Early script's write
        // (they touch different entities here, so it sees 0), and late_update sees the applied write
        assert_eq!(t, ["start a", "update a", "update b sees x=0", "late a sees x=1"]);
    }

    #[test]
    fn a_panicking_script_is_switched_off_and_the_rest_keep_running() {
        TRACE.with(|t| t.borrow_mut().clear());
        let mut w = world_with(&[("Late", "boom"), ("Early", "a")]);
        let mut h = host();
        let (input, mut time) = (Input::default(), Time::default());
        time.advance(0.1);
        h.frame(&mut w, &input, &time, &DefaultExtents, &[]);
        h.frame(&mut w, &input, &time, &DefaultExtents, &[]);
        let log = h.take_log();
        assert_eq!(log.len(), 1, "{log:?}");
        assert!(log[0].contains("Late") && log[0].contains("on purpose"));
        let updates = TRACE.with(|t| t.borrow().iter().filter(|s| s.starts_with("update a")).count());
        assert_eq!(updates, 2);
    }

    #[test]
    fn unknown_scripts_and_typos_are_logged_not_fatal() {
        let mut w = world_with(&[("Nope", "x")]);
        let e = w.spawn();
        w.insert(e, Scripts(vec![ScriptData { name: "Early".into(), params: Tree::new().prop("tga", "x") }]));
        let mut h = host();
        let (input, mut time) = (Input::default(), Time::default());
        time.advance(0.1);
        h.frame(&mut w, &input, &time, &DefaultExtents, &[]);
        let log = h.take_log();
        assert_eq!(log.len(), 2, "{log:?}");
        assert!(log.iter().any(|l| l.contains("not registered")) && log.iter().any(|l| l.contains("tga")));
        assert!(h.registry.validate("Early", &Tree::new().prop("tga", "x")).is_err());
    }
}
