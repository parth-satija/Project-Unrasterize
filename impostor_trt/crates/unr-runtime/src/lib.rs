//! The minimal engine (phase 4d): the world, the script host, input and time, scene load / save, and the requests scripts make of
//! the engine itself. It knows nothing about windows or the GPU: the app feeds it `Input` and a frame time, and acts on what `tick`
//! returns (`TickOut`: assets to make resident, mouse capture, a forced frame, quit).
//!
//! Frame (doc 00 section 4, the part that exists so far): `Engine::tick(dt, extents)` = clock -> `ScriptHost::frame` (scripts
//! record, one sync point after update, one after late update) -> engine requests -> input edges cleared.
//!
//! Owns: `Engine`, the scene file binding (`SceneBinding`) and the run-time editor tool that is attached to every world.
//! Must not depend on: the GPU or render crates. How far an asset reaches comes in through `unr_world::spatial::Extents`.
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;
use unr_scene::{AssetCatalog, SceneBinding, SceneLoader};
use unr_script::{EngineCmd, Event, GraphOp, Input, InputMap, ScriptHost, ScriptRegistry, Time};
use unr_world::components::{Camera, Environment, NeuralSprite, Scripts, Transient};
use unr_world::pose::{active_camera, root_of, world_pose};
use unr_world::spatial::Extents;
use unr_world::{Entity, Tree, World};

pub use unr_script;

/// How long an on-screen message stays (seconds).
pub const MESSAGE_SECONDS: f32 = 2.5;

/// What the app has to do after a tick.
#[derive(Debug, Default, PartialEq)]
pub struct TickOut {
    /// assets a script wants drawable (the app makes them resident)
    pub preload: Vec<String>,
    /// `Some(true)` = capture the mouse, `Some(false)` = release it (the last request of the tick)
    pub grab_cursor: Option<bool>,
    /// draw a frame even if nothing changed
    pub request_frame: bool,
    /// a script asked to shut down
    pub quit: bool,
}

/// What `Engine::save` did.
#[derive(Clone, Debug)]
pub struct SaveReport {
    /// the file written (always `.uscn`, even when the path asked for ended in `.json`)
    pub path: PathBuf,
    /// things that could not be written back to the file (the scene text is still saved)
    pub warnings: Vec<String>,
}

/// The path a scene is saved to: `.uscn`. A legacy `.json` name is turned into its `.uscn` sibling.
pub fn scene_save_path(path: &Path) -> PathBuf {
    match path.extension().and_then(|e| e.to_str()) {
        Some(e) if e.eq_ignore_ascii_case("uscn") => path.to_path_buf(),
        _ => path.with_extension(unr_scene::EXTENSION),
    }
}

/// The path a scene is loaded from: the file itself, or, when a `.uscn` does not exist yet but the old `.json` next to it does, that.
pub fn scene_load_path(path: &Path) -> PathBuf {
    if !path.exists() {
        let j = path.with_extension("json");
        if j.exists() {
            return j;
        }
    }
    path.to_path_buf()
}

/// The engine.
pub struct Engine {
    /// the entities, components and resources
    pub world: World,
    /// the scripts
    pub host: ScriptHost,
    /// what the app feeds in (keys, mouse); scripts read it through named actions
    pub input: Input,
    /// the clock
    pub time: Time,
    /// reads and writes scenes; holds the component registry
    pub loader: SceneLoader,
    /// the `.uscn` file the world was loaded from / last saved to: `save` edits it in place (comments and layout survive). `None`
    /// until a scene was loaded from `.uscn` or saved once (a legacy `.json` load has no file yet)
    pub file: Option<SceneBinding>,
    /// the loaded file has scatter generators that have not run yet (they need the assets' extents: `run_pending_generators`)
    pub pending_generators: bool,
    /// the debug view a script asked for and the app has not picked up yet (`take_aov_request`)
    aov_request: Option<String>,
    /// the render graph edits scripts recorded and the app has not applied yet (`take_graph_edit`), in order
    graph_ops: Vec<GraphOp>,
    msg: Option<(String, Instant)>,
    events: Vec<Event>,
    log: Vec<String>,
}

impl Engine {
    /// An engine with the built-in scripts and a fresh world: the player (with `FirstPersonController`) and its camera.
    pub fn new() -> Self {
        Self::with_registry(ScriptRegistry::with_builtins())
    }

    /// `new` with your own set of script types.
    pub fn with_registry(registry: ScriptRegistry) -> Self {
        let loader = SceneLoader::new();
        let world = loader.load_json("{}", "scene").map(|l| l.world).unwrap_or_default();
        let mut e = Self { world, host: ScriptHost::new(registry), input: Input::default(), time: Time::default(), loader, file: None, pending_generators: false, aov_request: None, graph_ops: Vec::new(), msg: None, events: Vec::new(), log: Vec::new() };
        e.attach_editor_tool();
        e
    }

    /// Rebinds the input actions from an `input.kdl`. `Ok(false)` = there is no such file. On an error the current bindings stay.
    pub fn load_input_map(&mut self, path: &Path) -> Result<bool> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        let map = InputMap::from_kdl(&text).map_err(|e| anyhow!("{}: {e}", path.display()))?;
        self.input.set_map(map);
        Ok(true)
    }

    // ---- the frame -----------------------------------------------------------------------------------------------------------

    /// One frame of `dt` seconds. `ext` says how far assets reach (the renderer's resident assets). Call after feeding `input`.
    pub fn tick(&mut self, dt: f64, ext: &dyn Extents) -> TickOut {
        self.time.advance(dt);
        let broadcast = std::mem::take(&mut self.events);
        let cmds = self.host.frame(&mut self.world, &self.input, &self.time, ext, &broadcast);
        self.input.end_frame();
        let mut out = TickOut::default();
        for c in cmds {
            match c {
                EngineCmd::Say(m) => self.say(m),
                EngineCmd::PreloadAsset(a) => {
                    if !out.preload.contains(&a) {
                        out.preload.push(a);
                    }
                }
                EngineCmd::GrabCursor(on) => out.grab_cursor = Some(on),
                EngineCmd::RequestFrame => out.request_frame = true,
                EngineCmd::Quit => out.quit = true,
                EngineCmd::SetAov(v) => self.aov_request = Some(v),
                EngineCmd::EditGraph(op) => self.graph_ops.push(op),
                EngineCmd::SetActiveCamera(_) => {} // applied by the host at the sync point
            }
        }
        self.log.extend(self.host.take_log());
        out
    }

    /// Sends a named signal to every script (`"reset_player"`). Delivered at the start of the next tick.
    pub fn send(&mut self, name: impl Into<String>) {
        self.events.push(Event::Custom(name.into()));
    }

    /// The debug view a script asked for with `set_aov` since the last call (the name as written; the renderer checks it). Only the
    /// last request counts. The runtime does not know what a view is: it only carries the request to the renderer.
    pub fn take_aov_request(&mut self) -> Option<String> {
        self.aov_request.take()
    }

    /// The render graph edits scripts recorded since the last call, in order. The renderer applies them as ONE batch (valid as a whole or
    /// not at all) and calls `reject_graph_edit` when it was not. The runtime does not know what a graph is: it only carries the edits.
    pub fn take_graph_edit(&mut self) -> Vec<GraphOp> {
        std::mem::take(&mut self.graph_ops)
    }

    /// Tells the scripts (an `Event::CommandRejected` at the start of the next tick) and the HUD that a batch of graph edits was rolled back.
    pub fn reject_graph_edit(&mut self, reason: impl Into<String>) {
        let reason = reason.into();
        self.say(format!("render graph edit rejected: {reason}"));
        self.events.push(Event::CommandRejected { script: "engine", command: "render().graph()".into(), reason });
    }

    /// Puts the player back at the start pose.
    pub fn reset_player(&mut self) {
        self.send("reset_player");
    }

    /// Shows a short message in the HUD.
    pub fn say(&mut self, m: impl Into<String>) {
        self.msg = Some((m.into(), Instant::now()));
    }

    /// The message to show now and how many seconds it has left.
    pub fn message(&self) -> Option<(&str, f32)> {
        let (m, t) = self.msg.as_ref()?;
        let left = MESSAGE_SECONDS - t.elapsed().as_secs_f32();
        (left > 0.0).then_some((m.as_str(), left))
    }

    /// Messages since the last call: scripts that failed to start, panics.
    pub fn take_log(&mut self) -> Vec<String> {
        std::mem::take(&mut self.log)
    }

    // ---- the world, as the app sees it ---------------------------------------------------------------------------------------

    /// The camera the renderer looks through.
    pub fn camera(&self) -> Option<Entity> {
        active_camera(&self.world)
    }

    /// Where the player body is and which way the camera looks (for the HUD): feet position of the camera's root entity, heading.
    pub fn view(&self) -> Option<([f64; 3], f64)> {
        let cam = self.camera()?;
        let pose = world_pose(&self.world, cam)?;
        let body = root_of(&self.world, cam);
        let pos = self.world.get::<unr_world::components::Transform>(body).map_or(pose.pos, |t| t.position);
        Some((pos, pose.yaw))
    }

    /// Vertical field of view of the active camera (degrees).
    pub fn fov_deg(&self) -> f64 {
        self.camera().and_then(|c| self.world.get::<Camera>(c)).map_or(Camera::default().fov_deg, |c| c.fov_deg)
    }

    /// Sets the field of view (only a real change is a write).
    pub fn set_fov_deg(&mut self, v: f64) {
        if let Some(c) = self.camera() {
            self.world.modify::<Camera>(c, |c| c.fov_deg = v);
        }
    }

    /// Ambient light and fog.
    pub fn environment(&self) -> Environment {
        self.world.resource::<Environment>().copied().unwrap_or_default()
    }

    /// Sets the ambient light (only a real change is a write).
    pub fn set_ambient(&mut self, v: f32) {
        self.world.modify_resource::<Environment>(|e| e.ambient = v);
    }

    /// Sets the fog density (only a real change is a write).
    pub fn set_fog(&mut self, v: f32) {
        self.world.modify_resource::<Environment>(|e| e.fog = v);
    }

    /// Number of placed objects (run-time entities such as the placement ghost do not count).
    pub fn object_count(&self) -> usize {
        self.world.query::<NeuralSprite>().filter(|(e, _)| !self.world.has::<Transient>(*e)).count()
    }

    /// Number of placed light blocks.
    pub fn light_count(&self) -> usize {
        self.world.query::<unr_world::components::Light>().filter(|(e, _)| !self.world.has::<Transient>(*e)).count()
    }

    /// Every asset a sprite entity uses, sorted, once each.
    pub fn assets_used(&self) -> Vec<String> {
        let mut v: Vec<String> = self.world.query::<NeuralSprite>().map(|(_, s)| s.asset.clone()).collect();
        v.sort();
        v.dedup();
        v
    }

    // ---- scenes --------------------------------------------------------------------------------------------------------------

    fn scene_has_script(&self, name: &str) -> bool {
        self.host.has(name) || self.world.query::<Scripts>().any(|(_, s)| s.0.iter().any(|x| x.name == name))
    }

    /// The editor tool is not part of any scene file: it is attached to a run-time entity of every world (unless the scene names a
    /// `BuilderTool` itself), so a save never writes it.
    fn attach_editor_tool(&mut self) {
        if self.scene_has_script("BuilderTool") || !self.host.registry.contains("BuilderTool") {
            return;
        }
        let e = self.world.spawn();
        self.world.insert(e, unr_world::components::Name("builder_tool".into()));
        self.world.insert(e, Transient);
        if let Err(m) = self.host.attach(&self.world, e, "BuilderTool", &Tree::new()) {
            self.log.push(m);
        }
    }

    /// Swaps in a whole new world (a loaded scene); returns the assets it needs. The version moves forward so a replaced world never
    /// looks unchanged to whoever watches it, the scripts of the old world are forgotten and the new ones start at the next tick.
    pub fn replace_world(&mut self, world: World) -> Vec<String> {
        let before = self.world.version();
        self.world = world;
        self.world.advance_version_to(before + 1);
        self.host.clear();
        self.attach_editor_tool();
        self.assets_used()
    }

    /// Saves the world as a `.uscn` scene (a `.json` path is turned into its `.uscn` sibling).
    ///
    /// Saving to the file the world came from edits that file's text in place: comments, layout and number spellings survive, only
    /// what changed is rewritten, entities without a `uid` get one. Saving anywhere else writes a new file for the whole world.
    pub fn save(&mut self, path: &Path) -> Result<SaveReport> {
        let path = scene_save_path(path);
        let same_file = self.file.as_ref().and_then(|b| b.path()).map_or(false, |p| p == path);
        let mut warnings = Vec::new();
        if same_file && path.exists() {
            let b = self.file.as_mut().expect("checked above");
            let rep = b.sync(&mut self.world, &self.loader.registry).map_err(|e| anyhow!("{e}"))?;
            warnings = rep.warnings;
            if rep.changed {
                std::fs::write(&path, b.text()).with_context(|| format!("writing {}", path.display()))?;
            }
        } else {
            let name = path.file_stem().map_or_else(|| "scene".to_string(), |s| s.to_string_lossy().into_owned());
            let b = self.loader.create(&self.world, &name, Some(path.clone())).map_err(|e| anyhow!("{e}"))?;
            std::fs::write(&path, b.text()).with_context(|| format!("writing {}", path.display()))?;
            self.file = Some(b);
        }
        Ok(SaveReport { path, warnings })
    }

    /// Replaces the scene with the one in `path` (`.uscn`; an old `.json` goes through the importer, and a missing `.uscn` falls back
    /// to the `.json` next to it). Returns the assets it needs, including those of its scatter generators, which have NOT run yet:
    /// make the assets resident, then call `run_pending_generators`.
    pub fn load(&mut self, path: &Path) -> Result<Vec<String>> {
        let path = scene_load_path(path);
        let loaded = self.loader.load_path(&path).map_err(|e| anyhow!("{e}"))?;
        let mut extra = loaded.binding.as_ref().map(|b| b.doc.generator_assets()).unwrap_or_default();
        let has_generators = loaded.binding.as_ref().map_or(false, |b| !b.doc.generators.is_empty());
        let mut names = self.replace_world(loaded.world);
        self.file = loaded.binding;
        self.pending_generators = has_generators;
        names.append(&mut extra);
        names.sort();
        names.dedup();
        Ok(names)
    }

    /// Runs the loaded scene's scatter generators (after `load`, once their assets are resident). Returns how many entities they made.
    pub fn run_pending_generators(&mut self, catalog: &dyn AssetCatalog) -> Result<usize> {
        if !std::mem::take(&mut self.pending_generators) {
            return Ok(0);
        }
        let Some(mut b) = self.file.take() else { return Ok(0) };
        let made = self.loader.run_generators(&mut b, &mut self.world, catalog);
        self.file = Some(b);
        made.map_err(|e| anyhow!("{e}"))
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unr_script::Key;
    use unr_world::components::{ActiveCamera, Name, Transform};
    use unr_world::spatial::DefaultExtents;

    fn player(e: &Engine) -> Entity {
        e.world.query::<Name>().find(|(_, n)| n.0 == "player").unwrap().0
    }

    #[test]
    fn a_fresh_engine_has_a_player_a_camera_and_the_editor_tool_and_walks_on_input() {
        let mut e = Engine::new();
        assert!(e.camera().is_some());
        let start = e.world.get::<Transform>(player(&e)).unwrap().position;
        e.tick(1.0 / 60.0, &DefaultExtents); // scripts start
        for _ in 0..60 {
            e.input.set_down(Key::W, true);
            e.tick(1.0 / 60.0, &DefaultExtents);
        }
        let now = e.world.get::<Transform>(player(&e)).unwrap().position;
        assert!((now[1] - start[1] - 3.2).abs() < 0.1, "about 3.2 m in a second: {now:?}");
        assert!(e.host.has("FirstPersonController") && e.host.has("BuilderTool"));
        assert!(e.take_log().is_empty());
    }

    #[test]
    fn input_kdl_rebinds_and_a_missing_or_broken_file_keeps_the_bindings() {
        let mut e = Engine::new();
        let path = std::env::temp_dir().join(format!("unr_input_{}.kdl", std::process::id()));
        std::fs::remove_file(&path).ok();
        assert!(!e.load_input_map(&path).unwrap());
        std::fs::write(&path, "input {\n  button \"jump\" \"Q\"\n}\n").unwrap();
        assert!(e.load_input_map(&path).unwrap());
        std::fs::write(&path, "input {\n  button \"jump\" \"Nope\"\n}\n").unwrap();
        assert!(e.load_input_map(&path).is_err());
        e.input.set_down(Key::Q, true);
        assert!(e.input.pressed("jump"));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn the_editor_tool_is_never_written_to_a_scene_file() {
        let mut e = Engine::new();
        e.tick(1.0 / 60.0, &DefaultExtents);
        let dir = std::env::temp_dir().join(format!("unr_runtime_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rep = e.save(&dir.join("s.json")).unwrap();
        assert_eq!(rep.path, dir.join("s.uscn"));
        let text = std::fs::read_to_string(&rep.path).unwrap();
        assert!(text.contains("FirstPersonController") && !text.contains("BuilderTool") && !text.contains("builder_tool"), "{text}");
        let mut e2 = Engine::new();
        e2.load(&rep.path).unwrap();
        assert!(e2.world.resource::<ActiveCamera>().is_some());
        assert_eq!(e2.object_count(), 0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn deleting_the_controller_leaves_an_engine_that_still_has_a_camera() {
        let mut e = Engine::new();
        let p = player(&e);
        e.world.remove::<Scripts>(p);
        e.host.clear();
        e.tick(1.0 / 60.0, &DefaultExtents);
        e.input.set_down(Key::W, true);
        e.tick(1.0 / 60.0, &DefaultExtents);
        assert!(e.camera().is_some(), "the camera is just an entity");
        assert_eq!(e.world.get::<Transform>(p).unwrap().position, [0.0, -7.0, 0.0], "nobody moves it");
    }

    #[test]
    fn world_settings_only_count_as_writes_when_they_change() {
        let mut e = Engine::new();
        let v = e.world.version();
        e.set_fov_deg(e.fov_deg());
        let env = e.environment();
        e.set_ambient(env.ambient);
        e.set_fog(env.fog);
        assert_eq!(e.world.version(), v);
        e.set_fov_deg(e.fov_deg() + 5.0);
        assert!(e.world.version() > v);
    }

    #[test]
    fn reset_player_goes_back_to_the_start_pose() {
        let mut e = Engine::new();
        e.tick(1.0 / 60.0, &DefaultExtents);
        for _ in 0..30 {
            e.input.set_down(Key::W, true);
            e.tick(1.0 / 60.0, &DefaultExtents);
        }
        e.input.set_down(Key::W, false);
        assert_ne!(e.world.get::<Transform>(player(&e)).unwrap().position, [0.0, -7.0, 0.0]);
        e.reset_player();
        e.tick(1.0 / 60.0, &DefaultExtents);
        assert_eq!(e.world.get::<Transform>(player(&e)).unwrap().position, [0.0, -7.0, 0.0]);
    }
}
