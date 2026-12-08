//! The legacy `scene.json` document (objects, light blocks, one player, camera and environment numbers) and its translation to and
//! from entities. Kept so existing scene files load and save unchanged.
use crate::components::{ActiveCamera, Camera, Children, Collider, Environment, Light, Name, NeuralSprite, Parent, Scripts, Transform};
use crate::{Entity, World};
use serde::{Deserialize, Serialize};
use unr_math::geom::V3;

pub const EYE_HEIGHT: f64 = 1.7;
pub const PLAYER_RADIUS: f64 = 0.3;
pub const PLAYER_HEIGHT: f64 = 1.8;
/// edge length of a light block in metres
pub const LIGHT_SIZE: f64 = 0.4;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Placed {
    pub asset: String,
    /// world position of the asset's local origin (the object is stood on the floor when placed)
    pub pos: V3,
    /// rotation about Z, radians
    pub yaw: f64,
    /// metres per R
    pub scale: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LightBlock {
    /// centre of the cube
    pub pos: V3,
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
}

/// The first-person player of the old file format: a vertical capsule (circle in plan) with an eye 1.7 m above the feet.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Player {
    /// feet
    pub pos: V3,
    /// radians, 0 = looking along +X, counter-clockwise
    pub yaw: f64,
    pub pitch: f64,
    #[serde(skip)]
    pub vz: f64,
    #[serde(skip)]
    pub on_ground: bool,
}

impl Default for Player {
    fn default() -> Self {
        Self { pos: [0.0, -7.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, pitch: 0.0, vz: 0.0, on_ground: true }
    }
}

/// What is saved to the scene file.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Scene {
    pub objects: Vec<Placed>,
    pub lights: Vec<LightBlock>,
    pub player: Player,
    pub fov_deg: f64,
    /// 1 = the assets as trained, lower = darker (night), light blocks add on top
    pub ambient: f32,
    pub fog: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self { objects: Vec::new(), lights: Vec::new(), player: Player::default(), fov_deg: 75.0, ambient: 1.0, fog: 0.008 }
    }
}

/// An object placed by the editor (the placement tool, populate). Named after its asset; names are made unique when a scene file
/// is saved.
pub fn object_entity(world: &mut World, p: &Placed) -> Entity {
    object_entity_named(world, p, &p.asset)
}

/// `object_entity` with an explicit name (the `scene.json` importer names them `obj_<i>`).
pub fn object_entity_named(world: &mut World, p: &Placed, name: &str) -> Entity {
    let e = world.spawn();
    world.insert(e, Name(name.to_string()));
    world.insert(e, Transform { position: p.pos, yaw: p.yaw, pitch: 0.0, scale: p.scale });
    world.insert(e, NeuralSprite { asset: p.asset.clone() });
    world.insert(e, Collider::FromAssetBounds);
    e
}

/// A light block placed by the editor.
pub fn light_entity(world: &mut World, l: &LightBlock) -> Entity {
    light_entity_named(world, l, "light")
}

/// `light_entity` with an explicit name (the importer names them `light_<i>`).
pub fn light_entity_named(world: &mut World, l: &LightBlock, name: &str) -> Entity {
    let e = world.spawn();
    world.insert(e, Name(name.to_string()));
    world.insert(e, Transform::at(l.pos));
    world.insert(e, Light { size: LIGHT_SIZE, color: l.color, intensity: l.intensity, range: l.range });
    e
}

/// The player body with its eye-height camera child, plus the environment resource. The body carries no script here: the caller
/// attaches `FirstPersonController` (the importer writes it into the scene, the app adds it to a fresh world).
pub fn spawn_rig(world: &mut World, player: &Player, fov_deg: f64, env: Environment) -> (Entity, Entity) {
    let body = world.spawn();
    world.insert(body, Name("player".into()));
    world.insert(body, Transform { position: player.pos, yaw: player.yaw, pitch: 0.0, scale: 1.0 });
    world.insert(body, Collider::Capsule { radius: PLAYER_RADIUS, height: PLAYER_HEIGHT });
    let cam = world.spawn();
    world.insert(cam, Name("main_camera".into()));
    world.insert(cam, Transform { position: [0.0, 0.0, EYE_HEIGHT], yaw: 0.0, pitch: player.pitch, scale: 1.0 });
    world.insert(cam, Camera { fov_deg, ..Camera::default() });
    world.set_parent(cam, body);
    world.insert_resource(ActiveCamera(cam));
    world.insert_resource(env);
    (body, cam)
}

/// Builds a fresh world from a legacy scene: rig first, then objects (`obj_<i>`), then light blocks (`light_<i>`), each in file order.
pub fn import(scene: &Scene) -> World {
    let mut w = World::new();
    spawn_rig(&mut w, &scene.player, scene.fov_deg, Environment { ambient: scene.ambient, fog: scene.fog });
    for (i, p) in scene.objects.iter().enumerate() {
        object_entity_named(&mut w, p, &format!("obj_{i}"));
    }
    for (i, l) in scene.lights.iter().enumerate() {
        light_entity_named(&mut w, l, &format!("light_{i}"));
    }
    w
}

fn named(w: &World, n: &str) -> Option<Entity> {
    w.query::<Name>().find(|(_, x)| x.0 == n).map(|(e, _)| e)
}

/// Settles what a world that came from a scene FILE needs to be drawn: finds the body (the entity called `player`, else one carrying
/// a `FirstPersonController` script) and its camera (a child with a `Camera`, else the entity called `main_camera`, else any
/// `Camera`), hangs the camera on the body when both exist, records the camera as the `ActiveCamera` (unless a live one is already
/// set) and makes sure there is an `Environment`. Creates nothing but the environment. Returns true when both a body and a camera
/// were found.
pub fn adopt_rig(world: &mut World) -> bool {
    let body = named(world, "player").or_else(|| world.query::<Scripts>().find(|(_, s)| s.0.iter().any(|x| x.name == "FirstPersonController")).map(|(e, _)| e));
    let cam = body.and_then(|b| {
        let kids: Vec<Entity> = world.get::<Children>(b).map(|c| c.0.clone()).unwrap_or_default();
        kids.into_iter().find(|k| world.has::<Camera>(*k))
    });
    let cam = cam.or_else(|| named(world, "main_camera").filter(|e| world.has::<Camera>(*e))).or_else(|| world.query::<Camera>().next().map(|(e, _)| e));
    if let (Some(b), Some(c)) = (body, cam) {
        if world.get::<Parent>(c).map(|p| p.0) != Some(b) {
            world.set_parent(c, b);
        }
    }
    if let Some(c) = cam {
        let live = world.resource::<ActiveCamera>().map_or(false, |a| world.is_alive(a.0) && world.has::<Camera>(a.0));
        if !live {
            world.insert_resource(ActiveCamera(c));
        }
    }
    if world.resource::<Environment>().is_none() {
        world.insert_resource(Environment::default());
    }
    body.is_some() && cam.is_some()
}

/// The app's convenience for a scene that brings no player or no camera: adds a body called `player` and / or a camera called
/// `main_camera` at eye height on it, then runs `adopt_rig`. Returns the body when it had to be created, so the caller can give it
/// its controller script. The engine itself never needs this: without a camera it draws a fixed default view.
pub fn ensure_player(world: &mut World) -> Option<Entity> {
    let had_body = named(world, "player").is_some();
    let had_cam = world.query::<Camera>().next().is_some();
    if had_body && had_cam {
        adopt_rig(world);
        return None;
    }
    let mut created = None;
    let body = named(world, "player").unwrap_or_else(|| {
        let e = world.spawn();
        let d = Player::default();
        world.insert(e, Name("player".into()));
        world.insert(e, Transform { position: d.pos, yaw: d.yaw, pitch: 0.0, scale: 1.0 });
        world.insert(e, Collider::Capsule { radius: PLAYER_RADIUS, height: PLAYER_HEIGHT });
        created = Some(e);
        e
    });
    if !had_cam {
        let c = world.spawn();
        world.insert(c, Name("main_camera".into()));
        world.insert(c, Transform { position: [0.0, 0.0, EYE_HEIGHT], yaw: 0.0, pitch: 0.0, scale: 1.0 });
        world.insert(c, Camera::default());
        world.set_parent(c, body);
    }
    adopt_rig(world);
    created
}

/// The legacy document of a world (objects and light blocks in spawn order, run-time `Transient` entities left out). Anything a
/// legacy scene cannot hold is dropped.
pub fn export(world: &World) -> Scene {
    use crate::components::Transient;
    let mut s = Scene::default();
    for (e, n) in world.query::<NeuralSprite>() {
        if world.has::<Transient>(e) {
            continue;
        }
        if let Some(t) = world.get::<Transform>(e) {
            s.objects.push(Placed { asset: n.asset.clone(), pos: t.position, yaw: t.yaw, scale: t.scale });
        }
    }
    for (e, l) in world.query::<Light>() {
        if world.has::<Transient>(e) {
            continue;
        }
        if let Some(t) = world.get::<Transform>(e) {
            s.lights.push(LightBlock { pos: t.position, color: l.color, intensity: l.intensity, range: l.range });
        }
    }
    if let Some(cam) = world.resource::<ActiveCamera>().map(|a| a.0) {
        let body = crate::pose::root_of(world, cam);
        if let Some(t) = world.get::<Transform>(body) {
            s.player.pos = t.position;
            s.player.yaw = t.yaw;
        }
        if let Some(t) = world.get::<Transform>(cam) {
            s.player.pitch = t.pitch;
        }
        if let Some(c) = world.get::<Camera>(cam) {
            s.fov_deg = c.fov_deg;
        }
    }
    if let Some(env) = world.resource::<Environment>() {
        s.ambient = env.ambient;
        s.fog = env.fog;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Scene {
        let mut s = Scene::default();
        for i in 0..5 {
            let a = i as f64;
            s.objects.push(Placed { asset: format!("a{}", i % 2), pos: [a, -a * 2.0, 0.25], yaw: a * 0.7, scale: 1.0 + a * 0.1 });
        }
        s.lights.push(LightBlock { pos: [1.0, 2.0, 3.0], color: [1.0, 0.5, 0.25], intensity: 1.5, range: 9.0 });
        s.lights.push(LightBlock { pos: [-1.0, 2.5, 0.5], color: [0.2, 0.4, 1.0], intensity: 0.5, range: 4.0 });
        s.player.pos = [3.0, 4.0, 0.5];
        s.player.yaw = 2.0;
        s.player.pitch = -0.25;
        s.fov_deg = 62.0;
        s.ambient = 0.3;
        s.fog = 0.02;
        s
    }

    #[test]
    fn import_then_export_gives_the_same_document() {
        let s = sample();
        let back = export(&import(&s));
        assert_eq!(serde_json::to_string(&s).unwrap(), serde_json::to_string(&back).unwrap());
    }

    #[test]
    fn an_empty_scene_still_has_a_player_and_a_camera_at_eye_height() {
        let w = import(&Scene::default());
        let cam = w.resource::<ActiveCamera>().unwrap().0;
        assert_eq!(w.get::<Transform>(cam).unwrap().position, [0.0, 0.0, EYE_HEIGHT]);
        assert!(w.get::<Parent>(cam).is_some());
        assert_eq!(export(&w).objects.len(), 0);
    }

    #[test]
    fn the_importer_names_entities_by_index() {
        let w = import(&sample());
        let names: Vec<&str> = w.query::<NeuralSprite>().map(|(e, _)| w.get::<Name>(e).unwrap().0.as_str()).collect();
        assert_eq!(names, ["obj_0", "obj_1", "obj_2", "obj_3", "obj_4"]);
        let lights: Vec<&str> = w.query::<Light>().map(|(e, _)| w.get::<Name>(e).unwrap().0.as_str()).collect();
        assert_eq!(lights, ["light_0", "light_1"]);
    }

    #[test]
    fn adopt_rig_creates_nothing_and_ensure_player_does() {
        let mut w = World::new();
        assert!(!adopt_rig(&mut w));
        assert!(w.resource::<ActiveCamera>().is_none() && w.is_empty(), "no camera: the renderer falls back to its default view");
        let body = ensure_player(&mut w).expect("a body was created");
        let cam = w.resource::<ActiveCamera>().unwrap().0;
        assert_eq!(w.get::<Parent>(cam).unwrap().0, body);
        assert!(ensure_player(&mut w).is_none(), "a second call finds everything in place");
        let mut w = import(&sample());
        let before = w.resource::<ActiveCamera>().unwrap().0;
        assert!(adopt_rig(&mut w));
        assert_eq!(w.resource::<ActiveCamera>().unwrap().0, before);
    }

    #[test]
    fn entities_keep_file_order() {
        let w = import(&sample());
        let assets: Vec<&str> = w.query::<NeuralSprite>().map(|(_, n)| n.asset.as_str()).collect();
        assert_eq!(assets, ["a0", "a1", "a0", "a1", "a0"]);
    }
}
