//! The legacy `scene.json` document (objects, light blocks, one player, camera and environment numbers) and its translation to and
//! from entities. Kept so existing scene files load and save unchanged; the new scene format arrives with phase 3.
use crate::components::{Camera, Collider, Controller, Environment, Light, Name, NeuralSprite, PlayerRig, Transform};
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

/// The first-person player: a vertical capsule (circle in plan) with an eye 1.7 m above the feet.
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

pub fn object_entity(world: &mut World, p: &Placed) -> Entity {
    let e = world.spawn();
    world.insert(e, Name(p.asset.clone()));
    world.insert(e, Transform { position: p.pos, yaw: p.yaw, pitch: 0.0, scale: p.scale });
    world.insert(e, NeuralSprite { asset: p.asset.clone() });
    world.insert(e, Collider::FromAssetBounds);
    e
}

pub fn light_entity(world: &mut World, l: &LightBlock) -> Entity {
    let e = world.spawn();
    world.insert(e, Name("light".into()));
    world.insert(e, Transform::at(l.pos));
    world.insert(e, Light { size: LIGHT_SIZE, color: l.color, intensity: l.intensity, range: l.range });
    e
}

/// The player body with its eye-height camera child, plus the environment resource. Used by `import` and for an empty scene.
pub fn spawn_rig(world: &mut World, player: &Player, fov_deg: f64, env: Environment) {
    let body = world.spawn();
    world.insert(body, Name("player".into()));
    world.insert(body, Transform { position: player.pos, yaw: player.yaw, pitch: 0.0, scale: 1.0 });
    world.insert(body, Collider::Capsule { radius: PLAYER_RADIUS, height: PLAYER_HEIGHT });
    world.insert(body, Controller { vz: player.vz, on_ground: player.on_ground });
    let cam = world.spawn();
    world.insert(cam, Name("main_camera".into()));
    world.insert(cam, Transform { position: [0.0, 0.0, EYE_HEIGHT], yaw: 0.0, pitch: player.pitch, scale: 1.0 });
    world.insert(cam, Camera { fov_deg, ..Camera::default() });
    world.set_parent(cam, body);
    world.insert_resource(PlayerRig { player: body, camera: cam });
    world.insert_resource(env);
}

/// Builds a fresh world from a legacy scene: rig first, then objects, then light blocks (each in file order).
pub fn import(scene: &Scene) -> World {
    let mut w = World::new();
    spawn_rig(&mut w, &scene.player, scene.fov_deg, Environment { ambient: scene.ambient, fog: scene.fog });
    for p in &scene.objects {
        object_entity(&mut w, p);
    }
    for l in &scene.lights {
        light_entity(&mut w, l);
    }
    w
}

/// The legacy document of a world (objects and light blocks in spawn order). Anything a legacy scene cannot hold is dropped.
pub fn export(world: &World) -> Scene {
    let mut s = Scene::default();
    for (e, n) in world.query::<NeuralSprite>() {
        if let Some(t) = world.get::<Transform>(e) {
            s.objects.push(Placed { asset: n.asset.clone(), pos: t.position, yaw: t.yaw, scale: t.scale });
        }
    }
    for (e, l) in world.query::<Light>() {
        if let Some(t) = world.get::<Transform>(e) {
            s.lights.push(LightBlock { pos: t.position, color: l.color, intensity: l.intensity, range: l.range });
        }
    }
    if let Some(rig) = world.resource::<PlayerRig>() {
        if let Some(t) = world.get::<Transform>(rig.player) {
            s.player.pos = t.position;
            s.player.yaw = t.yaw;
        }
        if let Some(t) = world.get::<Transform>(rig.camera) {
            s.player.pitch = t.pitch;
        }
        if let Some(c) = world.get::<Camera>(rig.camera) {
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
        let rig = *w.resource::<PlayerRig>().unwrap();
        assert_eq!(w.get::<Transform>(rig.camera).unwrap().position, [0.0, 0.0, EYE_HEIGHT]);
        assert_eq!(w.get::<crate::components::Parent>(rig.camera).unwrap().0, rig.player);
        assert_eq!(export(&w).objects.len(), 0);
    }

    #[test]
    fn entities_keep_file_order() {
        let w = import(&sample());
        let assets: Vec<&str> = w.query::<NeuralSprite>().map(|(_, n)| n.asset.as_str()).collect();
        assert_eq!(assets, ["a0", "a1", "a0", "a1", "a0"]);
    }
}
