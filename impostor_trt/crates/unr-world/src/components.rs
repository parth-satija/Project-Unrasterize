//! Built-in components and resources. Plain data, `Clone + PartialEq` so `World::modify` can skip writes that change nothing.
use crate::Entity;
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fov_deg: f64,
    pub near: f64,
    pub far: f64,
}

impl Default for Camera {
    fn default() -> Self {
        Self { fov_deg: 75.0, near: 0.05, far: 120.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Collider {
    /// the footprint comes from the baked asset's bounds and the entity's scale
    FromAssetBounds,
    /// vertical capsule, circle in plan; the transform position is the feet
    Capsule { radius: f64, height: f64 },
}

/// State of the natively coded first-person controller. Not read by the renderer, so it is written with `get_mut_quiet`.
/// Goes away when the controller moves to a script (phase 4).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Controller {
    pub vz: f64,
    pub on_ground: bool,
}

impl Default for Controller {
    fn default() -> Self {
        Self { vz: 0.0, on_ground: true }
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

/// Which entities are the player body and its camera (resource). The camera is a child of the player at eye height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayerRig {
    pub player: Entity,
    pub camera: Entity,
}
