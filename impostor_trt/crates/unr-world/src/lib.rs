//! The world model of the engine: entities with components, a parent / child hierarchy, global resources and change tracking.
//!
//! Owns: `World`, the built-in components, and the importer / exporter of the legacy `scene.json` (`legacy`).
//! Must not depend on: GPU, assets or render crates. The renderer reads the world through plain-data frames (`SceneFrame`), never
//! the other way round.
mod ecs;

pub mod components;
pub mod legacy;

pub use ecs::{Component, Entity, Tick, Uid, World};
