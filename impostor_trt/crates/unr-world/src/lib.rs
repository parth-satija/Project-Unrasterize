//! The world: entities with components, a parent / child hierarchy, global resources and change tracking.
//!
//! Owns: `World`, the built-in components, the neutral value tree (`Tree`) and the component `Registry` that maps component names
//! to read / write functions over it, the spatial services (`spatial`), world poses (`pose`), and the importer / exporter of the
//! legacy `scene.json` (`legacy`).
//! Must not depend on: GPU, assets or render crates, nor on any text-format crate (the scene crate converts `Tree` to and from KDL).
//! The renderer reads the world through plain-data frames (`SceneFrame`), never the other way round.
mod ecs;

pub mod components;
pub mod legacy;
pub mod pose;
pub mod registry;
pub mod spatial;
pub mod value;

pub use ecs::{Component, Entity, Tick, Uid, World};
pub use registry::{ComponentDef, Registry, ResourceDef};
pub use value::{Tree, Value};
