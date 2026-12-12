//! Scripting for the engine (doc 04): a script is ordinary Rust implementing `Behavior`, with a serde parameter struct that lives in
//! the scene file, registered by name in a `ScriptRegistry` and run by a `ScriptHost`.
//!
//! Layers: `Behavior` (the trait) -> `Ctx` (what a callback can reach: reads are immediate, writes are RECORDED in a command buffer
//! and applied at a sync point) -> `ScriptHost` (instances, lifecycle order, panic isolation, the sync point) -> the runtime, which
//! feeds it `Input` and `Time` and acts on the `EngineCmd`s that come out.
//!
//! Owns: the script API, the host, `Input` (named actions over keys, rebindable by `input.kdl`) and the two built-in scripts
//! (`FirstPersonController`, `BuilderTool`).
//! Must not depend on: the GPU, render or runtime crates. Scripts never see CUDA / TensorRT types.
#![warn(missing_docs)]

pub mod behavior;
pub mod builder;
pub mod ctx;
pub mod first_person;
pub mod host;
pub mod ijkl_mover;
pub mod input;
pub mod params;

pub use behavior::{Behavior, DynBehavior};
pub use ctx::{Commands, Ctx, EngineCmd, EngineControl, Event, GraphEdit, GraphOp, Time};
pub use host::{ScriptHost, ScriptRegistry};
pub use input::{Binding, Input, InputMap, Key};

/// What a game crate imports: `use unr_script::prelude::*;`
pub mod prelude {
    pub use crate::behavior::Behavior;
    pub use crate::ctx::{Ctx, EngineCmd, EngineControl, Event, Time};
    pub use crate::host::{ScriptHost, ScriptRegistry};
    pub use crate::input::{Input, InputMap, Key};
    pub use serde::{Deserialize, Serialize};
    pub use unr_world::components::{ActiveCamera, Camera, Collider, Name, NeuralSprite, RenderPolicy, Tags, Transform};
    pub use unr_world::spatial::{LayerMask, Shape};
    pub use unr_world::{Entity, Tree, Value, World};
}
