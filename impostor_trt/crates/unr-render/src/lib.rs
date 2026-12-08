//! CPU-side scene planning for the neural-impostor renderer.
//! Interim home of the whole of the old scene.rs; phase 2 carves the world types out into `unr-world`.
pub mod aov;
pub mod graph;
pub mod scene;
#[allow(dead_code)] // wired into scene mode together with the DLSS backend
pub mod sr_plan;
