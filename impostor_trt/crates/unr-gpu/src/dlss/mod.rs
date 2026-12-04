//! NVIDIA DLSS (Super Resolution, Multi Frame Generation) through Streamline 2.14. Built with `--features dlss`.
#![allow(dead_code)]
pub mod abi;
pub mod abi_guids;
pub mod math;
pub mod synth;
#[cfg(test)]
mod abi_layout_tests;
#[cfg(windows)]
pub mod sl;
#[cfg(windows)]
pub mod d3d;
#[cfg(windows)]
pub mod interop;
#[cfg(windows)]
pub mod sr;
#[cfg(windows)]
pub mod probe;
#[cfg(windows)]
pub mod selftest;
