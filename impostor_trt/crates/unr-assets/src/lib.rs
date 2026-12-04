//! Asset loading (.gzc container, poses, calibration) and the camera-distance conventions of the trained models.
//! Owns: `HostAsset`, `Bounds`, `DIST_*`. Must not depend on: GPU, world or render crates.
pub mod asset;

pub const DIST_TRAIN: f64 = 2.5;
pub const DIST_MIN: f64 = 1.6;
pub const DIST_MAX: f64 = 4.0;
