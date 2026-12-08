//! The CPU/GPU contract of scene mode: the single source of truth for the scene parameter block and its caps.
//!
//! Compiled twice: as a module of the crate, and by `build.rs`, which writes `header()` to `$OUT_DIR/scene_layout.h`. That header is
//! put in front of `kernels.cu` before NVRTC compiles it, so the two sides cannot drift. No dependencies allowed here.

/// eye position [3]
pub const SP_CAM_POS: usize = 0;
/// camera axes, row-major, columns = x / y / z axes [9] (looks down -Z, +Y up)
pub const SP_CAM_ROT: usize = 3;
/// tan(horizontal half fov)
pub const SP_TH_H: usize = 12;
/// tan(vertical half fov)
pub const SP_TH_V: usize = 13;
/// image width
pub const SP_W: usize = 14;
/// image height
pub const SP_H: usize = 15;
/// number of light blocks
pub const SP_NLIGHT: usize = 16;
/// ambient light
pub const SP_AMBIENT: usize = 17;
/// exponential fog density
pub const SP_FOG: usize = 18;
/// start of the light records
pub const SP_LIGHTS: usize = 32;
/// floats per light: pos[3], half size, colour[3], intensity, range, mode, pad[2]
pub const LIGHT_STRIDE: usize = 12;
/// most light blocks per frame
pub const MAX_LIGHTS: usize = 8;
/// start of the per-object records
pub const SP_OBJ: usize = SP_LIGHTS + MAX_LIGHTS * LIGHT_STRIDE;
/// floats per object record (see k_sprite)
pub const OBJ_STRIDE: usize = 20;
/// most objects drawn per frame (the nearest ones)
pub const MAX_OBJ: usize = 256;
/// floats in the whole scene block
pub const SP_TOTAL: usize = SP_OBJ + MAX_OBJ * OBJ_STRIDE;
/// largest scene image
pub const MAX_SCENE_PX: usize = 1920 * 1080;

/// The C header. Ends with `#line 1` so NVRTC errors keep the line numbers of `kernels.cu`.
pub fn header() -> String {
    let defs = [
        ("SP_CAM_POS", SP_CAM_POS),
        ("SP_CAM_ROT", SP_CAM_ROT),
        ("SP_TH_H", SP_TH_H),
        ("SP_TH_V", SP_TH_V),
        ("SP_W", SP_W),
        ("SP_H", SP_H),
        ("SP_NLIGHT", SP_NLIGHT),
        ("SP_AMBIENT", SP_AMBIENT),
        ("SP_FOG", SP_FOG),
        ("SP_LIGHTS", SP_LIGHTS),
        ("LIGHT_STRIDE", LIGHT_STRIDE),
        ("MAX_LIGHTS", MAX_LIGHTS),
        ("SP_OBJ", SP_OBJ),
        ("OBJ_STRIDE", OBJ_STRIDE),
        ("MAX_OBJ", MAX_OBJ),
        ("SP_TOTAL", SP_TOTAL),
        ("MAX_SCENE_PX", MAX_SCENE_PX),
    ];
    let mut h = String::from("// generated from unr-gpu/src/scene_layout.rs: do not edit\n");
    for (name, value) in defs {
        h.push_str(&format!("#define {name} {value}\n"));
    }
    h.push_str("#line 1 \"kernels.cu\"\n");
    h
}
