//! Phase 4b/4e: the `FirstPersonController` script must walk the way the native `SceneState::look` + `step` did.
//!
//! `tests/golden/player_trajectory.txt` was recorded from the NATIVE code (before phase 4e): 720 frames, one line every 10th frame
//! (`frame x y z yaw pitch`).
//!
//! What is replayed here: frame times are 1/60 s except every 7th frame (`f % 7 == 0`), which takes 0.033 s; the player holds W; one
//! `oak` (footprint radius 0.9 m, so the player, 0.3 m wide, is pushed out of a 1.2 m circle) stands at (0.5, -3). That reproduces the
//! first 110 frames of the golden file (straight walk, hitting the oak, sliding around it) to float precision.
//!
//! NOT replayed yet: frames 111..720. They contain strafing, mouse look, jumps and a second obstacle, and the original `input_at()`
//! that generated them was not in the repository. `FULL_REPLAY` must stay `false` until that function is restored (then make it
//! `true`, add the missing frames to `input_at` and the missing objects to `fixture`).
use unr_runtime::unr_script::Key;
use unr_runtime::Engine;
use unr_world::components::{Name, Transform};
use unr_world::legacy::{self, Placed};
use unr_world::spatial::{Extent, Extents};

const GOLDEN: &str = include_str!("golden/player_trajectory.txt");
const FULL_REPLAY: bool = false;
const VERIFIED_FRAMES: usize = 110;
const EPS: f64 = 1e-9;

struct Oak;
impl Extents for Oak {
    fn extent(&self, _asset: &str) -> Extent {
        Extent { zmin: -0.5, zmax: 1.0, rad_xy: 0.6, rad: 1.2 }
    }
}

fn dt_at(f: usize) -> f64 {
    if f % 7 == 0 {
        0.033
    } else {
        1.0 / 60.0
    }
}

/// Which keys are held at frame `f` (the part of the original stream that has been recovered).
fn input_at(_f: usize) -> Vec<Key> {
    vec![Key::W]
}

fn fixture() -> Engine {
    let mut e = Engine::new();
    legacy::object_entity(&mut e.world, &Placed { asset: "oak".into(), pos: [0.5, -3.0, 0.5], yaw: 0.0, scale: 1.0 });
    e
}

fn golden() -> Vec<(usize, [f64; 5])> {
    GOLDEN
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(|l| {
            let v: Vec<f64> = l.split_whitespace().map(|x| x.parse().unwrap()).collect();
            (v[0] as usize, [v[1], v[2], v[3], v[4], v[5]])
        })
        .collect()
}

#[test]
fn the_script_walks_like_the_native_player() {
    let mut e = fixture();
    let player = e.world.query::<Name>().find(|(_, n)| n.0 == "player").unwrap().0;
    let cam = e.camera().unwrap();
    let frames = if FULL_REPLAY { 720 } else { VERIFIED_FRAMES };
    let want = golden();
    let mut checked = 0;
    for f in 0..frames {
        let held = input_at(f);
        for k in [Key::W, Key::A, Key::S, Key::D, Key::Shift, Key::Space] {
            e.input.set_down(k, held.contains(&k));
        }
        e.tick(dt_at(f), &Oak);
        if (f + 1) % 10 == 0 {
            let (n, g) = &want[(f + 1) / 10 - 1];
            assert_eq!(*n, f + 1);
            let t = e.world.get::<Transform>(player).unwrap();
            let pitch = e.world.get::<Transform>(cam).unwrap().pitch;
            let got = [t.position[0], t.position[1], t.position[2], t.yaw, pitch];
            for (i, name) in ["x", "y", "z", "yaw", "pitch"].iter().enumerate() {
                assert!((got[i] - g[i]).abs() < EPS, "frame {n}: {name} is {} but the native player had {}", got[i], g[i]);
            }
            checked += 1;
        }
    }
    assert_eq!(checked, frames / 10);
    assert!(e.take_log().is_empty());
}
