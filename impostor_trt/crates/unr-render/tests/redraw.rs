//! Redraw tests: `RenderState::fingerprint` decides whether the scene is rendered again, so it must change for everything the
//! renderer reads and for nothing else. The world's write counter stands in for almost all of it, and these tests pin the behaviour
//! that mattered, now driven by the real engine and its scripts:
//!   * standing still never redraws (collision wobble, gravity on the floor, zero mouse movement, writing the same value);
//!   * every real edit redraws (move, turn, jump, place, remove, field of view, ambient, fog, resident assets, load).
use unr_assets::asset::{Bounds, HostAsset};
use unr_render::scene::{Placed, RenderState};
use unr_runtime::unr_script::Key;
use unr_runtime::Engine;
use unr_world::legacy;
use unr_world::spatial::DefaultExtents;

fn state() -> (Engine, RenderState) {
    let mut e = Engine::new();
    let mut r = RenderState::new();
    let b = Bounds { zmin: -0.5, zmax: 1.0, rad_xy: 0.6, rad: 1.2 };
    r.hosts.insert("oak".into(), HostAsset::synthetic("oak", 24, b, 0.5));
    e.tick(1.0 / 60.0, &DefaultExtents); // scripts start (camera, tool resource)
    e.tick(1.0 / 60.0, &DefaultExtents);
    (e, r)
}

fn tick(e: &mut Engine) {
    e.tick(1.0 / 60.0, &DefaultExtents);
}

fn place(e: &mut Engine, x: f64) {
    legacy::object_entity(&mut e.world, &Placed { asset: "oak".into(), pos: [x, 0.0, 0.5], yaw: 0.0, scale: 1.0 });
}

#[test]
fn an_untouched_scene_keeps_its_fingerprint() {
    let (e, r) = state();
    assert_eq!(r.fingerprint(&e.world), r.fingerprint(&e.world));
}

#[test]
fn standing_still_never_redraws() {
    let (mut e, r) = state();
    place(&mut e, 6.0);
    tick(&mut e);
    let before = r.fingerprint(&e.world);
    for _ in 0..30 {
        tick(&mut e); // gravity pushes into the floor and is cancelled every frame; no mouse movement
    }
    assert_eq!(r.fingerprint(&e.world), before);
}

#[test]
fn writing_the_same_value_is_not_a_change() {
    let (mut e, r) = state();
    let before = r.fingerprint(&e.world);
    e.set_fov_deg(e.fov_deg());
    let env = e.environment();
    e.set_ambient(env.ambient);
    e.set_fog(env.fog);
    assert_eq!(r.fingerprint(&e.world), before);
}

#[test]
fn walking_turning_and_looking_redraw() {
    let (mut e, r) = state();
    let a = r.fingerprint(&e.world);
    e.input.set_down(Key::W, true);
    tick(&mut e);
    e.input.set_down(Key::W, false);
    let b = r.fingerprint(&e.world);
    assert_ne!(a, b, "walking");
    e.input.mouse_motion(10.0, 0.0);
    tick(&mut e);
    let c = r.fingerprint(&e.world);
    assert_ne!(b, c, "turning");
    e.input.mouse_motion(0.0, 10.0);
    tick(&mut e);
    assert_ne!(c, r.fingerprint(&e.world), "looking up or down");
}

#[test]
fn jumping_redraws_while_airborne() {
    let (mut e, r) = state();
    let a = r.fingerprint(&e.world);
    e.input.set_down(Key::Space, true);
    tick(&mut e);
    assert_ne!(a, r.fingerprint(&e.world));
}

#[test]
fn world_settings_redraw() {
    let (mut e, r) = state();
    let a = r.fingerprint(&e.world);
    e.set_fov_deg(e.fov_deg() + 5.0);
    let b = r.fingerprint(&e.world);
    assert_ne!(a, b, "field of view");
    e.set_ambient(0.4);
    let c = r.fingerprint(&e.world);
    assert_ne!(b, c, "ambient");
    e.set_fog(0.03);
    assert_ne!(c, r.fingerprint(&e.world), "fog");
}

#[test]
fn placing_removing_clearing_and_resetting_redraw() {
    let (mut e, r) = state();
    let empty = r.fingerprint(&e.world);
    place(&mut e, 6.0);
    assert_eq!(e.object_count(), 1);
    let one = r.fingerprint(&e.world);
    assert_ne!(empty, one, "placing an object");
    unr_runtime::unr_script::builder::clear_objects(&mut e.world);
    assert_eq!(e.object_count(), 0);
    assert_ne!(one, r.fingerprint(&e.world), "removing");

    e.input.set_down(Key::W, true);
    for _ in 0..10 {
        tick(&mut e);
    }
    e.input.set_down(Key::W, false);
    let walked = r.fingerprint(&e.world);
    e.reset_player();
    tick(&mut e);
    let back = r.fingerprint(&e.world);
    assert_ne!(walked, back, "back to start");
    e.reset_player();
    tick(&mut e);
    assert_eq!(back, r.fingerprint(&e.world), "already at the start");
}

#[test]
fn the_resident_asset_set_redraws() {
    let (e, mut r) = state();
    let a = r.fingerprint(&e.world);
    let b = Bounds { zmin: -0.5, zmax: 1.0, rad_xy: 0.6, rad: 1.2 };
    r.hosts.insert("pine".into(), HostAsset::synthetic("pine", 24, b, 0.5));
    assert_ne!(a, r.fingerprint(&e.world));
}

#[test]
fn save_and_load_round_trip_and_always_redraw() {
    let (mut e, r) = state();
    place(&mut e, 6.0);
    e.set_fov_deg(80.0);
    e.set_ambient(0.5);
    let dir = std::env::temp_dir().join(format!("unr_scene_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p1, p2) = (dir.join("a.json"), dir.join("b.json"));
    let rep = e.save(&p1).unwrap();
    assert_eq!(rep.path, dir.join("a.uscn"));
    let before = r.fingerprint(&e.world);
    let needs = e.load(&rep.path).unwrap();
    assert_eq!(needs, vec!["oak".to_string()]);
    assert_ne!(before, r.fingerprint(&e.world), "a loaded scene is always drawn again");
    e.save(&p2).unwrap();
    // the second file is a new file for the same world: same content as the first up to the scene's own name
    let (t1, t2) = (std::fs::read_to_string(dir.join("a.uscn")).unwrap(), std::fs::read_to_string(dir.join("b.uscn")).unwrap());
    assert_eq!(t1.replace("\"a\"", "\"b\""), t2);
    let _ = std::fs::remove_dir_all(&dir);
}
