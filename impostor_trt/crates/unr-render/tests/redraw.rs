//! Redraw tests: `SceneState::fingerprint` decides whether the scene is rendered again, so it must change for everything the
//! renderer reads and for nothing else. Before phase 2 it hashed the whole scene each frame; now the world's write counter
//! stands in for most of it, and these tests pin the behaviour that mattered:
//!   * standing still never redraws (collision wobble, gravity on the floor, zero mouse movement, writing the same value);
//!   * every real edit redraws (move, turn, place, remove, field of view, ambient, fog, resident assets, crosshair, load).
use unr_assets::asset::{Bounds, HostAsset};
use unr_render::scene::{Hit, Item, MoveInput, SceneState};

fn state() -> SceneState {
    let mut st = SceneState::new();
    let b = Bounds { zmin: -0.5, zmax: 1.0, rad_xy: 0.6, rad: 1.2 };
    st.hosts.insert("oak".into(), HostAsset::synthetic("oak", 24, b, 0.5));
    st.item = Item::Asset("oak".into());
    st
}

/// places one object at `x` metres in front of the start position
fn place_at(st: &mut SceneState, x: f64) {
    st.aim.target = Some([x, 0.0, 0.0]);
    st.aim.valid = true;
    st.place();
}

#[test]
fn an_untouched_scene_keeps_its_fingerprint() {
    let st = state();
    assert_eq!(st.fingerprint(), st.fingerprint());
}

#[test]
fn standing_still_never_redraws() {
    let mut st = state();
    place_at(&mut st, 6.0);
    let before = st.fingerprint();
    for _ in 0..30 {
        st.step(MoveInput::default(), 1.0 / 60.0); // gravity pushes into the floor and is cancelled every frame
        st.look(0.0, 0.0); // no mouse movement
    }
    assert_eq!(st.fingerprint(), before);
}

#[test]
fn writing_the_same_value_is_not_a_change() {
    let mut st = state();
    let before = st.fingerprint();
    st.set_fov_deg(st.fov_deg());
    let e = st.environment();
    st.set_ambient(e.ambient);
    st.set_fog(e.fog);
    assert_eq!(st.fingerprint(), before);
}

#[test]
fn walking_turning_and_looking_redraw() {
    let mut st = state();
    let a = st.fingerprint();
    st.step(MoveInput { fwd: 1.0, ..Default::default() }, 0.1);
    let b = st.fingerprint();
    assert_ne!(a, b, "walking");
    st.look(0.2, 0.0);
    let c = st.fingerprint();
    assert_ne!(b, c, "turning");
    st.look(0.0, 0.1);
    assert_ne!(c, st.fingerprint(), "looking up");
}

#[test]
fn jumping_redraws_while_airborne() {
    let mut st = state();
    let a = st.fingerprint();
    st.step(MoveInput { jump: true, ..Default::default() }, 1.0 / 60.0);
    assert_ne!(a, st.fingerprint());
}

#[test]
fn world_settings_redraw() {
    let mut st = state();
    let a = st.fingerprint();
    st.set_fov_deg(st.fov_deg() + 5.0);
    let b = st.fingerprint();
    assert_ne!(a, b, "field of view");
    st.set_ambient(0.4);
    let c = st.fingerprint();
    assert_ne!(b, c, "ambient");
    st.set_fog(0.03);
    assert_ne!(c, st.fingerprint(), "fog");
}

#[test]
fn placing_and_removing_redraw() {
    let mut st = state();
    let empty = st.fingerprint();
    place_at(&mut st, 6.0);
    assert_eq!(st.object_count(), 1);
    let one = st.fingerprint();
    assert_ne!(empty, one, "placing an object");
    st.item = Item::Light;
    st.aim.target = Some([3.0, 4.0, 0.0]);
    st.place();
    assert_eq!(st.light_count(), 1);
    let with_light = st.fingerprint();
    assert_ne!(one, with_light, "placing a light block");

    let (obj, _) = st.objects().next().unwrap();
    st.aim.hit = Some(Hit::Object(obj));
    let aimed = st.fingerprint();
    assert_ne!(with_light, aimed, "the crosshair highlight changes the picture");
    st.remove_aimed();
    assert_eq!(st.object_count(), 0);
    assert_ne!(aimed, st.fingerprint(), "removing");
}

#[test]
fn a_stale_aim_target_is_harmless() {
    let mut st = state();
    place_at(&mut st, 6.0);
    let (obj, _) = st.objects().next().unwrap();
    st.aim.hit = Some(Hit::Object(obj));
    st.clear_objects(); // the aimed entity is gone
    st.remove_aimed(); // must not panic or remove something else
    assert_eq!(st.object_count(), 0);
    assert!(st.aim.hit.is_none());
}

#[test]
fn clearing_and_resetting_redraw() {
    let mut st = state();
    place_at(&mut st, 6.0);
    st.step(MoveInput { fwd: 1.0, ..Default::default() }, 0.2);
    let a = st.fingerprint();
    st.reset_player();
    let b = st.fingerprint();
    assert_ne!(a, b, "back to start");
    st.reset_player();
    assert_eq!(b, st.fingerprint(), "already at the start");
    st.clear_objects();
    assert_ne!(b, st.fingerprint(), "clear");
}

#[test]
fn the_resident_asset_set_redraws() {
    let mut st = state();
    let a = st.fingerprint();
    let b = Bounds { zmin: -0.5, zmax: 1.0, rad_xy: 0.6, rad: 1.2 };
    st.hosts.insert("pine".into(), HostAsset::synthetic("pine", 24, b, 0.5));
    assert_ne!(a, st.fingerprint());
}

#[test]
fn save_and_load_round_trip_and_always_redraw() {
    let mut st = state();
    place_at(&mut st, 6.0);
    st.item = Item::Light;
    st.aim.target = Some([2.0, 3.0, 0.0]);
    st.place();
    st.look(0.3, -0.2);
    st.set_fov_deg(80.0);
    st.set_ambient(0.5);
    let dir = std::env::temp_dir().join(format!("unr_scene_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (p1, p2) = (dir.join("a.json"), dir.join("b.json"));
    st.save(&p1).unwrap();
    let before = st.fingerprint();
    let needs = st.load(&p1).unwrap();
    assert_eq!(needs, vec!["oak".to_string()]);
    assert_ne!(before, st.fingerprint(), "a loaded scene is always drawn again");
    st.save(&p2).unwrap();
    assert_eq!(std::fs::read_to_string(&p1).unwrap(), std::fs::read_to_string(&p2).unwrap(), "the scene file survives a round trip unchanged");
    let _ = std::fs::remove_dir_all(&dir);
}
