//! Phase 0 golden test: the CPU frame plan (`build_frame`) of a fixed scene must not change during the restyle.
//!
//! The plan is the extract boundary between world and GPU: the camera / light header, the draw list (far to near, resolution, screen
//! rectangle, sprite slot, reuse), then the same scene again after small and large player moves, with the sprite cache committed in
//! between. Floats are written as their bit patterns (`f:` / `d:` tokens) and compared with a tiny tolerance (1e-5 relative), because
//! sin / cos come from the platform's libm and may differ in the last bits between Windows and Linux; everything discrete (object
//! order, resolutions, rectangles, slots, reuse flags, source views) must match exactly.
//!
//! `tests/golden/scene_plan.txt` was recorded from the code BEFORE the world became entities (phase 1 state), so it also proves
//! phase 2 changed nothing the GPU sees. `UPDATE_GOLDEN=1 cargo test -p unr-render --test golden_plan` rewrites it (only do that for
//! an intended change).
use std::fmt::Write;
use unr_assets::asset::{Bounds, HostAsset};
use unr_render::scene::{BuildParams, LightBlock, Placed, RenderState, Scene};
use unr_world::components::{Light, NeuralSprite, RenderPolicy, Transform, Transient, GHOST_SLOT_KEY};
use unr_world::legacy;
use unr_world::World;

fn fixture_scene() -> (RenderState, Scene) {
    let mut st = RenderState::new();
    let b = |zmin: f64, zmax: f64, rxy: f64| Bounds { zmin, zmax, rad_xy: rxy, rad: (rxy * rxy + zmax * zmax).sqrt() };
    st.hosts.insert("oak".into(), HostAsset::synthetic("oak", 60, b(-0.9, 1.1, 0.8), 0.5));
    st.hosts.insert("pine".into(), HostAsset::synthetic("pine", 40, b(-1.0, 1.6, 0.5), 0.35));
    st.hosts.insert("rock".into(), HostAsset::synthetic("rock", 24, b(-0.5, 0.5, 0.6), 0.7));
    let mut sc = Scene::default();
    let names = ["oak", "pine", "rock"];
    for i in 0..9usize {
        let a = i as f64 * 0.9;
        let r = 3.0 + i as f64 * 3.0;
        let scale = 0.8 + (i % 4) as f64 * 0.3;
        let name = names[i % 3];
        let zmin = st.bounds(name).zmin;
        sc.objects.push(Placed { asset: name.into(), pos: [r * a.cos(), r * a.sin() + 2.0, -zmin * scale], yaw: a, scale });
    }
    // one object beside / behind the player and one beyond the draw distance: both must be culled
    sc.objects.push(Placed { asset: "oak".into(), pos: [0.0, -9.5, 1.0], yaw: 0.0, scale: 1.0 });
    sc.objects.push(Placed { asset: "oak".into(), pos: [0.0, 400.0, 1.0], yaw: 0.0, scale: 1.0 });
    for (i, p) in [[1.0, 3.0, 1.6], [-4.0, 6.0, 1.2], [6.0, 12.0, 2.0]].iter().enumerate() {
        sc.lights.push(LightBlock { pos: *p, color: [1.0, 0.8 - 0.1 * i as f32, 0.5], intensity: 1.0 + i as f32 * 0.25, range: 8.0 + i as f32 });
    }
    sc.player.pos = [0.5, -7.0, 0.0];
    sc.player.yaw = 1.45;
    sc.player.pitch = 0.05;
    sc.fov_deg = 70.0;
    sc.ambient = 0.7;
    sc.fog = 0.01;
    (st, sc)
}

/// What the editor tool used to keep in `SceneState` (selected item, crosshair) is now plain entities and policies: the aimed object
/// carries a highlight tint, the placement ghost is a translucent `Transient` entity spawned last with its own cache key and priority.
fn finish(st: RenderState, mut world: World) -> (RenderState, World) {
    let aimed = world.query::<NeuralSprite>().nth(1).unwrap().0;
    world.insert(aimed, RenderPolicy { tint_add: [0.10, 0.10, 0.16], ..RenderPolicy::default() });
    let zmin = st.bounds("pine").zmin;
    let g = world.spawn();
    world.insert(g, Transient);
    world.insert(g, Transform { position: [1.0, 0.0, -zmin], yaw: 0.0, pitch: 0.0, scale: 1.0 });
    world.insert(g, NeuralSprite { asset: "pine".into() });
    world.insert(g, RenderPolicy { tint_add: [0.0, 0.04, 0.10], alpha: 0.55, priority: 1.0, slot_key: Some(GHOST_SLOT_KEY), ..RenderPolicy::default() });
    (st, world)
}

fn fixture() -> (RenderState, World) {
    let (st, sc) = fixture_scene();
    finish(st, legacy::import(&sc))
}

fn move_player(world: &mut World, d: [f64; 3], dyaw: f64) {
    let cam = unr_world::pose::active_camera(world).unwrap();
    let body = unr_world::pose::root_of(world, cam);
    world.modify::<Transform>(body, |t| {
        for i in 0..3 {
            t.position[i] += d[i];
        }
        t.yaw += dyaw;
    });
}

/// Floats as `f:` bit patterns; a run of exact zeros (most of the light / object header) as `z:<count>` to keep the file small.
fn hex(v: &[f32]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut zeros = 0usize;
    let flush = |zeros: &mut usize, out: &mut Vec<String>| {
        match *zeros {
            0 => {}
            1 => out.push("f:00000000".into()),
            n => out.push(format!("z:{n}")),
        }
        *zeros = 0;
    };
    for x in v {
        if x.to_bits() == 0 {
            zeros += 1;
        } else {
            flush(&mut zeros, &mut out);
            out.push(format!("f:{:08x}", x.to_bits()));
        }
    }
    flush(&mut zeros, &mut out);
    out.join(" ")
}

fn dump(out: &mut String, title: &str, st: &RenderState, world: &World, bp: &BuildParams) -> unr_gpu::pipeline::scene_gpu::SceneFrame {
    let f = st.build_frame(world, bp);
    writeln!(out, "== {title}: {}x{}, {} objects, deferred {}", f.w, f.h, f.objs.len(), f.deferred).unwrap();
    let head = hex(&f.head);
    if !out.contains(&head) {
        writeln!(out, "head {head}").unwrap(); // the camera / light header, only when it differs from every earlier one
    }
    for (i, o) in f.objs.iter().enumerate() {
        writeln!(out, "obj {i} {} res {} hole {} rect {:?} slot {} reuse {} span d:{:016x}", o.asset, o.res, o.hole_iters, o.rect, o.slot, o.reuse, o.span_px.to_bits()).unwrap();
        writeln!(out, "  rec {}", hex(&o.rec)).unwrap();
        writeln!(out, "  tpos {} trot {} ht f:{:08x} rel f:{:08x}", hex(&o.fp.tpos), hex(&o.fp.trot), o.fp.ht.to_bits(), o.fp.rel.to_bits()).unwrap();
        writeln!(out, "  sel {:?} {} {:?}", o.fp.sel.idx, hex(&o.fp.sel.bary), o.fp.sel.valid).unwrap();
    }
    f
}

fn run_plan((mut st, mut world): (RenderState, World)) -> String {
    let bp = BuildParams { w: 640, h: 360, h_full: (0.8f64 / 2.0).tan(), k: 3, multires: true, res: 128, src_res: 256, res_list: vec![32, 48, 64, 96, 128, 192, 256], lod_scale: 1.0 };
    let mut out = String::new();
    let f1 = dump(&mut out, "frame 1 (all sprites new)", &st, &world, &bp);
    st.commit_sprites(&f1, |_| true);
    // a frame for the sprites the pass budget deferred
    let f = dump(&mut out, "settle 0", &st, &world, &bp);
    st.commit_sprites(&f, |_| true);
    move_player(&mut world, [0.01, 0.0, 0.0], 0.0);
    let f = dump(&mut out, "moved 1 cm", &st, &world, &bp);
    st.commit_sprites(&f, |_| true);
    move_player(&mut world, [0.0, 0.6, 0.0], 0.3);
    let f = dump(&mut out, "moved 0.6 m and turned", &st, &world, &bp);
    st.commit_sprites(&f, |_| true);
    let first_light = world.query::<Light>().next().unwrap().0;
    world.despawn(first_light);
    let aimed = world.query::<NeuralSprite>().nth(1).unwrap().0;
    world.remove::<RenderPolicy>(aimed);
    dump(&mut out, "light removed, no aim", &st, &world, &bp);
    out
}

#[test]
fn scene_plan_matches_golden() {
    check_golden(run_plan(fixture()), true);
}

/// Phase 3 exit check: the same scene taken `scene.json` -> `.uscn` text -> loaded must give exactly the recorded plan.
#[test]
fn uscn_round_trip_matches_golden() {
    let (st, sc) = fixture_scene();
    let loader = unr_scene::SceneLoader::new();
    // the phase-3 scene.json has the player only as data: the importer writes the controller script into the .uscn
    let json = serde_json::to_string(&sc).unwrap();
    let doc = unr_scene::import_json::import_json(&json, &loader.registry, "golden").unwrap();
    let text = doc.to_text().unwrap();
    let loaded = loader.load_str(text, None).unwrap();
    check_golden(run_plan(finish(st, loaded.world)), false);
}

fn check_golden(out: String, may_write: bool) {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/scene_plan.txt");
    if may_write && (std::env::var_os("UPDATE_GOLDEN").is_some() || !path.exists()) {
        std::fs::write(&path, &out).unwrap();
        eprintln!("wrote {}", path.display());
        return;
    }
    let want = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
    assert_eq!(want.lines().count(), out.lines().count(), "the plan has a different number of lines than the golden file");
    for (n, (a, b)) in want.lines().zip(out.lines()).enumerate() {
        assert!(line_matches(a, b), "scene plan differs from the golden file at line {}:\n golden: {a}\n now:    {b}", n + 1);
    }
}

fn line_matches(a: &str, b: &str) -> bool {
    let (ta, tb): (Vec<&str>, Vec<&str>) = (a.split_whitespace().collect(), b.split_whitespace().collect());
    ta.len() == tb.len()
        && ta.iter().zip(&tb).all(|(x, y)| match (x.strip_prefix("f:"), y.strip_prefix("f:")) {
            (Some(x), Some(y)) => {
                let (x, y) = (f32::from_bits(u32::from_str_radix(x, 16).unwrap()) as f64, f32::from_bits(u32::from_str_radix(y, 16).unwrap()) as f64);
                (x - y).abs() <= 1e-5 * x.abs().max(y.abs()).max(1e-2) || (x.is_nan() && y.is_nan())
            }
            _ => match (x.strip_prefix("d:"), y.strip_prefix("d:")) {
                (Some(x), Some(y)) => {
                    let (x, y) = (f64::from_bits(u64::from_str_radix(x, 16).unwrap()), f64::from_bits(u64::from_str_radix(y, 16).unwrap()));
                    x == y || (x - y).abs() <= 1e-6 * x.abs().max(y.abs()).max(1.0)
                }
                _ => x == y,
            },
        })
}
