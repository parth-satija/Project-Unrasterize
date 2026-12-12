//! Phase 5c safety net: a headless GPU frame hash. `#[ignore]`d, because it needs an NVIDIA GPU, the TensorRT engine and the baked
//! assets of the machine it runs on.
//!
//! What it pins: the pixels `Pipeline::render_scene` produces for a fixed scene (real baked assets, the plan of `golden_plan.rs`:
//! 9 objects in view plus two culled ones, three lights, a highlighted object, a placement ghost), over a short walk: first frame
//! (every sprite new), the frames that settle the budget-deferred sprites, a 1 cm move (sprites reused), a 0.6 m move plus turn
//! (reused and stale sprites mixed), and a light removed. Splitting `render_scene_inner` into pass executors must not change one
//! pixel of any of them.
//!
//! Not covered: DLSS Super Resolution (needs the `dlss` feature, Windows and the Streamline DLLs), the orbit viewer, and the pass
//! budget governor (`adapt_pass_budget` depends on wall-clock time; this test never calls it, exactly like `golden_plan.rs`).
//!
//! The hash is only valid for the GPU, driver and engine file it was recorded on (TensorRT picks kernels per GPU), so the recorded
//! file names them. Recording runs the whole walk TWICE on fresh pipelines and refuses to record unless both runs are bit-identical:
//! a hash of a non-deterministic renderer would be worthless as a regression check.
//!
//! ```text
//! cargo test -p unr-render --test gpu_frame_hash -- --ignored --nocapture                    # first run records, later runs compare
//! UPDATE_GOLDEN=1 cargo test -p unr-render --test gpu_frame_hash -- --ignored --nocapture    # re-record (only for an intended change)
//! ```
//!
//! Where things come from (each can be overridden with an environment variable):
//! * `impostor_gui.json` next to the workspace `Cargo.toml`: `cache_dir`, `data_root`, `calib_dir`, `engines_dir`
//!   (`UNR_GOLDEN_CACHE`, `UNR_GOLDEN_DATA`, `UNR_GOLDEN_CALIB`, `UNR_GOLDEN_ENGINES`)
//! * the engine: `UNR_GOLDEN_ENGINE`, relative to `engines_dir` unless absolute; default `models__s50k_a60_r2/ema_k3_fp16_rdyn.engine`
//!   (the dynamic-resolution engine of the current `impostor_gui.json`, so the LOD ladder and the engine re-binding are exercised)
//! * the assets: `UNR_GOLDEN_ASSETS=a,b,c`; default the first three of the cache folder. The names used are written into the recorded
//!   file and reused on every later run, so adding assets to the cache does not change the scene.
//!
//! Frames are also written as `.ppm` images to `target/gpu_frame_hash/` (`baseline_*` when recording, `now_*` when comparing), so a
//! mismatch can be reported as "N pixels differ, largest channel difference D" and looked at.
use anyhow::{anyhow, bail, Context, Result};
use std::path::{Path, PathBuf};
use unr_assets::asset::{list_assets, load_asset, peek_views};
use unr_gpu::pipeline::scene_gpu::ScenePass;
use unr_gpu::pipeline::{Meta, Pipeline};
use unr_render::graph::{self, ModelCaps};
use unr_render::scene::{BuildParams, LightBlock, Placed, RenderState, Scene};
use unr_world::components::{Light, NeuralSprite, RenderPolicy, Transform, Transient, GHOST_SLOT_KEY};
use unr_world::legacy;
use unr_world::World;

const DEFAULT_ENGINE: &str = "models__s50k_a60_r2/ema_k3_fp16_rdyn.engine";
/// the same resolution steps `Session` uses for the scene LOD of a dynamic engine
const LOD_STEPS: [usize; 9] = [32, 48, 64, 96, 128, 192, 256, 384, 512];
const W: u32 = 640;
const H: u32 = 360;

// ---- configuration --------------------------------------------------------------------------------------------------------

struct Cfg {
    engine: PathBuf,
    /// the engine as written into the recorded file (relative form, forward slashes)
    engine_label: String,
    cache_dir: PathBuf,
    data_root: PathBuf,
    calib_dir: PathBuf,
}

fn detect_cfg() -> Result<Cfg> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
    let settings: serde_json::Value = match std::fs::read(root.join("impostor_gui.json")) {
        Ok(b) => serde_json::from_slice(&b).context("impostor_gui.json is not valid JSON")?,
        Err(_) => serde_json::Value::Null,
    };
    let from_settings = |k: &str| settings[k].as_str().filter(|s| !s.is_empty()).map(PathBuf::from);
    let from_env = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let need = |env: &str, key: &str| {
        from_env(env).or_else(|| from_settings(key)).ok_or_else(|| anyhow!("no {key}: set {env} or put it in impostor_gui.json"))
    };
    let cache_dir = need("UNR_GOLDEN_CACHE", "cache_dir")?;
    let data_root = need("UNR_GOLDEN_DATA", "data_root")?;
    let calib_dir = need("UNR_GOLDEN_CALIB", "calib_dir")?;
    let engines_dir = from_env("UNR_GOLDEN_ENGINES").or_else(|| from_settings("engines_dir")).unwrap_or_else(|| root.join("engines"));
    let engine_rel = std::env::var("UNR_GOLDEN_ENGINE").unwrap_or_else(|_| DEFAULT_ENGINE.to_string());
    let p = PathBuf::from(&engine_rel);
    let engine = if p.is_absolute() { p } else { engines_dir.join(p) };
    if !engine.exists() {
        bail!("engine {} not found (set UNR_GOLDEN_ENGINE; build it in the GUI first)", engine.display());
    }
    Ok(Cfg { engine, engine_label: engine_rel.replace('\\', "/"), cache_dir, data_root, calib_dir })
}

fn pick_assets(cfg: &Cfg) -> Result<Vec<String>> {
    if let Ok(s) = std::env::var("UNR_GOLDEN_ASSETS") {
        let v: Vec<String> = s.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
        if !v.is_empty() {
            return Ok(v);
        }
    }
    Ok(list_assets(&cfg.cache_dir)?.into_iter().take(3).collect())
}

// ---- the scene ------------------------------------------------------------------------------------------------------------

/// The scene of `golden_plan.rs` with real assets (`names` are cycled over the objects), plus its aim highlight and placement ghost.
fn build_world(st: &RenderState, names: &[String]) -> World {
    let mut sc = Scene::default();
    for i in 0..9usize {
        let a = i as f64 * 0.9;
        let r = 3.0 + i as f64 * 3.0;
        let scale = 0.8 + (i % 4) as f64 * 0.3;
        let name = &names[i % names.len()];
        let zmin = st.bounds(name).zmin;
        sc.objects.push(Placed { asset: name.clone(), pos: [r * a.cos(), r * a.sin() + 2.0, -zmin * scale], yaw: a, scale });
    }
    // one object beside / behind the player and one beyond the draw distance: both must be culled
    sc.objects.push(Placed { asset: names[0].clone(), pos: [0.0, -9.5, 1.0], yaw: 0.0, scale: 1.0 });
    sc.objects.push(Placed { asset: names[0].clone(), pos: [0.0, 400.0, 1.0], yaw: 0.0, scale: 1.0 });
    for (i, p) in [[1.0, 3.0, 1.6], [-4.0, 6.0, 1.2], [6.0, 12.0, 2.0]].iter().enumerate() {
        sc.lights.push(LightBlock { pos: *p, color: [1.0, 0.8 - 0.1 * i as f32, 0.5], intensity: 1.0 + i as f32 * 0.25, range: 8.0 + i as f32 });
    }
    sc.player.pos = [0.5, -7.0, 0.0];
    sc.player.yaw = 1.45;
    sc.player.pitch = 0.05;
    sc.fov_deg = 70.0;
    sc.ambient = 0.7;
    sc.fog = 0.01;
    let mut world = legacy::import(&sc);
    let aimed = world.query::<NeuralSprite>().nth(1).unwrap().0;
    world.insert(aimed, RenderPolicy { tint_add: [0.10, 0.10, 0.16], ..RenderPolicy::default() });
    let ghost_asset = names[1 % names.len()].clone();
    let zmin = st.bounds(&ghost_asset).zmin;
    let g = world.spawn();
    world.insert(g, Transient);
    world.insert(g, Transform { position: [1.0, 0.0, -zmin], yaw: 0.0, pitch: 0.0, scale: 1.0 });
    world.insert(g, NeuralSprite { asset: ghost_asset });
    world.insert(g, RenderPolicy { tint_add: [0.0, 0.04, 0.10], alpha: 0.55, priority: 1.0, slot_key: Some(GHOST_SLOT_KEY), ..RenderPolicy::default() });
    world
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

// ---- running it -----------------------------------------------------------------------------------------------------------

struct Frame {
    label: String,
    w: u32,
    h: u32,
    pixels: Vec<u32>,
    /// objects in the draw list, of which this many got a network pass, and sprites deferred to later frames
    objs: usize,
    rendered: usize,
    deferred: usize,
}

/// The resolution steps the scene LOD may pick (what `Session::scene_ladder` gives with LOD on).
fn scene_ladder(pipe: &Pipeline, meta: &Meta) -> Vec<usize> {
    if !meta.multires {
        return vec![pipe.res];
    }
    match pipe.dyn_range() {
        Some((lo, hi)) => {
            let mut v: Vec<usize> = LOD_STEPS.iter().copied().filter(|r| *r >= lo && *r <= hi).collect();
            if !v.contains(&hi) {
                v.push(hi);
            }
            v
        }
        None => pipe.engine_resolutions(),
    }
}

/// One frame the way `Session::render_scene` draws it (build, render, wait, commit the sprite cache), minus DLSS and the governor.
/// `passes` = None renders with `Pipeline::render_scene` (the fixed pipeline); Some(list) renders that pass list.
fn draw(pipe: &mut Pipeline, st: &mut RenderState, world: &World, bp: &BuildParams, passes: Option<&[ScenePass]>, label: &str, out: &mut Vec<Frame>) -> Result<usize> {
    let f = st.build_frame(world, bp);
    match passes {
        None => pipe.render_scene(&f, 0)?,
        Some(list) => pipe.render_scene_passes(&f, 0, list)?,
    }
    let npix = (f.w as usize) * (f.h as usize);
    let pixels = pipe.wait_n(0, npix)?.pixels.to_vec();
    {
        let p = &*pipe;
        st.commit_sprites(&f, |s| p.sprite_filled(s));
    }
    out.push(Frame {
        label: label.to_string(),
        w: f.w,
        h: f.h,
        pixels,
        objs: f.objs.len(),
        rendered: f.objs.iter().filter(|o| !o.reuse).count(),
        deferred: f.deferred,
    });
    Ok(f.deferred)
}

/// `draw`, then more frames (at most 8) until no sprite is deferred any more.
fn draw_settled(pipe: &mut Pipeline, st: &mut RenderState, world: &World, bp: &BuildParams, passes: Option<&[ScenePass]>, label: &str, out: &mut Vec<Frame>) -> Result<()> {
    let mut deferred = draw(pipe, st, world, bp, passes, label, out)?;
    let mut i = 0;
    while deferred > 0 && i < 8 {
        i += 1;
        deferred = draw(pipe, st, world, bp, passes, &format!("{label}_settle{i}"), out)?;
    }
    Ok(())
}

/// The whole walk on a fresh pipeline (fresh CUDA buffers, fresh sprite cache), so two runs start from identical states.
/// `via_graph`: draw with the pass list of the default render graph instead of `render_scene`.
fn run_scenario(cfg: &Cfg, names: &[String], via_graph: bool) -> Result<Vec<Frame>> {
    if names.is_empty() {
        bail!("no assets to draw");
    }
    let meta = Meta::load(&cfg.engine)?;
    let engines = meta.expand(&cfg.engine);
    let mut uniq: Vec<String> = Vec::new();
    for n in names {
        if !uniq.contains(n) {
            uniq.push(n.clone());
        }
    }
    let mut max_views = 0;
    for n in &uniq {
        max_views = max_views.max(peek_views(&cfg.cache_dir.join(format!("{n}.gzc")))?);
    }
    let mut pipe = Pipeline::new(&meta, &engines, meta.res, max_views, false)?;
    let mut st = RenderState::new();
    for n in &uniq {
        let mut a = load_asset(n, &cfg.cache_dir, &cfg.data_root, &cfg.calib_dir, meta.src_res(), meta.fov_rad)?;
        pipe.add_resident(&a)?;
        a.raw = Vec::new(); // the pixels live on the GPU now
        st.hosts.insert(n.clone(), a);
    }
    let res_list = scene_ladder(&pipe, &meta);
    if res_list.len() > 1 {
        pipe.warm_resolutions(&res_list)?;
    }
    let bp = BuildParams {
        w: W,
        h: H,
        h_full: meta.h_full(),
        k: meta.k,
        multires: meta.multires,
        res: pipe.res,
        src_res: pipe.src_res,
        res_list,
        lod_scale: 1.0,
    };
    let mut world = build_world(&st, names);
    let graph_passes = if via_graph {
        let g = graph::parse(graph::DEFAULT_GRAPH, ModelCaps::of(&meta)).map_err(|e| anyhow!(e))?;
        Some(g.scene_passes())
    } else {
        None
    };
    let passes = graph_passes.as_deref();
    let mut out = Vec::new();
    draw_settled(&mut pipe, &mut st, &world, &bp, passes, "new", &mut out)?;
    move_player(&mut world, [0.01, 0.0, 0.0], 0.0);
    draw_settled(&mut pipe, &mut st, &world, &bp, passes, "moved_1cm", &mut out)?;
    move_player(&mut world, [0.0, 0.6, 0.0], 0.3);
    draw_settled(&mut pipe, &mut st, &world, &bp, passes, "moved_turned", &mut out)?;
    let first_light = world.query::<Light>().next().unwrap().0;
    world.despawn(first_light);
    let aimed = world.query::<NeuralSprite>().nth(1).unwrap().0;
    world.remove::<RenderPolicy>(aimed);
    draw_settled(&mut pipe, &mut st, &world, &bp, passes, "light_removed", &mut out)?;
    Ok(out)
}

#[test]
#[ignore = "needs an NVIDIA GPU, the TensorRT engine and the baked assets; run: cargo test -p unr-render --test gpu_frame_hash aov -- --ignored --nocapture"]
fn gpu_aov_views_show_something_and_differ_from_beauty() {
    use unr_gpu::pipeline::scene_gpu::GpuAov;
    let Some(_) = unr_gpu::device_name() else {
        eprintln!("no CUDA device found: nothing to check");
        return;
    };
    let cfg = detect_cfg().unwrap();
    let names = pick_assets(&cfg).unwrap();
    let meta = Meta::load(&cfg.engine).unwrap();
    let engines = meta.expand(&cfg.engine);
    let mut max_views = 0;
    for n in &names {
        max_views = max_views.max(peek_views(&cfg.cache_dir.join(format!("{n}.gzc"))).unwrap());
    }
    let mut pipe = Pipeline::new(&meta, &engines, meta.res, max_views, false).unwrap();
    let mut st = RenderState::new();
    for n in &names {
        if st.hosts.contains_key(n) {
            continue;
        }
        let mut a = load_asset(n, &cfg.cache_dir, &cfg.data_root, &cfg.calib_dir, meta.src_res(), meta.fov_rad).unwrap();
        pipe.add_resident(&a).unwrap();
        a.raw = Vec::new();
        st.hosts.insert(n.clone(), a);
    }
    let res_list = scene_ladder(&pipe, &meta);
    let bp = BuildParams { w: W, h: H, h_full: meta.h_full(), k: meta.k, multires: meta.multires, res: pipe.res, src_res: pipe.src_res, res_list, lod_scale: 1.0 };
    let world = build_world(&st, &names);
    // settle every sprite first, so each view below draws the same finished sprites
    let mut out = Vec::new();
    draw_settled(&mut pipe, &mut st, &world, &bp, None, "settle", &mut out).unwrap();
    let base = graph::parse(graph::DEFAULT_GRAPH, ModelCaps::of(&meta)).unwrap().scene_passes();
    let mut shots: Vec<(&str, Vec<u32>)> = Vec::new();
    for (label, view) in [("beauty", None), ("normal", Some(GpuAov::Normal)), ("alpha", Some(GpuAov::Alpha)), ("depth", Some(GpuAov::Depth))] {
        let mut list = base.clone();
        list.extend(view.map(ScenePass::Aov));
        let mut frames = Vec::new();
        draw(&mut pipe, &mut st, &world, &bp, Some(&list), label, &mut frames).unwrap();
        write_ppm(&ppm_path("aov", label), &frames[0]);
        shots.push((label, frames.remove(0).pixels));
    }
    for (label, px) in &shots[1..] {
        let (n, _) = diff(&shots[0].1, px);
        assert!(n > 1000, "the {label} view differs from beauty in only {n} pixels");
        let distinct = px.iter().collect::<std::collections::HashSet<_>>().len();
        assert!(distinct > 8, "the {label} view is flat ({distinct} colours)");
    }
    // alpha is grey: every pixel has r == g == b
    assert!(shots[2].1.iter().all(|p| (p >> 16) & 255 == (p >> 8) & 255 && (p >> 8) & 255 == p & 255), "the alpha view is not grey");
    println!("aov images: {}", out_dir().display());
}

/// A walk that drew nothing would record a meaningless hash.
fn sanity(frames: &[Frame]) {
    let f = &frames[0];
    assert!(f.objs >= 3, "the first frame draws only {} objects: the scene is not in view of the camera, so the hash would pin nothing", f.objs);
    assert!(f.rendered >= 1, "the first frame ran no network pass");
    for fr in frames {
        println!("  {:<22} {} objects, {} network passes, {} deferred", fr.label, fr.objs, fr.rendered, fr.deferred);
    }
}

// ---- hashing, images, the recorded file -----------------------------------------------------------------------------------

/// FNV-1a over the little-endian bytes of the packed pixels.
fn fnv1a(px: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for p in px {
        for b in p.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn out_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..").join("target").join("gpu_frame_hash")
}

fn ppm_path(prefix: &str, label: &str) -> PathBuf {
    out_dir().join(format!("{prefix}_{label}.ppm"))
}

fn write_ppm(path: &Path, f: &Frame) {
    let _ = std::fs::create_dir_all(out_dir());
    let mut v = format!("P6\n{} {}\n255\n", f.w, f.h).into_bytes();
    for &p in &f.pixels {
        v.extend_from_slice(&[(p >> 16) as u8, (p >> 8) as u8, p as u8]);
    }
    let _ = std::fs::write(path, v);
}

/// Pixels (0x00RRGGBB) of a `.ppm` written by `write_ppm`.
fn read_ppm(path: &Path) -> Option<Vec<u32>> {
    let b = std::fs::read(path).ok()?;
    let mut newlines = 0;
    let mut start = None;
    for (i, &c) in b.iter().enumerate() {
        if c == b'\n' {
            newlines += 1;
            if newlines == 3 {
                start = Some(i + 1);
                break;
            }
        }
    }
    let start = start?;
    Some(b[start..].chunks_exact(3).map(|c| ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | c[2] as u32).collect())
}

/// (pixels that differ, largest difference of any colour channel); the top byte is ignored (the images do not store it).
fn diff(a: &[u32], b: &[u32]) -> (usize, u32) {
    if a.len() != b.len() {
        return (usize::MAX, 0);
    }
    let (mut n, mut max) = (0usize, 0u32);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (x & 0x00FF_FFFF, y & 0x00FF_FFFF);
        if x != y {
            n += 1;
            for s in [0u32, 8, 16] {
                max = max.max(((x >> s) & 255).abs_diff((y >> s) & 255));
            }
        }
    }
    (n, max)
}

#[derive(Default)]
struct Golden {
    gpu: String,
    engine: String,
    assets: Vec<String>,
    /// (label, hash, "WxH")
    frames: Vec<(String, u64, String)>,
}

fn golden_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("golden").join("gpu_frame_hash.txt")
}

fn parse_golden(text: &str) -> Golden {
    let mut g = Golden::default();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, rest) = line.split_once(' ').unwrap_or((line, ""));
        match key {
            "gpu" => g.gpu = rest.to_string(),
            "engine" => g.engine = rest.to_string(),
            "assets" => g.assets = rest.split_whitespace().map(String::from).collect(),
            "frame" => {
                let mut it = rest.split_whitespace();
                if let (Some(label), Some(hash), Some(dims)) = (it.next(), it.next(), it.next()) {
                    if let Ok(h) = u64::from_str_radix(hash, 16) {
                        g.frames.push((label.to_string(), h, dims.to_string()));
                    }
                }
            }
            _ => {}
        }
    }
    g
}

fn render_golden(gpu: &str, cfg: &Cfg, names: &[String], frames: &[Frame]) -> String {
    let mut s = String::new();
    s.push_str("# GPU frame hashes of the scene walk in tests/gpu_frame_hash.rs (FNV-1a over the packed pixels).\n");
    s.push_str("# Valid only for this GPU, driver and engine file; re-record with UPDATE_GOLDEN=1 after an intended change.\n");
    s.push_str(&format!("gpu {gpu}\nengine {}\nassets {}\n", cfg.engine_label, names.join(" ")));
    for f in frames {
        s.push_str(&format!("frame {} {:016x} {}x{}\n", f.label, fnv1a(&f.pixels), f.w, f.h));
    }
    s
}

// ---- the two modes --------------------------------------------------------------------------------------------------------

fn record(cfg: &Cfg, gpu: &str, path: &Path) {
    let names = pick_assets(cfg).unwrap();
    println!("recording on {gpu} with engine {} and assets {names:?}", cfg.engine_label);
    println!("run 1:");
    let a = run_scenario(cfg, &names, false).unwrap();
    sanity(&a);
    println!("run 2 (fresh pipeline, to check the renderer is deterministic):");
    let b = run_scenario(cfg, &names, false).unwrap();
    for f in &a {
        write_ppm(&ppm_path("baseline", &f.label), f);
    }
    let mut unstable = Vec::new();
    if a.len() != b.len() {
        unstable.push(format!("{} frames in run 1, {} in run 2", a.len(), b.len()));
    }
    for (x, y) in a.iter().zip(&b) {
        let (hx, hy) = (fnv1a(&x.pixels), fnv1a(&y.pixels));
        if x.label != y.label || hx != hy {
            let (n, max) = diff(&x.pixels, &y.pixels);
            unstable.push(format!("{}: {hx:016x} vs {hy:016x} ({n} pixels differ, largest channel difference {max})", x.label));
        }
    }
    assert!(
        unstable.is_empty(),
        "the renderer is not deterministic on this machine, so nothing was recorded (a hash would flag noise as a regression):\n  {}\n\
         tell Claude which frames differ and by how much; a tolerance-based comparison may be needed instead",
        unstable.join("\n  ")
    );
    std::fs::write(path, render_golden(gpu, cfg, &names, &a)).unwrap();
    println!("\nrecorded {} frame hashes in {}", a.len(), path.display());
    println!("baseline images: {}", out_dir().display());
    // the graph's pass list must reproduce what was just recorded
    let g = parse_golden(&std::fs::read_to_string(path).unwrap());
    compare_mode(cfg, gpu, &g, true);
}

/// Both ways of drawing against the recorded hashes: `render_scene`, then the default graph's pass list.
fn compare(cfg: &Cfg, gpu: &str, g: &Golden) {
    compare_mode(cfg, gpu, g, false);
    compare_mode(cfg, gpu, g, true);
}

fn compare_mode(cfg: &Cfg, gpu: &str, g: &Golden, via_graph: bool) {
    let prefix = if via_graph { "graph" } else { "now" };
    println!("\ncomparing, drawing {}:", if via_graph { "with the default render graph's pass list" } else { "with render_scene" });
    let mut notes = Vec::new();
    if g.engine != cfg.engine_label {
        panic!("recorded with engine {} but this run uses {} (set UNR_GOLDEN_ENGINE, or re-record with UPDATE_GOLDEN=1)", g.engine, cfg.engine_label);
    }
    if g.gpu != gpu {
        notes.push(format!("note: recorded on '{}', running on '{gpu}'; hashes are expected to differ between GPUs", g.gpu));
    }
    let now = run_scenario(cfg, &g.assets, via_graph).unwrap();
    sanity(&now);
    let mut bad = Vec::new();
    if now.len() != g.frames.len() {
        bad.push(format!("{} frames now, {} recorded", now.len(), g.frames.len()));
    }
    for (f, (label, want, _)) in now.iter().zip(&g.frames) {
        write_ppm(&ppm_path(prefix, &f.label), f);
        let got = fnv1a(&f.pixels);
        if f.label != *label {
            bad.push(format!("frame order changed: now '{}', recorded '{label}'", f.label));
        } else if got != *want {
            let detail = match read_ppm(&ppm_path("baseline", label)) {
                Some(b) => {
                    let (n, max) = diff(&b, &f.pixels);
                    format!("{n} pixels differ from the baseline image, largest channel difference {max}")
                }
                None => "no baseline image to compare with (target/ was cleaned)".to_string(),
            };
            bad.push(format!("{label}: hash {got:016x}, recorded {want:016x} ({detail})"));
        }
    }
    for n in &notes {
        println!("{n}");
    }
    assert!(
        bad.is_empty(),
        "GPU frames differ from the recorded ones ({prefix}):\n  {}\n{}\nimages: {} ({prefix}_* vs baseline_*)",
        bad.join("\n  "),
        notes.join("\n"),
        out_dir().display()
    );
    println!("all {} frame hashes match", now.len());
}

#[test]
#[ignore = "needs an NVIDIA GPU, the TensorRT engine and the baked assets; run: cargo test -p unr-render --test gpu_frame_hash -- --ignored --nocapture"]
fn gpu_frame_hashes_match_recorded() {
    let Some(gpu) = unr_gpu::device_name() else {
        eprintln!("no CUDA device found: nothing to check");
        return;
    };
    let cfg = detect_cfg().unwrap();
    let path = golden_path();
    let recorded = std::fs::read_to_string(&path).ok().map(|t| parse_golden(&t)).filter(|g| !g.frames.is_empty() && !g.assets.is_empty());
    let update = std::env::var_os("UPDATE_GOLDEN").is_some();
    match recorded {
        Some(g) if !update => compare(&cfg, &gpu, &g),
        _ => record(&cfg, &gpu, &path),
    }
}
