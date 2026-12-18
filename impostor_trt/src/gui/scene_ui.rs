//! Scene mode UI (a child module of `gui`, so it can use `GuiApp`'s private fields).
//!
//! Side panel: choose what to place, ghost / light / world settings, save / load. Central view: the first-person image
//! (rendered by `Session::render_scene`: every asset drawn by the neural impostor), the crosshair, hotbar and a minimap.
//!
//! Mouse capture: click the view to capture the mouse (cursor hidden, recentred every frame, which also works on Windows
//! where winit cannot lock the cursor); Esc releases it.
use super::{GuiApp, ACCENT, GOOD, WARN};
use crate::pipeline::scene_gpu::MAX_OBJ;
use crate::scene::{ResidentExtents, MAX_DRAW_DIST};
use crate::session::{Session, Shown, MAX_RESIDENT};
use eframe::egui::{self, Color32, RichText};
use std::path::{Path, PathBuf};
use unr_runtime::unr_script::builder::{self, Band, BuilderState, Item, PopulateCfg};
use unr_runtime::unr_script::Key;

/// Save the scene as `.uscn`; the message says where it went and what could not be written back to the file.
fn do_save(s: &mut Session, path: &Path) -> anyhow::Result<String> {
    let r = s.save_scene(path)?;
    Ok(match r.warnings.first() {
        None => format!("Saved {}", r.path.display()),
        Some(w) => format!("Saved {} ({} thing(s) not written back, e.g. {w})", r.path.display(), r.warnings.len()),
    })
}

/// Load a `.uscn` (or an old `.json` through the importer); the message names the file actually read and the first problem.
fn do_load(s: &mut Session, path: &Path) -> anyhow::Result<String> {
    let (read, warnings) = s.load_scene(path)?;
    Ok(match warnings.first() {
        None => format!("Loaded {}", read.display()),
        Some(w) => format!("Loaded {} ({} problem(s): {w})", read.display(), warnings.len()),
    })
}

fn upload_scene(ctx: &egui::Context, tex: &mut Option<egui::TextureHandle>, size: &mut (u32, u32), sh: Shown) {
    let mut rgba = Vec::with_capacity(sh.pixels.len() * 4);
    for p in &sh.pixels {
        rgba.extend_from_slice(&[(*p >> 16) as u8, (*p >> 8) as u8, *p as u8, 255]);
    }
    let img = egui::ColorImage::from_rgba_unmultiplied([sh.w as usize, sh.h as usize], &rgba);
    match tex {
        Some(t) => t.set(img, egui::TextureOptions::LINEAR),
        None => *tex = Some(ctx.load_texture("view", img, egui::TextureOptions::LINEAR)),
    }
    *size = (sh.w, sh.h);
}

#[derive(Default)]
struct HudData {
    /// (label, selected, light colour)
    hotbar: Vec<(String, bool, Option<[f32; 3]>)>,
    player: [f64; 3],
    yaw: f64,
    objs: Vec<([f64; 2], f64)>,
    lights: Vec<[f64; 2]>,
    aim: Option<String>,
    aim_ok: bool,
    has_target: bool,
    msg: Option<String>,
    /// seconds until the on-screen message expires (0 = none showing)
    msg_left: f32,
}

impl GuiApp {
    /// Captures / releases the mouse for looking around.
    pub(super) fn set_look(&mut self, ctx: &egui::Context, on: bool) {
        if on == (self.look != 0) {
            return;
        }
        self.look = if on { 1 } else { 0 };
        if on {
            ctx.request_repaint(); // one frame to swallow the capture jump (look 1 -> 2); frames are otherwise only drawn on demand
        }
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorVisible(!on));
        ctx.send_viewport_cmd(egui::ViewportCommand::CursorGrab(if on { egui::CursorGrab::Confined } else { egui::CursorGrab::None }));
    }

    pub(super) fn ui_scene_panel(&mut self, ui: &mut egui::Ui) {
        let mut soft: Vec<anyhow::Error> = Vec::new();
        let mut notice: Option<String> = None;
        let mut leave = false;
        let mut settings_dirty = false;
        let path = PathBuf::from(&self.settings.scene_file);
        {
            let Some(s) = self.session.as_mut() else {
                ui.weak("Open a model first.");
                return;
            };
            if !s.scene_mode {
                if s.pipe.is_signature() {
                    ui.weak(crate::pipeline::scene_gpu::SIG_SCENE_MSG);
                    return;
                }
                ui.weak("Walk through a world of placed assets. Every asset is drawn by the neural impostor (warp + TensorRT) per object and per frame; light blocks light them using the network's normals.");
                if ui.button(RichText::new("Enter scene (walk mode)").strong().size(15.0)).clicked() {
                    soft.extend(s.enter_scene().err());
                }
            } else {
                if ui.button("Back to orbit viewer").clicked() {
                    leave = true;
                }
                ui.separator();
                ui.label(RichText::new("Selected item").strong().color(ACCENT));
                let mut st = BuilderState::read(&s.engine.world);
                let names = s.names.clone();
                let mut pick: Option<Item> = None;
                if ui.selectable_label(st.item == Item::Light, "Light block").clicked() {
                    pick = Some(Item::Light);
                }
                egui::ScrollArea::vertical().max_height(170.0).id_salt("scene_assets").show(ui, |ui| {
                    for n in &names {
                        let on = matches!(&st.item, Item::Asset(x) if x == n);
                        if ui.selectable_label(on, n.as_str()).clicked() {
                            pick = Some(Item::Asset(n.clone()));
                        }
                    }
                });
                if let Some(it) = pick {
                    if let Item::Asset(n) = &it {
                        soft.extend(s.ensure_resident(n).err());
                    }
                    st.select(it);
                }

                ui.add_space(4.0);
                if st.item == Item::Light {
                    ui.horizontal(|ui| {
                        ui.label("colour");
                        ui.color_edit_button_rgb(&mut st.light_color);
                    });
                    ui.add(egui::Slider::new(&mut st.light_intensity, 0.2..=4.0).text("intensity"));
                    ui.add(egui::Slider::new(&mut st.light_range, 2.0..=40.0).text("range (m)"));
                    ui.add(egui::Slider::new(&mut st.light_height, 0.2..=6.0).text("height (m)"));
                } else {
                    ui.add(egui::Slider::new(&mut st.scale, 0.05..=20.0).logarithmic(true).text("scale (m per R)"));
                    let mut yd = st.yaw.to_degrees();
                    if ui.add(egui::Slider::new(&mut yd, 0.0..=360.0).text("rotation")).changed() {
                        st.yaw = yd.to_radians();
                    }
                }
                ui.checkbox(&mut st.snap, "Snap to a 0.5 m grid").on_hover_text("G");
                BuilderState::write(&mut s.engine.world, st);

                ui.add_space(4.0);
                ui.separator();
                ui.label(RichText::new("World").strong().color(ACCENT));
                let mut fov = s.engine.fov_deg();
                ui.add(egui::Slider::new(&mut fov, 50.0..=110.0).text("field of view"));
                s.engine.set_fov_deg(fov);
                let env = s.engine.environment();
                let (mut ambient, mut fog) = (env.ambient, env.fog);
                ui.add(egui::Slider::new(&mut ambient, 0.1..=1.5).text("ambient light")).on_hover_text("1 = the assets as trained; lower it and the light blocks take over");
                ui.add(egui::Slider::new(&mut fog, 0.0..=0.05).text("fog"));
                s.engine.set_ambient(ambient);
                s.engine.set_fog(fog);
                ui.add(egui::Slider::new(&mut s.scene.sprite_tol_deg, 0.0..=3.0).text("sprite reuse (deg)"))
                    .on_hover_text("An object is only re-rendered by the network when you have moved enough for it to look different: when the view direction toward it changed by more than this, or a different set of source views applies. Turning your head, lights, fog, ambient and the crosshair highlight never re-render it. 0 = only when exactly unchanged.");
                ui.add(egui::Slider::new(&mut s.scene.frame_ms_target, 0.0..=100.0).step_by(1.0).text("max frame time (ms)"))
                    .on_hover_text("Upper limit for the time one scene frame may take (the renderer's CPU work plus waiting for the GPU; not vsync or the UI). The number of network passes per frame adapts to stay under it: when a frame runs over, fewer sprites are re-rendered, the most important first, and the rest keep their slightly older sprite until there is headroom again. 0 = off (the fixed budget below is used). It cannot go below the fixed cost of a frame (floor, sky, compositing, at least one pass); lower the render scale for that. The HUD shows the measured time.");
                ui.add(egui::Slider::new(&mut s.scene.sprite_budget, 0..=64).text("re-render budget / frame"))
                    .on_hover_text("Only used when 'max frame time' is 0. Most objects that get a new network pass per frame (0 = no limit). When many sprites go stale at once, which happens while you walk and turn, the most important ones (the placement ghost, objects without a sprite, the biggest and most outdated ones) are re-rendered first and the rest keep their slightly older sprite for a few frames. Lower = smoother movement, a little more lag in distant detail. Newly visible objects appear within a few frames.");
                if ui.add(egui::Slider::new(&mut self.settings.scene_scale, 0.25..=1.0).text("render scale")).on_hover_text("Internal resolution as a fraction of the window: the main speed knob").changed() {
                    settings_dirty = true;
                }
                if s.multires {
                    ui.checkbox(&mut s.lod, "Per-object resolution (LOD)").on_hover_text(
                        "Every object runs the network at a size that matches its size on screen: far objects get a small, cheap pass. \
                         Needs several engines or, best, one dynamic-resolution engine (Model > One dynamic-resolution engine).",
                    );
                    if s.lod {
                        ui.add(egui::Slider::new(&mut s.lod_scale, 0.5..=2.0).logarithmic(true).text("LOD quality"))
                            .on_hover_text("Network pixels per screen pixel of an object. 1 = sharp, lower = faster and softer, higher = oversampled");
                        let lad = s.scene_ladder();
                        if lad.len() < 2 {
                            ui.colored_label(WARN, "Only one resolution is available, so LOD has nothing to choose from. Build more engines or a dynamic one.");
                        } else {
                            ui.weak(format!("LOD steps: {} px", lad.iter().map(|r| r.to_string()).collect::<Vec<_>>().join(" / ")));
                        }
                    }
                } else {
                    ui.weak("Per-object resolution needs a multires model (this one was trained at a single resolution).");
                }

                ui.add_space(4.0);
                ui.separator();
                ui.label(RichText::new("Populate").strong().color(ACCENT));
                ui.weak("Scatter random assets around you, grouped by distance. Uses the current scale slider (with some variation).");
                let mut total = 0usize;
                {
                    let pop = &mut s.populate;
                    let mut remove_band: Option<usize> = None;
                    egui::Grid::new("pop_bands").num_columns(5).spacing([6.0, 4.0]).show(ui, |ui| {
                        ui.weak("band");
                        ui.weak("count");
                        ui.weak("from m");
                        ui.weak("to m");
                        ui.label("");
                        ui.end_row();
                        for (i, b) in pop.bands.iter_mut().enumerate() {
                            ui.add(egui::TextEdit::singleline(&mut b.label).desired_width(64.0));
                            ui.add(egui::DragValue::new(&mut b.count).speed(0.5));
                            ui.add(egui::DragValue::new(&mut b.min_m).speed(0.5));
                            ui.add(egui::DragValue::new(&mut b.max_m).speed(0.5));
                            if ui.small_button("x").on_hover_text("remove this band").clicked() {
                                remove_band = Some(i);
                            }
                            ui.end_row();
                            b.count = b.count.min(1000);
                            b.min_m = b.min_m.clamp(1.0, MAX_DRAW_DIST - 2.0);
                            b.max_m = b.max_m.clamp(1.0, MAX_DRAW_DIST - 1.0);
                        }
                    });
                    if let Some(i) = remove_band {
                        pop.bands.remove(i);
                    }
                    ui.horizontal(|ui| {
                        if ui.small_button("+ band").clicked() {
                            let n = pop.bands.len() + 1;
                            pop.bands.push(Band { label: format!("band {n}"), count: 10, min_m: 10.0, max_m: 40.0 });
                        }
                        if ui.small_button("reset bands").clicked() {
                            pop.bands = PopulateCfg::default().bands;
                        }
                    });
                    ui.add(egui::Slider::new(&mut pop.variety, 1..=MAX_RESIDENT).text("different assets"))
                        .on_hover_text("How many different assets to draw from. Each one takes VRAM, so at most this many are kept loaded at once.");
                    ui.add(egui::Slider::new(&mut pop.size_var, 0.0..=0.8).fixed_decimals(2).text("size variation"));
                    ui.add(egui::Slider::new(&mut pop.arc_deg, 30.0..=360.0).text("spread (deg)"))
                        .on_hover_text("360 = all around you; less = a wedge in front of where you are looking now");
                    ui.checkbox(&mut pop.clear_first, "Remove existing objects first");
                    ui.horizontal(|ui| {
                        ui.label("seed");
                        ui.add(egui::DragValue::new(&mut pop.seed))
                            .on_hover_text("0 = a new random arrangement every time; any other number gives the same arrangement again");
                    });
                    total = pop.bands.iter().map(|b| b.count).sum();
                }
                if ui.button(RichText::new(format!("Populate ({total} objects)")).strong()).clicked() {
                    match s.populate() {
                        Ok((placed, wanted)) if placed < wanted => {
                            notice = Some(format!("Placed {placed} of {wanted} objects ({} did not fit: widen the distance ranges)", wanted - placed));
                        }
                        Ok((placed, _)) => notice = Some(format!("Placed {placed} objects")),
                        Err(e) => soft.push(e),
                    }
                }
                if total > MAX_OBJ {
                    ui.weak(format!("More than {MAX_OBJ} objects: only the {MAX_OBJ} nearest visible ones are drawn at a time."));
                }

                ui.add_space(4.0);
                ui.separator();
                ui.label(RichText::new("Scene file").strong().color(ACCENT));
                if ui.add(egui::TextEdit::singleline(&mut self.settings.scene_file).desired_width(ui.available_width() - 8.0)).changed() {
                    settings_dirty = true;
                }
                ui.horizontal(|ui| {
                    if ui.button("Save").on_hover_text("F5 (writes a .uscn scene)").clicked() {
                        match do_save(s, &path) {
                            Ok(m) => notice = Some(m),
                            Err(e) => soft.push(e),
                        }
                    }
                    if ui.button("Load").on_hover_text("F9 (.uscn, or an old .json scene)").clicked() {
                        match do_load(s, &path) {
                            Ok(m) => notice = Some(m),
                            Err(e) => soft.push(e),
                        }
                    }
                    if ui.button("Clear").clicked() {
                        builder::clear_objects(&mut s.engine.world);
                        builder::clear_lights(&mut s.engine.world);
                    }
                    if ui.button("Back to start").clicked() {
                        s.engine.reset_player();
                    }
                });
                ui.weak(format!(
                    "{} objects, {} light blocks, {}/{} assets in VRAM",
                    s.engine.object_count(),
                    s.engine.light_count(),
                    s.scene.hosts.len(),
                    MAX_RESIDENT
                ));
                ui.collapsing("Controls", |ui| {
                    ui.label("Click the view to capture the mouse, Esc to release.");
                    ui.label("WASD walk | Shift sprint | Space jump | mouse look");
                    ui.label("V fly on / off | Space up, C down while flying");
                    ui.label("Left click place | Right click or X remove what you aim at");
                    ui.label("1-9 or wheel: pick item (1 = light block, then recent assets)");
                    ui.label("Q / E rotate | R / F scale (light block: height) | G snap");
                    ui.label("F5 save scene | F9 load scene");
                    ui.weak(format!("Only the {MAX_OBJ} nearest visible objects are drawn. Objects whose sprite did not change cost almost nothing, but every one that does change costs a network pass, so lower the render scale or the target resolution if it gets slow."));
                });
            }
        }
        if self.session.as_ref().map_or(false, |s| s.scene_mode) {
            self.ui_sharpen(ui, &mut soft);
        }
        if leave {
            if let Some(s) = self.session.as_mut() {
                soft.extend(s.exit_scene().err());
            }
        }
        if let Some(n) = notice {
            self.notice = Some(n);
        }
        if settings_dirty {
            self.save();
        }
        if let Some(e) = soft.into_iter().next() {
            self.fail(format!("{e:#}"));
        }
    }

    pub(super) fn ui_scene_central(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let ppp = ctx.pixels_per_point();
        let avail = ui.available_size();

        // internal render size: the panel's aspect, even numbers, at most 1920x1080
        let f = self.settings.scene_scale.clamp(0.25, 1.0) * ppp;
        let (mut wf, mut hf) = (avail.x * f, avail.y * f);
        let cap = (1920.0 / wf.max(1.0)).min(1080.0 / hf.max(1.0)).min(1.0);
        wf *= cap;
        hf *= cap;
        let (w, h) = (((wf as u32) & !1).max(96), ((hf as u32) & !1).max(64));

        let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.1) as f64;
        let (focused, esc) = ctx.input(|i| (i.focused, i.key_pressed(egui::Key::Escape)));
        if self.look != 0 && (!focused || esc) {
            self.set_look(&ctx, false);
        }

        // mouse look: raw relative device motion (egui::Event::MouseMoved), independent of where the cursor is.
        // No cursor recentring: that round trip through the OS is what made the view spin.
        let (mut mdx, mut mdy) = (0.0f64, 0.0f64);
        if self.look != 0 {
            let mut raw = egui::Vec2::ZERO;
            ctx.input(|i| {
                for e in &i.events {
                    if let egui::Event::MouseMoved(d) = e {
                        raw += *d;
                    }
                }
            });
            if self.look >= 2 {
                // device units are physical pixels; the controller's `mouse-sensitivity` turns them into radians
                mdx = raw.x as f64;
                mdy = raw.y as f64;
            }
            self.look = 2;
        }

        // keyboard / mouse buttons -> the engine's Input (named actions; `input.kdl` can rebind them). While a text field has focus or
        // the mouse is not captured nothing is fed, so scripts never need to know about UI focus.
        let looking = self.look != 0;
        let typing = ctx.wants_keyboard_input();
        let (mut save, mut load) = (false, false);
        let mut wheel = 0.0f64;
        let mut down: Vec<(Key, bool)> = Vec::new();
        ctx.input(|i| {
            use egui::Key as K;
            if !typing {
                let keys = [
                    (Key::W, K::W), (Key::A, K::A), (Key::S, K::S), (Key::D, K::D), (Key::C, K::C), (Key::V, K::V), (Key::Q, K::Q), (Key::E, K::E), (Key::R, K::R), (Key::F, K::F),
                    (Key::I, K::I), (Key::J, K::J), (Key::K, K::K), (Key::L, K::L),
                    (Key::G, K::G), (Key::X, K::X), (Key::Space, K::Space), (Key::Delete, K::Delete),
                    (Key::Num1, K::Num1), (Key::Num2, K::Num2), (Key::Num3, K::Num3), (Key::Num4, K::Num4), (Key::Num5, K::Num5),
                    (Key::Num6, K::Num6), (Key::Num7, K::Num7), (Key::Num8, K::Num8), (Key::Num9, K::Num9),
                ];
                for (k, ek) in keys {
                    down.push((k, i.key_down(ek)));
                }
                down.push((Key::Shift, i.modifiers.shift));
                save = i.key_pressed(K::F5);
                load = i.key_pressed(K::F9);
            }
            if looking && self.editor.gizmo.tool == super::gizmo::Tool::Walk {
                down.push((Key::MouseLeft, i.pointer.button_down(egui::PointerButton::Primary)));
                down.push((Key::MouseRight, i.pointer.button_down(egui::PointerButton::Secondary)));
                wheel = i.raw_scroll_delta.y as f64;
            } else {
                down.push((Key::MouseLeft, false));
                down.push((Key::MouseRight, false));
            }
        });

        let scene_path = PathBuf::from(&self.settings.scene_file);
        let continuous = self.continuous; // the benchmark checkbox still forces a frame every update
        let mut soft: Vec<anyhow::Error> = Vec::new();
        let mut fatal: Option<anyhow::Error> = None;
        let mut notice: Option<String> = None;
        let mut shown: Option<Shown> = None;
        let mut redraw = false;
        let mut want_look: Option<bool> = None;
        let mut hud = HudData::default();
        {
            let Some(s) = self.session.as_mut() else { return };
            if typing {
                s.engine.input.release_all();
            }
            for (k, d) in &down {
                s.engine.input.set_down(*k, *d);
            }
            s.engine.input.mouse_motion(mdx, mdy);
            s.engine.input.scroll(wheel);
            if save {
                match do_save(s, &scene_path) {
                    Ok(m) => notice = Some(m),
                    Err(e) => soft.push(e),
                }
            }
            if load {
                match do_load(s, &scene_path) {
                    Ok(m) => notice = Some(m),
                    Err(e) => soft.push(e),
                }
            }

            // one engine tick: the player, the camera and the editor tool are scripts; they read the input above
            let out = s.engine.tick(dt, &ResidentExtents(&s.scene.hosts));
            for a in &out.preload {
                soft.extend(s.ensure_resident(a).err());
            }
            if let Some(on) = out.grab_cursor {
                want_look = Some(on);
            }
            for l in s.engine.take_log() {
                self.log.push_back(format!("[script] {l}"));
            }
            if continuous {
                s.dirty = true;
            }
            // On demand: the scene is rendered only when something that decides the image changed (player, mouse look, objects,
            // lights, settings, window size, ...). Otherwise nothing is submitted, the GPU idles and the last frame is just flushed.
            match s.render_scene_on_demand(w, h) {
                Ok((sh, changed)) => {
                    shown = sh;
                    redraw = changed;
                }
                Err(e) => fatal = Some(e),
            }

            // HUD data
            let st = BuilderState::read(&s.engine.world);
            let (ppos, pyaw) = s.engine.view().unwrap_or(([0.0; 3], 0.0));
            hud.player = ppos;
            hud.yaw = pyaw;
            for it in st.hotbar() {
                let sel = it == st.item;
                match it {
                    Item::Light => hud.hotbar.push(("Light".to_string(), sel, Some(st.light_color))),
                    Item::Asset(n) => hud.hotbar.push((n, sel, None)),
                }
            }
            {
                use unr_world::components::{Light, NeuralSprite, Transform, Transient};
                let wd = &s.engine.world;
                for (e, sp) in wd.query::<NeuralSprite>() {
                    if let (false, Some(t)) = (wd.has::<Transient>(e), wd.get::<Transform>(e)) {
                        hud.objs.push(([t.position[0], t.position[1]], s.scene.footprint(&sp.asset, t.scale)));
                    }
                }
                for (e, _) in wd.query::<Light>() {
                    if let (false, Some(t)) = (wd.has::<Transient>(e), wd.get::<Transform>(e)) {
                        hud.lights.push([t.position[0], t.position[1]]);
                    }
                }
            }
            hud.aim = st.aim.hit.and_then(|e| {
                let wd = &s.engine.world;
                if let Some(sp) = wd.get::<unr_world::components::NeuralSprite>(e) {
                    Some(format!("{} (right click removes)", sp.asset))
                } else if wd.has::<unr_world::components::Light>(e) {
                    Some("light block (right click removes)".to_string())
                } else {
                    None
                }
            });
            hud.aim_ok = st.aim.valid;
            hud.has_target = st.aim.target.is_some();
            if let Some((m, left)) = s.engine.message() {
                hud.msg = Some(m.to_string());
                hud.msg_left = left;
            }
        }
        if let Some(on) = want_look {
            self.set_look(&ctx, on);
        }
        // One more frame after every submitted one: the pipeline hands back frame N-1, the next (unchanged) update flushes frame N.
        // Then nothing is requested at all; egui wakes on input events (keys, mouse look, clicks) by itself.
        if redraw || continuous {
            ctx.request_repaint();
        }
        if hud.msg_left > 0.0 {
            ctx.request_repaint_after(std::time::Duration::from_secs_f32(hud.msg_left + 0.02)); // UI only: hides the message, no GPU work
        }
        if let Some(n) = notice {
            self.notice = Some(n);
        }
        if let Some(e) = soft.into_iter().next() {
            self.fail(format!("{e:#}"));
        }
        if let Some(e) = fatal {
            self.set_look(&ctx, false);
            self.fail_session(e);
            return;
        }
        if let Some(sh) = shown {
            upload_scene(&ctx, &mut self.tex, &mut self.tex_size, sh);
            ctx.request_repaint(); // the stats bar was drawn before this frame arrived
        }
        let Some(tex) = &self.tex else {
            ui.spinner();
            return;
        };
        let resp = ui.add(egui::Image::new((tex.id(), avail)).sense(egui::Sense::click_and_drag()));
        let walking = self.editor.gizmo.tool == super::gizmo::Tool::Walk;
        if walking && self.look == 0 && resp.clicked() {
            self.set_look(&ctx, true);
        }
        // editing tools: look around only while the right button is held
        if !walking {
            let (pressed, held) = ctx.input(|i| (i.pointer.button_pressed(egui::PointerButton::Secondary), i.pointer.button_down(egui::PointerButton::Secondary)));
            if pressed && resp.hovered() {
                self.set_look(&ctx, true);
            } else if !held {
                self.set_look(&ctx, false);
            }
        }

        // ---- overlay
        let painter = ui.painter_at(resp.rect);
        let c = resp.rect.center();
        let cross = if hud.aim.is_some() {
            Color32::from_rgb(255, 120, 100)
        } else if hud.has_target && !hud.aim_ok {
            WARN
        } else {
            Color32::from_white_alpha(230)
        };
        let st = egui::Stroke::new(2.0f32, cross);
        painter.line_segment([c + egui::vec2(-9.0, 0.0), c + egui::vec2(-3.0, 0.0)], st);
        painter.line_segment([c + egui::vec2(3.0, 0.0), c + egui::vec2(9.0, 0.0)], st);
        painter.line_segment([c + egui::vec2(0.0, -9.0), c + egui::vec2(0.0, -3.0)], st);
        painter.line_segment([c + egui::vec2(0.0, 3.0), c + egui::vec2(0.0, 9.0)], st);
        if let Some(a) = &hud.aim {
            painter.text(c + egui::vec2(14.0, 10.0), egui::Align2::LEFT_TOP, a.as_str(), egui::FontId::proportional(13.0), Color32::from_rgb(255, 190, 170));
        }

        if !walking && self.look == 0 {
            painter.text(egui::pos2(c.x, resp.rect.top() + 18.0), egui::Align2::CENTER_CENTER, "Hold right mouse to look  |  Walk tool to play and build", egui::FontId::proportional(13.0), Color32::WHITE);
        }
        if walking && self.look == 0 {
            painter.text(c + egui::vec2(0.0, -60.0), egui::Align2::CENTER_CENTER, "Click to capture the mouse  (Esc releases)", egui::FontId::proportional(16.0), Color32::WHITE);
        }
        if let Some(m) = &hud.msg {
            painter.text(egui::pos2(c.x, resp.rect.bottom() - 62.0), egui::Align2::CENTER_BOTTOM, m.as_str(), egui::FontId::proportional(14.0), WARN);
        }

        // hotbar
        let (bw, bh) = (108.0f32, 28.0f32);
        let n = hud.hotbar.len() as f32;
        let x0 = c.x - (n * (bw + 4.0) - 4.0) / 2.0;
        let y0 = resp.rect.bottom() - bh - 12.0;
        for (i, (label, sel, col)) in hud.hotbar.iter().enumerate() {
            let r = egui::Rect::from_min_size(egui::pos2(x0 + i as f32 * (bw + 4.0), y0), egui::vec2(bw, bh));
            painter.rect_filled(r, 4.0, if *sel { Color32::from_rgba_unmultiplied(70, 110, 200, 225) } else { Color32::from_black_alpha(150) });
            let mut tx = 7.0;
            if let Some(cc) = col {
                let sw = egui::Rect::from_min_size(r.min + egui::vec2(6.0, 6.0), egui::vec2(16.0, 16.0));
                painter.rect_filled(sw, 2.0, Color32::from_rgb((cc[0] * 255.0) as u8, (cc[1] * 255.0) as u8, (cc[2] * 255.0) as u8));
                tx = 28.0;
            }
            let short: String = label.chars().take(11).collect();
            painter.text(r.min + egui::vec2(tx, 7.0), egui::Align2::LEFT_TOP, format!("{} {}", i + 1, short), egui::FontId::proportional(12.0), Color32::WHITE);
        }

        // minimap (north = +Y): the player, placed objects (to scale) and light blocks
        let mm = egui::Rect::from_min_size(resp.rect.right_top() + egui::vec2(-168.0, 8.0), egui::vec2(160.0, 160.0));
        painter.rect_filled(mm, 4.0, Color32::from_black_alpha(150));
        let mc = mm.center();
        let pxm = 76.0 / 16.0; // 16 m radius
        let to_map = |p: [f64; 2]| mc + egui::vec2(((p[0] - hud.player[0]) * pxm) as f32, (-(p[1] - hud.player[1]) * pxm) as f32);
        for (p, r) in &hud.objs {
            let q = to_map(*p);
            if (q - mc).length() < 76.0 {
                painter.circle_filled(q, ((*r * pxm) as f32).max(2.5), Color32::from_rgb(110, 160, 240));
            }
        }
        for p in &hud.lights {
            let q = to_map(*p);
            if (q - mc).length() < 76.0 {
                painter.circle_filled(q, 3.0, Color32::from_rgb(255, 210, 90));
            }
        }
        let dir = egui::vec2(hud.yaw.cos() as f32, -(hud.yaw.sin() as f32));
        painter.line_segment([mc, mc + dir * 16.0], egui::Stroke::new(2.0f32, GOOD));
        painter.circle_filled(mc, 4.0, Color32::WHITE);
        self.ui_gizmo(ui, &resp);
    }
}
