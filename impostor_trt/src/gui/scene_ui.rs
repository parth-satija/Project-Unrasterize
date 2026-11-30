//! Scene mode UI (a child module of `gui`, so it can use `GuiApp`'s private fields).
//!
//! Side panel: choose what to place, ghost / light / world settings, save / load. Central view: the first-person image
//! (rendered by `Session::render_scene`: every asset drawn by the neural impostor), the crosshair, hotbar and a minimap.
//!
//! Mouse capture: click the view to capture the mouse (cursor hidden, recentred every frame, which also works on Windows
//! where winit cannot lock the cursor); Esc releases it.
use super::{GuiApp, ACCENT, GOOD, WARN};
use crate::pipeline::scene_gpu::MAX_OBJ;
use crate::scene::{Band, Hit, Item, MoveInput, Player, PopulateCfg, MAX_DRAW_DIST};
use crate::session::{Shown, MAX_RESIDENT};
use eframe::egui::{self, Color32, RichText};
use std::path::PathBuf;

/// radians of rotation per physical pixel of mouse movement
const MOUSE_SENS: f64 = 0.0024;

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
    lines: Vec<String>,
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
                let names = s.names.clone();
                let mut pick: Option<Item> = None;
                if ui.selectable_label(s.world.item == Item::Light, "Light block").clicked() {
                    pick = Some(Item::Light);
                }
                egui::ScrollArea::vertical().max_height(170.0).id_salt("scene_assets").show(ui, |ui| {
                    for n in &names {
                        let on = matches!(&s.world.item, Item::Asset(x) if x == n);
                        if ui.selectable_label(on, n.as_str()).clicked() {
                            pick = Some(Item::Asset(n.clone()));
                        }
                    }
                });
                if let Some(it) = pick {
                    if let Item::Asset(n) = &it {
                        soft.extend(s.ensure_resident(n).err());
                    }
                    s.world.select(it);
                }

                ui.add_space(4.0);
                if s.world.item == Item::Light {
                    ui.horizontal(|ui| {
                        ui.label("colour");
                        ui.color_edit_button_rgb(&mut s.world.light_color);
                    });
                    ui.add(egui::Slider::new(&mut s.world.light_intensity, 0.2..=4.0).text("intensity"));
                    ui.add(egui::Slider::new(&mut s.world.light_range, 2.0..=40.0).text("range (m)"));
                    ui.add(egui::Slider::new(&mut s.world.light_height, 0.2..=6.0).text("height (m)"));
                } else {
                    ui.add(egui::Slider::new(&mut s.world.scale, 0.05..=20.0).logarithmic(true).text("scale (m per R)"));
                    let mut yd = s.world.yaw.to_degrees();
                    if ui.add(egui::Slider::new(&mut yd, 0.0..=360.0).text("rotation")).changed() {
                        s.world.yaw = yd.to_radians();
                    }
                }
                ui.checkbox(&mut s.world.snap, "Snap to a 0.5 m grid").on_hover_text("G");

                ui.add_space(4.0);
                ui.separator();
                ui.label(RichText::new("World").strong().color(ACCENT));
                ui.add(egui::Slider::new(&mut s.world.scene.fov_deg, 50.0..=110.0).text("field of view"));
                ui.add(egui::Slider::new(&mut s.world.scene.ambient, 0.1..=1.5).text("ambient light")).on_hover_text("1 = the assets as trained; lower it and the light blocks take over");
                ui.add(egui::Slider::new(&mut s.world.scene.fog, 0.0..=0.05).text("fog"));
                ui.add(egui::Slider::new(&mut s.world.sprite_tol_deg, 0.0..=3.0).text("sprite reuse (deg)"))
                    .on_hover_text("An object is only re-rendered by the network when you have moved enough for it to look different: when the view direction toward it changed by more than this, or a different set of source views applies. Turning your head, lights, fog, ambient and the crosshair highlight never re-render it. 0 = only when exactly unchanged.");
                ui.add(egui::Slider::new(&mut s.world.frame_ms_target, 0.0..=100.0).step_by(1.0).text("max frame time (ms)"))
                    .on_hover_text("Upper limit for the time one scene frame may take (the renderer's CPU work plus waiting for the GPU; not vsync or the UI). The number of network passes per frame adapts to stay under it: when a frame runs over, fewer sprites are re-rendered, the most important first, and the rest keep their slightly older sprite until there is headroom again. 0 = off (the fixed budget below is used). It cannot go below the fixed cost of a frame (floor, sky, compositing, at least one pass); lower the render scale for that. The HUD shows the measured time.");
                ui.add(egui::Slider::new(&mut s.world.sprite_budget, 0..=64).text("re-render budget / frame"))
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
                    let pop = &mut s.world.populate;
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
                    if ui.button("Save").on_hover_text("F5").clicked() {
                        match s.world.save(&path) {
                            Ok(()) => notice = Some(format!("Saved {}", path.display())),
                            Err(e) => soft.push(e),
                        }
                    }
                    if ui.button("Load").on_hover_text("F9").clicked() {
                        match s.world.load(&path) {
                            Ok(names) => {
                                for n in names {
                                    soft.extend(s.ensure_resident(&n).err());
                                }
                                notice = Some(format!("Loaded {}", path.display()));
                            }
                            Err(e) => soft.push(e),
                        }
                    }
                    if ui.button("Clear").clicked() {
                        s.world.scene.objects.clear();
                        s.world.scene.lights.clear();
                    }
                    if ui.button("Back to start").clicked() {
                        s.world.scene.player = Player::default();
                    }
                });
                ui.weak(format!(
                    "{} objects, {} light blocks, {}/{} assets in VRAM",
                    s.world.scene.objects.len(),
                    s.world.scene.lights.len(),
                    s.world.hosts.len(),
                    MAX_RESIDENT
                ));
                ui.collapsing("Controls", |ui| {
                    ui.label("Click the view to capture the mouse, Esc to release.");
                    ui.label("WASD walk | Shift sprint | Space jump | mouse look");
                    ui.label("Left click place | Right click or X remove what you aim at");
                    ui.label("1-9 or wheel: pick item (1 = light block, then recent assets)");
                    ui.label("Q / E rotate | R / F scale (light block: height) | G snap");
                    ui.label("F5 save scene | F9 load scene");
                    ui.weak(format!("Only the {MAX_OBJ} nearest visible objects are drawn. Objects whose sprite did not change cost almost nothing, but every one that does change costs a network pass, so lower the render scale or the target resolution if it gets slow."));
                });
            }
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
        let (mut dyaw, mut dpitch) = (0.0f64, 0.0f64);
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
                // device units are physical pixels
                dyaw = -(raw.x as f64) * MOUSE_SENS;
                dpitch = -(raw.y as f64) * MOUSE_SENS;
            }
            self.look = 2;
        }

        // keyboard / mouse buttons
        let looking = self.look != 0;
        let typing = ctx.wants_keyboard_input();
        let mut mv = MoveInput::default();
        let (mut rot, mut scl) = (0i32, 0i32);
        let (mut toggle_snap, mut del, mut save, mut load) = (false, false, false, false);
        let mut slot: Option<usize> = None;
        let (mut place, mut remove, mut wheel) = (false, false, 0i32);
        ctx.input(|i| {
            use egui::Key as K;
            if !typing {
                mv.fwd = i.key_down(K::W) as i32 as f64 - i.key_down(K::S) as i32 as f64;
                mv.strafe = i.key_down(K::D) as i32 as f64 - i.key_down(K::A) as i32 as f64;
                mv.sprint = i.modifiers.shift;
                mv.jump = i.key_down(K::Space);
                rot = i.key_pressed(K::E) as i32 - i.key_pressed(K::Q) as i32;
                scl = i.key_pressed(K::R) as i32 - i.key_pressed(K::F) as i32;
                toggle_snap = i.key_pressed(K::G);
                del = i.key_pressed(K::Delete) || i.key_pressed(K::X);
                save = i.key_pressed(K::F5);
                load = i.key_pressed(K::F9);
                let nums = [K::Num1, K::Num2, K::Num3, K::Num4, K::Num5, K::Num6, K::Num7, K::Num8, K::Num9];
                for (n, k) in nums.iter().enumerate() {
                    if i.key_pressed(*k) {
                        slot = Some(n);
                    }
                }
            }
            if looking {
                place = i.pointer.button_pressed(egui::PointerButton::Primary);
                remove = i.pointer.button_pressed(egui::PointerButton::Secondary);
                let sy = i.raw_scroll_delta.y;
                wheel = if sy > 0.5 { -1 } else if sy < -0.5 { 1 } else { 0 };
            }
        });

        let scene_path = PathBuf::from(&self.settings.scene_file);
        let continuous = self.continuous; // the benchmark checkbox still forces a frame every update
        let mut soft: Vec<anyhow::Error> = Vec::new();
        let mut fatal: Option<anyhow::Error> = None;
        let mut notice: Option<String> = None;
        let mut shown: Option<Shown> = None;
        let mut redraw = false;
        let mut hud = HudData::default();
        {
            let Some(s) = self.session.as_mut() else { return };
            {
                let pl = &mut s.world.scene.player;
                pl.yaw = (pl.yaw + dyaw).rem_euclid(std::f64::consts::TAU);
                pl.pitch = (pl.pitch + dpitch).clamp(-1.5, 1.5);
            }
            s.world.step(mv, dt);

            // item selection
            let bar = s.world.hotbar();
            let cur = bar.iter().position(|x| *x == s.world.item).unwrap_or(0);
            let mut want: Option<Item> = None;
            if let Some(n) = slot {
                if let Some(it) = bar.get(n) {
                    want = Some(it.clone());
                }
            }
            if wheel != 0 {
                let n = bar.len() as i32;
                want = Some(bar[((cur as i32 + wheel).rem_euclid(n)) as usize].clone());
            }
            if let Some(it) = want {
                if let Item::Asset(n) = &it {
                    soft.extend(s.ensure_resident(n).err());
                }
                s.world.select(it);
            }
            if rot != 0 {
                s.world.yaw = (s.world.yaw + rot as f64 * 15f64.to_radians()).rem_euclid(std::f64::consts::TAU);
            }
            if scl != 0 {
                if s.world.item == Item::Light {
                    s.world.light_height = (s.world.light_height + 0.25 * scl as f64).clamp(0.2, 6.0);
                } else {
                    s.world.scale = (s.world.scale * 1.1f64.powi(scl)).clamp(0.05, 20.0);
                }
            }
            if toggle_snap {
                s.world.snap = !s.world.snap;
            }
            if save {
                match s.world.save(&scene_path) {
                    Ok(()) => notice = Some(format!("Saved {}", scene_path.display())),
                    Err(e) => soft.push(e),
                }
            }
            if load {
                match s.world.load(&scene_path) {
                    Ok(names) => {
                        for n in names {
                            soft.extend(s.ensure_resident(&n).err());
                        }
                        notice = Some(format!("Loaded {}", scene_path.display()));
                    }
                    Err(e) => soft.push(e),
                }
            }

            s.world.update_aim();
            if place {
                s.world.place();
            }
            if remove || del {
                s.world.remove_aimed();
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
            let pl = &s.world.scene.player;
            hud.lines.push(format!("{:.0} fps | gpu {:.1} ms | {}x{} | {}", s.fps, s.gpu_ms, w, h, s.last_info));
            hud.lines.push(format!("x {:.1}  y {:.1}  z {:.1}  heading {:.0} deg{}", pl.pos[0], pl.pos[1], pl.pos[2], pl.yaw.to_degrees(), if s.world.snap { "  [snap]" } else { "" }));
            hud.player = pl.pos;
            hud.yaw = pl.yaw;
            for it in s.world.hotbar() {
                let sel = it == s.world.item;
                match it {
                    Item::Light => hud.hotbar.push(("Light".to_string(), sel, Some(s.world.light_color))),
                    Item::Asset(n) => hud.hotbar.push((n, sel, None)),
                }
            }
            hud.objs = s.world.scene.objects.iter().map(|o| ([o.pos[0], o.pos[1]], s.world.footprint(&o.asset, o.scale))).collect();
            hud.lights = s.world.scene.lights.iter().map(|l| [l.pos[0], l.pos[1]]).collect();
            hud.aim = match s.world.aim.hit {
                Some(Hit::Object(i)) => s.world.scene.objects.get(i).map(|o| format!("{} (right click removes)", o.asset)),
                Some(Hit::Light(_)) => Some("light block (right click removes)".to_string()),
                None => None,
            };
            hud.aim_ok = s.world.aim.valid;
            hud.has_target = s.world.aim.target.is_some();
            hud.msg = s.world.msg.as_ref().filter(|(_, t)| t.elapsed().as_secs_f32() < 2.5).map(|(m, _)| m.clone());
            hud.msg_left = s.world.msg.as_ref().map_or(0.0, |(_, t)| (2.5 - t.elapsed().as_secs_f32()).max(0.0));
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
        }
        let Some(tex) = &self.tex else {
            ui.spinner();
            return;
        };
        let resp = ui.add(egui::Image::new((tex.id(), avail)).sense(egui::Sense::click()));
        if self.look == 0 && resp.clicked() {
            self.set_look(&ctx, true);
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

        let galley = painter.layout_no_wrap(hud.lines.join("\n"), egui::FontId::monospace(12.0), Color32::WHITE);
        let box_rect = egui::Rect::from_min_size(resp.rect.left_top() + egui::vec2(8.0, 8.0), galley.size() + egui::vec2(12.0, 8.0));
        painter.rect_filled(box_rect, 4.0, Color32::from_black_alpha(165));
        painter.galley(box_rect.min + egui::vec2(6.0, 4.0), galley, Color32::WHITE);
        if self.look == 0 {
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
    }
}
