//! Engine editor UI: sidebar tabs, world outliner + inspector, render graph and debug views.
use super::{DialogKind, GuiApp};
use unr_script::builder::{BuilderState, Item};
use eframe::egui::{self, RichText};
use unr_render::aov::Aov;
use unr_render::graph::PassKind;
use unr_world::components::{Camera, Light, Name, NeuralSprite, Parent, RenderPolicy, Scripts, SrMode, Transform, Transient};
use unr_world::pose::{active_camera, root_of};
use unr_world::Uid;

#[derive(Clone, Copy, PartialEq, Default)]
pub(super) enum Tab {
    Inspector,
    #[default]
    Model,
    View,
    Scene,
    Render,
    Settings,
}

#[derive(Default)]
pub(super) struct EditorUi {
    pub tab: Tab,
    pub(super) selected: Option<Uid>,
    pub(super) gizmo: super::gizmo::Gizmo,
    filter: String,
}

impl GuiApp {
    /// Unity-style layout: toolbar, Hierarchy left, Inspector right, Project / Console below, the view in the middle.
    pub(super) fn ui_layout(&mut self, ctx: &egui::Context) {
        egui::TopBottomPanel::top("toolbar").show(ctx, |ui| self.ui_toolbar(ui));
        egui::TopBottomPanel::bottom("stats").show(ctx, |ui| self.ui_stats(ui));
        egui::SidePanel::left("hierarchy").resizable(true).default_width(230.0).min_width(180.0).show(ctx, |ui| self.ui_hierarchy(ui));
        egui::SidePanel::right("inspector_dock").resizable(true).default_width(350.0).min_width(300.0).max_width((ctx.screen_rect().width() * 0.35).max(320.0)).show(ctx, |ui| self.ui_sidebar(ui));
        // added after the side panels so it sits under the view only
        egui::TopBottomPanel::bottom("dock").resizable(true).default_height(170.0).show(ctx, |ui| self.ui_dock(ui));
    }

    /// The renderer's numbers, formerly drawn over the picture.
    fn ui_stats(&mut self, ui: &mut egui::Ui) {
        let Some(s) = self.session.as_ref() else {
            ui.weak("No model open");
            return;
        };
        if !s.scene_mode {
            ui.monospace(s.status());
            return;
        }
        let (w, h) = self.tex_size;
        let (p, yaw) = s.engine.view().unwrap_or(([0.0; 3], 0.0));
        let snap = if BuilderState::read(&s.engine.world).snap { "  [snap]" } else { "" };
        ui.monospace(format!("{:.0} fps | gpu {:.1} ms | {w}x{h} | x {:.1}  y {:.1}  z {:.1}  heading {:.0} deg{snap}", s.fps, s.gpu_ms, p[0], p[1], p[2], yaw.to_degrees()));
        ui.monospace(s.last_info.as_str());
    }

    fn ui_toolbar(&mut self, ui: &mut egui::Ui) {
        let mut toggle = false;
        let mut light = false;
        let scene = self.session.as_ref().map(|s| s.scene_mode);
        egui::menu::bar(ui, |ui| {
            ui.menu_button("File", |ui| {
                if ui.button("Open checkpoint...").clicked() {
                    self.open_dialog(DialogKind::Ckpt);
                    ui.close_menu();
                }
                if ui.button("Open engine...").clicked() {
                    self.open_dialog(DialogKind::Engine);
                    ui.close_menu();
                }
            });
            ui.menu_button("GameObject", |ui| {
                if ui.add_enabled(scene == Some(true), egui::Button::new("Light")).clicked() {
                    light = true;
                    ui.close_menu();
                }
            });
            ui.separator();
            let label = if scene == Some(true) { "Asset view" } else { "Scene view" };
            toggle = ui.add_enabled(scene.is_some(), egui::Button::new(label)).clicked();
            if scene == Some(true) {
                ui.separator();
                self.ui_gizmo_buttons(ui);
            }
        });
        let Some(s) = self.session.as_mut() else { return };
        if light {
            let w = &mut s.engine.world;
            let e = w.spawn();
            w.insert(e, Name("light".into()));
            w.insert(e, Transform::at([0.0, 0.0, 2.0]));
            w.insert(e, Light { size: 0.3, color: [1.0; 3], intensity: 1.0, range: 10.0 });
            self.editor.selected = w.uid(e);
            self.editor.tab = Tab::Inspector;
        }
        if toggle {
            let entering = !s.scene_mode;
            let r = if entering { s.enter_scene() } else { s.exit_scene() };
            match r {
                Ok(()) => self.editor.tab = if entering { Tab::Inspector } else { Tab::View },
                Err(e) => self.fail(format!("{e:#}")),
            }
        }
    }

    fn ui_dock(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.show_log, false, "Project");
            ui.selectable_value(&mut self.show_log, true, "Console");
            if self.show_log && ui.small_button("Clear").clicked() {
                self.log.clear();
            }
        });
        ui.separator();
        if self.show_log {
            egui::ScrollArea::vertical().id_salt("console").stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
                for l in &self.log {
                    ui.monospace(l.as_str());
                }
            });
            return;
        }
        let mut error = None;
        let Some(s) = self.session.as_mut() else {
            ui.weak("Open a model to list its assets.");
            return;
        };
        let mut pick = None;
        egui::ScrollArea::vertical().id_salt("project").auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                for (i, n) in s.names.iter().enumerate() {
                    if s.pipe.has_signature(n) && ui.button(n.as_str()).clicked() {
                        pick = Some((i, n.clone()));
                    }
                }
            });
        });
        if let Some((i, name)) = pick {
            if s.scene_mode {
                // becomes the item to place in the scene
                match s.ensure_resident(&name) {
                    Ok(()) => {
                        let mut st = BuilderState::read(&s.engine.world);
                        st.select(Item::Asset(name));
                        BuilderState::write(&mut s.engine.world, st);
                    }
                    Err(e) => error = Some(e),
                }
            } else {
                error = s.set_asset(i).err();
            }
        }
        if let Some(e) = error {
            self.fail(format!("{e:#}"));
        }
    }

    fn ui_sidebar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal_wrapped(|ui| {
            for (t, label) in [(Tab::Inspector, "Inspector"), (Tab::Model, "Model"), (Tab::View, "View"), (Tab::Scene, "Scene"), (Tab::Render, "Render"), (Tab::Settings, "Settings")] {
                ui.selectable_value(&mut self.editor.tab, t, RichText::new(label).strong());
            }
        });
        ui.separator();
        if self.editor.tab == Tab::Inspector {
            self.ui_inspector(ui);
            return;
        }
        egui::ScrollArea::vertical().id_salt(self.editor.tab as u8).auto_shrink([false, false]).show(ui, |ui| match self.editor.tab {
            Tab::Model => {
                self.ui_model(ui);
                ui.separator();
                ui.label(RichText::new("Data").strong());
                self.ui_data(ui);
            }
            Tab::View => self.ui_view(ui),
            Tab::Scene => self.ui_scene_panel(ui),
            Tab::Render => {
                self.ui_graph(ui);
                ui.separator();
                ui.label(RichText::new("DLSS").strong());
                self.ui_dlss_panel(ui);
            }
            Tab::Settings => self.ui_advanced(ui),
            Tab::Inspector => {}
        });
    }

    fn ui_graph(&mut self, ui: &mut egui::Ui) {
        let mut error = None;
        let Some(s) = self.session.as_mut().filter(|s| s.scene_mode) else {
            ui.weak("Enter the scene to see its render graph and debug views.");
            return;
        };
        let mut aov = s.aov;
        egui::ComboBox::from_label("Debug view").selected_text(aov.label()).show_ui(ui, |ui| {
            // GPU views are left out: the session does not add their pass yet
            for a in Aov::ALL.into_iter().filter(|a| a.gpu().is_none()) {
                ui.selectable_value(&mut aov, a, a.label());
            }
        });
        s.set_aov(aov);

        ui.label(RichText::new("Render graph passes").strong());
        let passes: Vec<(String, PassKind, bool)> =
            s.graph().map(|g| g.passes.iter().map(|p| (p.name.clone(), p.kind, p.enabled)).collect()).unwrap_or_default();
        for (name, kind, mut on) in passes {
            // DLSS follows its own switch, views follow the box above, custom kernels need compiling
            let editable = !matches!(kind, PassKind::SuperRes | PassKind::Aov | PassKind::Custom);
            let label = format!("{name}  ({})", kind.name());
            if ui.add_enabled(editable, egui::Checkbox::new(&mut on, label)).changed() {
                error = s.set_pass(&name, on).err();
            }
        }
        if let Some(e) = error {
            self.fail(format!("{e:#}"));
        }
    }

    fn ui_hierarchy(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Hierarchy").strong());
        let Some(s) = self.session.as_mut().filter(|s| s.scene_mode) else {
            ui.weak("Open a model, then Scene view.");
            return;
        };
        let w = &mut s.engine.world;

        ui.add(egui::TextEdit::singleline(&mut self.editor.filter).hint_text("filter..."));
        let filter = self.editor.filter.to_lowercase();
        let mut rows = Vec::new();
        for &e in w.entities() {
            if w.has::<Transient>(e) {
                continue;
            }
            let Some(uid) = w.uid(e) else { continue };
            let name = w
                .get::<Name>(e)
                .map(|n| n.0.clone())
                .or_else(|| w.get::<NeuralSprite>(e).map(|n| n.asset.clone()))
                .unwrap_or_else(|| if w.has::<Light>(e) { "light".into() } else { "entity".into() });
            if !name.to_lowercase().contains(&filter) {
                continue;
            }
            let mut depth = 0;
            let mut up = w.get::<Parent>(e).map(|p| p.0);
            while let Some(p) = up {
                depth += 1;
                up = w.get::<Parent>(p).map(|p| p.0);
            }
            rows.push((uid, format!("{}{name}  #{}", "    ".repeat(depth), uid.0)));
        }
        egui::ScrollArea::vertical().id_salt("outliner").auto_shrink([false, false]).show_rows(ui, ui.spacing().interact_size.y, rows.len(), |ui, range| {
            for (uid, label) in &rows[range] {
                if ui.selectable_label(self.editor.selected == Some(*uid), label.as_str()).clicked() {
                    self.editor.selected = Some(*uid);
                    self.editor.tab = Tab::Inspector;
                }
            }
        });
    }

    fn ui_inspector(&mut self, ui: &mut egui::Ui) {
        let Some(s) = self.session.as_mut().filter(|s| s.scene_mode) else {
            ui.weak("The inspector works in the Scene view.");
            return;
        };
        let w = &mut s.engine.world;
        let Some(e) = self.editor.selected.and_then(|u| w.find_uid(u)) else {
            ui.weak("Select an entity in the Hierarchy.");
            return;
        };
        egui::ScrollArea::vertical().id_salt("inspector").auto_shrink([false, false]).show(ui, |ui| {
            if let Some(mut t) = w.get::<Transform>(e).copied() {
                ui.label("Transform (local)");
                ui.horizontal(|ui| {
                    for (axis, v) in ["x ", "y ", "z "].into_iter().zip(t.position.iter_mut()) {
                        ui.add(egui::DragValue::new(v).speed(0.05).prefix(axis));
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("yaw");
                    let mut deg = t.yaw.to_degrees();
                    if ui.add(egui::DragValue::new(&mut deg).suffix("°")).changed() {
                        t.yaw = deg.to_radians();
                    }
                    ui.label("scale");
                    ui.add(egui::DragValue::new(&mut t.scale).speed(0.02).range(0.01..=100.0));
                });
                w.modify::<Transform>(e, |x| *x = t);
            }
            if let Some(sp) = w.get::<NeuralSprite>(e) {
                ui.label(format!("Neural sprite: {}", sp.asset));
                let old = w.get::<RenderPolicy>(e).copied().unwrap_or_default();
                let mut p = old;
                ui.checkbox(&mut p.visible, "visible");
                ui.checkbox(&mut p.always_render, "re-render every frame");
                ui.add(egui::Slider::new(&mut p.lod.bias, 0.25..=4.0).logarithmic(true).text("LOD bias"));
                ui.horizontal(|ui| {
                    ui.label("DLSS SR");
                    for (m, label) in [(SrMode::Auto, "auto"), (SrMode::Off, "off"), (SrMode::Force, "force")] {
                        ui.selectable_value(&mut p.sr, m, label);
                    }
                });
                if p != old {
                    w.insert(e, p);
                }
            }
            if let Some(mut l) = w.get::<Light>(e).copied() {
                ui.label("Light");
                ui.color_edit_button_rgb(&mut l.color);
                ui.add(egui::Slider::new(&mut l.intensity, 0.0..=4.0).text("intensity"));
                ui.add(egui::Slider::new(&mut l.range, 2.0..=40.0).text("range (m)"));
                ui.add(egui::Slider::new(&mut l.size, 0.05..=3.0).text("size (m)"));
                w.modify::<Light>(e, |x| *x = l);
            }
            if let Some(mut c) = w.get::<Camera>(e).copied() {
                ui.label("Camera");
                ui.add(egui::Slider::new(&mut c.fov_deg, 50.0..=110.0).text("field of view"));
                w.modify::<Camera>(e, |x| *x = c);
            }
            if let Some(scripts) = w.get::<Scripts>(e) {
                ui.label("Scripts");
                for sc in &scripts.0 {
                    ui.collapsing(sc.name.as_str(), |ui| ui.monospace(format!("{:#?}", sc.params)));
                }
            }
            ui.separator();
            // never delete the camera in use or the body that carries it
            let keep = active_camera(w).map_or(false, |c| c == e || root_of(w, c) == e);
            if ui.add_enabled(!keep, egui::Button::new("Delete entity")).clicked() {
                w.despawn(e);
                self.editor.selected = None;
            }
        });
    }
}
