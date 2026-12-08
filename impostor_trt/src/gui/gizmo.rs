//! Viewport editing: click to select, drag gizmo handles to move / rotate / scale.
use super::GuiApp;
use crate::scene::camera_view;
use eframe::egui::{self, Color32, Pos2, Rect, Stroke};
use unr_world::components::{Collider, Light, Name, NeuralSprite, Parent, RenderPolicy, Transform, Transient};
use unr_world::pose::world_pose;

#[derive(Clone, Copy, PartialEq, Default)]
pub(super) enum Tool {
    Walk,
    #[default]
    Move,
    Rotate,
    Scale,
}

#[derive(Default)]
pub(super) struct Gizmo {
    pub tool: Tool,
    /// handle being dragged: 0..3 = x, y, z axis; 0 for rotate / scale
    drag: Option<usize>,
}

const COLORS: [Color32; 3] = [Color32::from_rgb(230, 70, 70), Color32::from_rgb(90, 200, 90), Color32::from_rgb(80, 140, 240)];

fn segment_dist(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let t = ((p - a).dot(ab) / ab.length_sq().max(1e-6)).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

impl GuiApp {
    pub(super) fn ui_gizmo_buttons(&mut self, ui: &mut egui::Ui) {
        for (t, label) in [(Tool::Walk, "Walk"), (Tool::Move, "Move"), (Tool::Rotate, "Rotate"), (Tool::Scale, "Scale")] {
            ui.selectable_value(&mut self.editor.gizmo.tool, t, label);
        }
        if !ui.button("Duplicate").clicked() {
            return;
        }
        let Some(s) = self.session.as_mut().filter(|s| s.scene_mode) else { return };
        let w = &mut s.engine.world;
        let Some(src) = self.editor.selected.and_then(|u| w.find_uid(u)) else { return };
        // only placed things: copying the player or a camera makes no sense
        if !w.has::<NeuralSprite>(src) && !w.has::<Light>(src) {
            return;
        }
        let Some(pose) = world_pose(w, src) else { return };
        let Some(mut t) = w.get::<Transform>(src).copied() else { return };
        t.position = [pose.pos[0] + 1.0, pose.pos[1], pose.pos[2]];
        t.yaw = pose.yaw;
        let e = w.spawn();
        w.insert(e, t);
        macro_rules! copy {
            ($($c:ty),*) => { $( if let Some(v) = w.get::<$c>(src).cloned() { w.insert(e, v); } )* };
        }
        copy!(Name, NeuralSprite, Light, RenderPolicy, Collider);
        self.editor.selected = w.uid(e);
    }

    pub(super) fn ui_gizmo(&mut self, ui: &egui::Ui, resp: &egui::Response) {
        let tool = self.editor.gizmo.tool;
        if self.look != 0 || tool == Tool::Walk {
            self.editor.gizmo.drag = None;
            return;
        }
        let Some(s) = self.session.as_mut() else { return };
        let rect: Rect = resp.rect;
        let cam = camera_view(&s.engine.world, (rect.width() / rect.height().max(1.0)) as f64);
        // world point -> (screen position, depth), the renderer's own projection
        let project = |p: [f64; 3]| -> Option<(Pos2, f64)> {
            let d = [p[0] - cam.pos[0], p[1] - cam.pos[1], p[2] - cam.pos[2]];
            let u = [0, 1, 2].map(|j| cam.rot[j] * d[0] + cam.rot[3 + j] * d[1] + cam.rot[6 + j] * d[2]);
            let depth = -u[2];
            if depth < 0.05 {
                return None;
            }
            let x = (u[0] / depth / cam.th_h * 0.5 + 0.5) as f32;
            let y = (0.5 - u[1] / depth / cam.th_v * 0.5) as f32;
            Some((rect.min + egui::vec2(x * rect.width(), y * rect.height()), depth))
        };

        // click: select the nearest thing under the pointer
        if let Some(at) = resp.interact_pointer_pos().filter(|_| resp.clicked()) {
            let w = &s.engine.world;
            let mut best: Option<(f64, unr_world::Entity)> = None;
            for &e in w.entities() {
                if w.has::<Transient>(e) || !(w.has::<NeuralSprite>(e) || w.has::<Light>(e)) {
                    continue;
                }
                let Some((q, depth)) = world_pose(w, e).and_then(|p| project(p.pos)) else { continue };
                let size = match (w.get::<NeuralSprite>(e), w.get::<Transform>(e)) {
                    (Some(sp), Some(t)) => s.scene.footprint(&sp.asset, t.scale),
                    _ => 0.3,
                };
                let radius = ((size / depth / cam.th_v * 0.5) as f32 * rect.height()).max(14.0);
                if q.distance(at) <= radius && best.map_or(true, |b| depth < b.0) {
                    best = Some((depth, e));
                }
            }
            self.editor.selected = best.and_then(|b| w.uid(b.1));
            ui.ctx().request_repaint();
        }

        let w = &mut s.engine.world;
        let Some(e) = self.editor.selected.and_then(|u| w.find_uid(u)) else { return };
        let Some(pos) = world_pose(w, e).map(|p| p.pos) else { return };
        let Some((origin, depth)) = project(pos) else { return };
        let len = depth * cam.th_v * 0.3; // same size on screen at any distance
        let is_light = w.has::<Light>(e);
        let painter = ui.painter_at(rect);

        // handles as (index, screen end point)
        let mut handles: Vec<(usize, Pos2)> = Vec::new();
        match tool {
            Tool::Move => {
                for i in 0..3 {
                    let mut p = pos;
                    p[i] += len;
                    if let Some((end, _)) = project(p) {
                        handles.push((i, end));
                    }
                }
            }
            Tool::Rotate if !is_light => handles.push((0, origin + egui::vec2(60.0, 0.0))),
            Tool::Scale => handles.push((0, origin + egui::vec2(50.0, -50.0))),
            _ => {}
        }

        if resp.drag_started_by(egui::PointerButton::Primary) {
            if let Some(at) = ui.input(|i| i.pointer.press_origin()) {
                self.editor.gizmo.drag = handles
                    .iter()
                    .map(|&(i, end)| {
                        let d = if tool == Tool::Rotate { (at.distance(origin) - 60.0).abs() } else { segment_dist(at, origin, end) };
                        (i, d)
                    })
                    .filter(|h| h.1 < 9.0)
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|h| h.0);
            }
        }
        if !resp.dragged_by(egui::PointerButton::Primary) {
            self.editor.gizmo.drag = None;
        }

        let delta = resp.drag_delta();
        if let (Some(i), true) = (self.editor.gizmo.drag, delta != egui::Vec2::ZERO) {
            let factor = (((delta.x - delta.y) * 0.01) as f64).exp();
            match tool {
                Tool::Move => {
                    if let Some(&(_, end)) = handles.iter().find(|h| h.0 == i) {
                        let axis = end - origin;
                        // an axis pointing at the camera has almost no screen length: do not let it fly off
                        let amount = (delta.dot(axis) / axis.length_sq().max(100.0)) as f64 * len;
                        let mut world_delta = [0.0; 3];
                        world_delta[i] = amount;
                        // Transform is local: undo the parent's heading
                        let yaw = w.get::<Parent>(e).and_then(|p| world_pose(w, p.0)).map_or(0.0, |p| p.yaw);
                        let (c, sn) = (yaw.cos(), yaw.sin());
                        w.modify::<Transform>(e, |t| {
                            t.position[0] += c * world_delta[0] + sn * world_delta[1];
                            t.position[1] += -sn * world_delta[0] + c * world_delta[1];
                            t.position[2] += world_delta[2];
                        });
                    }
                }
                Tool::Rotate => {
                    w.modify::<Transform>(e, |t| t.yaw += (delta.x * 0.01) as f64);
                }
                Tool::Scale if is_light => {
                    w.modify::<Light>(e, |l| l.size = (l.size * factor).clamp(0.05, 3.0));
                }
                Tool::Scale => {
                    w.modify::<Transform>(e, |t| t.scale = (t.scale * factor).clamp(0.01, 100.0));
                }
                Tool::Walk => {}
            }
            ui.ctx().request_repaint(); // the picture was rendered before this edit
        }

        let active = self.editor.gizmo.drag;
        let color = |i: usize| if active == Some(i) { Color32::YELLOW } else { COLORS[i] };
        for &(i, end) in &handles {
            match tool {
                Tool::Move => {
                    painter.line_segment([origin, end], Stroke::new(3.0, color(i)));
                    painter.circle_filled(end, 6.0, color(i));
                }
                Tool::Rotate => {
                    painter.circle_stroke(origin, 60.0, Stroke::new(3.0, color(2)));
                }
                _ => {
                    painter.line_segment([origin, end], Stroke::new(2.0, Color32::WHITE));
                    painter.rect_filled(Rect::from_center_size(end, egui::vec2(11.0, 11.0)), 1.0, Color32::WHITE);
                }
            }
        }
        painter.circle_filled(origin, 4.0, Color32::YELLOW);
    }
}
