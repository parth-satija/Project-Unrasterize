//! "Benchmark" window: options, progress, results table and export. The measuring is in `bench_all.rs`.
use super::*;
use crate::bench_all::{self, Options, Perf, Row, Run, Scope, QUALITY};

#[derive(Default)]
pub struct BenchUi {
    pub open: bool,
    opts: Options,
    run: Option<Run>,
    rows: Vec<Row>,
    perf: Vec<Perf>,
    model: String,
    status: String,
    lpips_rx: Option<Receiver<std::result::Result<Vec<f64>, String>>>,
    /// full checkpoint path of the model in the viewer, and of the model the shown results belong to
    loaded_ckpt: String,
    result_ckpt: String,
    /// an export is waiting for the user to decide what to do with existing files of this name
    confirm: Option<String>,
}

impl BenchUi {
    /// The model is being replaced: drop a run in progress (finished results stay on screen).
    pub fn opened(&mut self, ckpt: String) {
        self.loaded_ckpt = ckpt;
        self.abort();
    }

    fn abort(&mut self) {
        if self.run.take().is_some() {
            self.status = "Stopped: another model was opened.".into();
        }
    }
}

impl GuiApp {
    pub(super) fn ui_bench(&mut self, ctx: &egui::Context) {
        self.bench_tick(ctx);
        if !self.bench.open {
            return;
        }
        let mut open = true;
        egui::Window::new("Benchmark").open(&mut open).default_size([640.0, 600.0]).vscroll(true).show(ctx, |ui| self.bench_body(ui));
        self.bench.open = open;
    }

    /// One step of the running benchmark, and the LPIPS result when it arrives.
    fn bench_tick(&mut self, ctx: &egui::Context) {
        if let Some(r) = self.bench.lpips_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.bench.lpips_rx = None;
            match r {
                Ok(v) => {
                    bench_all::set_lpips(&mut self.bench.rows, &v);
                    self.bench.status = "Done.".into();
                }
                Err(e) => self.bench.status = format!("Done, without LPIPS: {e}"),
            }
        }
        if self.bench.lpips_rx.is_some() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
        let Some(mut run) = self.bench.run.take() else { return };
        let Some(s) = self.session.as_mut() else {
            self.bench.status = "Stopped: the model was closed.".into();
            return;
        };
        if s.scene_mode {
            self.bench.status = "Stopped: scene mode was entered.".into();
            return;
        }
        match run.step(s) {
            Ok(false) => {
                self.bench.run = Some(run);
                ctx.request_repaint();
            }
            Ok(true) => self.finish_bench(run),
            Err(e) => {
                let back = run.restore(s);
                self.bench.status = format!("Failed: {e:#}");
                if let Err(e) = back {
                    self.fail_session(e);
                }
            }
        }
    }

    /// Ends a run (complete or cancelled): restores the viewer, keeps what was measured, starts LPIPS.
    fn finish_bench(&mut self, mut run: Run) {
        let data = run.take_lpips();
        let secs = run.started.elapsed().as_secs();
        let restored = self.session.as_mut().map(|s| run.restore(s));
        self.bench.rows = std::mem::take(&mut run.rows);
        self.bench.perf = std::mem::take(&mut run.perf);
        self.bench.status = format!("Done in {secs} s.");
        if !data.is_empty() {
            let (py, paths) = (self.py(), self.paths.clone());
            let (tx, rx) = channel();
            std::thread::spawn(move || {
                let _ = tx.send(prep::run_lpips(&py, &paths, &data));
            });
            self.bench.lpips_rx = Some(rx);
            self.bench.status = "Computing LPIPS in Python...".into();
        }
        if let Some(Err(e)) = restored {
            self.fail_session(e);
        }
    }

    fn bench_body(&mut self, ui: &mut egui::Ui) {
        let ready = self.session.as_ref().map_or(false, |s| !s.scene_mode) && self.loading.is_none();
        let idle = self.bench.run.is_none() && self.bench.lpips_rx.is_none();
        let o = &mut self.bench.opts;
        ui.add_enabled_ui(idle, |ui| {
            ui.horizontal(|ui| {
                ui.label("Assets");
                ui.selectable_value(&mut o.scope, Scope::Current, "Current");
                ui.selectable_value(&mut o.scope, Scope::HeldOut, "Held out (VAL)");
                ui.selectable_value(&mut o.scope, Scope::All, "All");
            });
            ui.horizontal(|ui| {
                ui.label("Views per asset");
                ui.add(egui::DragValue::new(&mut o.views).range(0..=512));
                ui.weak("(0 = all)");
                ui.label("   Speed test frames");
                ui.add(egui::DragValue::new(&mut o.frames).range(10..=5000));
            });
            ui.checkbox(&mut o.all_res, "Every target resolution (multires)");
            ui.checkbox(&mut o.lpips, "LPIPS (needs `pip install lpips` in the Python environment)");
        });
        ui.horizontal(|ui| {
            if ui.add_enabled(ready && idle, egui::Button::new("Run benchmark")).clicked() {
                let opts = self.bench.opts.clone();
                if let Some(s) = self.session.as_mut() {
                    match Run::new(s, opts) {
                        Ok(run) => {
                            let m = &s.meta;
                            self.bench.model = format!(
                                "{} | {} | {} {} | K={} | step {} | best val PSNR {}",
                                m.ckpt, m.arch_label(), m.weights, m.precision, m.k,
                                m.step.map_or("?".into(), |v| v.to_string()),
                                m.best_val_psnr.map_or("?".into(), |v| format!("{v:.2}"))
                            );
                            self.bench.rows.clear();
                            self.bench.perf.clear();
                            self.bench.status.clear();
                            self.bench.confirm = None;
                            self.bench.result_ckpt = if self.bench.loaded_ckpt.is_empty() { m.ckpt.clone() } else { self.bench.loaded_ckpt.clone() };
                            self.bench.run = Some(run);
                            ui.ctx().request_repaint();
                        }
                        Err(e) => self.bench.status = format!("{e:#}"),
                    }
                }
            }
            if self.bench.run.is_some() && ui.button("Stop").clicked() {
                if let Some(run) = self.bench.run.take() {
                    self.finish_bench(run);
                }
            }
        });
        if !ready && idle {
            ui.weak("Open a model in the viewer first (not in scene mode).");
        }
        if let Some(r) = &self.bench.run {
            ui.add(egui::ProgressBar::new(r.done as f32 / r.total.max(1) as f32).text(format!("{}/{} assets x resolutions, {} views measured", r.done, r.total, r.rows.len())));
        }
        if !self.bench.status.is_empty() {
            ui.label(self.bench.status.as_str());
        }

        // results (live while running)
        let b = &self.bench;
        let (rows, perf) = match &b.run {
            Some(r) => (&r.rows, &r.perf),
            None => (&b.rows, &b.perf),
        };
        if perf.is_empty() {
            return;
        }
        ui.separator();
        ui.label(RichText::new(&b.model).strong());
        if self.session.as_ref().map_or(false, |s| s.meta.is_fu7()) {
            ui.colored_label(WARN, "Curve models output curves, not images: only the performance numbers apply.");
        }
        if !rows.is_empty() {
            egui::Grid::new("bench_quality").striped(true).show(ui, |ui| {
                ui.strong("Quality (mean ± sd)");
                for p in perf {
                    ui.strong(format!("{} px", p.res));
                }
                ui.end_row();
                for (q, (_, label)) in QUALITY.iter().enumerate() {
                    ui.label(*label);
                    for p in perf {
                        match bench_all::stats(rows, p.res, q) {
                            Some((m, sd)) => ui.label(format!("{m:.4} ± {sd:.4}")),
                            None => ui.weak("n/a"),
                        };
                    }
                    ui.end_row();
                }
            });
            ui.weak("Depth comes from the network when the engine has that output, otherwise from the warp.");
        }
        for p in perf {
            ui.add_space(6.0);
            ui.strong(format!("Performance at {} px", p.res));
            egui::Grid::new(("bench_perf", p.res)).striped(true).show(ui, |ui| {
                for (k, v) in &p.lines {
                    ui.label(k.as_str());
                    ui.label(v.as_str());
                    ui.end_row();
                }
            });
        }
        if !idle {
            return;
        }
        let dir = self.paths.crate_dir.join("bench_results");
        let stem = bench_all::export_stem(&self.bench.result_ckpt);
        let mut write_as: Option<String> = None;
        if let Some(name) = self.bench.confirm.clone() {
            ui.colored_label(WARN, format!("An export named '{name}' already exists for this checkpoint name."));
            if let Ok(old) = std::fs::read_to_string(dir.join(format!("{name}_summary.txt"))) {
                if let Some(line) = old.lines().next() {
                    ui.weak(format!("Existing: {line}"));
                }
            }
            ui.horizontal(|ui| {
                if ui.button("Overwrite").clicked() {
                    write_as = Some(name.clone());
                }
                if ui.button("Keep both").clicked() {
                    write_as = Some(bench_all::free_stem(&dir, &name));
                }
                if ui.button("Cancel").clicked() {
                    self.bench.confirm = None;
                }
            });
        } else if ui.button("Export CSV + summary").on_hover_text(format!("{stem}.csv")).clicked() {
            if bench_all::export_exists(&dir, &stem) {
                self.bench.confirm = Some(stem);
            } else {
                write_as = Some(stem);
            }
        }
        if let Some(name) = write_as {
            self.bench.confirm = None;
            let header = format!("Checkpoint: {} | {}", self.bench.result_ckpt, self.bench.model);
            self.bench.status = match bench_all::export(&dir, &name, &header, &self.bench.rows, &self.bench.perf) {
                Ok(p) => format!("Saved {}", p.display()),
                Err(e) => format!("Export failed: {e:#}"),
            };
        }
    }
}
