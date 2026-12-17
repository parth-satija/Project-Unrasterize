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
    full_confirm: Option<String>,
    full_dir: Option<std::path::PathBuf>,
    visuals_rx: Option<Receiver<std::result::Result<(), String>>>,
    /// "all models": checkpoints still to do, where the current one is, and what was skipped
    queue: std::collections::VecDeque<PathBuf>,
    batch: Option<(Stage, PathBuf)>,
    pending: Option<Options>,
    redo: bool,
    skipped: Vec<String>,
    scene: Option<crate::bench_scene::SceneBench>,
    scene_done: bool,
}

#[derive(Clone, Copy)]
enum Stage {
    Next,
    Inspect,
    Build,
    Open,
    Run,
}

impl BenchUi {
    /// The model is being replaced: drop a run in progress (finished results stay on screen).
    pub fn opened(&mut self, ckpt: String) {
        self.loaded_ckpt = ckpt;
        self.abort();
    }

    fn abort(&mut self) {
        self.scene = None;
        self.scene_done = false;
        if self.run.take().is_some() {
            self.status = "Stopped: another model was opened.".into();
        }
    }
}

impl GuiApp {
    /// Queues the highest revision (`_r<N>`) of every properly named model (`<model>_s50k_a60_r2.pt`, see `bench_all::is_release_name`);
    /// working checkpoints such as ckpt_last.pt or epoch000.pt and older revisions are never benchmarked here.
    fn start_batch(&mut self) {
        self.rescan();
        // `ckpts` is sorted newest first, so on equal revisions the newest file wins
        let mut best: std::collections::HashMap<String, (u64, PathBuf)> = Default::default();
        for p in self.ckpts.iter() {
            if let Some((family, rev)) = bench_all::revision_of(p) {
                if best.get(&family).map_or(true, |(r, _)| rev > *r) {
                    best.insert(family, (rev, p.clone()));
                }
            }
        }
        self.bench.queue = self
            .ckpts
            .iter()
            .filter(|p| bench_all::revision_of(p).map_or(false, |(f, _)| best.get(&f).map_or(false, |(_, b)| b == *p)))
            .cloned()
            .collect();
        self.bench.skipped.clear();
        if self.bench.queue.is_empty() {
            self.bench.status = "No properly named checkpoints found (expected names like co1impostor_s50k_a60_r2.pt or fu8_s50k_a60_r2.pt in runs/ or models/).".into();
            return;
        }
        self.bench.batch = Some((Stage::Next, PathBuf::new()));
    }

    fn batch_tick(&mut self, ctx: &egui::Context) {
        let Some((stage, path)) = self.bench.batch.clone() else { return };
        ctx.request_repaint_after(Duration::from_millis(100));
        let mut skip: Option<&str> = None;
        let mut next = Some((stage, path.clone()));
        match stage {
            Stage::Next => match self.bench.queue.pop_front() {
                None => {
                    self.bench.status = format!("All models done. Skipped: {}", if self.bench.skipped.is_empty() { "none".into() } else { self.bench.skipped.join("; ") });
                    next = None;
                }
                Some(p) => {
                    let dir = self.paths.crate_dir.join("bench_results").join(bench_all::export_stem(&p.to_string_lossy()));
                    if dir.exists() && !self.bench.redo {
                        self.bench.skipped.push(format!("{} (already benchmarked)", self.rel(&p)));
                    } else if self.job.is_none() {
                        self.select_ckpt(p.clone());
                        next = Some((Stage::Inspect, p));
                    } else {
                        self.bench.queue.push_front(p); // wait for a build the user started
                    }
                }
            },
            Stage::Inspect => match &self.source {
                Some(Source::Ckpt { path: p, info }) if *p == path => match info {
                    InfoState::Loading => {}
                    InfoState::Err(_) => skip = Some("unreadable checkpoint"),
                    InfoState::Ok(_) => {
                        self.refresh_states();
                        if self.ready_engines().is_empty() {
                            self.start_prepare(true);
                            next = Some((Stage::Build, path.clone()));
                        } else {
                            self.open_model();
                            next = Some((Stage::Open, path.clone()));
                        }
                    }
                },
                _ => skip = Some("selection was changed"),
            },
            Stage::Build => {
                if self.job.is_none() {
                    next = Some((Stage::Open, path.clone()));
                }
            }
            Stage::Open => {
                if self.loading.is_none() {
                    if self.session.is_none() || self.bench.loaded_ckpt != path.to_string_lossy() {
                        skip = Some("engine build or load failed (see Log)");
                    } else {
                        let dir = self.paths.crate_dir.join("bench_results").join(bench_all::export_stem(&self.bench.loaded_ckpt));
                        // only reached for an existing folder when "redo" is ticked
                        let _ = std::fs::remove_dir_all(&dir);
                        match std::fs::create_dir_all(&dir) {
                            Ok(()) => {
                                self.bench.open = true;
                                self.bench.pending = Some(Options { views: 0, all_res: true, lpips: true, visuals: Some(dir), ..self.bench.opts.clone() });
                                next = Some((Stage::Run, path.clone()));
                            }
                            Err(_) => skip = Some("could not create the export folder"),
                        }
                    }
                }
            }
            Stage::Run => {
                let b = &self.bench;
                if b.pending.is_none() && b.run.is_none() && b.lpips_rx.is_none() && b.visuals_rx.is_none() && b.scene.is_none() {
                    if !b.status.ends_with("Report ready.") {
                        let why = format!("{}: {}", self.rel(&path), b.status);
                        self.bench.skipped.push(why);
                    }
                    next = Some((Stage::Next, PathBuf::new()));
                }
            }
        }
        if let Some(why) = skip {
            let line = format!("{} ({why})", self.rel(&path));
            self.bench.skipped.push(line);
            next = Some((Stage::Next, PathBuf::new()));
        }
        self.bench.batch = next;
    }

    /// The one-click button; returns the options once the output folder is settled.
    fn full_button(&mut self, ui: &mut egui::Ui, enabled: bool) -> Option<Options> {
        let root = self.paths.crate_dir.join("bench_results");
        let stem = bench_all::export_stem(&self.bench.loaded_ckpt);
        let mut go: Option<String> = None;
        if let Some(name) = self.bench.full_confirm.clone() {
            ui.colored_label(WARN, format!("'{name}' already has a full benchmark."));
            if ui.button("Overwrite").clicked() {
                match std::fs::remove_dir_all(root.join(&name)) {
                    Ok(()) => go = Some(name.clone()),
                    Err(e) => self.bench.status = format!("Could not remove the old export: {e}"),
                }
            }
            if ui.button("Keep both").clicked() {
                go = (2..).map(|i| format!("{name}_{i}")).find(|n| !root.join(n).exists());
            }
            if ui.button("Cancel").clicked() {
                self.bench.full_confirm = None;
            }
        } else if ui.add_enabled(enabled, egui::Button::new(RichText::new("Full benchmark").strong())).clicked() {
            if root.join(&stem).exists() {
                self.bench.full_confirm = Some(stem);
            } else {
                go = Some(stem);
            }
        }
        let dir = root.join(go?);
        self.bench.full_confirm = None;
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.bench.status = format!("Could not create {}: {e}", dir.display());
            return None;
        }
        Some(Options { views: 0, all_res: true, lpips: true, visuals: Some(dir), ..self.bench.opts.clone() })
    }

    /// After the metrics of a full benchmark: write the tables, then build images, videos and the report.
    fn bench_visuals(&mut self) {
        // the scene stress test runs first; it calls back here when it is over
        if !self.bench.scene_done {
            if let (Some(dir), Some(s)) = (self.bench.full_dir.clone(), self.session.as_mut()) {
                if !s.meta.is_fu7() {
                    match crate::bench_scene::SceneBench::new(s, dir) {
                        Ok(b) => {
                            self.bench.scene = Some(b);
                            return;
                        }
                        Err(e) => self.bench.status = format!("{} Scene test skipped: {e:#}.", self.bench.status),
                    }
                }
            }
        }
        self.bench.scene_done = false;
        let Some(dir) = self.bench.full_dir.take() else { return };
        let stem = bench_all::export_stem(&self.bench.result_ckpt);
        let header = format!("Checkpoint: {} | {}", self.bench.result_ckpt, self.bench.model);
        if let Err(e) = bench_all::export(&dir, &stem, &header, &self.bench.rows, &self.bench.perf) {
            self.bench.status = format!("Export failed: {e:#}");
            return;
        }
        let (py, paths) = (self.py(), self.paths.clone());
        let (tx, rx) = channel();
        self.bench.status = format!("{} Building images, videos and report in {}...", self.bench.status, dir.display());
        std::thread::spawn(move || {
            let _ = tx.send(prep::run_visuals(&py, &paths, &dir));
        });
        self.bench.visuals_rx = Some(rx);
    }

    fn scene_tick(&mut self, ctx: &egui::Context) {
        let Some(mut b) = self.bench.scene.take() else { return };
        let Some(s) = self.session.as_mut() else { return };
        ctx.request_repaint();
        match b.step(s) {
            Ok(false) => {
                self.bench.status = b.label();
                self.bench.scene = Some(b);
                return;
            }
            Ok(true) => self.bench.status = "Scene test done.".into(),
            Err(e) => self.bench.status = format!("Scene test failed: {e:#}."),
        }
        if let Err(e) = b.restore(s) {
            self.bench.status = format!("{} Could not restore the scene: {e:#}.", self.bench.status);
        }
        self.bench.scene_done = true;
        self.bench_visuals();
    }

    pub(super) fn ui_bench(&mut self, ctx: &egui::Context) {
        self.scene_tick(ctx);
        self.bench_tick(ctx);
        self.batch_tick(ctx);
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
            self.bench_visuals();
        }
        if let Some(r) = self.bench.visuals_rx.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.bench.visuals_rx = None;
            match r {
                Ok(()) => self.bench.status.push_str(" Report ready."),
                Err(e) => self.bench.status = format!("Visuals failed: {e}"),
            }
        }
        if self.bench.lpips_rx.is_some() || self.bench.visuals_rx.is_some() {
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
        } else {
            self.bench_visuals();
        }
        if let Some(Err(e)) = restored {
            self.fail_session(e);
        }
    }

    fn bench_body(&mut self, ui: &mut egui::Ui) {
        let ready = self.session.as_ref().map_or(false, |s| !s.scene_mode) && self.loading.is_none();
        let idle = self.bench.run.is_none() && self.bench.lpips_rx.is_none() && self.bench.visuals_rx.is_none() && self.bench.scene.is_none();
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
            if self.bench.batch.is_none() {
                if ui.add_enabled(idle && self.job.is_none(), egui::Button::new(RichText::new("Full benchmark: all latest models").strong())).on_hover_text("Only properly named checkpoints (e.g. co1impostor_s50k_a60_r2.pt, fu8_s50k_a60_r2.pt), highest revision of each; ckpt_last, epoch000 and similar are skipped").clicked() {
                    self.start_batch();
                }
                ui.checkbox(&mut self.bench.redo, "Redo finished ones (overwrites their exports)");
            } else {
                ui.label(format!("All models: {} waiting", self.bench.queue.len()));
                if ui.button("Stop after this model").clicked() {
                    self.bench.queue.clear();
                }
            }
        });
        ui.horizontal(|ui| {
            let clicked = ui.add_enabled(ready && idle, egui::Button::new("Run benchmark")).clicked();
            let full = self.full_button(ui, ready && idle);
            if let Some(opts) = self.bench.pending.take().or(full).or_else(|| clicked.then(|| self.bench.opts.clone())) {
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
                            self.bench.full_dir = run.visuals.clone();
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
            ui.colored_label(WARN, "Curve / outline models: the line metrics compare the drawn lines with the drawn original (not comparable between Fu9 and Fu7 / Fu8, whose originals differ).");
        }
        if !rows.is_empty() {
            egui::Grid::new("bench_quality").striped(true).show(ui, |ui| {
                ui.strong("Quality (mean ± sd)");
                for p in perf {
                    ui.strong(format!("{} px", p.res));
                }
                ui.end_row();
                for (q, (_, label)) in QUALITY.iter().enumerate() {
                    // image and curve models fill different metrics: skip the rows that have no value at all
                    if perf.iter().all(|p| bench_all::stats(rows, p.res, q).is_none()) {
                        continue;
                    }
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
