//! The "DLSS" section of the side panel (a child module of `gui`, so it can use `GuiApp`'s private fields).
//!
//! * SDK folder + a check that `sl.interposer.dll` is there, with the exact download instructions when it is not
//! * "Check this machine" / "Self-test" / "Calibrate": run the `dlss-info` / `dlss-selftest` commands of THIS executable as a child
//!   process and stream their output into the panel. A child process keeps the Streamline interposer and its own CUDA / D3D12
//!   contexts out of the GUI's OpenGL process, and a crash in a driver component cannot take the window down.
//! * Super Resolution settings for scene objects, with a live preview of how many objects currently need more pixels than the
//!   highest native resolution
//! * Multi Frame Generation: shown, disabled, with the reason (it needs a Streamline-owned D3D12 swapchain; this window is OpenGL)
use super::{GuiApp, ACCENT, GOOD, WARN};
use crate::sr_plan::RENDERER_CONNECTED;
use eframe::egui::{self, RichText};
use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{channel, Receiver, TryRecvError};

/// DLSS is only built into Windows executables compiled with `--features dlss`
const AVAILABLE: bool = cfg!(all(feature = "dlss", windows));
const SDK_URL: &str = "https://github.com/NVIDIA-RTX/Streamline/releases/tag/v2.14.16";

#[derive(Default)]
pub struct DlssUi {
    out: Vec<String>,
    rx: Option<Receiver<String>>,
    running: Option<&'static str>,
}

impl DlssUi {
    /// pulls whatever the child process printed; true while it is still running
    pub fn poll(&mut self) -> bool {
        let Some(rx) = &self.rx else { return false };
        loop {
            match rx.try_recv() {
                Ok(l) => self.out.push(l),
                Err(TryRecvError::Empty) => return true,
                Err(TryRecvError::Disconnected) => {
                    self.rx = None;
                    self.running = None;
                    return false;
                }
            }
        }
    }

    fn spawn(&mut self, label: &'static str, args: Vec<String>) {
        self.out.clear();
        self.out.push(format!("> impostor_trt {}", args.join(" ")));
        let exe = match std::env::current_exe() {
            Ok(e) => e,
            Err(e) => {
                self.out.push(format!("cannot find this executable: {e}"));
                return;
            }
        };
        let mut cmd = Command::new(exe);
        cmd.args(&args).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW: no console flashing up
        }
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                self.out.push(format!("cannot start the process: {e}"));
                return;
            }
        };
        let (tx, rx) = channel::<String>();
        let (so, se) = (child.stdout.take(), child.stderr.take());
        let mut readers = Vec::new();
        if let Some(so) = so {
            let t = tx.clone();
            readers.push(std::thread::spawn(move || BufReader::new(so).lines().map_while(Result::ok).for_each(|l| drop(t.send(l)))));
        }
        if let Some(se) = se {
            let t = tx.clone();
            readers.push(std::thread::spawn(move || BufReader::new(se).lines().map_while(Result::ok).for_each(|l| drop(t.send(l)))));
        }
        std::thread::spawn(move || {
            for r in readers {
                let _ = r.join();
            }
            let status = child.wait().map(|s| s.to_string()).unwrap_or_else(|e| e.to_string());
            let _ = tx.send(format!("-- finished: {status}"));
        });
        self.rx = Some(rx);
        self.running = Some(label);
    }
}

impl GuiApp {
    /// where sl.interposer.dll is expected: the chosen folder, else the folder next to the sources
    fn dlss_dir(&self) -> PathBuf {
        let d = self.settings.dlss_sdk_dir.trim();
        if d.is_empty() { self.paths.crate_dir.join("third_party").join("streamline").join("bin").join("x64") } else { PathBuf::from(d) }
    }

    /// keeps the session's super-resolution policy in step with the settings (called every frame)
    pub(super) fn sync_dlss(&mut self, ctx: &egui::Context) {
        if let Some(s) = self.session.as_mut() {
            s.sr_cfg.enabled = self.settings.dlss_sr;
            s.sr_cfg.max_objects = self.settings.dlss_max_objects.clamp(1, crate::pipeline::scene_gpu::MAX_SR);
            let d = self.settings.dlss_sdk_dir.trim();
            let dir = if d.is_empty() { None } else { Some(PathBuf::from(d)) };
            if s.sr_sdk_dir != dir {
                s.sr_sdk_dir = dir;
                s.sr_error = None; // another folder: try again
            }
        }
        if self.dlss.poll() {
            ctx.request_repaint();
        }
    }

    pub(super) fn ui_dlss_panel(&mut self, ui: &mut egui::Ui) {
        let mut changed = false;
        if !AVAILABLE {
            ui.label(RichText::new("This build has no DLSS support.").color(WARN));
            ui.label("Rebuild on Windows with:");
            ui.monospace("cargo run --release --features dlss");
            ui.add_space(4.0);
        }

        // ---- SDK ---------------------------------------------------------------------------------------------------------
        ui.label(RichText::new("Streamline SDK").strong());
        ui.horizontal(|ui| {
            let r = ui.add(egui::TextEdit::singleline(&mut self.settings.dlss_sdk_dir).hint_text("auto: third_party\\streamline\\bin\\x64").desired_width(210.0));
            changed |= r.changed();
            if ui.button("Browse…").clicked() {
                if let Some(p) = rfd::FileDialog::new().set_title("Folder with sl.interposer.dll (Streamline bin\\x64)").pick_folder() {
                    self.settings.dlss_sdk_dir = p.to_string_lossy().into_owned();
                    changed = true;
                }
            }
        });
        let dir = self.dlss_dir();
        let found = dir.join("sl.interposer.dll").is_file();
        if found {
            ui.label(RichText::new("✔ sl.interposer.dll found").color(GOOD));
        } else {
            ui.label(RichText::new("✘ sl.interposer.dll not found").color(WARN));
            ui.label("1. Download streamline-sdk-v2.14.16.zip (the x64 one) from the release page:");
            ui.hyperlink_to(SDK_URL, SDK_URL);
            ui.label("2. Copy the contents of its bin\\x64 folder to:");
            ui.monospace(dir.display().to_string());
            ui.label(RichText::new("The repository itself has no DLLs (they are Git LFS / release artifacts).").weak().small());
        }

        // ---- diagnostics -------------------------------------------------------------------------------------------------
        ui.add_space(6.0);
        let busy = self.dlss.running.is_some();
        let can_run = AVAILABLE && found && !busy;
        let sdk_arg = self.settings.dlss_sdk_dir.trim().to_string();
        let cap = self.session.as_ref().map(|s| s.scene_ladder().last().copied().unwrap_or(256)).unwrap_or(256);
        let with_sdk = |mut a: Vec<String>| {
            if !sdk_arg.is_empty() {
                a.push("--sl-dir".into());
                a.push(sdk_arg.clone());
            }
            a
        };
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(can_run, egui::Button::new("Check this machine")).on_hover_text("Runs `dlss-info`: which DLSS features this GPU / driver supports").clicked() {
                self.dlss.spawn("check", with_sdk(vec!["dlss-info".into(), "--native-cap".into(), cap.to_string()]));
            }
            if ui.add_enabled(can_run, egui::Button::new("Self-test")).on_hover_text("Upscales a synthetic sphere through the real CUDA → D3D12 → DLSS path and measures it against bilinear").clicked() {
                self.dlss.spawn("self-test", with_sdk(vec!["dlss-selftest".into()]));
            }
            if ui.add_enabled(can_run, egui::Button::new("Calibrate")).on_hover_text("Self-test with all four motion-vector / jitter sign combinations; reports the best one").clicked() {
                self.dlss.spawn("calibrate", with_sdk(vec!["dlss-selftest".into(), "--sweep".into()]));
            }
        });
        if let Some(l) = self.dlss.running {
            ui.label(RichText::new(format!("running {l}…")).color(ACCENT));
        }
        if !self.dlss.out.is_empty() {
            egui::ScrollArea::vertical().max_height(220.0).stick_to_bottom(true).auto_shrink([false, true]).show(ui, |ui| {
                for l in &self.dlss.out {
                    ui.label(RichText::new(l).monospace().small());
                }
            });
        }

        // ---- Super Resolution --------------------------------------------------------------------------------------------
        ui.separator();
        ui.label(RichText::new("Super Resolution (per object)").strong());
        changed |= ui
            .checkbox(&mut self.settings.dlss_sr, "Upscale objects larger than the native resolution")
            .on_hover_text("Objects the network can render at their on-screen size never use DLSS. Only those that would otherwise be magnified by plain filtering do.")
            .changed();
        changed |= ui.add(egui::Slider::new(&mut self.settings.dlss_max_objects, 1..=8).text("max objects per frame")).on_hover_text("Each upscaled object is its own DLSS viewport (history + VRAM): only the nearest ones get it").changed();
        match self.session.as_ref() {
            Some(s) if s.scene_mode => {
                let st = s.sr_stats;
                if !self.settings.dlss_sr {
                    ui.label(RichText::new("off").weak());
                } else if st.native_cap == 0 {
                    ui.label(RichText::new("waiting for a scene frame…").weak());
                } else {
                    ui.label(format!(
                        "Native cap {} px. {} object(s) need more now → {} within budget{}.",
                        st.native_cap,
                        st.wanting,
                        st.using,
                        if st.largest_out > 0 { format!(", largest sprite {} px", st.largest_out) } else { String::new() }
                    ));
                }
            }
            _ => {
                ui.label(RichText::new("Open scene mode to see which objects would use it.").weak());
            }
        }
        let mut retry = false;
        if !RENDERER_CONNECTED {
            ui.label(RichText::new("This build cannot drive DLSS from the renderer (see the note at the top).").color(WARN).small());
        } else if let Some(s) = self.session.as_ref() {
            if let Some(e) = &s.sr_error {
                ui.label(RichText::new(format!("DLSS could not run: {e}")).color(WARN).small());
                ui.label(RichText::new("Objects are drawn with the plain sprite path.").weak().small());
                retry = ui.button("Retry").clicked();
            } else if s.sr_stats.drawn > 0 {
                ui.label(RichText::new(format!("Renderer connected: {} object(s) drawn through DLSS this frame.", s.sr_stats.drawn)).color(GOOD).small());
            } else if self.settings.dlss_sr {
                let note = s.pipe.sr_note().unwrap_or_default();
                ui.label(RichText::new(format!("Renderer connected; starts when an object needs more than the native size. {note}")).weak().small());
            }
        }
        if retry {
            if let Some(s) = self.session.as_mut() {
                s.sr_retry();
            }
        }

        // ---- Multi Frame Generation --------------------------------------------------------------------------------------
        ui.separator();
        let mut off = false;
        ui.add_enabled(false, egui::Checkbox::new(&mut off, "Multi Frame Generation"))
            .on_disabled_hover_text("Frame generation needs a swapchain owned by Streamline (D3D12 / Vulkan) plus Reflex markers. This window presents through OpenGL, so it cannot host it; it will be offered by a separate D3D12 viewer window.");
        ui.label(RichText::new("Needs a D3D12 window (this one is OpenGL).").weak().small());

        if changed {
            self.save();
        }
    }
}
