//! Native viewer (winit + softbuffer). Same controls as view_impostor_3d.py, minus the browser/JPEG/HTTP round trip.
//! (The desktop GUI in gui.rs wraps the same `Session`; this is the lightweight command-line viewer: `impostor_trt run`.)
//!
//! Frame pipelining: frame N is submitted to the GPU, then frame N-1 (already finished or finishing) is copied into the
//! window. CPU and GPU therefore overlap; `--sync` presents the frame just submitted instead (lowest latency).
use crate::session::{wrap, Session, Shown, DIST_MAX, DIST_MIN, EL_MAX};
use anyhow::Result;
use std::num::NonZeroU32;
use std::sync::Arc;
use std::time::{Duration, Instant};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

pub struct Config {
    pub continuous: bool,
    pub sync: bool,
    pub max_fps: f64,
}

struct App {
    cfg: Config,
    s: Session,
    window: Option<Arc<Window>>,
    surface: Option<softbuffer::Surface<Arc<Window>, Arc<Window>>>,
    dragging: bool,
    last_cursor: (f64, f64),
    last_click: Option<(Instant, (f64, f64))>,
    last_title: Instant,
    error: Option<anyhow::Error>,
}

impl App {
    fn resize_window(&mut self) {
        let (w, h) = self.s.disp_cfg().size();
        if let Some(win) = &self.window {
            let _ = win.request_inner_size(PhysicalSize::new(w, h));
        }
    }

    fn show(&mut self, shown: Shown) -> Result<()> {
        if let Some(surface) = &mut self.surface {
            surface.resize(NonZeroU32::new(shown.w).unwrap(), NonZeroU32::new(shown.h).unwrap()).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut buf = surface.buffer_mut().map_err(|e| anyhow::anyhow!("{e}"))?;
            buf.copy_from_slice(&shown.pixels);
            buf.present().map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        Ok(())
    }

    fn render(&mut self) -> Result<()> {
        let t0 = Instant::now();
        if let Some(shown) = self.s.render(self.cfg.sync)? {
            self.show(shown)?;
        }
        let now = Instant::now();
        if now.duration_since(self.last_title) > Duration::from_millis(250) {
            self.last_title = now;
            if let Some(win) = &self.window {
                win.set_title(&self.s.status());
            }
        }
        if self.cfg.max_fps > 0.0 {
            let target = Duration::from_secs_f64(1.0 / self.cfg.max_fps);
            let el = t0.elapsed();
            if el < target {
                std::thread::sleep(target - el);
            }
        }
        Ok(())
    }

    fn key(&mut self, el: &ActiveEventLoop, key: &Key) -> Result<()> {
        let s = &mut self.s;
        match key {
            Key::Named(NamedKey::Escape) => el.exit(),
            Key::Named(NamedKey::ArrowLeft) => { s.az = wrap(s.az + 5.0); s.dirty = true; }
            Key::Named(NamedKey::ArrowRight) => { s.az = wrap(s.az - 5.0); s.dirty = true; }
            Key::Named(NamedKey::ArrowUp) => { s.el = (s.el + 5.0).min(EL_MAX); s.dirty = true; }
            Key::Named(NamedKey::ArrowDown) => { s.el = (s.el - 5.0).max(-EL_MAX); s.dirty = true; }
            Key::Named(NamedKey::Space) => { s.auto_orbit = !s.auto_orbit; s.reset_clock(); }
            Key::Character(c) => {
                let mut relayout = true;
                match c.to_lowercase().as_str() {
                    "1" => s.set_chan(0)?,
                    "2" => s.set_chan(1)?,
                    "3" => s.set_chan(2)?,
                    "4" => s.set_chan(4)?,
                    "n" => s.set_chan(if s.chan == 1 { 0 } else { 1 })?,
                    "d" => s.set_chan(if s.chan == 3 { 0 } else { 3 })?,
                    "o" => s.set_src((s.src + 1) % 4)?,
                    "c" => s.set_src(if s.src == 2 { 0 } else { 2 })?,
                    "v" => { let on = !s.snap; s.set_snap(on); relayout = false; }
                    "h" => { s.hold = !s.hold; s.dirty = true; relayout = false; }
                    "r" => { s.reset(); relayout = false; }
                    "p" => { let on = !s.smooth; s.set_smooth(on)?; }
                    "+" | "=" => { let t = (s.tile + s.tile / 4).max(s.tile + 32); s.set_tile(t)?; }
                    "-" => { let t = (s.tile - s.tile / 5).max(64); s.set_tile(t)?; }
                    "[" => { s.switch_asset(-1)?; relayout = false; }
                    "]" => { s.switch_asset(1)?; relayout = false; }
                    // multires models: T = next target resolution, X = next crop mode, , / . = tighter / looser crop
                    "t" => { s.cycle_res()?; relayout = false; }
                    "x" => { s.crop = s.crop.next(); s.dirty = true; relayout = false; }
                    "," => { s.loosen = (s.loosen - 0.1).max(0.0); s.dirty = true; relayout = false; }
                    "." => { s.loosen = (s.loosen + 0.1).min(1.0); s.dirty = true; relayout = false; }
                    _ => relayout = false,
                }
                if relayout {
                    self.resize_window();
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_some() {
            return;
        }
        let (w, h) = self.s.disp_cfg().size();
        let attrs = Window::default_attributes().with_title("impostor_trt").with_inner_size(PhysicalSize::new(w, h));
        let win = match el.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.error = Some(e.into());
                el.exit();
                return;
            }
        };
        let ctx = softbuffer::Context::new(win.clone()).map_err(|e| anyhow::anyhow!("{e}"));
        let surf = ctx.and_then(|c| softbuffer::Surface::new(&c, win.clone()).map_err(|e| anyhow::anyhow!("{e}")));
        match surf {
            Ok(s) => self.surface = Some(s),
            Err(e) => {
                self.error = Some(e);
                el.exit();
                return;
            }
        }
        self.window = Some(win);
        self.s.dirty = true;
        println!("[viewer] keys: drag orbit | wheel dolly | 1/2/3/4 rgb/normals/rgb+normals/all | D depth | O source | C compare | V snap | H hold-out | +/- size | P smooth | Space orbit | R reset | [ ] asset | Esc quit");
        if self.s.multires {
            println!("[viewer] multires: T target resolution ({:?}) | X crop mode | , . tighter / looser crop", self.s.resolutions());
        }
        if self.s.meta.is_fu7() {
            println!("[viewer] Fu7Functest (curves): 1 learned | N learned + dropped candidates | 3 baseline 3 (visibility test only) | D baseline (magenta) vs learned | 4 all candidates | contour white, crease orange, material boundary cyan");
            println!("[viewer] vs the ORIGINAL curves of the snapped view (O cycles, C compare; they snap to a dataset view, H keeps it held out): original only | compare: original green under learned | error: red = learned curve with no original nearby, blue = original curve the model missed");
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, ev: WindowEvent) {
        let r: Result<()> = (|| {
            match ev {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::RedrawRequested => self.render()?,
                WindowEvent::KeyboardInput { event, .. } if event.state == ElementState::Pressed => self.key(el, &event.logical_key)?,
                WindowEvent::MouseInput { state, button: MouseButton::Left, .. } => {
                    self.dragging = state == ElementState::Pressed;
                    if self.dragging {
                        self.s.auto_orbit = false;
                        let now = Instant::now();
                        if let Some((t, p)) = self.last_click {
                            let near = (p.0 - self.last_cursor.0).abs() < 6.0 && (p.1 - self.last_cursor.1).abs() < 6.0;
                            if near && now.duration_since(t) < Duration::from_millis(350) {
                                self.s.reset();
                            }
                        }
                        self.last_click = Some((now, self.last_cursor));
                    }
                }
                WindowEvent::CursorMoved { position, .. } => {
                    let (dx, dy) = (position.x - self.last_cursor.0, position.y - self.last_cursor.1);
                    self.last_cursor = (position.x, position.y);
                    if self.dragging {
                        let h = self.window.as_ref().map(|w| w.inner_size().height as f64).unwrap_or(512.0).max(1.0);
                        let k = 180.0 / h;
                        self.s.az = wrap(self.s.az - dx * k);
                        self.s.el = (self.s.el + dy * k).clamp(-EL_MAX, EL_MAX);
                        self.s.dirty = true;
                    }
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    let dy = match delta {
                        MouseScrollDelta::LineDelta(_, y) => -(y as f64) * 100.0,
                        MouseScrollDelta::PixelDelta(p) => -p.y,
                    };
                    self.s.dist = (self.s.dist * (dy * 0.001).exp()).clamp(DIST_MIN, DIST_MAX);
                    self.s.dirty = true;
                }
                _ => {}
            }
            Ok(())
        })();
        if let Err(e) = r {
            self.error = Some(e);
            el.exit();
        }
    }

    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        let active = self.cfg.continuous || self.s.dirty || self.s.auto_orbit;
        if active {
            el.set_control_flow(ControlFlow::Poll);
            if let Some(w) = &self.window {
                w.request_redraw();
            }
        } else {
            let r = self.s.flush().and_then(|f| match f {
                Some(shown) => self.show(shown),
                None => Ok(()),
            });
            if let Err(e) = r {
                self.error = Some(e);
                el.exit();
            }
            el.set_control_flow(ControlFlow::Wait);
        }
    }
}

pub fn run(cfg: Config, session: Session) -> Result<()> {
    let mut app = App {
        cfg,
        s: session,
        window: None,
        surface: None,
        dragging: false,
        last_cursor: (0.0, 0.0),
        last_click: None,
        last_title: Instant::now(),
        error: None,
    };
    let event_loop = EventLoop::new()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    event_loop.run_app(&mut app)?;
    match app.error.take() {
        Some(e) => Err(e),
        None => Ok(()),
    }
}
