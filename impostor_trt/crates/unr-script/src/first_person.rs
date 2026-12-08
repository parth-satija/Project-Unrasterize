//! `FirstPersonController`: the player as a script (phase 4e). This is the old native `SceneState::look` + `SceneState::step`,
//! line for line, so a recorded walk gives the same trajectory (`unr-runtime/tests/player_trajectory.rs`).
//!
//! The script drives the entity it is attached to (the body: position and heading) and its camera child (pitch). The camera is just
//! an entity with a `Camera`; nothing in the engine knows about eyes. The collision capsule is the body's `Collider::Capsule`.
//! Parameters (all optional, written as in the scene file: `eye-height 1.7`):
//! `eye_height`, `walk_speed`, `sprint_speed`, `gravity`, `jump_speed`, `mouse_sensitivity` and `camera` (the name of the camera
//! entity; default: the body's `Camera` child).
use crate::behavior::Behavior;
use crate::ctx::{Ctx, Event};
use crate::host::ScriptRegistry;
use serde::{Deserialize, Serialize};
use unr_world::components::{Children, Collider, Camera, Transform};
use unr_world::legacy::{PLAYER_HEIGHT, PLAYER_RADIUS};
use unr_world::spatial::{LayerMask, Shape};
use unr_world::Entity;

/// Parameters of `FirstPersonController`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FirstPersonParams {
    /// camera height above the feet (m)
    pub eye_height: f64,
    /// m/s
    pub walk_speed: f64,
    /// m/s
    pub sprint_speed: f64,
    /// m/s^2
    pub gravity: f64,
    /// m/s
    pub jump_speed: f64,
    /// radians per pixel of mouse motion
    pub mouse_sensitivity: f64,
    /// name of the camera entity; empty = the body's camera child
    pub camera: String,
}

impl Default for FirstPersonParams {
    fn default() -> Self {
        Self { eye_height: 1.7, walk_speed: 3.2, sprint_speed: 6.5, gravity: 20.0, jump_speed: 6.5, mouse_sensitivity: 0.0024, camera: String::new() }
    }
}

/// The first-person player.
pub struct FirstPersonController {
    p: FirstPersonParams,
    vz: f64,
    on_ground: bool,
    /// V toggles it: no gravity, Space rises, C descends
    flying: bool,
    cam: Option<Entity>,
    /// start pose captured in `on_start`: (position, yaw, pitch); what "back to start" returns to
    start: Option<([f64; 3], f64, f64)>,
}

impl Behavior for FirstPersonController {
    type Params = FirstPersonParams;
    const NAME: &'static str = "FirstPersonController";

    fn new(p: FirstPersonParams) -> Self {
        Self { p, vz: 0.0, on_ground: true, flying: false, cam: None, start: None }
    }

    fn on_start(&mut self, ctx: &mut Ctx<'_>) {
        let me = ctx.entity();
        self.cam = if self.p.camera.is_empty() {
            ctx.get::<Children>(me).and_then(|c| c.0.iter().copied().find(|k| ctx.get::<Camera>(*k).is_some()))
        } else {
            ctx.find(&self.p.camera)
        };
        let pitch = self.cam.and_then(|c| ctx.get::<Transform>(c)).map_or(0.0, |t| t.pitch);
        if let Some(t) = ctx.get::<Transform>(me) {
            self.start = Some((t.position, t.yaw, pitch));
        }
        if let Some(c) = self.cam {
            let h = self.p.eye_height;
            ctx.edit::<Transform>(c, move |t| t.position[2] = h);
            ctx.engine().render().set_active_camera(c);
        }
    }

    fn on_update(&mut self, ctx: &mut Ctx<'_>) {
        let me = ctx.entity();
        let Some(body) = ctx.get::<Transform>(me).copied() else { return };
        let dt = ctx.time().dt();
        let (mx, my) = ctx.input().mouse_delta();

        // look (SceneState::look): heading on the body, pitch on the camera
        let yaw = (body.yaw + -mx * self.p.mouse_sensitivity).rem_euclid(std::f64::consts::TAU);
        if let Some(c) = self.cam {
            if let Some(ct) = ctx.get::<Transform>(c) {
                let pitch = (ct.pitch + -my * self.p.mouse_sensitivity).clamp(-1.5, 1.5);
                ctx.edit::<Transform>(c, move |t| t.pitch = pitch);
            }
        }

        // walk (SceneState::step)
        let (radius, height) = match ctx.get::<Collider>(me) {
            Some(Collider::Capsule { radius, height }) => (*radius, *height),
            _ => (PLAYER_RADIUS, PLAYER_HEIGHT),
        };
        let (fwd, strafe) = (ctx.input().axis("move_forward"), ctx.input().axis("move_right"));
        let (cy, sy) = (yaw.cos(), yaw.sin());
        let mut wish = [cy * fwd + sy * strafe, sy * fwd - cy * strafe];
        let len = (wish[0] * wish[0] + wish[1] * wish[1]).sqrt();
        if len > 1.0 {
            wish[0] /= len;
            wish[1] /= len;
        }
        let speed = if ctx.input().pressed("sprint") { self.p.sprint_speed } else { self.p.walk_speed };
        let (dx, dy) = (wish[0] * speed * dt, wish[1] * speed * dt);
        let (mut vz, mut on_ground) = (self.vz, self.on_ground);
        if ctx.input().just_pressed("fly_toggle") {
            self.flying = !self.flying;
            vz = 0.0;
            on_ground = false;
        }
        if self.flying {
            vz = ctx.input().axis("fly_vertical") * speed;
        } else {
            if ctx.input().pressed("jump") && on_ground {
                vz = self.p.jump_speed;
                on_ground = false;
            }
            vz -= self.p.gravity * dt;
        }
        let mut pos = ctx.spatial().move_character(Shape::Capsule { radius, height }, body.position, [dx, dy, vz * dt], LayerMask::SOLID).pos;
        if pos[2] <= 0.0 {
            pos[2] = 0.0;
            vz = 0.0;
            on_ground = true;
        }
        self.vz = vz;
        self.on_ground = on_ground;

        // Collision push-out can wobble in the last float bit while you stand still against an object. Only a move of at least 1 um
        // (far below anything visible) counts as a change of the pose, so that never makes the scene re-render.
        let q = |x: f64| (x * 1e6).round() as i64;
        let moved = (0..3).any(|i| q(pos[i]) != q(body.position[i]));
        ctx.edit::<Transform>(me, move |t| {
            t.yaw = yaw;
            if moved {
                t.position = pos;
            }
        });
    }

    fn on_event(&mut self, ctx: &mut Ctx<'_>, event: &Event) {
        if !matches!(event, Event::Custom(s) if s == "reset_player") {
            return;
        }
        let Some((pos, yaw, pitch)) = self.start else { return };
        let me = ctx.entity();
        ctx.edit::<Transform>(me, move |t| {
            t.position = pos;
            t.yaw = yaw;
        });
        if let Some(c) = self.cam {
            ctx.edit::<Transform>(c, move |t| t.pitch = pitch);
        }
        self.vz = 0.0;
        self.flying = false;
        self.on_ground = true;
    }
}

/// Registers the script.
pub fn register(reg: &mut ScriptRegistry) {
    reg.add::<FirstPersonController>();
}
