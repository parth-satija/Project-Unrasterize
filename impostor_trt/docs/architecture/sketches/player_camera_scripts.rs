//! SKETCH, not compiled. Today's native player + camera + builder tool rewritten as scripts.
//! Numbers come straight from `scene.rs` (EYE_HEIGHT 1.7, WALK_SPEED 3.2, SPRINT_SPEED 6.5, GRAVITY 20, JUMP_SPEED 6.5,
//! PLAYER_RADIUS 0.3, PLAYER_HEIGHT 1.8, REACH 12, PICK_REACH 16, SNAP_STEP 0.5). They are now parameters, not engine constants.

use unr_script::prelude::*;

// ============================================================ player ==================================================

#[derive(serde::Serialize, serde::Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FirstPersonParams {
    pub eye_height: f64,
    pub radius: f64,
    pub height: f64,
    pub walk_speed: f64,
    pub sprint_speed: f64,
    pub gravity: f64,
    pub jump_speed: f64,
    pub mouse_sensitivity: f64,
    pub camera: String, // name of the camera entity this controller drives
}
impl Default for FirstPersonParams {
    fn default() -> Self {
        Self { eye_height: 1.7, radius: 0.3, height: 1.8, walk_speed: 3.2, sprint_speed: 6.5, gravity: 20.0,
               jump_speed: 6.5, mouse_sensitivity: 0.0022, camera: "main_camera".into() }
    }
}

pub struct FirstPersonController { p: FirstPersonParams, yaw: f64, pitch: f64, vz: f64, on_ground: bool, cam: Option<Entity> }

impl Behavior for FirstPersonController {
    type Params = FirstPersonParams;
    const NAME: &'static str = "FirstPersonController";

    fn new(p: Self::Params) -> Self { Self { p, yaw: std::f64::consts::FRAC_PI_2, pitch: 0.0, vz: 0.0, on_ground: true, cam: None } }

    fn on_start(&mut self, ctx: &mut Ctx) {
        self.cam = ctx.find(&self.p.camera);
        if let Some(c) = self.cam { ctx.engine().render().set_active_camera(c); }
        ctx.engine().window().grab_cursor(true);
    }

    fn on_update(&mut self, ctx: &mut Ctx) {
        let dt = ctx.time().dt();
        let me = ctx.entity();

        // look
        let (dx, dy) = ctx.input().mouse_delta();
        self.yaw   -= dx * self.p.mouse_sensitivity;
        self.pitch  = (self.pitch - dy * self.p.mouse_sensitivity).clamp(-1.55, 1.55);

        // wish direction (same maths as SceneState::step)
        let fwd = ctx.input().axis("move_forward");
        let strafe = ctx.input().axis("move_right");
        let (cy, sy) = (self.yaw.cos(), self.yaw.sin());
        let mut wish = [cy * fwd + sy * strafe, sy * fwd - cy * strafe];
        let len = wish[0].hypot(wish[1]);
        if len > 1.0 { wish = [wish[0] / len, wish[1] / len]; }
        let speed = if ctx.input().pressed("sprint") { self.p.sprint_speed } else { self.p.walk_speed };

        // vertical (floor at z = 0 for now; a `Collider::Plane` would replace this)
        if ctx.input().just_pressed("jump") && self.on_ground { self.vz = self.p.jump_speed; self.on_ground = false; }
        self.vz -= self.p.gravity * dt;

        let pos = ctx.get::<Transform>(me).unwrap().position;
        let delta = [wish[0] * speed * dt, wish[1] * speed * dt, self.vz * dt];
        let mv = ctx.spatial().move_character(
            Shape::Capsule { radius: self.p.radius, height: self.p.height }, pos, delta, LayerMask::SOLID);
        let mut np = mv.pos;
        if np[2] <= 0.0 { np[2] = 0.0; self.vz = 0.0; self.on_ground = true; }

        ctx.edit::<Transform>(me, |t| { t.position = np; t.set_yaw(self.yaw); });
    }

    fn on_late_update(&mut self, ctx: &mut Ctx) {
        // THE CAMERA IS JUST AN ENTITY: this script places it, nothing in the engine knows about "eyes".
        if let Some(cam) = self.cam {
            let me = ctx.get::<Transform>(ctx.entity()).unwrap().position;
            ctx.edit::<Transform>(cam, |t| {
                t.position = [me[0], me[1], me[2] + self.p.eye_height];
                t.set_yaw_pitch(self.yaw, self.pitch);
            });
        }
    }
}

// ============================================================ other cameras are 15 lines ===============================

pub struct OrbitCamera { target: String, dist: f64, az: f64, el: f64 }
// impl Behavior for OrbitCamera { ... on_update: read mouse, compute position around target, ctx.edit::<Transform>(self_entity, ...) }
// A free-fly camera, a rail camera, a cutscene camera: same pattern. Swapping at runtime:
//     ctx.engine().render().set_active_camera(other_camera_entity);

// ============================================================ builder tool (was SceneState place/remove/populate) =======

#[derive(serde::Serialize, serde::Deserialize, Default)]
#[serde(default)]
pub struct BuilderParams { pub reach: f64, pub pick_reach: f64, pub snap_step: f64, pub camera: String }

pub struct BuilderTool { p: BuilderParams, selected: Option<String>, ghost: Option<Entity>, yaw: f64, scale: f64, hotbar: Vec<String> }

impl Behavior for BuilderTool {
    type Params = BuilderParams;
    const NAME: &'static str = "BuilderTool";
    fn new(p: Self::Params) -> Self { Self { p, selected: None, ghost: None, yaw: 0.0, scale: 1.0, hotbar: vec![] } }

    fn on_update(&mut self, ctx: &mut Ctx) {
        let cam = ctx.find(&self.p.camera).unwrap();
        let t = ctx.get::<Transform>(cam).unwrap();
        let (eye, dir) = (t.position, t.forward());

        // what the crosshair points at (was update_aim)
        let pick = ctx.spatial().raycast(eye, dir, self.p.pick_reach, LayerMask::PICKABLE);
        let floor = ctx.spatial().ray_plane_z(eye, dir, 0.0, self.p.reach);

        if let (Some(asset), Some(p)) = (&self.selected, floor) {
            let p = if ctx.input().toggled("snap") { snap(p, self.p.snap_step) } else { p };
            let ghost = *self.ghost.get_or_insert_with(|| spawn_ghost(ctx, asset));
            ctx.edit::<Transform>(ghost, |t| { t.position = p; t.set_yaw(self.yaw); t.scale = self.scale; });
            let free = ctx.spatial().overlap(Shape::Cylinder { radius: 0.9 * self.scale, z0: 0.0, z1: 2.0 }, p, LayerMask::SOLID).is_empty();
            ctx.edit::<RenderPolicy>(ghost, |r| { r.alpha = 0.55; r.tint_add = if free { [0.0, 0.04, 0.10] } else { [0.45, 0.0, 0.0] }; });
            if free && ctx.input().just_pressed("place") { place_instance(ctx, asset, p, self.yaw, self.scale); }
        }
        if let (Some(hit), true) = (pick, ctx.input().just_pressed("remove")) { ctx.despawn(hit.entity); }
        // hotbar, populate (-> a `Scatter` command), save (-> ctx.engine().scene().save_as(...)) follow the same pattern
    }
}

fn snap(p: V3, s: f64) -> V3 { [(p[0] / s).round() * s, (p[1] / s).round() * s, p[2]] }
fn spawn_ghost(_ctx: &mut Ctx, _asset: &str) -> Entity { todo!() }
fn place_instance(_ctx: &mut Ctx, _asset: &str, _p: V3, _yaw: f64, _scale: f64) { todo!() }

// ============================================================ the game's entry point ===================================

pub fn register(reg: &mut ScriptRegistry) {
    reg.add::<FirstPersonController>();
    reg.add::<BuilderTool>();
}

fn main() -> anyhow::Result<()> {
    Engine::builder()
        .register_scripts(register)
        .config("engine.kdl")
        .run_scene("scenes/forest.uscn")
}
