//! `IjklMover`: slides the entity it is attached to across the floor with the `ijkl_forward` / `ijkl_right` input actions
//! (I / K and L / J by default). A small example script: it shows the whole `Behavior` cycle (params in the scene file, read input,
//! read and write the `Transform`) without touching the player.
//!
//! Directions are world axes (Z up): I = +Y, K = -Y, L = +X, J = -X. That is "away from you" and "to your right" when you spawn
//! facing +Y, as the example scene does (`yaw (deg)90`).
//!
//! Parameters (all optional, written as in the scene file: `Script "IjklMover" speed=4.0 limit=20.0`):
//! `speed` (m/s) and `limit` (the entity is kept within +-`limit` metres of the world origin on X and Y; 0 or less = unlimited).
use crate::behavior::Behavior;
use crate::ctx::Ctx;
use crate::host::ScriptRegistry;
use serde::{Deserialize, Serialize};
use unr_world::components::Transform;

/// Parameters of `IjklMover`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct IjklMoverParams {
    /// m/s
    pub speed: f64,
    /// stay within +-limit metres of the origin on X and Y; 0 or less = no limit
    pub limit: f64,
}

impl Default for IjklMoverParams {
    fn default() -> Self {
        Self { speed: 4.0, limit: 30.0 }
    }
}

/// Moves its entity with I / J / K / L.
pub struct IjklMover {
    p: IjklMoverParams,
}

impl Behavior for IjklMover {
    type Params = IjklMoverParams;
    const NAME: &'static str = "IjklMover";

    fn new(p: IjklMoverParams) -> Self {
        Self { p }
    }

    fn on_update(&mut self, ctx: &mut Ctx<'_>) {
        let me = ctx.entity();
        let Some(t) = ctx.get::<Transform>(me).copied() else { return };
        let (fwd, right) = (ctx.input().axis("ijkl_forward"), ctx.input().axis("ijkl_right"));
        if fwd == 0.0 && right == 0.0 {
            return; // nothing held: no write, so an idle scene never re-renders
        }
        // a diagonal is as fast as a straight line
        let len = (fwd * fwd + right * right).sqrt().max(1.0);
        let step = self.p.speed * ctx.time().dt();
        let mut pos = t.position;
        pos[0] += right / len * step;
        pos[1] += fwd / len * step;
        if self.p.limit > 0.0 {
            let l = self.p.limit;
            pos[0] = pos[0].clamp(-l, l);
            pos[1] = pos[1].clamp(-l, l);
        }
        ctx.edit::<Transform>(me, move |t| t.position = pos);
    }
}

/// Registers the script.
pub fn register(reg: &mut ScriptRegistry) {
    reg.add::<IjklMover>();
}
