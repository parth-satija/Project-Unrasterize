//! The `Behavior` trait: a script is ordinary Rust (doc 04 section 1).
use crate::ctx::{Ctx, Event};
use serde::{de::DeserializeOwned, Serialize};

/// A script. Its parameters are a serde struct that lives in the scene file under `Script "<NAME>" { ... }`.
///
/// Callbacks run in this order each frame: `on_update` (variable dt), `on_fixed_update` (if `FIXED_HZ` is set), a sync point where
/// the recorded writes are applied, `on_late_update`, another sync point. `on_start` runs once, before the first update, after the
/// whole scene is loaded. Across scripts the order is `ORDER`, then registration order; across entities, scene order.
pub trait Behavior: 'static {
    /// Serialisable parameters. Use `#[serde(default, deny_unknown_fields)]` so a typo in a scene file is an error.
    type Params: Serialize + DeserializeOwned + Default;

    /// Registered name used in scene files.
    const NAME: &'static str;
    /// Fixed timestep rate, if the script wants `on_fixed_update`.
    const FIXED_HZ: Option<f32> = None;
    /// Lower runs first.
    const ORDER: i32 = 0;

    /// Creates the script from its parameters.
    fn new(params: Self::Params) -> Self
    where
        Self: Sized;

    /// Once, before the first update.
    fn on_start(&mut self, _ctx: &mut Ctx<'_>) {}
    /// Every frame.
    fn on_update(&mut self, _ctx: &mut Ctx<'_>) {}
    /// At `FIXED_HZ`.
    fn on_fixed_update(&mut self, _ctx: &mut Ctx<'_>) {}
    /// After the writes of `on_update` are applied (camera follow, HUD).
    fn on_late_update(&mut self, _ctx: &mut Ctx<'_>) {}
    /// An event addressed to this script, or broadcast.
    fn on_event(&mut self, _ctx: &mut Ctx<'_>, _event: &Event) {}
    /// When the entity is gone. `ctx.entity()` is dead by then.
    fn on_destroy(&mut self, _ctx: &mut Ctx<'_>) {}
}

/// Object-safe face of a `Behavior` (implemented for every one).
pub trait DynBehavior {
    /// see `Behavior::on_start`
    fn on_start(&mut self, ctx: &mut Ctx<'_>);
    /// see `Behavior::on_update`
    fn on_update(&mut self, ctx: &mut Ctx<'_>);
    /// see `Behavior::on_fixed_update`
    fn on_fixed_update(&mut self, ctx: &mut Ctx<'_>);
    /// see `Behavior::on_late_update`
    fn on_late_update(&mut self, ctx: &mut Ctx<'_>);
    /// see `Behavior::on_event`
    fn on_event(&mut self, ctx: &mut Ctx<'_>, event: &Event);
    /// see `Behavior::on_destroy`
    fn on_destroy(&mut self, ctx: &mut Ctx<'_>);
}

impl<B: Behavior> DynBehavior for B {
    fn on_start(&mut self, ctx: &mut Ctx<'_>) {
        <B as Behavior>::on_start(self, ctx)
    }
    fn on_update(&mut self, ctx: &mut Ctx<'_>) {
        <B as Behavior>::on_update(self, ctx)
    }
    fn on_fixed_update(&mut self, ctx: &mut Ctx<'_>) {
        <B as Behavior>::on_fixed_update(self, ctx)
    }
    fn on_late_update(&mut self, ctx: &mut Ctx<'_>) {
        <B as Behavior>::on_late_update(self, ctx)
    }
    fn on_event(&mut self, ctx: &mut Ctx<'_>, event: &Event) {
        <B as Behavior>::on_event(self, ctx, event)
    }
    fn on_destroy(&mut self, ctx: &mut Ctx<'_>) {
        <B as Behavior>::on_destroy(self, ctx)
    }
}
