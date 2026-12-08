//! World-space pose of an entity: its local transform carried through its parents. The camera of the first-person player is a child
//! of the player body, so "where is the eye" is a question for this module, not for a player type.
use crate::components::{Parent, Transform};
use crate::{Entity, World};
use unr_math::geom::V3;

/// Position, heading and pitch in the world (radians, Z up, yaw 0 = looking along +X).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    /// position
    pub pos: V3,
    /// heading: the entity's own yaw plus those of its ancestors
    pub yaw: f64,
    /// the entity's own pitch (ancestors' pitch is not carried: only cameras use it)
    pub pitch: f64,
}

impl Pose {
    /// Unit view direction.
    pub fn forward(&self) -> V3 {
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        [cp * self.yaw.cos(), cp * self.yaw.sin(), sp]
    }
}

/// The pose of `e` in the world (`None` without a `Transform`). Each parent rotates the offset about Z by its yaw and adds its
/// position; scale is not applied.
pub fn world_pose(world: &World, e: Entity) -> Option<Pose> {
    let t = world.get::<Transform>(e)?;
    let (mut pos, mut yaw) = (t.position, t.yaw);
    let mut up = world.get::<Parent>(e).map(|p| p.0);
    while let Some(p) = up {
        let Some(pt) = world.get::<Transform>(p) else { break };
        let (c, s) = (pt.yaw.cos(), pt.yaw.sin());
        pos = [pt.position[0] + pos[0] * c - pos[1] * s, pt.position[1] + pos[0] * s + pos[1] * c, pt.position[2] + pos[2]];
        yaw = pt.yaw + yaw;
        up = world.get::<Parent>(p).map(|x| x.0);
    }
    Some(Pose { pos, yaw, pitch: t.pitch })
}

/// The camera the renderer looks through: the `ActiveCamera` resource when it is alive and still has a `Camera`, else the first
/// `Camera` entity in spawn order, else `None` (the renderer then uses a fixed default view).
pub fn active_camera(world: &World) -> Option<Entity> {
    use crate::components::{ActiveCamera, Camera};
    world.resource::<ActiveCamera>().map(|a| a.0).filter(|e| world.is_alive(*e) && world.has::<Camera>(*e)).or_else(|| world.query::<Camera>().next().map(|(e, _)| e))
}

/// The topmost ancestor of `e` (`e` itself without a parent): for a first-person camera, the body it hangs on.
pub fn root_of(world: &World, e: Entity) -> Entity {
    let mut cur = e;
    while let Some(p) = world.get::<Parent>(cur) {
        cur = p.0;
    }
    cur
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_child_is_carried_through_its_parents_heading() {
        let mut w = World::new();
        let (body, cam) = (w.spawn(), w.spawn());
        w.insert(body, Transform { position: [1.0, 2.0, 0.0], yaw: std::f64::consts::FRAC_PI_2, pitch: 0.0, scale: 1.0 });
        w.insert(cam, Transform { position: [1.0, 0.0, 1.7], yaw: 0.0, pitch: -0.2, scale: 1.0 });
        w.set_parent(cam, body);
        let p = world_pose(&w, cam).unwrap();
        assert!((p.pos[0] - 1.0).abs() < 1e-12 && (p.pos[1] - 3.0).abs() < 1e-12 && p.pos[2] == 1.7);
        assert!((p.yaw - std::f64::consts::FRAC_PI_2).abs() < 1e-12 && p.pitch == -0.2);
        assert_eq!(root_of(&w, cam), body);
    }
}
