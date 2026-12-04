//! Minimal entity / component storage with change ticks.
//!
//! Why not `hecs`: the renderer must re-draw only when something it reads changed, which needs a record of every write (`Tick`),
//! and `hecs` hands out `&mut` access without one. Writes here all go through `World`, so each one is counted.
//!
//! Iteration order of every query is **spawn order** (`Uid` order), never storage order: draw lists, sprite-slot assignment and saved
//! files must not depend on which entity index happened to be free.
use std::any::{Any, TypeId};
use std::collections::HashMap;

/// Monotonic write counter. `World::version()` is the tick of the latest write of any kind.
pub type Tick = u64;

/// Generational handle: using it after the entity was despawned is detected (`World::is_alive`), never a different entity.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct Entity {
    index: u32,
    generation: u32,
}

/// Stable id that survives save / load and index reuse (persisted in scene files from phase 3 on).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Default)]
pub struct Uid(pub u64);

/// Anything `'static + Send + Sync` can be a component.
pub trait Component: 'static + Send + Sync {}
impl<T: 'static + Send + Sync> Component for T {}

trait Store: Any {
    fn remove(&mut self, index: usize);
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

struct Column<T> {
    slots: Vec<Option<(T, Tick)>>,
    /// tick of the latest write to any value of this column
    version: Tick,
}

impl<T: Component> Store for Column<T> {
    fn remove(&mut self, index: usize) {
        if let Some(s) = self.slots.get_mut(index) {
            *s = None;
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

struct Meta {
    generation: u32,
    alive: bool,
    uid: Uid,
}

#[derive(Default)]
pub struct World {
    meta: Vec<Meta>,
    free: Vec<u32>,
    /// live entities in spawn order
    order: Vec<Entity>,
    next_uid: u64,
    columns: HashMap<TypeId, Box<dyn Store>>,
    resources: HashMap<TypeId, (Box<dyn Any + Send + Sync>, Tick)>,
    version: Tick,
}

impl World {
    pub fn new() -> Self {
        Self { next_uid: 1, ..Default::default() }
    }

    /// Tick of the latest recorded write (spawn, despawn, insert, remove, tracked mutation, resource write).
    /// Equal before and after = nothing the renderer could read has changed.
    pub fn version(&self) -> Tick {
        self.version
    }

    fn bump(&mut self) -> Tick {
        self.version += 1;
        self.version
    }

    /// Moves the version counter forward to at least `v` (never back). Used when a world is replaced by another one, so the
    /// replacement can never show a version an observer has already seen.
    pub fn advance_version_to(&mut self, v: Tick) {
        self.version = self.version.max(v);
    }

    // ---- entities ------------------------------------------------------------------------------------------------------------

    pub fn spawn(&mut self) -> Entity {
        let uid = Uid(self.next_uid.max(1));
        self.spawn_with_uid(uid)
    }

    /// Spawns with a given stable id (scene loading). The id counter moves past it.
    pub fn spawn_with_uid(&mut self, uid: Uid) -> Entity {
        self.next_uid = self.next_uid.max(uid.0 + 1).max(1);
        let e = match self.free.pop() {
            Some(i) => {
                let m = &mut self.meta[i as usize];
                m.alive = true;
                m.uid = uid;
                Entity { index: i, generation: m.generation }
            }
            None => {
                self.meta.push(Meta { generation: 0, alive: true, uid });
                Entity { index: (self.meta.len() - 1) as u32, generation: 0 }
            }
        };
        self.order.push(e);
        self.bump();
        e
    }

    pub fn is_alive(&self, e: Entity) -> bool {
        self.meta.get(e.index as usize).map_or(false, |m| m.alive && m.generation == e.generation)
    }

    pub fn uid(&self, e: Entity) -> Option<Uid> {
        self.is_alive(e).then(|| self.meta[e.index as usize].uid)
    }

    pub fn find_uid(&self, uid: Uid) -> Option<Entity> {
        self.order.iter().copied().find(|e| self.meta[e.index as usize].uid == uid)
    }

    /// Live entities, in spawn order.
    pub fn entities(&self) -> &[Entity] {
        &self.order
    }

    pub fn len(&self) -> usize {
        self.order.len()
    }

    pub fn is_empty(&self) -> bool {
        self.order.is_empty()
    }

    /// Removes the entity, its components and (recursively) its children; detaches it from its parent.
    pub fn despawn(&mut self, e: Entity) -> bool {
        if !self.is_alive(e) {
            return false;
        }
        let kids: Vec<Entity> = self.get::<crate::components::Children>(e).map(|c| c.0.clone()).unwrap_or_default();
        for k in kids {
            self.despawn(k);
        }
        if let Some(p) = self.get::<crate::components::Parent>(e).map(|p| p.0) {
            if let Some(c) = self.get_mut::<crate::components::Children>(p) {
                c.0.retain(|x| *x != e);
            }
        }
        for col in self.columns.values_mut() {
            col.remove(e.index as usize);
        }
        let m = &mut self.meta[e.index as usize];
        m.alive = false;
        m.generation = m.generation.wrapping_add(1);
        self.free.push(e.index);
        self.order.retain(|x| *x != e);
        self.bump();
        true
    }

    // ---- components ----------------------------------------------------------------------------------------------------------

    fn column<T: Component>(&self) -> Option<&Column<T>> {
        self.columns.get(&TypeId::of::<T>()).and_then(|c| c.as_any().downcast_ref::<Column<T>>())
    }

    fn column_mut<T: Component>(&mut self) -> &mut Column<T> {
        self.columns
            .entry(TypeId::of::<T>())
            .or_insert_with(|| Box::new(Column::<T> { slots: Vec::new(), version: 0 }))
            .as_any_mut()
            .downcast_mut::<Column<T>>()
            .expect("column type matches its TypeId")
    }

    /// Adds or replaces a component. Returns false (and does nothing) for a dead entity.
    pub fn insert<T: Component>(&mut self, e: Entity, value: T) -> bool {
        if !self.is_alive(e) {
            return false;
        }
        let tick = self.bump();
        let col = self.column_mut::<T>();
        if col.slots.len() <= e.index as usize {
            col.slots.resize_with(e.index as usize + 1, || None);
        }
        col.slots[e.index as usize] = Some((value, tick));
        col.version = tick;
        true
    }

    pub fn remove<T: Component>(&mut self, e: Entity) -> Option<T> {
        if !self.is_alive(e) {
            return None;
        }
        let tick = self.bump();
        let col = self.column_mut::<T>();
        let old = col.slots.get_mut(e.index as usize).and_then(|s| s.take());
        if old.is_some() {
            col.version = tick;
        }
        old.map(|(v, _)| v)
    }

    pub fn get<T: Component>(&self, e: Entity) -> Option<&T> {
        if !self.is_alive(e) {
            return None;
        }
        self.column::<T>()?.slots.get(e.index as usize)?.as_ref().map(|(v, _)| v)
    }

    pub fn has<T: Component>(&self, e: Entity) -> bool {
        self.get::<T>(e).is_some()
    }

    /// Mutable access that counts as a write (the renderer will see a change).
    pub fn get_mut<T: Component>(&mut self, e: Entity) -> Option<&mut T> {
        if !self.is_alive(e) || !self.has::<T>(e) {
            return None;
        }
        let tick = self.bump();
        let col = self.column_mut::<T>();
        col.version = tick;
        let slot = col.slots.get_mut(e.index as usize)?.as_mut()?;
        slot.1 = tick;
        Some(&mut slot.0)
    }

    /// Mutable access that is NOT recorded: only for state the renderer never reads (e.g. a controller's vertical speed).
    pub fn get_mut_quiet<T: Component>(&mut self, e: Entity) -> Option<&mut T> {
        if !self.is_alive(e) {
            return None;
        }
        self.column_mut::<T>().slots.get_mut(e.index as usize)?.as_mut().map(|(v, _)| v)
    }

    /// Applies `f` to a copy of the component and writes it back only when the result differs: the write that records a change
    /// only if there is one. Returns whether it changed.
    pub fn modify<T: Component + Clone + PartialEq>(&mut self, e: Entity, f: impl FnOnce(&mut T)) -> bool {
        let Some(old) = self.get::<T>(e) else { return false };
        let mut new = old.clone();
        f(&mut new);
        if new == *old {
            return false;
        }
        self.insert(e, new);
        true
    }

    /// All entities that have a `T`, in spawn order.
    pub fn query<T: Component>(&self) -> impl Iterator<Item = (Entity, &T)> + '_ {
        let col = self.column::<T>();
        self.order.iter().filter_map(move |e| col?.slots.get(e.index as usize)?.as_ref().map(|(v, _)| (*e, v)))
    }

    /// Tick of the latest write to any `T`.
    pub fn component_version<T: Component>(&self) -> Tick {
        self.column::<T>().map_or(0, |c| c.version)
    }

    /// Was this entity's `T` written after `tick`?
    pub fn changed_since<T: Component>(&self, e: Entity, tick: Tick) -> bool {
        self.is_alive(e) && self.column::<T>().and_then(|c| c.slots.get(e.index as usize)?.as_ref()).map_or(false, |(_, t)| *t > tick)
    }

    // ---- hierarchy -----------------------------------------------------------------------------------------------------------

    /// Makes `child` a child of `parent` (moving it away from a previous parent). Refuses cycles.
    pub fn set_parent(&mut self, child: Entity, parent: Entity) -> bool {
        use crate::components::{Children, Parent};
        if !self.is_alive(child) || !self.is_alive(parent) || child == parent {
            return false;
        }
        let mut up = Some(parent);
        while let Some(a) = up {
            if a == child {
                return false;
            }
            up = self.get::<Parent>(a).map(|p| p.0);
        }
        if let Some(old) = self.get::<Parent>(child).map(|p| p.0) {
            if let Some(c) = self.get_mut::<Children>(old) {
                c.0.retain(|x| *x != child);
            }
        }
        self.insert(child, Parent(parent));
        if self.has::<Children>(parent) {
            if let Some(c) = self.get_mut::<Children>(parent) {
                c.0.push(child);
            }
        } else {
            self.insert(parent, Children(vec![child]));
        }
        true
    }

    // ---- resources -----------------------------------------------------------------------------------------------------------

    pub fn insert_resource<R: Component>(&mut self, r: R) {
        let tick = self.bump();
        self.resources.insert(TypeId::of::<R>(), (Box::new(r), tick));
    }

    pub fn resource<R: Component>(&self) -> Option<&R> {
        self.resources.get(&TypeId::of::<R>()).and_then(|(b, _)| b.downcast_ref::<R>())
    }

    /// Mutable access that counts as a write.
    pub fn resource_mut<R: Component>(&mut self) -> Option<&mut R> {
        if !self.resources.contains_key(&TypeId::of::<R>()) {
            return None;
        }
        let tick = self.bump();
        let (b, t) = self.resources.get_mut(&TypeId::of::<R>())?;
        *t = tick;
        b.downcast_mut::<R>()
    }

    /// Like `modify`, for a resource: records a write only when the value changed.
    pub fn modify_resource<R: Component + Clone + PartialEq>(&mut self, f: impl FnOnce(&mut R)) -> bool {
        let Some(old) = self.resource::<R>() else { return false };
        let mut new = old.clone();
        f(&mut new);
        if new == *old {
            return false;
        }
        self.insert_resource(new);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::components::{Children, Name, Parent};

    #[test]
    fn stale_handles_are_detected_after_index_reuse() {
        let mut w = World::new();
        let a = w.spawn();
        w.insert(a, Name("a".into()));
        assert!(w.despawn(a));
        let b = w.spawn();
        assert!(!w.is_alive(a) && w.is_alive(b));
        assert!(w.get::<Name>(a).is_none() && w.get::<Name>(b).is_none(), "a reused slot starts empty");
    }

    #[test]
    fn queries_follow_spawn_order_even_when_indices_are_reused() {
        let mut w = World::new();
        let (a, b, c) = (w.spawn(), w.spawn(), w.spawn());
        for (e, n) in [(a, "a"), (b, "b"), (c, "c")] {
            w.insert(e, Name(n.into()));
        }
        w.despawn(a); // frees index 0, the next spawn takes it but is the LAST in spawn order
        let d = w.spawn();
        w.insert(d, Name("d".into()));
        let names: Vec<&str> = w.query::<Name>().map(|(_, n)| n.0.as_str()).collect();
        assert_eq!(names, ["b", "c", "d"]);
    }

    #[test]
    fn version_moves_only_on_recorded_writes() {
        let mut w = World::new();
        let e = w.spawn();
        w.insert(e, Name("x".into()));
        let v = w.version();
        assert!(w.get::<Name>(e).is_some() && w.query::<Name>().count() == 1);
        assert_eq!(w.version(), v, "reads do not count");
        assert!(!w.modify::<Name>(e, |n| n.0 = "x".into()), "writing the same value is not a change");
        assert_eq!(w.version(), v);
        *w.get_mut_quiet::<Name>(e).unwrap() = Name("quiet".into());
        assert_eq!(w.version(), v, "quiet writes are not recorded");
        assert!(w.modify::<Name>(e, |n| n.0 = "y".into()));
        assert!(w.version() > v && w.changed_since::<Name>(e, v));
        assert!(!w.changed_since::<Name>(e, w.version()));
    }

    #[test]
    fn resources_are_tracked_too() {
        let mut w = World::new();
        w.insert_resource(5u32);
        let v = w.version();
        assert!(!w.modify_resource::<u32>(|x| *x = 5));
        assert_eq!(w.version(), v);
        assert!(w.modify_resource::<u32>(|x| *x = 6));
        assert_eq!(w.resource::<u32>(), Some(&6));
        assert!(w.version() > v);
    }

    #[test]
    fn hierarchy_links_both_ways_refuses_cycles_and_despawns_children() {
        let mut w = World::new();
        let (p, c, g) = (w.spawn(), w.spawn(), w.spawn());
        assert!(w.set_parent(c, p) && w.set_parent(g, c));
        assert_eq!(w.get::<Children>(p).unwrap().0, vec![c]);
        assert_eq!(w.get::<Parent>(g).unwrap().0, c);
        assert!(!w.set_parent(p, g), "a cycle must be refused");
        assert!(w.set_parent(g, p), "re-parenting moves it");
        assert_eq!(w.get::<Children>(c).unwrap().0, Vec::<Entity>::new());
        w.despawn(p);
        assert!(w.is_empty(), "despawning the parent removes the whole subtree");
    }
}
