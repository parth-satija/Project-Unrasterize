//! Importer: the legacy `scene.json` -> a `SceneDoc`.
//!
//! Rules (doc 02): `player` becomes an entity `player` with a `FirstPersonController` script (the old constants written out) and a
//! child camera `main_camera` that carries the field of view; objects are `obj_<i>`, light blocks `light_<i>`, in file order;
//! entities get ids 1, 2, 3, ... in file order. The entities are made by the same `legacy::import` the engine used before, so the
//! poses are exactly the old ones.
use crate::doc::*;
use crate::error::SceneError;
use unr_world::components::ScriptData;
use unr_world::legacy::{self, Scene, EYE_HEIGHT};
use unr_world::{Registry, Tree, Value};

/// Mouse look speed of the old native controller (radians per pixel; `MOUSE_SENS` in the GUI).
pub const MOUSE_SENSITIVITY: f64 = 0.0024;

/// The `FirstPersonController` parameters of the old native player, written explicitly.
pub fn first_person_controller() -> ScriptData {
    let f = |n: &str, v: f64| (n.to_string(), Tree::of([Value::Float(v)]));
    ScriptData {
        name: "FirstPersonController".into(),
        params: Tree {
            args: vec![],
            props: vec![],
            children: vec![
                f("eye-height", EYE_HEIGHT),
                f("walk-speed", 3.2),
                f("sprint-speed", 6.5),
                f("gravity", 20.0),
                f("jump-speed", 6.5),
                f("mouse-sensitivity", MOUSE_SENSITIVITY),
            ],
        },
    }
}

/// A legacy scene as a document.
pub fn import_scene(sc: &Scene, reg: &Registry, name: &str) -> Result<SceneDoc, String> {
    let world = legacy::import(sc);
    let mut doc = SceneDoc::from_world(&world, reg, name)?;
    // the camera first, as in the doc's example, then sequential uids in file order
    if let Some(p) = doc.items.iter().position(|i| matches!(i, Item::Entity(e) if e.comps.iter().any(|c| c.name == "Camera"))) {
        let it = doc.items.remove(p);
        doc.items.insert(0, it);
    }
    for (i, it) in doc.items.iter_mut().enumerate() {
        if let Item::Entity(e) = it {
            e.uid = Some(i as u64 + 1);
            if e.name == "player" {
                e.scripts.push(first_person_controller());
            }
        }
    }
    Ok(doc)
}

/// The text of a legacy `scene.json` as a document.
pub fn import_json(text: &str, reg: &Registry, name: &str) -> Result<SceneDoc, SceneError> {
    let sc: Scene = serde_json::from_str(text).map_err(|e| SceneError::msg(format!("not a scene.json: {e}")))?;
    import_scene(&sc, reg, name).map_err(SceneError::msg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use unr_world::components::{Name, NeuralSprite, Scripts};

    #[test]
    fn the_import_names_entities_and_adds_the_controller() {
        let reg = Registry::builtin();
        let sc = Scene {
            objects: vec![legacy::Placed { asset: "oak_12".into(), pos: [4.0, 12.5, 0.9], yaw: 0.52, scale: 1.2 }, legacy::Placed { asset: "pine_3".into(), pos: [-3.0, 8.0, 0.5], yaw: 2.1, scale: 0.8 }],
            lights: vec![legacy::LightBlock { pos: [1.0, 2.0, 1.6], color: [1.0, 0.8, 0.5], intensity: 1.2, range: 12.0 }],
            ..Scene::default()
        };
        let doc = import_scene(&sc, &reg, "imported").unwrap();
        let names: Vec<&str> = doc.items.iter().map(|i| match i { Item::Entity(e) => e.name.as_str(), _ => "?" }).collect();
        assert_eq!(&names[..2], ["main_camera", "player"]);
        assert!(names.contains(&"obj_0") && names.contains(&"light_0"), "{names:?}");
        let w = doc.instantiate(&reg, false).unwrap().world;
        let p = w.query::<Name>().find(|(_, n)| n.0 == "player").unwrap().0;
        assert_eq!(w.get::<Scripts>(p).unwrap().0[0].name, "FirstPersonController");
        assert_eq!(w.query::<NeuralSprite>().count(), sc.objects.len());
    }
}
