//! The front door: `SceneLoader` reads a `.uscn` (or a legacy `.json`) into a `World` plus the `SceneBinding` that lets a later save
//! edit the same file in place.
use crate::doc::*;
use crate::error::SceneError;
use crate::import_json;
use crate::save::SceneBinding;
use crate::scatter::AssetCatalog;
use std::path::{Path, PathBuf};
use unr_world::{Registry, World};

/// Reads scenes. Holds the component registry (add your own components to `registry` before loading).
pub struct SceneLoader {
    /// the components scene files may use
    pub registry: Registry,
    /// keep unknown components as opaque data instead of failing
    pub lenient: bool,
}

impl Default for SceneLoader {
    fn default() -> Self {
        Self::new()
    }
}

/// A loaded scene.
pub struct Loaded {
    /// the entities (scatter generators have NOT run yet: see `SceneLoader::run_generators`)
    pub world: World,
    /// the file the world came from; `None` for an imported `.json` (it has no `.uscn` yet)
    pub binding: Option<SceneBinding>,
    /// non-fatal findings
    pub warnings: Vec<String>,
}

impl SceneLoader {
    /// A loader with the built-in components.
    pub fn new() -> Self {
        Self { registry: Registry::builtin(), lenient: false }
    }

    /// Loads a file: `.json` goes through the importer, everything else is read as `.uscn`.
    pub fn load_path(&self, path: &Path) -> Result<Loaded, SceneError> {
        let text = std::fs::read_to_string(path).map_err(|e| SceneError::msg(format!("cannot read: {e}")).in_file(Some(path.to_path_buf())))?;
        if path.extension().map_or(false, |e| e.eq_ignore_ascii_case("json")) {
            return self.load_json(&text, &path.file_stem().map_or("scene".into(), |s| s.to_string_lossy().to_string())).map_err(|e| e.in_file(Some(path.to_path_buf())));
        }
        self.load_str(text, Some(path.to_path_buf()))
    }

    /// Loads `.uscn` text. `path` is where relative `include`s are found.
    pub fn load_str(&self, text: String, path: Option<PathBuf>) -> Result<Loaded, SceneError> {
        let doc = crate::parse::parse(text, path)?;
        let inst = doc.instantiate(&self.registry, self.lenient)?;
        let warnings = inst.warnings.clone();
        Ok(Loaded { world: inst.world, binding: Some(SceneBinding { doc, bindings: inst.bindings, generated: Default::default() }), warnings })
    }

    /// Loads a legacy `scene.json` through the importer (entities are called `obj_<i>` / `light_<i>`).
    pub fn load_json(&self, text: &str, name: &str) -> Result<Loaded, SceneError> {
        let doc = import_json::import_json(text, &self.registry, name)?;
        let inst = doc.instantiate(&self.registry, false)?;
        Ok(Loaded { world: inst.world, binding: None, warnings: inst.warnings })
    }

    /// Runs the scene's scatter generators into `world` (call after the assets they use are available to `catalog`).
    /// Returns how many entities were made.
    pub fn run_generators(&self, binding: &mut SceneBinding, world: &mut World, catalog: &dyn AssetCatalog) -> Result<usize, SceneError> {
        let made = binding.doc.run_generators(world, &self.registry, catalog, self.lenient)?;
        for g in &made {
            binding.generated.insert(g.uid, g.generator);
        }
        Ok(made.len())
    }

    /// A new file for `world`: writes its text and returns the binding that edits it from then on.
    pub fn create(&self, world: &World, name: &str, path: Option<PathBuf>) -> Result<SceneBinding, SceneError> {
        let doc = SceneDoc::from_world(world, &self.registry, name).map_err(SceneError::msg)?;
        let text = doc.to_text().map_err(SceneError::msg)?;
        SceneBinding::attach(text, path, world)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unr_world::components::{Name, NeuralSprite, Transform};
    use unr_world::legacy::{self, Placed, Scene};

    #[test]
    fn json_to_uscn_to_world_reproduces_the_legacy_scene() {
        let sc = Scene {
            objects: vec![Placed { asset: "oak_12".into(), pos: [4.0, 12.5, 0.9], yaw: 0.52, scale: 1.2 }, Placed { asset: "pine_3".into(), pos: [-3.0, 8.0, 0.5], yaw: 2.1, scale: 0.8 }],
            lights: vec![legacy::LightBlock { pos: [1.0, 2.0, 1.6], color: [1.0, 0.8, 0.5], intensity: 1.2, range: 12.0 }],
            ..Scene::default()
        };
        let loader = SceneLoader::new();
        let json = serde_json::to_string(&sc).unwrap();
        let doc = import_json::import_json(&json, &loader.registry, "imported").unwrap();
        let text = doc.to_text().unwrap();
        let loaded = loader.load_str(text.clone(), None).unwrap();
        let back = legacy::export(&loaded.world);
        assert_eq!(serde_json::to_string(&back).unwrap(), json, "{text}");
        // loading and saving again changes nothing
        let mut b = loaded.binding.unwrap();
        let mut w = loaded.world;
        let rep = b.sync(&mut w, &loader.registry).unwrap();
        assert!(!rep.changed, "{:?}\n{}", rep.warnings, b.text());
        assert_eq!(b.text(), text);
        let n = w.query::<NeuralSprite>().map(|(e, _)| w.get::<Name>(e).unwrap().0.clone()).collect::<Vec<_>>();
        assert_eq!(n, ["obj_0", "obj_1"]);
        assert!(w.query::<Transform>().count() >= 5);
    }
}
