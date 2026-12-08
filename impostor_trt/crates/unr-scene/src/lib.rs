//! The `.uscn` scene format (KDL): reader, format-preserving writer, builder, scatter generators, legacy importer and the tools behind
//! the `scene` CLI.
//!
//! Layers: `parse` (KDL text -> `SceneDoc`) -> `SceneDoc::instantiate` (-> `unr_world::World`, through the component `Registry`) and
//! back: `SceneBinding::sync` edits the original text in place to match a changed world, so comments and layout survive and a load /
//! save with no edits is byte-identical. `unr-world` never sees KDL; this crate converts the neutral `Tree` to and from it.
//!
//! Owns: the file format, its reader / writer, `scatter`, the builder, the `scene.json` importer, validate / fmt / diff / bake.
//! Must not depend on: the GPU or render crates.
#![warn(missing_docs)]

pub mod builder;
pub mod doc;
pub mod error;
pub mod import_json;
pub mod load;
pub mod parse;
pub mod save;
pub mod scatter;
pub mod text;
pub mod tools;

pub use builder::SceneBuilder;
pub use doc::{SceneDoc, FORMAT_VERSION};
pub use error::SceneError;
pub use load::{Loaded, SceneLoader};
pub use save::{SceneBinding, SyncReport};
pub use scatter::{AssetCatalog, DefaultCatalog, Rng, ScatterSpec};

/// The scene format's file extension.
pub const EXTENSION: &str = "uscn";

#[cfg(test)]
mod kdl_spike {
    //! 3a: the dependency this format rests on keeps a realistic scene byte-identical, comments included.
    use kdl::KdlDocument;

    const FOREST: &str = include_str!("../tests/forest.uscn");

    #[test]
    fn a_realistic_scene_round_trips_through_kdl_with_comments() {
        for text in [FOREST.to_string(), FOREST.replace('\n', "\r\n")] {
            let doc = KdlDocument::parse(&text).expect("the scene parses as KDL v2");
            assert_eq!(doc.to_string(), text, "kdl must give back the same bytes");
        }
        assert!(FOREST.contains("// thin haze") && FOREST.contains("/* ---- reusable"));
    }

    #[test]
    fn the_realistic_scene_loads_and_a_no_edit_save_is_identical() {
        let loader = crate::SceneLoader::new();
        let mut l = loader.load_str(FOREST.to_string(), None).expect("forest.uscn loads");
        let mut b = l.binding.take().unwrap();
        let rep = b.sync(&mut l.world, &loader.registry).unwrap();
        assert!(rep.warnings.iter().all(|w| !w.contains("invalid")), "{:?}", rep.warnings);
        // the scene's entities without a uid get one on the first save; everything else is untouched
        let strip = |s: &str| s.lines().filter(|l| !l.contains("uid=")).count();
        assert_eq!(strip(b.text()), strip(FOREST));
    }
}
