//! Tools behind `scene validate / fmt / diff / bake`.
use crate::doc::*;
use crate::error::SceneError;
use crate::load::SceneLoader;
use crate::scatter::AssetCatalog;
use crate::text;
use kdl::KdlDocument;
use std::path::PathBuf;
use unr_world::components::{Name, NeuralSprite, Scripts};
use unr_world::{Registry, Tree, Value, World};

/// Checks a scene: it parses, every component is known and valid, names and uids are unique, references resolve, scatter generators
/// run, and every sprite's asset exists in `catalog`. Returns the warnings; errors are `Err` with line and column.
pub fn validate(loader: &SceneLoader, text: String, path: Option<PathBuf>, catalog: &dyn AssetCatalog) -> Result<Vec<String>, SceneError> {
    let mut loaded = loader.load_str(text, path)?;
    let mut warnings = std::mem::take(&mut loaded.warnings);
    let mut b = loaded.binding.take().expect("a .uscn load has a binding");
    loader.run_generators(&mut b, &mut loaded.world, catalog)?;
    for (_, s) in loaded.world.query::<NeuralSprite>() {
        if !catalog.exists(&s.asset) {
            warnings.push(format!("asset \"{}\" does not exist", s.asset));
        }
    }
    for p in &b.doc.prefabs {
        let used = b.doc.items.iter().any(|i| matches!(i, Item::Instance(n) if n.prefab == p.name)) || b.doc.generators.iter().any(|g| g.prefabs.contains(&p.name)) || b.doc.prefabs.iter().any(|q| q.extends.as_deref() == Some(p.name.as_str()));
        if !used {
            warnings.push(format!("prefab \"{}\" is never used", p.name));
        }
    }
    warnings.sort();
    warnings.dedup();
    Ok(warnings)
}

/// Re-indents a scene file (2 spaces per nesting level), trims trailing spaces and collapses runs of blank lines. Comments, values
/// and everything else stay as written. Refuses files that use raw or multi-line strings.
pub fn format_text(src: &str) -> Result<String, String> {
    KdlDocument::parse(src).map_err(|_| "the file does not parse; fix that first".to_string())?;
    if src.contains("\"\"\"") || src.contains("#\"") {
        return Err("raw and multi-line strings are not supported by `fmt`; the file was left alone".into());
    }
    let nl = if src.contains("\r\n") { "\r\n" } else { "\n" };
    let mut out = String::new();
    let mut depth: i64 = 0;
    let mut block: usize = 0; // nesting of /* */ at the start of a line
    let mut blank = false;
    for raw in src.replace("\r\n", "\n").split('\n') {
        let line = raw.trim_end();
        if block > 0 {
            out.push_str(line);
            out.push_str(nl);
            block = scan(line, 0, block).1;
            continue;
        }
        let t = line.trim_start();
        if t.is_empty() {
            if !blank && !out.is_empty() {
                out.push_str(nl);
            }
            blank = true;
            continue;
        }
        blank = false;
        let lead = t.chars().take_while(|c| *c == '}').count() as i64;
        let ind = (depth - lead).max(0) as usize;
        out.push_str(&"  ".repeat(ind));
        out.push_str(t);
        out.push_str(nl);
        let (d, b) = scan(t, 0, 0);
        depth += d;
        block = b;
    }
    while out.ends_with(&format!("{nl}{nl}")) {
        out.truncate(out.len() - nl.len());
    }
    Ok(out)
}

/// Net brace depth change of one line, and the block-comment nesting at its end.
fn scan(line: &str, _d: i64, mut block: usize) -> (i64, usize) {
    let c: Vec<char> = line.chars().collect();
    let (mut i, mut depth, mut in_str) = (0, 0i64, false);
    while i < c.len() {
        if block > 0 {
            if c[i] == '*' && c.get(i + 1) == Some(&'/') {
                block -= 1;
                i += 1;
            } else if c[i] == '/' && c.get(i + 1) == Some(&'*') {
                block += 1;
                i += 1;
            }
        } else if in_str {
            if c[i] == '\\' {
                i += 1;
            } else if c[i] == '"' {
                in_str = false;
            }
        } else if c[i] == '"' {
            in_str = true;
        } else if c[i] == '/' && c.get(i + 1) == Some(&'/') {
            break;
        } else if c[i] == '/' && c.get(i + 1) == Some(&'*') {
            block += 1;
            i += 1;
        } else if c[i] == '{' {
            depth += 1;
        } else if c[i] == '}' {
            depth -= 1;
        }
        i += 1;
    }
    (depth, block)
}

/// What differs between two scenes (matched by `uid`; entities without one by name). Explicit entities and instances only: scatter
/// generators are compared as text-level nodes are not, so `bake` both files first to compare generated content.
pub fn diff(a: &SceneDoc, b: &SceneDoc, reg: &Registry) -> Result<Vec<String>, SceneError> {
    let ia = a.instantiate(reg, true)?;
    let ib = b.instantiate(reg, true)?;
    let key = |doc: &SceneDoc, inst: &Instantiated| -> Vec<(String, unr_world::Entity)> {
        inst.bindings
            .iter()
            .map(|bd| {
                let k = match doc.items[bd.item].uid() {
                    Some(u) => format!("0x{u:04x}"),
                    None => format!("name:{}", item_name(&doc.items[bd.item])),
                };
                (k, inst.world.find_uid(bd.uid).expect("bound"))
            })
            .collect()
    };
    let (ka, kb) = (key(a, &ia), key(b, &ib));
    let mut out = Vec::new();
    let label = |w: &World, e| w.get::<Name>(e).map_or("?".to_string(), |n| n.0.clone());
    for (k, ea) in &ka {
        match kb.iter().find(|(k2, _)| k2 == k) {
            None => out.push(format!("- entity \"{}\" ({k})", label(&ia.world, *ea))),
            Some((_, eb)) => {
                let mut what: Vec<String> = Vec::new();
                let (na, nb) = (label(&ia.world, *ea), label(&ib.world, *eb));
                if na != nb {
                    what.push(format!("renamed to \"{nb}\""));
                }
                for d in reg.components() {
                    if d.read(&ia.world, *ea) != d.read(&ib.world, *eb) {
                        what.push(format!("{} changed", d.name));
                    }
                }
                if ia.world.get::<Scripts>(*ea) != ib.world.get::<Scripts>(*eb) {
                    what.push("scripts changed".into());
                }
                if !what.is_empty() {
                    out.push(format!("~ entity \"{na}\" ({k}): {}", what.join(", ")));
                }
            }
        }
    }
    for (k, eb) in &kb {
        if !ka.iter().any(|(k2, _)| k2 == k) {
            out.push(format!("+ entity \"{}\" ({k})", label(&ib.world, *eb)));
        }
    }
    if let Some(d) = reg.resource("environment") {
        if d.read(&ia.world) != d.read(&ib.world) {
            out.push("~ environment changed".into());
        }
    }
    if a.generators != b.generators {
        out.push("~ scatter generators changed".into());
    }
    Ok(out)
}

fn item_name(i: &Item) -> String {
    match i {
        Item::Entity(e) => e.name.clone(),
        Item::Instance(n) => n.name.clone().unwrap_or_else(|| n.prefab.clone()),
    }
}

/// Replaces every `scatter` node by the explicit `instance` nodes it produces (same seed, so the same arrangement), keeping the rest
/// of the text byte for byte. With `DefaultCatalog` the positions assume default asset extents, NOT the real ones.
pub fn bake(loader: &SceneLoader, text: String, path: Option<PathBuf>, catalog: &dyn AssetCatalog) -> Result<String, SceneError> {
    let doc = crate::parse::parse(text.clone(), path.clone())?;
    if doc.generators.is_empty() {
        return Ok(text);
    }
    let mut world = doc.instantiate(&loader.registry, loader.lenient)?.world;
    let made = doc.run_generators(&mut world, &loader.registry, catalog, loader.lenient)?;
    let kdl = KdlDocument::parse(&text).map_err(|_| SceneError::msg("does not parse"))?;
    let scene = kdl.nodes().iter().find(|n| n.name().value() == "scene").ok_or_else(|| SceneError::msg("no scene node"))?;
    let kids = scene.children().ok_or_else(|| SceneError::msg("empty scene"))?;
    let mut edits: Vec<(usize, usize, String)> = Vec::new();
    for (gi, node) in kids.nodes().iter().filter(|n| n.name().value() == "scatter").enumerate() {
        let s = node.span();
        let ls = text[..s.offset()].rfind('\n').map_or(0, |i| i + 1);
        let indent = text[ls..s.offset()].to_string();
        let unit = "  ";
        let level = indent.chars().count() / unit.len();
        let mut parts = vec![format!("// baked from scatter \"{}\" (seed {})", doc.generators[gi].name, doc.generators[gi].seed)];
        for g in made.iter().filter(|g| g.generator == gi) {
            let pl = &g.placement;
            let t = Tree::new()
                .arg(g.prefab.as_str())
                .prop("name", g.name.as_str())
                .prop("uid", Value::Int(g.uid.0 as i128))
                .child("Transform", Tree::new().field("position", pl.position.iter().map(|x| Value::Float(*x))).field("yaw", [Value::angle_from_rad(pl.yaw)]).field("scale", [Value::Float(pl.scale)]));
            parts.push(text::node("instance", &t, level, unit, true).map_err(SceneError::msg)?);
        }
        edits.push((s.offset(), s.offset() + s.len(), parts.join(&format!("\n{indent}"))));
    }
    let mut out = text;
    for (a, b, t) in edits.into_iter().rev() {
        out.replace_range(a..b, &t);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scatter::DefaultCatalog;

    const SCENE: &str = "scene \"t\" {\n  format 1\n  prefab \"oak\" {\n    NeuralSprite asset=\"oak_12\"\n  }\n\n  entity \"player\" uid=0x0001 {\n    Transform { position 0.0 -7.0 0.0 }\n  }\n\n  scatter \"woods\" seed=42 {\n    prefab \"oak\"\n    band \"near\" count=4 {\n      distance 4.0 10.0\n    }\n  }\n}\n";

    #[test]
    fn bake_turns_the_generator_into_the_same_instances() {
        let loader = SceneLoader::new();
        let baked = bake(&loader, SCENE.to_string(), None, &DefaultCatalog).unwrap();
        assert!(!baked.contains("scatter \"woods\" seed"), "{baked}");
        assert_eq!(baked.matches("instance \"oak\"").count(), 4);
        let positions = |text: &str, generate: bool| {
            let mut l = loader.load_str(text.to_string(), None).unwrap();
            if generate {
                let mut b = l.binding.take().unwrap();
                loader.run_generators(&mut b, &mut l.world, &DefaultCatalog).unwrap();
            }
            let mut v: Vec<[f64; 3]> = l.world.query::<NeuralSprite>().map(|(e, _)| l.world.get::<unr_world::components::Transform>(e).unwrap().position).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v
        };
        assert_eq!(positions(SCENE, true), positions(&baked, false), "baking must not move anything");
        assert!(validate(&loader, baked, None, &DefaultCatalog).is_ok());
    }

    #[test]
    fn fmt_reindents_and_keeps_comments() {
        let messy = "scene \"t\" {\n// top\n      format 1   \n\n\n\n  entity \"a\" {   // c\n Transform { position 1 2 3 }\n    /* block\n  untouched */\n  }\n}\n";
        let f = format_text(messy).unwrap();
        assert_eq!(f, "scene \"t\" {\n  // top\n  format 1\n\n  entity \"a\" {   // c\n    Transform { position 1 2 3 }\n    /* block\n  untouched */\n  }\n}\n");
        assert_eq!(format_text(&f).unwrap(), f, "idempotent");
    }

    #[test]
    fn diff_lists_what_changed() {
        let reg = Registry::builtin();
        let a = crate::parse::parse(SCENE.to_string(), None).unwrap();
        let b = crate::parse::parse(SCENE.replace("0.0 -7.0 0.0", "1.0 -7.0 0.0").replace("seed=42", "seed=43"), None).unwrap();
        let d = diff(&a, &b, &reg).unwrap();
        assert!(d.iter().any(|l| l.contains("Transform changed")), "{d:?}");
        assert!(d.iter().any(|l| l.contains("scatter")), "{d:?}");
        assert!(diff(&a, &a, &reg).unwrap().is_empty());
    }

    #[test]
    fn validate_reports_unknown_assets_and_unused_prefabs() {
        let loader = SceneLoader::new();
        let mut cat: std::collections::HashMap<String, unr_assets::asset::Bounds> = Default::default();
        cat.insert("other".into(), unr_assets::asset::Bounds { zmin: -1.0, zmax: 1.0, rad_xy: 1.0, rad: 1.1 });
        let text = "scene \"t\" {\n  prefab \"oak\" {\n    NeuralSprite asset=\"oak_12\"\n  }\n\n  entity \"a\" uid=0x0001 {\n    NeuralSprite asset=\"missing_asset\"\n  }\n}\n";
        let w = validate(&loader, text.to_string(), None, &cat).unwrap();
        assert!(w.iter().any(|m| m.contains("never used")), "{w:?}");
        assert!(w.iter().any(|m| m.contains("missing_asset")), "{w:?}");
    }
}
