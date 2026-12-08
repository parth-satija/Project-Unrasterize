//! Reader: KDL text -> `SceneDoc`.
//!
//! Top-level nodes of `scene { }`: `format`, `units`, `environment`, `render-graph`, `include`, `prefab`, `entity`, `instance`,
//! `scatter`. Anything else is an error (with line and column) so a typo never silently loses data.
use crate::doc::*;
use crate::error::SceneError;
use crate::scatter::ScatterSpec;
use kdl::{KdlDocument, KdlEntry, KdlNode, KdlValue};
use std::path::{Path, PathBuf};
use unr_world::components::ScriptData;
use unr_world::{Tree, Value};

const MAX_INCLUDE_DEPTH: usize = 8;

fn value_of(e: &KdlEntry) -> Value {
    let v = match e.value() {
        KdlValue::String(s) => Value::Str(s.clone()),
        KdlValue::Integer(i) => Value::Int(*i),
        KdlValue::Float(f) => Value::Float(*f),
        KdlValue::Bool(b) => Value::Bool(*b),
        KdlValue::Null => Value::Null,
    };
    match e.ty() {
        Some(t) => Value::Typed(t.value().to_string(), Box::new(v)),
        None => v,
    }
}

/// A KDL node as a `Tree` (arguments, properties, children; the node's own name is not part of it).
pub fn tree_of(node: &KdlNode) -> Tree {
    let mut t = Tree::new();
    for e in node.entries() {
        match e.name() {
            Some(k) => t.props.push((k.value().to_string(), value_of(e))),
            None => t.args.push(value_of(e)),
        }
    }
    if let Some(ch) = node.children() {
        for c in ch.nodes() {
            t.children.push((c.name().value().to_string(), tree_of(c)));
        }
    }
    t
}

struct Reader {
    doc: SceneDoc,
}

/// Parses scene text (and the files it includes, relative to `path`'s directory).
pub fn parse(text: String, path: Option<PathBuf>) -> Result<SceneDoc, SceneError> {
    let mut r = Reader { doc: SceneDoc::new("") };
    r.read_file(text, path, Origin::Root, 0)?;
    Ok(r.doc)
}

/// Reads and parses a file.
pub fn parse_file(path: &Path) -> Result<SceneDoc, SceneError> {
    let text = std::fs::read_to_string(path).map_err(|e| SceneError::msg(format!("cannot read: {e}")).in_file(Some(path.to_path_buf())))?;
    parse(text, Some(path.to_path_buf()))
}

impl Reader {
    fn err(&self, file: usize, node: &KdlNode, m: impl Into<String>) -> SceneError {
        self.doc.err(Src { file, offset: node.span().offset() }, m)
    }

    fn read_file(&mut self, text: String, path: Option<PathBuf>, origin: Origin, depth: usize) -> Result<(), SceneError> {
        let kdl = KdlDocument::parse(&text).map_err(|e| {
            let d = e.diagnostics.first();
            let off = d.map_or(0, |d| d.span.offset());
            SceneError::at(path.clone(), &text, off, d.and_then(|d| d.message.clone()).unwrap_or_else(|| "not valid KDL".into()))
        })?;
        let file = self.doc.sources.len();
        self.doc.sources.push(Source { path: path.clone(), text });
        let mut scenes = kdl.nodes().iter().filter(|n| n.name().value() == "scene");
        let scene = scenes.next().ok_or_else(|| SceneError::msg("no `scene` node: a scene file is `scene \"name\" { ... }`").in_file(path.clone()))?;
        if let Some(extra) = scenes.next() {
            return Err(self.err(file, extra, "a file holds exactly one `scene` node"));
        }
        if let Some(stray) = kdl.nodes().iter().find(|n| n.name().value() != "scene") {
            return Err(self.err(file, stray, format!("unexpected top-level node `{}` (only `scene` is allowed)", stray.name().value())));
        }
        if origin == Origin::Root {
            self.doc.name = scene.entries().iter().find(|e| e.name().is_none()).and_then(|e| e.value().as_string()).unwrap_or("").to_string();
        }
        let Some(kids) = scene.children() else { return Ok(()) };
        let dir = path.as_ref().and_then(|p| p.parent()).map(|p| p.to_path_buf()).unwrap_or_default();
        for n in kids.nodes() {
            let name = n.name().value();
            match name {
                "format" => {
                    let v = n.entries().first().and_then(|e| e.value().as_integer()).ok_or_else(|| self.err(file, n, "`format` needs a whole number"))?;
                    if v > FORMAT_VERSION {
                        return Err(self.err(file, n, format!("this file is format {v}, newer than this engine understands (format {FORMAT_VERSION}); update the engine")));
                    }
                    if origin == Origin::Root {
                        self.doc.format = v;
                    }
                }
                "units" => {}
                "environment" => {
                    if origin == Origin::Root {
                        if self.doc.environment.is_some() {
                            return Err(self.err(file, n, "a second `environment` node"));
                        }
                        self.doc.environment = Some((tree_of(n), Src { file, offset: n.span().offset() }));
                    } else {
                        self.doc.warnings.push("an included file's `environment` is ignored".into());
                    }
                }
                "render-graph" => {
                    if origin == Origin::Root {
                        let t = tree_of(n);
                        let path_arg = t.args.first().and_then(|v| v.str()).map(|s| s.to_string());
                        self.doc.render_graph = match (path_arg, t.children.is_empty()) {
                            (Some(_), false) => return Err(self.err(file, n, "`render-graph` takes a path OR an inline block, not both (one authoritative source)")),
                            (Some(p), true) => Some(RenderGraph::Path(p)),
                            (None, false) => Some(RenderGraph::Inline(t)),
                            (None, true) => return Err(self.err(file, n, "`render-graph` needs a path or an inline block")),
                        };
                    }
                }
                "include" => {
                    if depth >= MAX_INCLUDE_DEPTH {
                        return Err(self.err(file, n, "includes are nested too deeply (cycle?)"));
                    }
                    let rel = n.entries().first().and_then(|e| e.value().as_string()).ok_or_else(|| self.err(file, n, "`include` needs a path"))?.to_string();
                    let full = dir.join(&rel);
                    let text = std::fs::read_to_string(&full).map_err(|e| self.err(file, n, format!("cannot include \"{rel}\": {e}")))?;
                    if origin == Origin::Root {
                        self.doc.includes.push(rel);
                    }
                    self.read_file(text, Some(full), Origin::Included, depth + 1)?;
                }
                "prefab" => {
                    let p = self.read_prefab(file, n)?;
                    if self.doc.prefabs.iter().any(|x| x.name == p.name) {
                        return Err(self.err(file, n, format!("prefab \"{}\" is defined twice", p.name)));
                    }
                    self.doc.prefabs.push(p);
                }
                "entity" => {
                    let e = self.read_entity(file, n, origin)?;
                    self.doc.items.push(Item::Entity(e));
                }
                "instance" => {
                    let i = self.read_instance(file, n, origin)?;
                    self.doc.items.push(Item::Instance(i));
                }
                "scatter" => {
                    if origin == Origin::Included {
                        self.doc.warnings.push("a `scatter` in an included file is ignored".into());
                        continue;
                    }
                    let s = ScatterSpec::from_tree(&tree_of(n)).map_err(|m| self.err(file, n, m))?;
                    self.doc.generators.push(s);
                }
                other => return Err(self.err(file, n, format!("unknown node `{other}` (known: format, units, environment, render-graph, include, prefab, entity, instance, scatter)"))),
            }
        }
        Ok(())
    }

    fn name_arg(&self, file: usize, n: &KdlNode, what: &str) -> Result<String, SceneError> {
        n.entries().iter().find(|e| e.name().is_none()).and_then(|e| e.value().as_string()).map(|s| s.to_string()).ok_or_else(|| self.err(file, n, format!("`{what}` needs a name in quotes, e.g. `{what} \"name\"`")))
    }

    fn uid_prop(&self, file: usize, n: &KdlNode) -> Result<Option<u64>, SceneError> {
        match n.entry("uid") {
            None => Ok(None),
            Some(e) => match e.value().as_integer() {
                Some(i) if (0..=u64::MAX as i128).contains(&i) => Ok(Some(i as u64)),
                _ => Err(self.err(file, n, "`uid` must be a whole number such as uid=0x002a")),
            },
        }
    }

    fn check_props(&self, file: usize, n: &KdlNode, allowed: &[&str]) -> Result<(), SceneError> {
        for e in n.entries() {
            if let Some(k) = e.name() {
                if !allowed.contains(&k.value()) {
                    return Err(self.err(file, n, format!("unknown property `{}` on `{}` (known: {})", k.value(), n.name().value(), allowed.join(", "))));
                }
            }
        }
        if n.entries().iter().filter(|e| e.name().is_none()).count() > 1 {
            return Err(self.err(file, n, format!("`{}` takes one name", n.name().value())));
        }
        Ok(())
    }

    /// Components, scripts and child refs of an entity / instance / prefab body.
    fn read_body(&self, file: usize, n: &KdlNode) -> Result<Body, SceneError> {
        let mut b = Body::default();
        let Some(kids) = n.children() else { return Ok(b) };
        for c in kids.nodes() {
            let src = Src { file, offset: c.span().offset() };
            match c.name().value() {
                "Script" => {
                    let mut t = tree_of(c);
                    let name = match t.args.first().and_then(|v| v.str()) {
                        Some(s) => s.to_string(),
                        None => return Err(self.err(file, c, "`Script` needs the script's name, `Script \"FirstPersonController\"`")),
                    };
                    t.args.remove(0);
                    if b.scripts.iter().any(|s| s.name == name) {
                        return Err(self.err(file, c, format!("Script \"{name}\" appears twice on one entity")));
                    }
                    b.scripts.push(ScriptData { name, params: t });
                }
                "Children" => {
                    let t = tree_of(c);
                    let r = match (t.prop_value("ref").and_then(|v| v.str()), t.prop_value("uid").and_then(|v| v.int())) {
                        (Some(n), None) => ChildRef::Name(n.to_string()),
                        (None, Some(u)) if u >= 0 => ChildRef::Uid(u as u64),
                        _ => return Err(self.err(file, c, "`Children` needs ref=\"name\" or uid=0x..")),
                    };
                    b.children.push((r, src));
                }
                "extends" => {
                    b.extends = Some(c.entries().first().and_then(|e| e.value().as_string()).ok_or_else(|| self.err(file, c, "`extends` needs a prefab name"))?.to_string());
                }
                name => {
                    if b.comps.iter().any(|x| x.name == name) {
                        return Err(self.err(file, c, format!("component `{name}` appears twice on one entity (merge them into one node)")));
                    }
                    b.comps.push(CompDef { name: name.to_string(), tree: tree_of(c), src });
                }
            }
        }
        Ok(b)
    }

    fn read_entity(&self, file: usize, n: &KdlNode, origin: Origin) -> Result<EntityDef, SceneError> {
        self.check_props(file, n, &["uid"])?;
        let b = self.read_body(file, n)?;
        if b.extends.is_some() {
            return Err(self.err(file, n, "`extends` belongs in a `prefab`"));
        }
        Ok(EntityDef { name: self.name_arg(file, n, "entity")?, uid: self.uid_prop(file, n)?, comps: b.comps, scripts: b.scripts, children: b.children, src: Src { file, offset: n.span().offset() }, origin })
    }

    fn read_instance(&self, file: usize, n: &KdlNode, origin: Origin) -> Result<InstanceDef, SceneError> {
        self.check_props(file, n, &["uid", "name"])?;
        let b = self.read_body(file, n)?;
        if b.extends.is_some() || !b.children.is_empty() {
            return Err(self.err(file, n, "an `instance` holds overrides only (no `extends`, no `Children`)"));
        }
        let name = match n.entry("name") {
            None => None,
            Some(e) => Some(e.value().as_string().ok_or_else(|| self.err(file, n, "`name` must be a string"))?.to_string()),
        };
        Ok(InstanceDef { prefab: self.name_arg(file, n, "instance")?, name, uid: self.uid_prop(file, n)?, overrides: b.comps, scripts: b.scripts, src: Src { file, offset: n.span().offset() }, origin })
    }

    fn read_prefab(&self, file: usize, n: &KdlNode) -> Result<PrefabDef, SceneError> {
        self.check_props(file, n, &[])?;
        let b = self.read_body(file, n)?;
        if !b.children.is_empty() {
            return Err(self.err(file, n, "a `prefab` cannot hold `Children` (prefab hierarchies are not supported yet)"));
        }
        Ok(PrefabDef { name: self.name_arg(file, n, "prefab")?, extends: b.extends, comps: b.comps, scripts: b.scripts, src: Src { file, offset: n.span().offset() } })
    }
}

#[derive(Default)]
struct Body {
    comps: Vec<CompDef>,
    scripts: Vec<ScriptData>,
    children: Vec<(ChildRef, Src)>,
    extends: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_carry_line_and_column() {
        let e = parse("scene \"x\" {\n  entity \"a\" {\n  }\n  bogus 1\n}\n".into(), None).unwrap_err();
        assert_eq!((e.line, e.col), (4, 3), "{e}");
        assert!(e.message.contains("bogus"));
        let e = parse("scene \"x\" {\n  format 9\n}\n".into(), None).unwrap_err();
        assert!(e.message.contains("newer"), "{e}");
        let e = parse("scene \"x\" {\n  entity \"a\" nope=1\n}\n".into(), None).unwrap_err();
        assert!(e.message.contains("unknown property `nope`"), "{e}");
        assert!(parse("scene \"x\" { render-graph \"a.ugraph\" { pass } }".into(), None).unwrap_err().message.contains("not both"));
    }

    #[test]
    fn nodes_become_trees() {
        let d = parse("scene \"x\" {\n  entity \"a\" uid=0x2 {\n    Transform { position 1 2 3; yaw (deg)30 }\n    Script \"S\" k=1 { deep 2 }\n  }\n}\n".into(), None).unwrap();
        let Item::Entity(e) = &d.items[0] else { panic!() };
        assert_eq!(e.uid, Some(2));
        assert_eq!(e.comps[0].tree.child_tree("yaw").unwrap().args[0], Value::Typed("deg".into(), Box::new(Value::Int(30))));
        assert_eq!(e.scripts[0].params.prop_value("k"), Some(&Value::Int(1)));
        assert!(e.scripts[0].params.child_tree("deep").is_some());
    }
}
