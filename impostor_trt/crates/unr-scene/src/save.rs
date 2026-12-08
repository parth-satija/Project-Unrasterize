//! Writer: brings a scene FILE in line with the current WORLD by editing the file's text in place.
//!
//! Nothing that did not change is re-serialised, so comments, spacing, number spellings (`0x002a`, `30.0`) and node order survive, and
//! a load followed by a save with no edits returns the same bytes. What it does:
//!
//! * an entity or instance node without a `uid` gets `uid=0x....` appended to its header (the id assigned at load);
//! * a component that differs from what the file says is edited field by field (only the changed value is replaced); when that is
//!   not possible the one component node is rewritten (comments inside it are lost); an instance gets overrides only;
//! * entities that were despawned lose their node (and `Children` lines pointing at them);
//! * new entities are appended after the last entity / instance;
//! * the `environment` node is edited like a component.
//!
//! Not persisted yet (reported as warnings): script edits, hierarchy changes of existing nodes, removal of a prefab's component from
//! one instance, scatter-generated entities that were changed or removed (`scene bake` makes them ordinary entities).
use crate::doc::*;
use crate::error::SceneError;
use crate::text;
use kdl::{KdlDocument, KdlNode};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use unr_world::components::{Name, Scripts};
use unr_world::{Entity, Registry, Tree, Uid, World};

/// A scene file tied to the world made from it.
pub struct SceneBinding {
    /// the parsed document; `sources[0]` is the file's current text
    pub doc: SceneDoc,
    /// item -> uid, from the load
    pub bindings: Vec<Binding>,
    /// scatter-made entity -> generator index
    pub generated: HashMap<Uid, usize>,
}

/// What a `sync` did.
#[derive(Debug, Default, Clone)]
pub struct SyncReport {
    /// the text differs from before
    pub changed: bool,
    /// entities appended
    pub added: usize,
    /// nodes removed
    pub removed: usize,
    /// uids written
    pub uids_assigned: usize,
    /// things that could not be written back
    pub warnings: Vec<String>,
}

struct Edit {
    start: usize,
    end: usize,
    text: String,
    seq: usize,
}

struct Ctx<'a> {
    text: &'a str,
    unit: String,
    nl: &'static str,
    reg: &'a Registry,
    edits: Vec<Edit>,
    warnings: Vec<String>,
}

fn end_of(s: miette_span::Span) -> usize {
    s.0 + s.1
}

/// The (offset, len) of a kdl span without naming the type.
mod miette_span {
    pub type Span = (usize, usize);
}

fn span_of<T: HasSpan>(x: &T) -> miette_span::Span {
    x.span_pair()
}

trait HasSpan {
    fn span_pair(&self) -> (usize, usize);
}
impl HasSpan for KdlNode {
    fn span_pair(&self) -> (usize, usize) {
        let s = self.span();
        (s.offset(), s.len())
    }
}
impl HasSpan for kdl::KdlEntry {
    fn span_pair(&self) -> (usize, usize) {
        let s = self.span();
        (s.offset(), s.len())
    }
}
impl HasSpan for kdl::KdlIdentifier {
    fn span_pair(&self) -> (usize, usize) {
        let s = self.span();
        (s.offset(), s.len())
    }
}

fn child_node<'a>(n: &'a KdlNode, name: &str) -> Option<&'a KdlNode> {
    n.children()?.nodes().iter().find(|c| c.name().value() == name)
}

/// End of the header of a node: after its last entry, or after its name.
fn header_end(n: &KdlNode) -> usize {
    n.entries().last().map(|e| end_of(span_of(e))).unwrap_or_else(|| end_of(span_of(n.name())))
}

impl<'a> Ctx<'a> {
    fn push(&mut self, start: usize, end: usize, s: String) {
        let seq = self.edits.len();
        self.edits.push(Edit { start, end, text: s.replace('\n', self.nl), seq });
    }

    fn indent_at(&self, off: usize) -> String {
        let ls = self.text[..off].rfind('\n').map_or(0, |i| i + 1);
        let pre = &self.text[ls..off];
        if pre.chars().all(|c| c == ' ' || c == '\t') {
            pre.to_string()
        } else {
            String::new()
        }
    }

    fn level_of(&self, indent: &str) -> usize {
        indent.chars().count() / self.unit.chars().count().max(1)
    }

    fn node_text(&mut self, name: &str, t: &Tree, level: usize) -> Option<String> {
        match text::node(name, t, level, &self.unit, false) {
            Ok(s) => Some(s),
            Err(e) => {
                self.warnings.push(format!("{name}: {e}"));
                None
            }
        }
    }

    fn delete_node(&mut self, n: &KdlNode) {
        let (s, l) = span_of(n);
        let mut start = s;
        let mut end = s + l;
        let ls = self.text[..s].rfind('\n').map_or(0, |i| i + 1);
        let only_ws_before = self.text[ls..s].chars().all(|c| c == ' ' || c == '\t');
        let rest = &self.text[end..];
        let eol = rest.find('\n');
        if only_ws_before && eol.map_or(false, |i| rest[..i].trim().is_empty()) {
            start = ls;
            end += eol.unwrap() + 1;
        }
        self.push(start, end, String::new());
    }

    fn replace_node(&mut self, n: &KdlNode, name: &str, t: &Tree) {
        let (s, l) = span_of(n);
        let level = self.level_of(&self.indent_at(s));
        if let Some(txt) = self.node_text(name, t, level) {
            self.push(s, s + l, txt);
        }
    }

    /// Adds a child node at the end of `parent`'s block (creating the block when the node has none).
    fn insert_child(&mut self, parent: &KdlNode, name: &str, t: &Tree) {
        let pind = self.indent_at(span_of(parent).0);
        let level = self.level_of(&pind) + 1;
        let Some(txt) = self.node_text(name, t, level) else { return };
        let cind = format!("{pind}{}", self.unit);
        match parent.children() {
            Some(kids) if !kids.nodes().is_empty() => {
                let last = kids.nodes().last().unwrap();
                let lind = self.indent_at(span_of(last).0);
                let end = end_of(span_of(last));
                let at = self.text[end..].find('\n').map(|i| end + i + 1);
                match at {
                    Some(at) => self.push(at, at, format!("{lind}{txt}\n")),
                    None => self.warnings.push(format!("could not add `{name}`: no line break after the last field")),
                }
            }
            Some(_) => self.warnings.push(format!("could not add `{name}` to an empty `{{}}` block; add a field to it by hand")),
            None => {
                let at = header_end(parent);
                self.push(at, at, format!(" {{\n{cind}{txt}\n{pind}}}"));
            }
        }
    }

    /// Replaces the arguments of a one-line field node (`yaw (deg)30` -> `yaw (deg)45.0`).
    fn set_field(&mut self, field: &KdlNode, name: &str, t: &Tree) {
        let plain = t.props.is_empty() && t.children.is_empty() && field.children().is_none() && field.entries().iter().all(|e| e.name().is_none());
        if !plain {
            self.replace_node(field, name, t);
            return;
        }
        match text::values(&t.args) {
            Ok(v) => match (field.entries().first(), field.entries().last()) {
                (Some(a), Some(b)) => self.push(span_of(a).0, end_of(span_of(b)), v),
                _ => {
                    let at = end_of(span_of(field.name()));
                    self.push(at, at, format!(" {v}"));
                }
            },
            Err(e) => self.warnings.push(format!("{name}: {e}")),
        }
    }

    /// Brings component node `cn` from the state `old` (what the file says) to `cur`, touching as little as possible.
    fn update_component(&mut self, cn: &KdlNode, name: &str, cur: &Tree, old: &Tree) {
        let removed_prop = old.props.iter().any(|(k, _)| cur.prop_value(k).is_none());
        let removed_child = old.children.iter().any(|(k, _)| cur.child_tree(k).is_none());
        if cur.args != old.args || removed_prop || removed_child {
            self.replace_node(cn, name, cur);
            return;
        }
        for (k, v) in &cur.props {
            if old.prop_value(k) == Some(v) {
                continue;
            }
            let vt = match text::value(v) {
                Ok(s) => s,
                Err(e) => {
                    self.warnings.push(format!("{name}: {e}"));
                    continue;
                }
            };
            if let Some(en) = cn.entries().iter().find(|e| e.name().map_or(false, |x| x.value() == k)) {
                let (s, l) = span_of(en);
                self.push(s, s + l, format!("{}={vt}", text::ident(k)));
            } else if let Some(ch) = child_node(cn, k) {
                self.set_field(ch, k, &Tree::of([v.clone()]));
            } else {
                let at = header_end(cn);
                self.push(at, at, format!(" {}={vt}", text::ident(k)));
            }
        }
        for (k, ct) in &cur.children {
            if old.child_tree(k) == Some(ct) {
                continue;
            }
            if let Some(ch) = child_node(cn, k) {
                self.set_field(ch, k, ct);
            } else if ct.props.is_empty() && ct.children.is_empty() && ct.args.len() == 1 {
                if let Some(en) = cn.entries().iter().find(|e| e.name().map_or(false, |x| x.value() == k)) {
                    if let Ok(vt) = text::value(&ct.args[0]) {
                        let (s, l) = span_of(en);
                        self.push(s, s + l, format!("{}={vt}", text::ident(k)));
                        continue;
                    }
                }
                self.insert_child(cn, k, ct);
            } else {
                self.insert_child(cn, k, ct);
            }
        }
    }

    fn norm(&mut self, name: &str, t: &Tree) -> Option<Tree> {
        match self.reg.normalize_component(name, t) {
            Ok(t) => Some(t),
            Err(e) => {
                self.warnings.push(format!("{name}: the file's value is not valid ({e}); left alone"));
                None
            }
        }
    }

    fn entity_diff(&mut self, node: &KdlNode, def: &EntityDef, world: &World, e: Entity) {
        let reg = self.reg;
        for d in reg.components() {
            let cur = d.read(world, e);
            let old = match def.comps.iter().find(|c| c.name == d.name) {
                Some(c) => match self.norm(&d.name, &c.tree) {
                    Some(t) => Some(t),
                    None => continue,
                },
                None => None,
            };
            if cur == old {
                continue;
            }
            let cn = child_node(node, &d.name);
            match (cur, old, cn) {
                (Some(c), Some(o), Some(cn)) => self.update_component(cn, &d.name, &c, &o),
                (Some(c), _, None) => self.insert_child(node, &d.name, &c),
                (Some(c), None, Some(cn)) => self.replace_node(cn, &d.name, &c),
                (None, _, Some(cn)) => self.delete_node(cn),
                _ => {}
            }
        }
        self.scripts_note(&def.name, &def.scripts, world, e);
    }

    fn scripts_note(&mut self, name: &str, file: &[unr_world::components::ScriptData], world: &World, e: Entity) {
        let now = world.get::<Scripts>(e).map(|s| s.0.clone()).unwrap_or_default();
        if now != file {
            self.warnings.push(format!("{name}: script changes are not written back yet (phase 4)"));
        }
    }

    fn instance_diff(&mut self, doc: &SceneDoc, node: &KdlNode, inst: &InstanceDef, world: &World, e: Entity) {
        let reg = self.reg;
        let base = match doc.resolve_prefab(&inst.prefab) {
            Ok(b) => b,
            Err((_, m)) => {
                self.warnings.push(m);
                return;
            }
        };
        let label = inst.name.clone().unwrap_or_else(|| inst.prefab.clone());
        for d in reg.components() {
            let cur = d.read(world, e);
            let base_raw = base.comps.iter().find(|c| c.name == d.name);
            let over_raw = inst.overrides.iter().find(|c| c.name == d.name);
            let resolved = match (base_raw, over_raw) {
                (Some(b), Some(o)) => match b.tree.merge_over(&o.tree) {
                    Ok(t) => Some(t),
                    Err(_) => continue,
                },
                (Some(x), None) | (None, Some(x)) => Some(x.tree.clone()),
                (None, None) => None,
            };
            let old = match resolved {
                Some(t) => match self.norm(&d.name, &t) {
                    Some(t) => Some(t),
                    None => continue,
                },
                None => None,
            };
            if cur == old {
                continue;
            }
            let base_norm = match base_raw {
                Some(b) => match self.norm(&d.name, &b.tree) {
                    Some(t) => Some(t),
                    None => continue,
                },
                None => None,
            };
            let cn = child_node(node, &d.name);
            let Some(c) = cur else {
                if base_norm.is_some() {
                    self.warnings.push(format!("{label}: cannot remove prefab component {} from one instance", d.name));
                } else if let Some(cn) = cn {
                    self.delete_node(cn);
                }
                continue;
            };
            let over = match &base_norm {
                Some(b) => {
                    let diff = c.diff_from(b);
                    let check = b.merge_over(&diff.clone().unwrap_or_default()).ok().and_then(|m| self.reg.normalize_component(&d.name, &m).ok());
                    if check.as_ref() != Some(&c) {
                        self.warnings.push(format!("{label}: the change to {} cannot be written as an override of the prefab", d.name));
                        continue;
                    }
                    diff
                }
                None => Some(c),
            };
            match (over, cn) {
                (Some(o), Some(cn)) => self.replace_node(cn, &d.name, &o),
                (Some(o), None) => self.insert_child(node, &d.name, &o),
                (None, Some(cn)) => self.delete_node(cn),
                (None, None) => {}
            }
        }
        let resolved_scripts = merge_scripts(&base.scripts, &inst.scripts).unwrap_or_default();
        self.scripts_note(&label, &resolved_scripts, world, e);
    }
}

impl SceneBinding {
    /// Ties a scene file to a world by `uid`. Every entity or instance node must carry one (a file written by this crate does).
    pub fn attach(text: String, path: Option<PathBuf>, world: &World) -> Result<Self, SceneError> {
        let doc = crate::parse::parse(text, path)?;
        let mut bindings = Vec::new();
        for (i, it) in doc.items.iter().enumerate() {
            if let Some(u) = it.uid() {
                if world.find_uid(Uid(u)).is_some() {
                    bindings.push(Binding { item: i, uid: Uid(u) });
                }
            }
        }
        Ok(Self { doc, bindings, generated: HashMap::new() })
    }

    /// The file this was read from.
    pub fn path(&self) -> Option<&Path> {
        self.doc.sources.first().and_then(|s| s.path.as_deref())
    }

    /// The file's current text.
    pub fn text(&self) -> &str {
        self.doc.sources.first().map_or("", |s| s.text.as_str())
    }

    /// Edits the text to match `world`; returns the new text in `self` (`text()`), the caller writes it to disk.
    pub fn sync(&mut self, world: &mut World, reg: &Registry) -> Result<SyncReport, SceneError> {
        let text = self.text().to_string();
        let path = self.path().map(|p| p.to_path_buf());
        let kdl = KdlDocument::parse(&text).map_err(|_| SceneError::msg("the scene text no longer parses").in_file(path.clone()))?;
        let scene = kdl.nodes().iter().find(|n| n.name().value() == "scene").ok_or_else(|| SceneError::msg("no `scene` node"))?;
        let Some(kids) = scene.children().filter(|k| !k.nodes().is_empty()) else {
            return Err(SceneError::msg("cannot edit a scene with an empty block; write the file from scratch").in_file(path));
        };
        let nl = if text.contains("\r\n") { "\r\n" } else { "\n" };
        let first = span_of(&kids.nodes()[0]).0;
        let ls = text[..first].rfind('\n').map_or(0, |i| i + 1);
        let unit = if text[ls..first].chars().all(|c| c == ' ' || c == '\t') && first > ls { text[ls..first].to_string() } else { "  ".to_string() };
        let mut cx = Ctx { text: &text, unit, nl, reg, edits: Vec::new(), warnings: Vec::new() };
        let mut rep = SyncReport::default();
        let node_at: HashMap<usize, &KdlNode> = kids.nodes().iter().map(|n| (span_of(n).0, n)).collect();
        let bound: HashSet<Uid> = self.bindings.iter().map(|b| b.uid).collect();

        // existing nodes
        let mut removed_names: Vec<String> = Vec::new();
        let mut deleted_ranges: Vec<(usize, usize)> = Vec::new();
        for b in &self.bindings {
            let item = &self.doc.items[b.item];
            if item.origin() == Origin::Included || item.src().file != 0 {
                continue;
            }
            let Some(node) = node_at.get(&item.src().offset).copied() else { continue };
            match world.find_uid(b.uid) {
                None => {
                    match item {
                        Item::Entity(e) => removed_names.push(e.name.clone()),
                        Item::Instance(i) => {
                            if let Some(n) = &i.name {
                                removed_names.push(n.clone());
                            }
                        }
                    }
                    deleted_ranges.push(span_of(node));
                    cx.delete_node(node);
                    rep.removed += 1;
                }
                Some(e) => {
                    if item.uid().is_none() {
                        cx.push(header_end(node), header_end(node), format!(" {}", text::uid_prop(b.uid.0)));
                        rep.uids_assigned += 1;
                    }
                    match item {
                        Item::Entity(d) => cx.entity_diff(node, d, world, e),
                        Item::Instance(i) => cx.instance_diff(&self.doc, node, i, world, e),
                    }
                }
            }
        }
        // Children lines that point at removed entities
        if !removed_names.is_empty() {
            for n in kids.nodes() {
                if !matches!(n.name().value(), "entity") {
                    continue;
                }
                let (ns, nl_) = span_of(n);
                if deleted_ranges.iter().any(|(s, l)| ns >= *s && ns + nl_ <= s + l) {
                    continue;
                }
                if let Some(ch) = n.children() {
                    for c in ch.nodes().iter().filter(|c| c.name().value() == "Children") {
                        if c.entry("ref").and_then(|e| e.value().as_string()).map_or(false, |r| removed_names.iter().any(|x| x == r)) {
                            cx.delete_node(c);
                        }
                    }
                }
            }
        }
        for (u, _) in &self.generated {
            if world.find_uid(*u).is_none() {
                cx.warnings.push("a scatter-generated entity was removed; it comes back when the file is loaded again (use `scene bake` to make generated entities ordinary)".into());
                break;
            }
        }

        // new entities
        let generated: HashSet<Uid> = self.generated.keys().copied().collect();
        let fresh: Vec<Entity> = world.entities().iter().copied().filter(|e| !world.has::<unr_world::components::Transient>(*e) && world.uid(*e).map_or(false, |u| !bound.contains(&u) && !generated.contains(&u))).collect();
        if !fresh.is_empty() {
            let fresh_set: HashSet<Entity> = fresh.iter().copied().collect();
            let mut taken: HashSet<String> = world.entities().iter().filter(|e| !fresh_set.contains(e)).filter_map(|e| world.get::<Name>(*e).map(|n| n.0.clone())).collect();
            let mut names: HashMap<Entity, String> = HashMap::new();
            for &e in world.entities() {
                if !fresh_set.contains(&e) {
                    names.insert(e, world.get::<Name>(e).map(|n| n.0.clone()).unwrap_or_else(|| "entity".into()));
                }
            }
            for &e in &fresh {
                let base = world.get::<Name>(e).map(|n| n.0.clone()).filter(|n| !n.is_empty()).unwrap_or_else(|| "entity".into());
                let mut n = base.clone();
                let mut k = 2;
                while taken.contains(&n) {
                    n = format!("{base}_{k}");
                    k += 1;
                }
                taken.insert(n.clone());
                names.insert(e, n);
            }
            for &e in &fresh {
                let n = names[&e].clone();
                if world.get::<Name>(e).map(|x| x.0.as_str()) != Some(n.as_str()) {
                    world.insert(e, Name(n));
                }
            }
            let anchor = kids.nodes().iter().rev().find(|n| matches!(n.name().value(), "entity" | "instance")).or_else(|| kids.nodes().last()).unwrap();
            let aind = cx.indent_at(span_of(anchor).0);
            let aend = end_of(span_of(anchor));
            let Some(at) = text[aend..].find('\n').map(|i| aend + i + 1) else {
                return Err(SceneError::msg("no line break after the last node").in_file(path));
            };
            let level = cx.level_of(&aind);
            for &e in &fresh {
                let def = entity_def(world, reg, e, &names);
                match text::node("entity", &entity_tree(&def), level, &cx.unit, true) {
                    Ok(t) => cx.push(at, at, format!("\n{aind}{t}\n")),
                    Err(m) => cx.warnings.push(format!("{}: {m}", def.name)),
                }
                rep.added += 1;
            }
        }

        // environment
        if let Some(def) = reg.resource("environment") {
            if let Some(cur) = def.read(world) {
                let old = match &self.doc.environment {
                    Some((t, _)) => reg.normalize_resource("environment", t).ok(),
                    None => reg.normalize_resource("environment", &Tree::new()).ok(),
                };
                if old.as_ref() != Some(&cur) {
                    match (kids.nodes().iter().find(|n| n.name().value() == "environment"), old) {
                        (Some(n), Some(o)) => cx.update_component(n, "environment", &cur, &o),
                        _ => {
                            let anchor = kids.nodes().iter().take_while(|n| matches!(n.name().value(), "format" | "units")).last().unwrap_or(&kids.nodes()[0]);
                            let aend = end_of(span_of(anchor));
                            let aind = cx.indent_at(span_of(anchor).0);
                            if let (Some(i), Some(t)) = (text[aend..].find('\n'), text::node("environment", &cur, cx.level_of(&aind), &cx.unit, true).ok()) {
                                cx.push(aend + i + 1, aend + i + 1, format!("{aind}{t}\n"));
                            }
                        }
                    }
                }
            }
        }

        // apply, last edit first
        let mut edits = std::mem::take(&mut cx.edits);
        rep.warnings = std::mem::take(&mut cx.warnings);
        edits.sort_by_key(|e| (e.start, e.end, e.seq));
        let mut out = text.clone();
        let mut limit = usize::MAX;
        for e in edits.iter().rev() {
            if e.end > limit {
                return Err(SceneError::msg("two edits overlap; nothing was changed").in_file(path));
            }
            out.replace_range(e.start..e.end, &e.text);
            limit = e.start;
        }
        if out != text {
            rep.changed = true;
            let new = crate::parse::parse(out, path)?;
            // keep the bindings: every item now has a uid, found again by scanning
            let mut bindings = Vec::new();
            for (i, it) in new.items.iter().enumerate() {
                if let Some(u) = it.uid() {
                    if world.find_uid(Uid(u)).is_some() {
                        bindings.push(Binding { item: i, uid: Uid(u) });
                    }
                }
            }
            self.doc = new;
            self.bindings = bindings;
        }
        Ok(rep)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use unr_world::components::{Light, Transform};

    const FILE: &str = "// a scene\nscene \"t\" {\n  format 1\n  environment {\n    ambient 0.6   // keep\n    fog density=0.008\n  }\n\n  entity \"a\" uid=0x0001 {\n    Transform { position 1.0 2.0 3.0; yaw (deg)30 };   // pose\n    Light \"cube\" size=0.4 {\n      color 1.0 0.5 0.25\n      intensity 1.2\n      range 12.0\n    }\n  }\n\n  entity \"b\" {\n    Transform { position 0 0 0 }\n  }\n\n  entity \"main_camera\" uid=0x0010 {\n    Transform { position 0.0 0.0 1.7 }\n    Camera \"perspective\" fov=(deg)75.0 near=0.05 far=120.0\n  }\n\n  entity \"player\" uid=0x0011 {\n    Transform { position 0.0 -7.0 0.0 }\n    Collider \"capsule\" radius=0.3 height=1.8\n    Children ref=\"main_camera\"\n  }\n}\n";

    fn load(text: &str) -> (World, SceneBinding) {
        let reg = Registry::builtin();
        let doc = crate::parse::parse(text.to_string(), None).unwrap();
        let inst = doc.instantiate(&reg, false).unwrap();
        (inst.world, SceneBinding { doc, bindings: inst.bindings, generated: HashMap::new() })
    }

    #[test]
    fn no_edit_changes_nothing_except_missing_uids() {
        let (mut w, mut b) = load(FILE);
        let r = b.sync(&mut w, &Registry::builtin()).unwrap();
        assert_eq!(r.uids_assigned, 1, "entity b had no uid");
        assert_eq!(b.text(), FILE.replace("entity \"b\" {", "entity \"b\" uid=0x0012 {"), "only the uid line may differ");
        let again = b.sync(&mut w, &Registry::builtin()).unwrap();
        assert!(!again.changed, "second save is stable");
    }

    #[test]
    fn a_changed_value_replaces_only_that_value() {
        let (mut w, mut b) = load(FILE);
        let a = w.find_uid(Uid(1)).unwrap();
        w.modify::<Transform>(a, |t| t.position = [9.5, 2.0, 3.0]);
        w.modify::<Light>(a, |l| l.intensity = 2.0);
        b.sync(&mut w, &Registry::builtin()).unwrap();
        let t = b.text();
        assert!(t.contains("Transform { position 9.5 2.0 3.0; yaw (deg)30 };   // pose"), "{t}");
        assert!(t.contains("      intensity 2.0\n"), "{t}");
        assert!(t.contains("ambient 0.6   // keep") && t.starts_with("// a scene"));
    }

    #[test]
    fn removed_and_new_entities() {
        let (mut w, mut b) = load(FILE);
        let a = w.find_uid(Uid(1)).unwrap();
        w.despawn(a);
        let n = w.spawn();
        w.insert(n, Name("b".into()));
        w.insert(n, Transform::at([1.0, 1.0, 0.0]));
        let r = b.sync(&mut w, &Registry::builtin()).unwrap();
        assert_eq!((r.removed, r.added), (1, 1));
        let t = b.text().to_string();
        assert!(!t.contains("entity \"a\""), "{t}");
        assert!(t.contains("entity \"b_2\" uid=0x0013"), "the new entity gets a unique name: {t}");
        // the text still loads, with the same entities
        let (w2, _) = load(&t);
        let bs = w2.query::<Name>().filter(|(_, n)| n.0.starts_with('b')).count();
        assert_eq!(bs, 2, "old b and the new b_2");
    }

    #[test]
    fn the_environment_is_edited_in_place() {
        let (mut w, mut b) = load(FILE);
        w.modify_resource::<unr_world::components::Environment>(|e| e.fog = 0.02);
        b.sync(&mut w, &Registry::builtin()).unwrap();
        assert!(b.text().contains("fog density=0.02"), "{}", b.text());
        assert!(b.text().contains("ambient 0.6   // keep"));
    }
}
