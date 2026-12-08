//! The neutral value tree that component readers / writers and the text format talk through.
//!
//! `unr-world` never depends on a text-format crate. A component is described to the outside as a `Tree`: positional `args`, named
//! `props` (scalars) and named `children` (each itself a `Tree`). That is deliberately the same shape as a KDL node, so the scene
//! crate converts it to and from KDL without interpreting it, and so field-level overrides (`Tree::merge_over`) are generic.
use std::fmt;

/// A scalar of a `Tree`.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// no value (`#null`, or a child written without arguments)
    Null,
    /// `#true` / `#false`
    Bool(bool),
    /// integer (KDL integers are 128 bit)
    Int(i128),
    /// floating point number
    Float(f64),
    /// string
    Str(String),
    /// a value with a type annotation, `(deg)30` is `Typed("deg", Int(30))`
    Typed(String, Box<Value>),
}

impl Value {
    /// `(deg)v`
    pub fn deg(v: f64) -> Self {
        Value::Typed("deg".into(), Box::new(Value::Float(v)))
    }

    /// `(rad)v`
    pub fn rad(v: f64) -> Self {
        Value::Typed("rad".into(), Box::new(Value::Float(v)))
    }

    /// An angle given in radians, written in degrees when that converts back to the same radians bit for bit, otherwise as radians.
    /// (Lets files read `(deg)90` while a load / save cycle never changes a single bit of the pose.)
    pub fn angle_from_rad(rad: f64) -> Self {
        let d = rad.to_degrees();
        if d.is_finite() && d.to_radians() == rad {
            Value::deg(d)
        } else {
            Value::rad(rad)
        }
    }

    /// An `f32` as the shortest decimal that reads back as the same `f32` (so `0.8f32` is written `0.8`, not `0.800000011920929`).
    pub fn f32(v: f32) -> Self {
        Value::Float(format!("{v}").parse::<f64>().unwrap_or(v as f64))
    }

    /// The type annotation, if any.
    pub fn annotation(&self) -> Option<&str> {
        match self {
            Value::Typed(t, _) => Some(t),
            _ => None,
        }
    }

    /// The value without its annotation.
    pub fn untyped(&self) -> &Value {
        match self {
            Value::Typed(_, v) => v.untyped(),
            v => v,
        }
    }

    /// A number (integer or float), annotation ignored.
    pub fn num(&self) -> Option<f64> {
        match self.untyped() {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    /// An integer.
    pub fn int(&self) -> Option<i128> {
        match self.untyped() {
            Value::Int(i) => Some(*i),
            _ => None,
        }
    }

    /// A string.
    pub fn str(&self) -> Option<&str> {
        match self.untyped() {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    /// A boolean.
    pub fn bool(&self) -> Option<bool> {
        match self.untyped() {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// An angle in radians: `(rad)x` as is, `(deg)x` converted, a bare number is degrees (the documented default unit).
    pub fn angle_rad(&self) -> Option<f64> {
        let n = self.num()?;
        match self.annotation() {
            Some("rad") => Some(n),
            Some("deg") | None => Some(n.to_radians()),
            Some(_) => None,
        }
    }

    /// An angle in degrees: `(deg)x` and bare numbers as is, `(rad)x` converted.
    pub fn angle_deg(&self) -> Option<f64> {
        let n = self.num()?;
        match self.annotation() {
            Some("deg") | None => Some(n),
            Some("rad") => Some(n.to_degrees()),
            Some(_) => None,
        }
    }
}

impl From<f64> for Value {
    fn from(v: f64) -> Self {
        Value::Float(v)
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Self {
        Value::Bool(v)
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Self {
        Value::Str(v.into())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Self {
        Value::Str(v)
    }
}
impl From<i64> for Value {
    fn from(v: i64) -> Self {
        Value::Int(v as i128)
    }
}

/// A component (or a field of one) as a node-shaped tree.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tree {
    /// positional values (`Light "cube"`, `position 1 2 3`)
    pub args: Vec<Value>,
    /// named scalar values (`size=0.4`)
    pub props: Vec<(String, Value)>,
    /// named sub-trees, in order, names may repeat (`band "near" ...`, `band "far" ...`)
    pub children: Vec<(String, Tree)>,
}

impl Tree {
    /// An empty tree.
    pub fn new() -> Self {
        Self::default()
    }

    /// A tree with these positional values.
    pub fn of(args: impl IntoIterator<Item = Value>) -> Self {
        Self { args: args.into_iter().collect(), ..Self::default() }
    }

    /// Adds a positional value.
    pub fn arg(mut self, v: impl Into<Value>) -> Self {
        self.args.push(v.into());
        self
    }

    /// Adds a property.
    pub fn prop(mut self, k: &str, v: impl Into<Value>) -> Self {
        self.props.push((k.into(), v.into()));
        self
    }

    /// Adds a child with the given positional values (`field("position", [x, y, z])`).
    pub fn field(mut self, name: &str, args: impl IntoIterator<Item = Value>) -> Self {
        self.children.push((name.into(), Tree::of(args)));
        self
    }

    /// Adds a child tree.
    pub fn child(mut self, name: &str, t: Tree) -> Self {
        self.children.push((name.into(), t));
        self
    }

    /// True when it holds nothing at all.
    pub fn is_empty(&self) -> bool {
        self.args.is_empty() && self.props.is_empty() && self.children.is_empty()
    }

    /// The property `k`.
    pub fn prop_value(&self, k: &str) -> Option<&Value> {
        self.props.iter().find(|(n, _)| n == k).map(|(_, v)| v)
    }

    /// The first child called `k`.
    pub fn child_tree(&self, k: &str) -> Option<&Tree> {
        self.children.iter().find(|(n, _)| n == k).map(|(_, t)| t)
    }

    /// The values of field `k`: the property if there is one (one value), else the arguments of the child.
    pub fn values(&self, k: &str) -> Option<Vec<&Value>> {
        if let Some(v) = self.prop_value(k) {
            return Some(vec![v]);
        }
        self.child_tree(k).map(|c| c.args.iter().collect())
    }

    /// The first value of field `k` (property or child argument).
    pub fn first(&self, k: &str) -> Option<&Value> {
        self.values(k).and_then(|v| v.into_iter().next())
    }

    /// Every name used as property or child (for "unknown field" checks).
    pub fn field_names(&self) -> impl Iterator<Item = &str> {
        self.props.iter().map(|(n, _)| n.as_str()).chain(self.children.iter().map(|(n, _)| n.as_str()))
    }

    /// Field-level override: `over` laid on `self`.
    ///
    /// * arguments: replaced when `over` has any; a list where every argument is a string starting with `+` is *appended* to the
    ///   base arguments instead (`Tags "+extra"`), mixing the two forms is an error;
    /// * properties: replaced one by one, new ones appended;
    /// * children: a name that occurs once on each side is merged recursively; otherwise the group of that name is replaced.
    pub fn merge_over(&self, over: &Tree) -> Result<Tree, String> {
        let mut out = self.clone();
        if !over.args.is_empty() {
            let plus = |v: &Value| v.str().map_or(false, |s| s.starts_with('+'));
            let n_plus = over.args.iter().filter(|v| plus(v)).count();
            if n_plus == over.args.len() {
                for v in &over.args {
                    out.args.push(Value::Str(v.str().unwrap_or("")[1..].to_string()));
                }
            } else if n_plus == 0 {
                out.args = over.args.clone();
            } else {
                return Err("a list cannot mix appended (`\"+x\"`) and replacing values".into());
            }
        }
        for (k, v) in &over.props {
            match out.props.iter_mut().find(|(n, _)| n == k) {
                Some(slot) => slot.1 = v.clone(),
                None => out.props.push((k.clone(), v.clone())),
            }
        }
        let mut done: Vec<&str> = Vec::new();
        for (name, _) in &over.children {
            if done.contains(&name.as_str()) {
                continue;
            }
            done.push(name);
            let theirs: Vec<&Tree> = over.children.iter().filter(|(n, _)| n == name).map(|(_, t)| t).collect();
            let ours: Vec<usize> = out.children.iter().enumerate().filter(|(_, (n, _))| n == name).map(|(i, _)| i).collect();
            if theirs.len() == 1 && ours.len() == 1 {
                let merged = out.children[ours[0]].1.merge_over(theirs[0])?;
                out.children[ours[0]].1 = merged;
            } else {
                let at = ours.first().copied().unwrap_or(out.children.len());
                let mut kept = 0;
                out.children.retain(|(n, _)| {
                    let drop = n == name;
                    if drop {
                        kept += 1;
                    }
                    !drop
                });
                let at = at.min(out.children.len());
                let _ = kept;
                for (i, t) in theirs.into_iter().enumerate() {
                    out.children.insert(at + i, (name.clone(), t.clone()));
                }
            }
        }
        Ok(out)
    }

    /// The smallest tree that, merged over `base`, gives `self`: only the fields that differ. (Used to write an instance's
    /// overrides.) `None` when nothing differs.
    pub fn diff_from(&self, base: &Tree) -> Option<Tree> {
        let mut out = Tree::new();
        if self.args != base.args {
            out.args = self.args.clone();
        }
        for (k, v) in &self.props {
            if base.prop_value(k) != Some(v) {
                out.props.push((k.clone(), v.clone()));
            }
        }
        let mut done: Vec<&str> = Vec::new();
        for (name, _) in &self.children {
            if done.contains(&name.as_str()) {
                continue;
            }
            done.push(name);
            let mine: Vec<&Tree> = self.children.iter().filter(|(n, _)| n == name).map(|(_, t)| t).collect();
            let theirs: Vec<&Tree> = base.children.iter().filter(|(n, _)| n == name).map(|(_, t)| t).collect();
            if mine == theirs {
                continue;
            }
            if mine.len() == 1 && theirs.len() == 1 {
                if let Some(d) = mine[0].diff_from(theirs[0]) {
                    out.children.push((name.clone(), d));
                }
            } else {
                for t in mine {
                    out.children.push((name.clone(), t.clone()));
                }
            }
        }
        (!out.is_empty()).then_some(out)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Value::Null => write!(f, "#null"),
            Value::Bool(b) => write!(f, "#{b}"),
            Value::Int(i) => write!(f, "{i}"),
            Value::Float(x) => write!(f, "{x:?}"),
            Value::Str(s) => write!(f, "{s:?}"),
            Value::Typed(t, v) => write!(f, "({t}){v}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angles_keep_their_bits_through_degrees() {
        for r in [0.0, 1.45, 0.05, std::f64::consts::FRAC_PI_2, -0.25, 2.0, 0.5235987755982988] {
            let v = Value::angle_from_rad(r);
            assert_eq!(v.angle_rad().unwrap().to_bits(), r.to_bits(), "{r}");
        }
        assert_eq!(Value::angle_from_rad(std::f64::consts::FRAC_PI_2), Value::deg(90.0));
        assert_eq!(Value::Int(30).angle_rad().unwrap(), 30f64.to_radians(), "a bare number is degrees");
    }

    #[test]
    fn f32_values_are_short_and_exact() {
        assert_eq!(Value::f32(0.8), Value::Float(0.8));
        let mut x = 0.000_123_f32;
        for _ in 0..2000 {
            x = x * 1.013 + 0.000_071;
            let Value::Float(d) = Value::f32(x) else { unreachable!() };
            assert_eq!(d as f32, x);
        }
    }

    #[test]
    fn override_replaces_field_by_field_and_appends_with_plus() {
        let base = Tree::new().arg("cube").prop("size", 0.4).field("intensity", [Value::Float(1.2)]).field("range", [Value::Float(12.0)]);
        let over = Tree::new().field("intensity", [Value::Float(2.0)]);
        let m = base.merge_over(&over).unwrap();
        assert_eq!(m.first("intensity"), Some(&Value::Float(2.0)));
        assert_eq!(m.first("range"), Some(&Value::Float(12.0)));
        assert_eq!(m.args, base.args);
        let tags = Tree::of([Value::from("tree"), Value::from("static")]);
        assert_eq!(tags.merge_over(&Tree::of([Value::from("x")])).unwrap().args, vec![Value::from("x")], "lists are replaced");
        assert_eq!(tags.merge_over(&Tree::of([Value::from("+x")])).unwrap().args, vec![Value::from("tree"), Value::from("static"), Value::from("x")]);
        assert!(tags.merge_over(&Tree::of([Value::from("+x"), Value::from("y")])).is_err());
    }

    #[test]
    fn diff_is_the_inverse_of_merge() {
        let base = Tree::new().arg("cube").prop("size", 0.4).field("color", [Value::Float(1.0), Value::Float(0.5), Value::Float(0.2)]).field("range", [Value::Float(12.0)]);
        let mut now = base.clone();
        now.children[1].1.args[0] = Value::Float(0.5);
        let d = now.diff_from(&base).unwrap();
        assert_eq!(base.merge_over(&d).unwrap(), now);
        assert!(base.diff_from(&base).is_none());
    }
}
