//! Canonical KDL text for a `Tree`. Used only for NEW or REPLACED nodes: text that is already in a file is never re-serialised, which
//! is what keeps a load / save cycle byte-identical.
use unr_world::{Tree, Value};

/// A string as a KDL quoted string.
pub fn quote(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// A node or property name: bare when KDL allows it, quoted otherwise.
pub fn ident(s: &str) -> String {
    let mut chars = s.chars();
    let ok = matches!(chars.next(), Some(c) if c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
        && !matches!(s, "true" | "false" | "null" | "inf" | "nan");
    if ok {
        s.to_string()
    } else {
        quote(s)
    }
}

/// One value, with its type annotation.
pub fn value(v: &Value) -> Result<String, String> {
    Ok(match v {
        Value::Null => "#null".into(),
        Value::Bool(b) => format!("#{b}"),
        Value::Int(i) => i.to_string(),
        Value::Float(x) => {
            if !x.is_finite() {
                return Err(format!("{x} cannot be written to a scene file"));
            }
            format!("{x:?}")
        }
        Value::Str(s) => quote(s),
        Value::Typed(t, inner) => format!("({}){}", ident(t), value(inner)?),
    })
}

/// A list of values separated by spaces.
pub fn values(vs: &[Value]) -> Result<String, String> {
    Ok(vs.iter().map(value).collect::<Result<Vec<_>, _>>()?.join(" "))
}

/// `uid=0x002a`
pub fn uid_prop(uid: u64) -> String {
    format!("uid=0x{uid:04x}")
}

/// The text of the node `name` with content `t`. The first line carries no indentation (the caller places it); lines after it are
/// indented by `level` units of `unit`. A block whose children are all one-liners and that fits in 90 columns is written inline
/// (`Transform { position 1 2 3; yaw (deg)30 }`) unless `block` forces a multi-line block. A property called `uid` is written in hex.
pub fn node(name: &str, t: &Tree, level: usize, unit: &str, block: bool) -> Result<String, String> {
    let mut head = ident(name);
    for a in &t.args {
        head.push(' ');
        head.push_str(&value(a)?);
    }
    for (k, v) in &t.props {
        head.push(' ');
        match (k.as_str(), v) {
            ("uid", Value::Int(i)) if *i >= 0 => head.push_str(&uid_prop(*i as u64)),
            _ => {
                head.push_str(&ident(k));
                head.push('=');
                head.push_str(&value(v)?);
            }
        }
    }
    if t.children.is_empty() {
        return Ok(head);
    }
    if !block && t.children.iter().all(|(_, c)| c.children.is_empty()) {
        let parts = t.children.iter().map(|(n, c)| node(n, c, 0, unit, false)).collect::<Result<Vec<_>, _>>()?;
        let inline = format!("{head} {{ {} }}", parts.join("; "));
        if inline.len() <= 90 {
            return Ok(inline);
        }
    }
    let pad = unit.repeat(level + 1);
    let mut out = format!("{head} {{\n");
    for (n, c) in &t.children {
        out.push_str(&pad);
        out.push_str(&node(n, c, level + 1, unit, false)?);
        out.push('\n');
    }
    out.push_str(&unit.repeat(level));
    out.push('}');
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nodes_are_written_in_the_documented_style() {
        let t = Tree::new().field("position", [Value::Float(4.0), Value::Float(12.5), Value::Float(0.0)]).field("yaw", [Value::deg(30.0)]);
        assert_eq!(node("Transform", &t, 0, "  ", false).unwrap(), "Transform { position 4.0 12.5 0.0; yaw (deg)30.0 }");
        let light = Tree::new().arg("cube").prop("size", 0.4).field("color", [Value::Float(1.0)]);
        assert_eq!(node("Light", &light, 0, "  ", false).unwrap(), "Light \"cube\" size=0.4 { color 1.0 }");
        let e = Tree::new().arg("a").prop("uid", Value::Int(2)).child("Transform", t);
        assert_eq!(node("entity", &e, 1, "  ", true).unwrap(), "entity \"a\" uid=0x0002 {\n    Transform { position 4.0 12.5 0.0; yaw (deg)30.0 }\n  }");
    }

    #[test]
    fn strings_and_names_are_escaped() {
        assert_eq!(quote("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(ident("eye-height"), "eye-height");
        assert_eq!(ident("two words"), "\"two words\"");
        assert!(value(&Value::Float(f64::NAN)).is_err());
    }
}
