//! Script parameters: the opaque `Tree` of a `Script` node -> the script's own `Params` struct (through `serde_json`).
//!
//! Rules: a field is a property (`speed=0.7`) or a child node (`speed 0.7`); one value is a scalar, several are an array, a child
//! with properties / children is an object, a child name that repeats makes an array; `kebab-case` names become `snake_case`;
//! type annotations (`(deg)30`) are ignored, the number is used as written; a child node with no values is `true`. Use
//! `#[serde(default, deny_unknown_fields)]` on a `Params` struct so a typo in a scene file is an error instead of being ignored.
use serde::de::DeserializeOwned;
use serde_json::{Map, Number, Value as Json};
use unr_world::{Tree, Value};

fn scalar(v: &Value) -> Json {
    match v.untyped() {
        Value::Null => Json::Null,
        Value::Bool(b) => Json::Bool(*b),
        Value::Int(i) => i64::try_from(*i).map(|x| Json::Number(x.into())).unwrap_or_else(|_| Number::from_f64(*i as f64).map_or(Json::Null, Json::Number)),
        Value::Float(f) => Number::from_f64(*f).map_or(Json::Null, Json::Number),
        Value::Str(s) => Json::String(s.clone()),
        Value::Typed(..) => unreachable!("untyped() strips annotations"),
    }
}

fn field(t: &Tree) -> Json {
    if t.props.is_empty() && t.children.is_empty() {
        return match t.args.len() {
            0 => Json::Bool(true),
            1 => scalar(&t.args[0]),
            _ => Json::Array(t.args.iter().map(scalar).collect()),
        };
    }
    let mut o = fields(t);
    if !t.args.is_empty() {
        o.insert("args".into(), Json::Array(t.args.iter().map(scalar).collect()));
    }
    Json::Object(o)
}

fn fields(t: &Tree) -> Map<String, Json> {
    let mut o = Map::new();
    for (k, v) in &t.props {
        o.insert(k.replace('-', "_"), scalar(v));
    }
    let mut done: Vec<&str> = Vec::new();
    for (name, _) in &t.children {
        if done.contains(&name.as_str()) {
            continue;
        }
        done.push(name);
        let all: Vec<Json> = t.children.iter().filter(|(n, _)| n == name).map(|(_, c)| field(c)).collect();
        o.insert(name.replace('-', "_"), if all.len() == 1 { all.into_iter().next().unwrap() } else { Json::Array(all) });
    }
    o
}

/// The parameter tree as JSON (what `from_tree` deserialises).
pub fn tree_to_json(t: &Tree) -> Json {
    Json::Object(fields(t))
}

/// Builds `P` from the parameter tree of a `Script` node; the error says which field is wrong.
pub fn from_tree<P: DeserializeOwned>(t: &Tree) -> Result<P, String> {
    serde_json::from_value(tree_to_json(t)).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Deserialize, Debug, PartialEq)]
    #[serde(default, deny_unknown_fields)]
    struct P {
        eye_height: f64,
        name: String,
        color: [f64; 3],
        flag: bool,
    }
    impl Default for P {
        fn default() -> Self {
            Self { eye_height: 1.7, name: "x".into(), color: [0.0; 3], flag: false }
        }
    }

    #[test]
    fn kebab_names_scalars_arrays_and_defaults() {
        let t = Tree::new().field("eye-height", [Value::Int(2)]).field("color", [Value::Float(1.0), Value::Float(0.5), Value::deg(30.0)]).prop("name", "abc").field("flag", []);
        let p: P = from_tree(&t).unwrap();
        assert_eq!(p, P { eye_height: 2.0, name: "abc".into(), color: [1.0, 0.5, 30.0], flag: true });
        assert_eq!(from_tree::<P>(&Tree::new()).unwrap(), P::default());
    }

    #[test]
    fn a_typo_is_an_error_that_names_the_field() {
        let e = from_tree::<P>(&Tree::new().field("eye-hieght", [Value::Float(1.0)])).unwrap_err();
        assert!(e.contains("eye_hieght"), "{e}");
    }
}
