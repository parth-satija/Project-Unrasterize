# 02: Text scene format (`.uscn`)

## 1. Choice: KDL v2

KDL is a node-based document language: `node-name arg1 arg2 key=value { children }`, with `//` and `/* */` comments and `/-` to comment out a whole node.

Why it fits scenes better than JSON (today), RON or TOML:
- comments and trailing structure: scenes are hand-edited;
- one node per component maps cleanly onto the entity/component model;
- the Rust `kdl` crate (6.x, KDL v2.0.0) parses into a **document model that round-trips formatting and comments**, like `toml_edit`. The editor and the in-game builder can therefore *rewrite a scene file without destroying the author's comments and layout*. Serde-based formats cannot do this.

Open item *[verify]*: pin the `kdl` version and check its MSRV against the project's toolchain before committing to it. Fallback if it disappoints: RON through serde, losing comment preservation.

File extension `.uscn` (scene), `.uprefab` (optional stand-alone prefab library), `.ugraph` (render graph, doc 03). All are KDL.

## 2. Grammar conventions

- Document root is a single `scene` node. First child is `format` (integer, bumps on breaking change).
- **Components** are child nodes of an `entity`, named exactly as registered (`Transform`, `NeuralSprite`, ...). Fields are children (`position 0 12.5 0`) or properties for scalars (`fov=75`).
- Vectors are multiple arguments: `position 4.0 12.5 0.0`. No tuples (KDL has none).
- Angles take a type annotation: `yaw (deg)30` or `(rad)0.5236`. Bare numbers are the component's documented default unit.
- Colours: `"#rrggbb"` strings or `(linear)1.0 0.82 0.55`.
- References: `ref="entity-name"` (by name, unique per scene) or `uid=0x2f..` (stable id). Asset references: `asset="oak_12"`.
- Booleans: `#true` / `#false` (KDL v2).
- Unknown component name: **error with line/column** by default (`--lenient` keeps it as opaque data and round-trips it).

## 3. Example

```kdl
scene "forest" {
  format 1
  units "metres" up="z"

  environment {
    ambient 0.6
    fog density=0.008
    sky "gradient" zenith="#4a7bd0" horizon="#cfe3ff"
    floor "plane" z=0.0 color="#6b7b52"
  }

  render-graph "graphs/default.ugraph"        // or an inline `render-graph { ... }` block

  // ---- reusable templates ------------------------------------------------
  prefab "oak" {
    Tags "tree" "static"
    NeuralSprite asset="oak_12"
    Collider "cylinder" from-asset-bounds=#true
    RenderPolicy {
      layers "world"
      lod bias=0
    }
    Script "Sway" amplitude=0.02 speed=0.7
  }

  prefab "lamp" {
    Light "cube" size=0.4 {
      color 1.0 0.82 0.55
      intensity 1.2
      range 12.0
    }
    Collider "box" half=0.24
  }

  // ---- entities ----------------------------------------------------------
  entity "main_camera" uid=0x0001 {
    Camera "perspective" fov=(deg)75 near=0.05 far=250.0
  }

  entity "player" uid=0x0002 {
    Transform { position 0.0 -7.0 0.0; yaw (deg)90 }
    Collider "capsule" radius=0.3 height=1.8
    Children ref="main_camera"
    Script "FirstPersonController" {
      eye-height 1.7
      walk-speed 3.2
      sprint-speed 6.5
      gravity 20.0
      jump-speed 6.5
      mouse-sensitivity 0.0022
    }
    Script "BuilderTool" reach=12.0 pick-reach=16.0 snap-step=0.5
  }

  instance "oak" name="oak_01" {
    Transform { position 4.0 12.5 0.0; yaw (deg)30; scale 1.2 }
  }

  instance "lamp" name="lamp_porch" {
    Transform { position -2.0 3.0 1.6 }
    Light { intensity 2.0 }                     // override one field only
  }

  // ---- generators (re-runnable, or bake them) ---------------------------
  scatter "woods" seed=42 {
    prefab "oak"
    prefab "pine"
    avoid tag="player"
    band "near"   count=5  { distance 4.0 10.0 }
    band "medium" count=10 { distance 10.0 25.0 }
    size-variation 0.25
  }
}
```

Note: KDL has no tuples, so pairs and vectors are multiple arguments of a child node (`distance 4.0 10.0`).

## 4. Semantics

| Topic | Rule |
|---|---|
| Load order | `environment` -> `render-graph` -> `prefab`s -> `entity`/`instance` (document order) -> `scatter` generators (after all explicit entities, so `avoid` sees them) |
| Identity | `uid` persists. Entities without `uid` get one assigned on first save and written back (format-preserving edit adds only that property) |
| Names | Unique within a scene; used by `ref=` and by scripts: `world.find("player")` |
| Overrides | `instance` fields override prefab fields component-by-component, field-by-field; list-valued fields (`Tags`) are *replaced*, not merged, unless written `Tags +"extra"` |
| Includes | `include "scenes/props.uscn"` merges another scene's prefabs and entities; ids must not collide |
| Scatter | Stored as a generator by default. `unr scene bake forest.uscn` replaces it with explicit `instance`s using the same seed, so the result is reproducible and reviewable |
| Script params | Parsed with the script's own `serde` params struct; unknown fields are an error naming the script and field |
| Determinism | Load -> save with no edits yields a byte-identical file (tested with golden files) |
| Versioning | `format N`. Loader keeps a migration function per old version (`migrate_v1_to_v2`); files newer than the engine are rejected with a clear message |

## 5. Tooling (CLI, part of `unr`)

```
unr scene validate  scenes/forest.uscn          # parse + resolve refs + check assets exist + script params
unr scene fmt       scenes/forest.uscn          # canonical formatting (opt-in, comment-preserving)
unr scene diff      a.uscn b.uscn               # semantic diff by uid, not by text
unr scene bake      scenes/forest.uscn          # expand generators into instances
unr scene import-json scene.json -o forest.uscn # one-way migration of today's format
```

## 6. Migration from today's `scene.json`

`scene.rs::Scene` serialises as `{ objects:[{asset,pos,yaw,scale}], lights:[{pos,color,intensity,range}], player:{pos,yaw,pitch}, fov_deg, ambient, fog }`.

Importer rules:
- each `objects[i]` -> `entity "obj_<i>"` with `Transform`, `NeuralSprite`, `Collider from-asset-bounds`;
- each `lights[i]` -> `entity "light_<i>"` with `Transform`, `Light cube size=0.4` (the old `LIGHT_SIZE`);
- `player` -> entity `player` with `FirstPersonController` (constants from the old `EYE_HEIGHT`, `WALK_SPEED`... written explicitly as params) plus a child camera carrying `fov_deg`;
- `ambient/fog` -> `environment`.

The old `Scene` has `#[serde(default)]`, so old files with missing keys import with defaults; the importer reproduces that.

## 7. Open questions

1. Binary cache: a compiled `.uscnc` for fast load of huge scenes (the 256 drawn-object cap makes this a non-issue today). Deferred.
2. Whether the render graph lives in the scene file or only by reference. Draft says both are allowed; one authoritative source per scene (error if both given).
