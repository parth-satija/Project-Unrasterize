# 01: Scene, objects and the scene builder

## 1. World model

Entity/component. An `Entity` is a generational id (`index:u32, generation:u32`) plus a stable **`Uid`** (`u64`, persisted in scene files) so references survive save/load and spawn order changes.

Coordinate conventions are kept from the current engine: **Z-up, metres, right-handed**, CPU math in `f64`, GPU structs in `f32`. An asset's local frame is in `R` units; `Transform.scale` = metres per R (same as `Placed.scale`).

### Built-in components

| Component | Fields | Replaces / comes from |
|---|---|---|
| `Name` | `String` | new |
| `Tags` | `SmallVec<Tag>` | new (script queries: `world.with_tag("tree")`) |
| `Transform` | `position: V3, yaw/rotation, scale` + cached `world` matrix | `Placed.pos/yaw/scale` (rotation starts as yaw only, quaternion-ready) |
| `Parent` / `Children` | hierarchy | new |
| `NeuralSprite` | `asset: AssetRef, model: Option<ModelRef>` | `Placed.asset` (the neural-impostor drawable) |
| `RenderPolicy` | layers, pass opt-in/out, LOD, cache, tint, alpha (doc 03) | implicit constants + `Aim` highlight colours |
| `Light` | `kind: Cube{size}`, `color, intensity, range`, `visible_cube: bool` | `LightBlock` (`LIGHT_SIZE` becomes `size`) |
| `Camera` | `fov_deg, near, far, target: Screen\|Texture(AOV), priority` | `Scene.fov_deg` + `SceneState::camera()` |
| `Collider` | `Cylinder{r,z0,z1} \| Box{half} \| Capsule{r,h}`, `layer mask`, `source: FromAssetBounds\|Manual` | `footprint()`, `Bounds`, `ray_cylinder`, `ray_box` |
| `Script` (0..n) | `name: String`, params (serde value), runtime state | new (doc 04) |
| `Environment` (singleton resource, not a component) | `ambient, fog, sky, floor` | `Scene.ambient/fog` + hard-coded sky/floor in `k_scene_base` |

Custom components are plain Rust structs registered with the **component registry** (`#[derive(Component)]` = `Serialize + Deserialize + Default + 'static` + name). The registry is what makes the text format and the scripting API generic: a scene file can contain a component the engine core has never heard of, as long as the game crate registered it.

### Resources (global, not per entity)

`Time`, `Input`, `Environment`, `RenderSettings`, `AssetServer`, `SpatialIndex`, `Rng` (seedable splitmix64, already in `scene.rs`), `Console`.

## 2. Spatial services (engine-native, player-agnostic)

The current code mixes world queries and player logic. Split them:

| Service (native) | Extracted from | Signature sketch |
|---|---|---|
| `raycast` | `ray_cylinder`, `ray_box`, `update_aim` hit search | `raycast(origin, dir, max, mask) -> Option<RayHit{entity, t, point, normal?}>` |
| `floor_hit` | the `t = -eye.z / d.z` floor intersection in `update_aim` | `ray_plane_z(origin, dir, z, max)` (floor becomes a `Collider::Plane` later) |
| `move_character` | `push_out`, the sub-stepping loop in `step` | `move_character(shape, pos, delta, mask) -> MoveResult{pos, hit_entities}` |
| `overlap_circle/shape` | `spot_free`, `dist2` checks | `overlap(shape, mask) -> Vec<Entity>` |
| `bounds_of(asset)` | `SceneState::bounds` | from `HostAsset.bounds` |

The **player behaviour** (walk speed, gravity, jump, eye height) is *script code* calling `move_character`; none of those constants stays in the engine.

## 3. Scene builder

Two layers:

1. **`SceneDoc`** (data): the in-memory representation of a `.uscn` file (doc 02). Pure data, deterministic, no GPU.
2. **`SceneBuilder`** (fluent Rust API): builds a `SceneDoc` or spawns straight into a `World`. Same builder is used by tests, scripts, and the `.uscn` loader (the loader is "builder driven by a parsed document").

```rust
let mut sb = SceneBuilder::new("forest");

sb.environment().ambient(0.6).fog(0.008).sky(Sky::gradient("#4a7bd0", "#cfe3ff"));

let cam = sb.entity("main_camera")
    .component(Camera::perspective_deg(75.0))
    .spawn();

let player = sb.entity("player")
    .at([0.0, -7.0, 0.0])
    .component(Collider::capsule(0.3, 1.8))
    .script::<FirstPersonController>(FirstPersonParams { eye_height: 1.7, ..default() })
    .child(cam)                       // camera rides the player; the script moves it
    .spawn();

let oak = sb.prefab("oak")            // reusable template
    .component(NeuralSprite::asset("oak_12"))
    .component(Collider::from_asset_bounds())
    .tag("tree")
    .script::<Sway>(SwayParams::default());

sb.instance(&oak).named("oak_01").at([4.0, 12.5, 0.0]).yaw_deg(30.0).scale(1.2).spawn();

sb.scatter("woods")                   // deterministic generator (replaces PopulateCfg)
    .prefabs([&oak, &pine])
    .seed(42)
    .band("near", 5, 4.0..10.0)
    .band("medium", 10, 10.0..25.0)
    .size_variation(0.25)
    .avoid(Tag::new("player"))
    .run();

let doc: SceneDoc = sb.finish();
doc.save("scenes/forest.uscn")?;
```

### Behaviours of the builder worth fixing in the design

- **Stand-on-floor** (today `pos.z = -b.zmin * scale` at placement): becomes `.grounded()` / `Transform::grounded` using the asset's `Bounds`; evaluated at spawn time, stored as a plain position in the file (WYSIWYG diff).
- **Collision-free placement** (`spot_free`): builder method `.place_free(radius, retries)`; scatter uses it per attempt, as `populate_objects` does today (60 attempts).
- **Determinism**: scatter takes an explicit seed; `seed = 0` is not "random" any more (today it is). "Random per run" must be spelled `seed = Seed::Time` in code and is baked to a number when saved.
- **Generators are stored, not only their output**: a `scatter` node in the file can be re-run or `bake`d into explicit entities (see doc 02).

## 4. Prefabs and instancing

- A prefab is a named entity template (components + children + script params).
- An instance stores only **overrides**: `instance "oak" name="oak_07" { Transform { position 1 2 0 } }`.
- Nested prefabs allowed; cycle detection at load.
- Many instances of the same prefab share the sprite *asset* but never a sprite *cache entry* (cache key stays per-placement, as `placed_key` does today).

## 5. Object behaviour: "what each object does"

Control comes from three composable layers, all data-driven from the scene file:

1. **Components** (what the object *is*: drawable, light, collider, camera).
2. **`RenderPolicy`** (how and in which passes it is drawn; doc 03).
3. **Scripts** (what it *does*: update logic, reacting to events). An entity may carry several scripts; execution order is explicit (`order` field, default registration order).

Events: typed, queued, delivered at the sync point: `Spawned`, `Despawned`, `ComponentChanged<T>`, `Collided{a,b}` (from `move_character`), `Picked{entity}`, user events (`ctx.send(MyEvent)`), plus `Engine*` events (`SceneLoaded`, `ModelSwapped`, `PassBudgetExceeded`).

## 6. Mapping from the current scene types

| Current | New |
|---|---|
| `Scene.objects[i]: Placed` | entity with `Transform + NeuralSprite + Collider + RenderPolicy` |
| `Scene.lights[i]: LightBlock` | entity with `Transform + Light` |
| `Scene.player: Player` | entity with a `FirstPersonController` script and a child `Camera` entity |
| `Scene.fov_deg` | `Camera.fov_deg` |
| `Scene.ambient / fog` | `Environment` |
| `SceneState.item / recent / hotbar / yaw / scale / light_*` | state inside a `BuilderTool` script |
| `SceneState.aim` + `update_aim` | `BuilderTool` script using `raycast` + `floor_hit` |
| `SceneState.sprites / sprite_* / pass_budget_w / frame_ms_target` | `unr-render` (`SpriteCache`, `BudgetGovernor`), configured by the render graph |
| `SceneState.hosts` | `AssetServer` residency |
| `Rng` | resource, unchanged |
