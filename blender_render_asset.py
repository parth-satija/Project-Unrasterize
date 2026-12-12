"""
Blender headless rendering script for Project-Unrasterize-style training data.

For ONE input mesh, renders 60 views sampled via Fibonacci sphere
distribution (Section 13.2: "60 renders per mesh via Fibonacci sphere
distribution. Split 48 training and 12 validation angles"), and for each
view writes:

    view_XX_rgb.png       RGB render
    view_XX_normal.png    world-space surface normals, encoded as RGB
    view_XX_depth.npy     z-depth buffer, float32, shape (H, W), origin top-left like the
                           PNGs; every background pixel is exactly 1e10 (BG_DEPTH_VALUE)
    view_XX_mask.png      binary foreground mask, 8-bit, 0=background/255=object
                           (see FOREGROUND MASK below)
    view_XX_pose.json     {"vec": [16 floats], "seven_points_px": [14 floats]}
    (no light json is written)

FOREGROUND MASK: rendered via Cycles' per-object "Object Index" pass rather
than alpha, so scene.render.film_transparent can stay False and the RGB
"beauty" pass keeps its baked-in bright background exactly as before (no
behavior change to view_XX_rgb.png). Every mesh object is given pass_index
= 1 (see setup_object_index); the compositor's IndexOB output is 1.0 over
the object's silhouette and 0.0 everywhere else, thresholded at 0.5 and
written as an 8-bit PNG. This mask is what the training script uses to
stop the model from spending capacity modelling the background (see
train_neural_texture_geometry.py's masked losses).
With EEVEE (which has no Object Index pass) the mask is derived from the depth
pass instead: foreground = depth strictly in front of camera_distance +
FG_DEPTH_MARGIN * radius. Mask and depth then agree pixel for pixel, which
convert_gpu_cache's validator (depth/mask mismatch, foreground fraction) needs.

ROW ORDER: EXR scanlines are stored top-to-bottom and OpenEXR returns them in
file order, so the arrays already have their origin at the top-left, like the
PNGs and like the projection in compute_seven_points(). Earlier versions
flipped every pass vertically (a bottom-left-origin assumption), leaving rgb /
normal / depth / mask upside down relative to the camera pose, which broke the
cross-view reprojection check for every asset. detect_row_flip() now verifies
the order against the real camera on the first view of each asset.

This produces exactly the directory layout expected by
MultiViewAssetDataset in train_neural_texture_geometry.py. The train/val
48-12 split itself is done later by that script (it reshuffles the 60
indices with a per-asset seed) -- this script's job is only to produce all
60 views, unsplit.

SEVEN-POINT PROJECTION (Section 4):
For each view, projects 7 world-space points through the camera:
  Point 0: object center (world-space bounding box center)
  Point 1/2: +X / -X axis gizmo endpoints
  Point 3/4: +Y / -Y axis gizmo endpoints
  Point 5/6: +Z / -Z axis gizmo endpoints
Gizmo length = half the object's bounding-box diagonal, so the points scale
with object size. Projects through the camera's view+projection matrix into
pixel coordinates, then normalises to [0,1] relative to the seven points'
own bounding rectangle (the "pixel plane rectangle" from Section 5) -- NOT
relative to the full image, per the doc's explicit normalisation rule.

VIEWPOINT VECTOR ENCODING (must match render_rotation.py's
build_viewpoint_vector -- update BOTH files together if you change this):
  [0] sin(azimuth)   [1] cos(azimuth)
  [2] sin(elevation) [3] cos(elevation)
  [4:7]  camera forward direction (world space, unit vector)
  [7:10] camera position, normalised by scene radius
  [10:16] zero-padded (reserved for future use, e.g. FOV / roll)

LIGHTING (Section: bright, shadow-free renders): the scene uses a
shadowless, all-directions sun-light rig plus a bright white emissive
world background (see setup_light / setup_world_background), instead of a
single directional sun, so the asset renders bright and evenly lit with no
visible cast shadows from any camera angle. Only the FIRST light created
("PoC_Sun") feeds the encoded lighting vector below -- the additional fill
lights and the world background are visual-only and are not represented in
the vector.

LIGHTING VECTOR ENCODING (must match render_rotation.py's
build_lighting_vector if you change the default lighting setup):
  [0:3]  light color (RGB)
  [3]    light energy / intensity
  [4:7]  light direction (world space, unit vector, for sun lights)
  [7:32] zero-padded (reserved for multi-light scenes)

USAGE (run with Blender's bundled Python, headless):

    Single asset:
        blender --background --python blender_render_asset.py -- \
            --mesh /path/to/asset.glb \
            --out_dir ./renders/my_test_asset \
            --n_views 60 \
            --resolution 512

    Folder of GLBs (batch mode -- each file gets its own output subfolder,
    named asset1, asset2, asset3, ... in sorted-filename order):
        blender --background --python blender_render_asset.py -- \
            --input_dir /path/to/glb_folder \
            --out_dir ./renders/my_batch \
            --n_views 60 \
            --resolution 512
        # -> ./renders/my_batch/asset1/, ./renders/my_batch/asset2/, ...

Provide exactly one of --mesh, --blend_file, or --input_dir.

Supports .glb/.gltf, .fbx, .obj as input mesh formats (via Blender's
built-in importers); --input_dir specifically only scans for .glb/.gltf
files. For other formats, import the mesh manually in Blender first, save
as .blend, and pass --blend_file instead of --mesh.

SIZE/LOCATION INVARIANCE: every asset -- whatever its real-world scale
(millimeters to kilometers) and wherever its geometry sits relative to the
scene origin -- is measured (compute_bounds, on evaluated/post-modifier
geometry), recentred to the world origin, and rescaled to a fixed unit
bounding radius (normalize_and_center) before the camera or lights are ever
placed. Camera distance, camera FOV (fit_camera_to_radius), and the
seven-point gizmo length are all then derived from that same fixed radius.
The net effect: a tiny prop and a building-scale asset, on-origin or
wildly off-origin in their source file, produce renders with the same
framing/scale conventions, so a model training across many assets never
has to learn to compensate for per-asset size or centering differences.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import traceback

import numpy as np
import bpy
import bmesh
from mathutils import Vector, Matrix

# curve_export.py (pure numpy) lives next to this script; Blender runs the script by path, so add its folder to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import curve_export
    import gzc_format          # hi-res depth goes into a .gzc (zstd frames); the zstandard package is only needed when it is written
except Exception as _exc:          # the renders themselves never depend on it; --curves reports the problem
    curve_export = None
    _CURVE_IMPORT_ERROR = repr(_exc)

# Depth written for every background pixel. The training code treats anything
# >= 1e5 as "no surface". The raw depth pass does NOT provide this by itself:
# Cycles writes ~1e10 but EEVEE fills the background with the far clip plane
# (~1000), which looks like a perfectly valid depth. exr_to_npy_file() therefore
# rewrites every non-foreground pixel to this value.
BG_DEPTH_VALUE = 1e10

# Foreground depth limit = camera_distance + FG_DEPTH_MARGIN * radius. Every
# vertex lies within `radius` of the origin, so nothing of the asset can be
# deeper than camera_distance + radius; the extra 25% only absorbs rounding.
# The limit is deliberately tight against the far clip plane: an anti-aliased
# edge pixel mixes object depth with ~1000 of background depth, ends up far above
# it, and is dropped instead of becoming a "flying pixel" with a wrong depth.
FG_DEPTH_MARGIN = 1.25


# ---------------------------------------------------------------------------
# CLI (Blender passes its own args before "--", so we split manually)
# ---------------------------------------------------------------------------

def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []

    parser = argparse.ArgumentParser()
    parser.add_argument("--mesh", type=str, default=None,
                         help="Path to a single .glb/.gltf/.fbx/.obj mesh to import.")
    parser.add_argument("--blend_file", type=str, default=None,
                         help="Alternative to --mesh: a .blend file with the "
                              "asset already in the scene (all mesh objects "
                              "in the scene are treated as the asset).")
    parser.add_argument("--input_dir", type=str, default=None,
                         help="Alternative to --mesh/--blend_file: a folder "
                              "containing multiple .glb/.gltf files. Every "
                              "matching file is rendered in turn, each into "
                              "its own subfolder of --out_dir named asset1, "
                              "asset2, asset3, ... in sorted-filename order.")
    parser.add_argument("--out_dir", type=str, required=True,
                         help="With --mesh/--blend_file: written to directly. "
                              "With --input_dir: the parent folder under which "
                              "asset1/, asset2/, ... are created.")
    parser.add_argument("--n_views", type=int, default=60)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--camera_distance_factor", type=float, default=2.5,
                         help="Camera distance as a multiple of the object's "
                              "bounding-sphere radius.")
    parser.add_argument("--light_energy", type=float, default=6.0,
                         help="Total energy split across the shadowless "
                              "multi-directional light rig (see setup_light); "
                              "raised from the old single-sun default of 3.0 "
                              "since it's now divided across 7 lights.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--engine", choices=["eevee", "cycles"], default="eevee",
                         help="Render engine. eevee (default) is much faster and uses "
                              "the GPU through OpenGL/Vulkan automatically; cycles is the "
                              "original path-traced pipeline.")
    parser.add_argument("--samples", type=int, default=None,
                         help="Samples per pixel. Default: 16 for eevee, 64 for cycles.")
    parser.add_argument("--no_gpu", action="store_true",
                         help="Cycles only: skip GPU device setup and render on CPU.")
    parser.add_argument("--eevee_raytracing", action="store_true",
                         help="EEVEE only: enable screen-space raytracing for softer "
                              "ambient occlusion / bounce light closer to Cycles (slower).")
    parser.add_argument("--row_order", choices=["auto", "top_down", "bottom_up"], default="auto",
                         help="Row order of the EXR passes as OpenEXR returns them. 'auto' (default) "
                              "checks it against the real camera on the first view of every asset "
                              "(see detect_row_flip); the other two force it.")
    # --- extra data for Fu7Functest / Co6Funcnet (README 6c.4) -------------------------------------------------
    parser.add_argument("--curves", action="store_true",
                         help="Also export mesh-derived curves (curves.npz + curves_report.json): static creases / material "
                              "boundaries with persistent ids, per-view visible occluding contours, visibility, and the "
                              "alignment gate. Never fails the render: problems are written to curves_report.json.")
    parser.add_argument("--hires_res", type=int, default=0,
                         help="With a value > 0 (README: 1024) every view is rendered a second time at this resolution, passes "
                              "depth + mask + normal. Stored only with --hires_gzc (hr.gzc); always used for the "
                              "curve visibility test and the alignment gate (needs --curves). 0 = use the base-resolution passes.")
    parser.add_argument("--hires_gzc", action="store_true",
                         help="With --hires_res: keep the hi-res depth of every view in RAM (zstd-compressed as it is rendered) and write ONE "
                              "hr.gzc for the asset at the end (same container as convert_gpu_cache.py, 2 planes: low / high byte of "
                              "fp16(depth / R), mask = depth > 0, decodable with the same nvCOMP path as planes 9/10). Nothing hi-res is "
                              "written per view. Needs `pip install zstandard` in Blender's Python; without it hi-res storage is skipped.")
    parser.add_argument("--curve_crease_deg", type=float, default=35.0, help="dihedral angle that makes an edge a crease")
    parser.add_argument("--curve_bez_tol", type=float, default=0.0015, help="Bezier fit tolerance in R units")
    parser.add_argument("--curve_vis_tol", type=float, default=0.04, help="visibility depth tolerance in R units")
    parser.add_argument("--curve_max_static_segs", type=int, default=3000)
    parser.add_argument("--curve_max_contour_segs", type=int, default=1200)
    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Scene setup
# ---------------------------------------------------------------------------

def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for block_collection in (bpy.data.meshes, bpy.data.materials,
                              bpy.data.cameras, bpy.data.lights):
        for block in list(block_collection):
            if block.users == 0:
                block_collection.remove(block)


def import_mesh(path: str):
    ext = Path(path).suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    else:
        raise ValueError(f"Unsupported mesh format: {ext}. Use .glb/.gltf/.fbx/.obj, "
                          f"or pre-import into a .blend file and use --blend_file.")


def get_asset_objects():
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def setup_object_index(objects):
    """Tags every asset mesh with Cycles pass_index = 1, so the compositor's
    IndexOB output pass can be used as a clean, exact foreground/background
    mask (1 = object, 0 = everything else) without touching film_transparent
    or the RGB beauty pass at all."""
    for obj in objects:
        obj.pass_index = 1


def compute_bounds(objects):
    """World-space axis-aligned bounding box center, half-extents, and
    bounding-sphere radius across all mesh objects (Section 8: a complex
    asset may be several objects assembled -- for the PoC we treat the
    whole imported mesh as one asset).

    IMPORTANT: this measures the *evaluated* (post-modifier) geometry, not
    obj.bound_box. obj.bound_box reflects the object's unmodified base-mesh
    cage -- for an asset with a Subdivision Surface, Armature, Displace, or
    any other modifier that expands geometry beyond that cage (extremely
    common on imported glTF/FBX assets), bound_box under-measures the true
    rendered silhouette. That under-measurement was the root cause of the
    object being slightly clipped at render time: the camera FOV was fit
    to a bounding sphere that didn't actually contain the whole mesh.
    Evaluating through the depsgraph and reading real vertex positions
    guarantees the sphere we fit the camera to actually contains every
    vertex that gets rendered.
    """
    depsgraph = bpy.context.evaluated_depsgraph_get()
    mins = Vector((float("inf"),) * 3)
    maxs = Vector((float("-inf"),) * 3)
    for obj in objects:
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = None
        try:
            mesh = eval_obj.to_mesh()
        except RuntimeError:
            mesh = None

        if mesh is not None and mesh.vertices:
            world_matrix = eval_obj.matrix_world
            for v in mesh.vertices:
                world_v = world_matrix @ v.co
                mins.x, mins.y, mins.z = (min(mins[i], world_v[i]) for i in range(3))
                maxs.x, maxs.y, maxs.z = (max(maxs[i], world_v[i]) for i in range(3))
            eval_obj.to_mesh_clear()
        else:
            # Fallback for objects that can't be converted to a mesh (rare
            # edge case) -- falls back to the base-mesh cage rather than
            # skipping the object outright.
            if mesh is not None:
                eval_obj.to_mesh_clear()
            for corner in eval_obj.bound_box:
                world_corner = eval_obj.matrix_world @ Vector(corner)
                mins.x, mins.y, mins.z = (min(mins[i], world_corner[i]) for i in range(3))
                maxs.x, maxs.y, maxs.z = (max(maxs[i], world_corner[i]) for i in range(3))
    center = (mins + maxs) / 2.0
    half_extents = (maxs - mins) / 2.0
    radius = half_extents.length
    return center, half_extents, radius


def normalize_and_center(objects, center: Vector, radius: float, target_radius: float = 1.0):
    """Recentre the asset at the origin and scale to a consistent bounding
    radius, so camera-distance and gizmo-length maths stays uniform across
    different assets, regardless of the asset's original real-world size or
    where it was placed in the scene, without per-asset tuning.

    A degenerate asset (a single point, or a perfectly flat/zero-volume
    mesh) can produce a bounding radius of exactly (or effectively) zero.
    Rather than silently skipping normalisation in that case -- which would
    leave the object off-origin and at an arbitrary scale, breaking the
    "every asset renders the same way" guarantee -- fall back to a tiny but
    non-zero radius so the object still gets recentred and scaled up to the
    same target_radius as every other asset.
    """
    safe_radius = radius if radius > 1e-6 else 1e-6
    scale = target_radius / safe_radius

    # IMPORTANT: glTF/FBX imports put the meshes under a deep hierarchy of
    # parent empties that carry their OWN scale/offset (e.g. a 0.001 unit
    # conversion on the root node). Setting obj.location / obj.scale on the
    # child meshes only changes their LOCAL transform, so it neither centres
    # nor scales the asset in world space (and compounds wrongly through the
    # hierarchy) -- the object stayed far from the origin at the wrong size,
    # the camera was then placed relative to the wrong bounds, and the asset
    # rendered as a tiny speck. Instead, parent the TOP-LEVEL ancestors of the
    # asset under one pivot empty and transform only that pivot, which moves
    # and scales the whole hierarchy rigidly in world space.
    roots = []
    seen = set()
    for obj in objects:
        top = obj
        while top.parent is not None:
            top = top.parent
        if top.name not in seen:
            seen.add(top.name)
            roots.append(top)

    pivot = bpy.data.objects.new("PoC_AssetPivot", None)
    bpy.context.scene.collection.objects.link(pivot)
    bpy.context.view_layer.update()
    for root in roots:
        world = root.matrix_world.copy()
        root.parent = pivot
        root.matrix_parent_inverse = Matrix.Identity(4)
        root.matrix_world = world  # keep world transform unchanged

    # world' = scale * (world - center)
    pivot.scale = (scale, scale, scale)
    pivot.location = -center * scale
    bpy.context.view_layer.update()


def setup_camera():
    cam_data = bpy.data.cameras.new("PoC_Camera")
    cam_obj = bpy.data.objects.new("PoC_Camera", cam_data)
    bpy.context.scene.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def fit_camera_to_radius(cam_obj, radius: float, distance: float, margin: float = 1.15):
    """
    Sets the camera's field of view so the object's bounding sphere is
    guaranteed to fit inside the frame at the given camera distance,
    regardless of Blender's default lens/sensor settings (a default 50mm
    lens on a 36mm sensor has no relation to this scene's actual
    camera_distance/radius, and can clip elongated meshes even though the
    camera is positioned using the bounding-sphere radius).

    `margin` inflates the fitted half-angle so the sphere doesn't touch the
    frame edge exactly (1.4 == the object's silhouette occupies at most
    ~72% of the shorter frame dimension -- deliberately generous, since
    "the full object must be included at all costs" matters more here than
    tightly framing it). If a caller passes a camera_distance_factor small
    enough to put the camera inside (or very near) the bounding sphere, the
    required FOV would approach/exceed 180 degrees -- clamp to a safe max
    so the render doesn't fail outright.
    """
    safe_radius = radius if radius > 1e-6 else 1e-6
    safe_distance = max(distance, safe_radius * 1.05, 1e-6)
    half_angle = math.asin(min(safe_radius * margin / safe_distance, 0.999))
    fov = min(2.0 * half_angle, math.radians(170))

    cam_data = cam_obj.data
    cam_data.lens_unit = "FOV"
    cam_data.angle = fov
    # AUTO sensor fit applies `angle` to whichever image dimension is
    # larger, so a square render (this script always uses resolution x ==
    # resolution y) gets the same FOV on both axes -- no separate
    # vertical/horizontal fitting needed.
    cam_data.sensor_fit = "AUTO"
    return fov


def _disable_shadow(light_data):
    """Turns off shadow casting for a light across Blender/Cycles API
    variants (the attribute moved around between versions), so the light
    contributes illumination without ever darkening any part of the mesh."""
    if hasattr(light_data, "use_shadow"):
        light_data.use_shadow = False
    if hasattr(light_data, "cycles"):
        if hasattr(light_data.cycles, "cast_shadow"):
            light_data.cycles.cast_shadow = False


def setup_light(energy: float):
    """
    Builds a shadowless, all-directions light rig instead of a single sun,
    so the asset renders bright and evenly lit from every camera angle with
    no visible cast shadows or self-shadowed dark faces (requirement: the
    model should look bright from all angles, not just the side facing one
    directional light).

    The *first* light created ("PoC_Sun") is the one returned and passed to
    build_lighting_vector() / used by the pose/light JSON encoding, so the
    LIGHTING VECTOR ENCODING documented at the top of this file (and its
    counterpart in render_rotation.py) is unaffected -- only the visual
    lighting setup changes, not the vector format or which object is
    considered "the" light for encoding purposes.
    """
    # Six axis-aligned sun lights (one per cube face direction) give
    # uniform coverage of the sphere the camera orbits on, so no matter
    # where the Fibonacci-sampled camera sits, the mesh is lit from a
    # nearby direction as well as every other side.
    directions = [
        (45, 0, 45),      # primary "key" direction (kept as the original
                           # default orientation, still used for the
                           # encoded lighting vector)
        (-90, 0, 0),
        (90, 0, 0),
        (0, 90, 0),
        (0, -90, 0),
        (0, 0, 90),
        (0, 0, -90),
    ]

    main_light_obj = None
    # Split the requested energy across all lights so the *total* incident
    # light is comparable to a single-sun setup at `energy`, rather than
    # multiplying overall exposure by the number of lights.
    per_light_energy = max(energy / len(directions), 0.05)

    for i, (rx, ry, rz) in enumerate(directions):
        name = "PoC_Sun" if i == 0 else f"PoC_Fill_{i}"
        light_data = bpy.data.lights.new(name=name, type="SUN")
        light_data.energy = per_light_energy
        light_data.angle = math.radians(180.0)  # max soft angular size ->
        # heavily diffused, very low-contrast falloff, avoiding harsh
        # specular hotspots even though shadows are already disabled below.
        _disable_shadow(light_data)

        light_obj = bpy.data.objects.new(name=name, object_data=light_data)
        bpy.context.scene.collection.objects.link(light_obj)
        light_obj.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))

        if i == 0:
            main_light_obj = light_obj

    return main_light_obj


def setup_world_background(color=(1.0, 1.0, 1.0), strength: float = 1.5):
    """
    Blender's default World is a dark gray background-emission shader
    (color ~0.05, strength 1.0) -- with film_transparent left False (which
    this script needs, so the compositor's beauty pass actually contains a
    background rather than alpha), that default world is what was making
    the background (and, via bounced/ambient light, the model itself) look
    dim rather than bright. This replaces it with a bright white,
    uniform-emission world so every pixel not covered by the mesh renders
    near-white, and the world also acts as soft fill light on the model
    from literally every direction.
    """
    scene = bpy.context.scene
    world = bpy.data.worlds.new("PoC_World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is None:
        bg = world.node_tree.nodes.new("ShaderNodeBackground")
        out = world.node_tree.nodes.get("World Output") or \
            world.node_tree.nodes.new("ShaderNodeOutputWorld")
        world.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])
    bg.inputs["Color"].default_value = (*color, 1.0)
    bg.inputs["Strength"].default_value = strength
    scene.world = world
    return world


def setup_color_management():
    """
    Blender 4.x's default view transform is AgX (or Filmic on older
    builds), both of which are tone-mapping curves that deliberately roll
    off and desaturate highlights -- exactly the opposite of what's wanted
    here. Without this, a scene lit to be genuinely bright in linear light
    can still render as dull/washed-out midtones instead of clean bright
    white/near-white. "Standard" applies a plain linear-to-sRGB conversion
    with no additional contrast curve or highlight compression, so the
    lighting/world brightness set up above actually shows up as bright
    pixels in the output PNGs.
    """
    view_settings = bpy.context.scene.view_settings
    view_settings.view_transform = "Standard"
    view_settings.look = "None"
    view_settings.exposure = 0.0
    view_settings.gamma = 1.0


def look_at(obj, target: Vector):
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _get_compositor_tree(scene):
    """
    Blender 5.0 removed scene.node_tree in favour of scene.compositing_node_group
    (a standalone, reusable CompositorNodeTree data-block). This creates the
    tree with whichever API the running Blender version supports.
    """
    if hasattr(scene, "compositing_node_group"):
        tree = bpy.data.node_groups.new("PoC_Compositing", "CompositorNodeTree")
        scene.compositing_node_group = tree
        # Blender 5.x compositor trees are node GROUPS: they only get
        # evaluated (and therefore only feed their File Output sink nodes)
        # if the tree has a registered output interface socket wired to a
        # Group Output node. Without this, the graph is never executed at
        # all -- not even to intermediate .exr -- which is why every
        # File Output node silently produced nothing.
        tree.interface.new_socket(
            name="Image", in_out="OUTPUT", socket_type="NodeSocketColor"
        )
        return tree
    else:
        scene.use_nodes = True
        return scene.node_tree


def _set_output_target(node, out_dir: Path, prefix: str):
    """
    Blender 5.0 replaced CompositorNodeOutputFile.base_path/.file_slots with
    .directory/.file_name (and .file_output_items, read-only). Since every
    output node here has exactly one input, directory+file_name alone fully
    control where the single image is written -- no need to touch
    file_output_items at all. Falls back to the pre-5.0 API otherwise.

    Uses forward slashes and a trailing slash on directory -- Blender's
    internal path parser is picky about this on Windows and can silently
    fail to resolve a path (no exception, just nothing written) if given a
    plain backslash Windows path without a trailing separator.
    """
    directory = out_dir.as_posix()
    if not directory.endswith("/"):
        directory += "/"
    if hasattr(node, "directory"):
        node.directory = directory
        node.file_name = prefix
        print(f"[blender_render_asset] debug: set node.directory={node.directory!r} "
              f"node.file_name={node.file_name!r}")
    else:
        node.base_path = directory
        node.file_slots[0].path = prefix
        print(f"[blender_render_asset] debug: set node.base_path={node.base_path!r} "
              f"node.file_slots[0].path={node.file_slots[0].path!r}")


def _resolve_object_index_output(rl):
    """
    Blender's compositor pass socket names have drifted across versions
    before (e.g. old 'Z' -> 'Depth'), and this build's error shows the same
    thing has happened to the object-index pass -- 'IndexOB' isn't present
    even though use_pass_object_index is on. Try every name we've seen or
    might reasonably expect, and if none hit, fail with the actual list of
    available outputs so it's a one-line fix instead of another guess.
    """
    for name in ("IndexOB", "Object Index", "ObjectIndex", "Index Object", "Object Index Pass"):
        if name in rl.outputs:
            return rl.outputs[name]
    available = ", ".join(o.name for o in rl.outputs)
    raise RuntimeError(
        "Couldn't find an object-index output on the Render Layers node "
        f"(tried IndexOB / Object Index / ObjectIndex / Index Object). "
        f"Available outputs on this Blender build: {available}. Add "
        "whichever of those is the real name to the candidate list in "
        "_resolve_object_index_output().")


def _enable_cycles_gpu():
    """Cycles only: picks the first available GPU backend (OptiX, CUDA, HIP,
    Metal, oneAPI) and enables its non-CPU devices. Falls back to CPU if none
    is found. (EEVEE needs no setup: it always renders on the GPU.)"""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = backend
        except TypeError:
            continue  # backend not supported by this Blender build/platform
        prefs.get_devices()
        gpus = [d for d in prefs.devices if d.type != "CPU"]
        if gpus:
            for d in prefs.devices:
                d.use = d.type != "CPU"
            bpy.context.scene.cycles.device = "GPU"
            print(f"[blender_render_asset] Cycles GPU: {backend}, "
                  f"devices={[d.name for d in gpus]}")
            return True
    bpy.context.scene.cycles.device = "CPU"
    print("[blender_render_asset] WARNING: no Cycles GPU device found, using CPU.")
    return False


def _set_eevee_engine(scene):
    """EEVEE's engine id changed across versions: BLENDER_EEVEE_NEXT on
    4.2-4.5, BLENDER_EEVEE again on 5.x. Try both."""
    for name in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = name
            return name
        except TypeError:
            continue
    raise RuntimeError("Couldn't find an EEVEE render engine id on this Blender build.")


def setup_render_settings(resolution: int, out_dir: Path, engine: str = "eevee",
                           samples: int = 16, use_gpu: bool = True,
                           raytracing: bool = False):
    """
    NOTE on format: Blender 5.x's File Output node redesign is still in
    flux -- as of this writing, node.format.file_format on a fresh node
    only accepts 'OPEN_EXR_MULTILAYER' (its current default) and raises a
    TypeError for 'PNG'/'OPEN_EXR' regardless of link order, likely because
    the single-image-vs-multilayer mode switch isn't exposed the same way
    it used to be. Rather than chase that moving target, this deliberately
    leaves format.file_format untouched (accepting whichever EXR default
    Blender gives us) for ALL THREE passes, including RGB. Every pass is
    written as an intermediate .exr file, which is then converted to the
    final .png/.npy in pure Python after rendering (see exr_to_png_file /
    exr_to_npy_file, called from main()). This also removes the need for a
    MapRange node to remap normals -- that remap is done in Python too.
    """
    scene = bpy.context.scene
    if engine == "cycles":
        scene.render.engine = "CYCLES"
        scene.cycles.samples = samples
        if use_gpu:
            _enable_cycles_gpu()
    else:
        engine_id = _set_eevee_engine(scene)
        scene.eevee.taa_render_samples = samples
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = raytracing
        print(f"[blender_render_asset] using {engine_id}, {samples} samples")
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    # film_transparent stays False: we want the render's "Image" pass to
    # already contain the bright world background baked in (see
    # setup_world_background), not an alpha channel to composite later.
    scene.render.film_transparent = False
    scene.render.use_compositing = True

    setup_world_background()
    setup_color_management()

    scene.view_layers[0].use_pass_z = True
    scene.view_layers[0].use_pass_normal = True
    if engine == "cycles":
        scene.view_layers[0].use_pass_object_index = True

    tree = _get_compositor_tree(scene)
    tree.nodes.clear()

    rl = tree.nodes.new("CompositorNodeRLayers")

    # On Blender 5.x, scene.compositing_node_group is a node-GROUP tree.
    # It only actually gets evaluated if it has a registered output
    # interface socket driven by a Group Output node -- otherwise the whole
    # graph (including the File Output sinks below) is silently never run.
    # On older Blenders (scene.node_tree), the classic Composite node still
    # plays that role.
    if hasattr(scene, "compositing_node_group"):
        group_output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(rl.outputs["Image"], group_output.inputs[0])
    else:
        try:
            composite = tree.nodes.new("CompositorNodeComposite")
            tree.links.new(rl.outputs["Image"], composite.inputs[0])
        except RuntimeError:
            print("[blender_render_asset] note: CompositorNodeComposite not "
                  "available on this Blender version, skipping (File Output "
                  "nodes should still work as independent sinks).")

    rgb_out = tree.nodes.new("CompositorNodeOutputFile")
    _set_output_target(rgb_out, out_dir, "rgb_")
    rgb_item = rgb_out.file_output_items.new(socket_type="RGBA", name="Image")
    rgb_item.override_node_format = True
    rgb_item.format.file_format = "OPEN_EXR"
    rgb_item.format.color_depth = "32"
    rgb_link = tree.links.new(rl.outputs["Image"], rgb_out.inputs[rgb_item.name])
    print(f"[blender_render_asset] debug: rgb_out has {len(rgb_out.inputs)} "
          f"input socket(s), {len(rgb_out.file_output_items)} file_output_items, "
          f"link valid={rgb_link.is_valid if rgb_link else None}")

    normal_out = tree.nodes.new("CompositorNodeOutputFile")
    _set_output_target(normal_out, out_dir, "normal_")
    normal_item = normal_out.file_output_items.new(socket_type="VECTOR", name="Normal")
    normal_item.override_node_format = True
    normal_item.format.file_format = "OPEN_EXR"
    normal_item.format.color_depth = "32"
    tree.links.new(rl.outputs["Normal"], normal_out.inputs[normal_item.name])

    depth_out = tree.nodes.new("CompositorNodeOutputFile")
    _set_output_target(depth_out, out_dir, "depth_")
    depth_item = depth_out.file_output_items.new(socket_type="FLOAT", name="Depth")
    depth_item.override_node_format = True
    depth_item.format.file_format = "OPEN_EXR"
    depth_item.format.color_depth = "32"
    tree.links.new(rl.outputs["Depth"], depth_out.inputs[depth_item.name])

    # Foreground mask, via the Object Index pass (see setup_object_index) --
    # 1.0 over the asset's silhouette, 0.0 elsewhere. Written through the
    # same EXR-intermediate path as the other passes (see the format note
    # above) and thresholded/converted to an 8-bit PNG in exr_to_mask_png_file.
    # EEVEE: no Object Index pass is relied on; the mask is derived from the
    # depth pass instead (background depth ~1e10), so mask_out stays None.
    mask_out = None
    if engine == "cycles":
        mask_out = tree.nodes.new("CompositorNodeOutputFile")
        _set_output_target(mask_out, out_dir, "mask_")
        mask_item = mask_out.file_output_items.new(socket_type="FLOAT", name="IndexOB")
        mask_item.override_node_format = True
        mask_item.format.file_format = "OPEN_EXR"
        mask_item.format.color_depth = "32"
        tree.links.new(_resolve_object_index_output(rl), mask_out.inputs[mask_item.name])

    print(f"[blender_render_asset] debug: tree has {len(tree.links)} total "
          f"links, {len(tree.nodes)} total nodes: "
          f"{[n.name for n in tree.nodes]}")

    return rgb_out, normal_out, depth_out, mask_out


# ---------------------------------------------------------------------------
# Fibonacci sphere sampling
# ---------------------------------------------------------------------------

def fibonacci_sphere(n: int):
    """Returns n (azimuth_rad, elevation_rad) pairs roughly evenly
    distributed over the sphere, per Section 13.2."""
    points = []
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        y = 1 - (i / max(n - 1, 1)) * 2  # from 1 to -1
        radius_at_y = math.sqrt(max(0.0, 1 - y * y))
        theta = golden_angle * i
        x = math.cos(theta) * radius_at_y
        z = math.sin(theta) * radius_at_y
        elevation = math.asin(max(-1.0, min(1.0, y)))
        azimuth = math.atan2(z, x)
        points.append((azimuth, elevation))
    return points


def camera_position(azimuth: float, elevation: float, distance: float) -> Vector:
    x = distance * math.cos(elevation) * math.cos(azimuth)
    y = distance * math.cos(elevation) * math.sin(azimuth)
    z = distance * math.sin(elevation)
    return Vector((x, y, z))


# ---------------------------------------------------------------------------
# Seven-point projection (Section 4)
# ---------------------------------------------------------------------------

def project_point(point_world: Vector, cam_obj, scene) -> "tuple[float, float] | None":
    """World point -> normalised device pixel coords in [0,1] over the FULL
    render frame (before the seven-points-only re-normalisation done by the
    caller). Returns None if the point is behind the camera."""
    from bpy_extras.object_utils import world_to_camera_view
    co = world_to_camera_view(scene, cam_obj, point_world)
    if co.z <= 0:
        return None
    # Blender's convention: y=0 is bottom of frame; flip to y=0 at top to
    # match standard image pixel-coordinate convention.
    return (co.x, 1.0 - co.y)


def compute_seven_points(cam_obj, scene, center: Vector, gizmo_length: float):
    """Returns 14 floats: 7 points x (u, v), normalised to the seven
    points' own bounding rectangle (Section 5: "normalised to the asset's
    pixel plane rectangle ... in [0,1] space relative to the rectangle"),
    NOT to the full image frame."""
    world_points = [
        center,
        center + Vector((gizmo_length, 0, 0)),
        center + Vector((-gizmo_length, 0, 0)),
        center + Vector((0, gizmo_length, 0)),
        center + Vector((0, -gizmo_length, 0)),
        center + Vector((0, 0, gizmo_length)),
        center + Vector((0, 0, -gizmo_length)),
    ]

    raw = []
    for wp in world_points:
        uv = project_point(wp, cam_obj, scene)
        if uv is None:
            uv = (0.5, 0.5)  # degenerate fallback: point behind camera
        raw.append(uv)

    us = [p[0] for p in raw]
    vs = [p[1] for p in raw]
    u_min, u_max = min(us), max(us)
    v_min, v_max = min(vs), max(vs)
    u_range = max(u_max - u_min, 1e-6)
    v_range = max(v_max - v_min, 1e-6)

    normalised = []
    for u, v in raw:
        normalised.append((u - u_min) / u_range)
        normalised.append((v - v_min) / v_range)
    return normalised  # 14 floats, interleaved u0,v0,u1,v1,...,u6,v6


# ---------------------------------------------------------------------------
# Viewpoint / lighting vector encoding
# ---------------------------------------------------------------------------

def build_viewpoint_vector(azimuth: float, elevation: float, cam_obj,
                            scene_radius: float, dim: int = 16):
    forward = -cam_obj.matrix_world.to_quaternion() @ Vector((0, 0, -1))
    forward.normalize()
    pos_norm = cam_obj.location / max(scene_radius, 1e-6)

    vec = [
        math.sin(azimuth), math.cos(azimuth),
        math.sin(elevation), math.cos(elevation),
        forward.x, forward.y, forward.z,
        pos_norm.x, pos_norm.y, pos_norm.z,
    ]
    vec += [0.0] * (dim - len(vec))
    return vec[:dim]


def build_lighting_vector(light_obj, dim: int = 32):
    data = light_obj.data
    color = list(data.color)
    energy = data.energy
    direction = -(light_obj.matrix_world.to_quaternion() @ Vector((0, 0, -1)))
    direction.normalize()

    vec = [color[0], color[1], color[2], energy,
           direction.x, direction.y, direction.z]
    vec += [0.0] * (dim - len(vec))
    return vec[:dim]


# ---------------------------------------------------------------------------
# EXR -> PNG / npy conversion (done entirely in Python, not via compositor
# nodes -- see the note in setup_render_settings() for why)
# ---------------------------------------------------------------------------

def _read_exr_channels(exr_path: Path):
    """
    Reads an EXR file's channels directly via the standalone `OpenEXR`
    package (not bpy.data.images.load()). Blender 5.x's own image loader
    was confirmed, via direct testing, to report these particular
    File-Output-written EXRs as empty (size (0,0), channels=0) even though
    the files are valid and correctly sized on disk -- a loader-side bug
    specific to this write path, not a problem with the files themselves.
    Reading with a standalone library sidesteps Blender's image subsystem
    entirely.

    Returns (channels: dict[str, np.ndarray of shape (H, W)], width, height).
    """
    import numpy as np
    import OpenEXR

    exr = OpenEXR.File(str(exr_path))
    part = exr.parts[0]
    channels = {}
    for name, chan in part.channels.items():
        arr = np.asarray(chan.pixels, dtype=np.float32)
        while arr.ndim > 2 and arr.shape[-1] == 1:
            arr = arr[..., 0]  # drop genuine trailing singleton dims only
        channels[name] = arr
    if not channels:
        raise RuntimeError(f"No channels found in {exr_path}")
    sample = next(iter(channels.values()))
    h, w = sample.shape[0], sample.shape[1]
    return channels, w, h


def _find_channel(names, *suffixes):
    """Finds a channel by exact name or '<prefix>.<suffix>' naming
    (Blender's File Output items prefix channels with the socket name,
    e.g. 'Image.R', 'Normal.X', 'Depth.V' -- the exact prefix/suffix
    convention isn't guaranteed across Blender versions, so this checks
    both bare and dotted forms)."""
    for suf in suffixes:
        for n in names:
            if n == suf or n.endswith("." + suf):
                return n
    return None


def _orient(arr, flip_rows: bool):
    """EXR rows come back top-down (origin top-left, like a PNG) -- see the ROW
    ORDER note in the module docstring -- so by default this returns `arr`
    untouched. Only flips (axis 0, works for (H, W) and (H, W, C)) when
    detect_row_flip() / --row_order says this Blender build writes bottom-up."""
    return arr[::-1] if flip_rows else arr


def exr_to_npy_file(exr_path: Path, npy_path, fg_depth_max: float, flip_rows: bool = False):
    """Depth: single-channel -> float32 (H, W), origin top-left, background = 1e10.

    Only pixels with 0 < depth < fg_depth_max (= camera distance + margin *
    radius, the farthest the asset can possibly be) count as foreground; every
    other pixel (EEVEE's far-clip fill of ~1000, Cycles' 1e10, inf, nan, and
    anti-aliased edge pixels whose depth is a blend with the background) is set
    to BG_DEPTH_VALUE. This is what makes the mask, the foreground fraction and
    the cross-view reprojection check meaningful downstream."""
    channels, w, h = _read_exr_channels(exr_path)
    names = list(channels.keys())
    sample = channels[names[0]]
    if sample.ndim == 3:
        depth = sample[..., 0]
    else:
        name = _find_channel(names, "V", "Z", "R", "X") or names[0]
        depth = channels[name]
    depth = _orient(np.asarray(depth, dtype=np.float32), flip_rows)
    with np.errstate(invalid="ignore"):
        fg = np.isfinite(depth) & (depth > 0.0) & (depth < fg_depth_max)
    depth = np.where(fg, depth, np.float32(BG_DEPTH_VALUE)).astype(np.float32)
    if npy_path is not None:          # None: only return the array (hi-res pass)
        np.save(str(npy_path), depth)
    return depth


def depth_to_mask_png_file(depth, png_path: Path):
    """EEVEE path: foreground = any pixel with a real depth. `depth` is the
    array returned by exr_to_npy_file(), where every background pixel has
    already been set to BG_DEPTH_VALUE (1e10), so this is exactly its
    foreground (the raw EEVEE pass can't be used: its background is ~1000)."""
    from PIL import Image
    fg = np.isfinite(depth) & (depth < 1e8)
    Image.fromarray(fg.astype("uint8") * 255, mode="L").save(png_path)


def exr_to_mask_png_file(exr_path: Path, png_path: Path, depth=None, flip_rows: bool = False):
    """
    Foreground mask: single-channel IndexOB pass -> thresholded (>0.5, since
    pass_index=1 on every asset object gives an exact 0.0/1.0 split with no
    partial values to worry about) -> 8-bit PNG, 0=background/255=object.
    """
    from PIL import Image
    channels, w, h = _read_exr_channels(exr_path)
    names = list(channels.keys())
    sample = channels[names[0]]
    if sample.ndim == 3:
        arr = sample[..., 0]
    else:
        name = _find_channel(names, "V", "X", "R") or names[0]
        arr = channels[name]
    arr = _orient(arr, flip_rows)
    fg = arr > 0.5
    if depth is not None:
        # Cycles path: keep mask and depth identical. Where the index pass says
        # "object" but the (cleaned) depth says background (anti-aliased edges),
        # trust the depth -- the validator flags mask pixels without a depth.
        fg &= depth < 1e8
    mask_u8 = fg.astype("uint8") * 255
    Image.fromarray(mask_u8, mode="L").save(png_path)


def exr_to_png_file(exr_path: Path, png_path: Path, remap_from=None, flip_rows: bool = False):
    """
    RGB / Normal: assembles the first 3 channels (by common naming
    convention -- R/G/B or X/Y/Z), optionally remaps them from an
    arbitrary float range (e.g. normals in [-1, 1]) into [0, 1], clips,
    and saves as an 8-bit PNG.
    """
    from PIL import Image
    channels, w, h = _read_exr_channels(exr_path)
    names = list(channels.keys())
    print(f"[blender_render_asset] debug: {exr_path.name} channels={names}, "
          f"shapes={[channels[n].shape for n in names]}")
    sample = channels[names[0]]
    if sample.ndim == 3 and sample.shape[-1] >= 3:
        arr = sample[..., :3]
    else:
        c0 = _find_channel(names, "R", "X") or names[0]
        c1 = _find_channel(names, "G", "Y") or names[1 % len(names)]
        c2 = _find_channel(names, "B", "Z") or names[2 % len(names)]
        arr = np.stack([channels[c0], channels[c1], channels[c2]], axis=-1)
    arr = _orient(arr, flip_rows)
    if remap_from is not None:
        lo, hi = remap_from
        arr = (arr - lo) / (hi - lo)
    arr = np.clip(arr, 0.0, 1.0)
    img_u8 = (arr * 255.0).astype("uint8")
    Image.fromarray(img_u8, mode="RGB").save(png_path)


# ---------------------------------------------------------------------------
# Main render loop
# ---------------------------------------------------------------------------

def sample_world_vertices(objects, n: int = 600, seed: int = 0):
    """Up to `n` evaluated (post-modifier) world-space vertex positions, as an
    (N, 3) float64 array. Used by detect_row_flip() as ground-truth points."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    chunks = []
    for obj in objects:
        eval_obj = obj.evaluated_get(depsgraph)
        try:
            mesh = eval_obj.to_mesh()
        except RuntimeError:
            mesh = None
        if mesh is None:
            continue
        if len(mesh.vertices):
            co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
            m = np.array(eval_obj.matrix_world, dtype=np.float64)
            chunks.append(co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3])
        eval_obj.to_mesh_clear()
    if not chunks:
        return np.zeros((0, 3))
    pts = np.concatenate(chunks)
    if len(pts) > n:
        pts = pts[np.random.default_rng(seed).choice(len(pts), n, replace=False)]
    return pts


def detect_row_flip(depth_exr: Path, cam_obj, scene, verts_world) -> bool:
    """True if the rows of the depth EXR, as OpenEXR returns them, are
    bottom-up; False if they are top-down (the expected case, see the ROW ORDER
    note in the module docstring).

    Projects real mesh vertices through the real camera with Blender's own
    world_to_camera_view (x right, y UP, z = depth along the view axis) and
    checks which row order reproduces the depth image at the pixels they land
    on. A vertex that is visible matches the depth image only under the correct
    order; occluded ones match under neither. Falls back to False (top-down)
    whenever the evidence is not clear, and never raises."""
    try:
        from bpy_extras.object_utils import world_to_camera_view
        channels, w, h = _read_exr_channels(depth_exr)
        names = list(channels.keys())
        sample = channels[names[0]]
        if sample.ndim == 3:
            dep = sample[..., 0]
        else:
            dep = channels[_find_channel(names, "V", "Z", "R", "X") or names[0]]
        dep = np.asarray(dep, dtype=np.float64)
        cols, rows, zs = [], [], []
        for p in verts_world:
            co = world_to_camera_view(scene, cam_obj, Vector((float(p[0]), float(p[1]), float(p[2]))))
            if co.z > 0.0 and 0.0 <= co.x < 1.0 and 0.0 <= co.y < 1.0:
                cols.append(min(int(co.x * w), w - 1))
                rows.append(min(int((1.0 - co.y) * h), h - 1))   # top-down row of this vertex
                zs.append(co.z)
        if len(zs) < 30:
            print(f"[blender_render_asset] row-order check: only {len(zs)} usable vertices, "
                  f"assuming top-down rows")
            return False
        cols, rows, zs = np.array(cols), np.array(rows), np.array(zs)
        tol = 0.05   # a pixel spans ~0.01 world units at this camera distance; slopes add a bit
        s_top = float(np.mean(np.abs(dep[rows, cols] - zs) < tol))
        s_bot = float(np.mean(np.abs(dep[h - 1 - rows, cols] - zs) < tol))
        flip = s_bot > 2.0 * s_top + 0.1
        print(f"[blender_render_asset] row-order check: depth matches {s_top:.2f} (top-down) vs "
              f"{s_bot:.2f} (bottom-up) over {len(zs)} vertices -> "
              f"{'FLIPPING rows' if flip else 'rows are top-down, no flip'}")
        if max(s_top, s_bot) < 0.1:
            print("[blender_render_asset] WARNING: row-order check found almost no matching "
                  "vertices in either order; keeping top-down. If convert_gpu_cache still "
                  "reports high reprojection error, re-render this asset with --row_order bottom_up.")
        return flip
    except Exception as exc:
        print(f"[blender_render_asset] WARNING: row-order check failed ({type(exc).__name__}: {exc}); "
              f"assuming top-down rows")
        return False


# ---------------------------------------------------------------------------
# Fu7Functest / Co6Funcnet data: evaluated mesh, camera, 1024 px pass (README 6c.4)
# ---------------------------------------------------------------------------

def extract_eval_mesh(objects, radius: float):
    """Evaluated (post-modifier) geometry of all asset meshes, exactly as compute_bounds sees it: world-space vertices in
    R units (world / radius, the unit of pose['vec'][7:10]), triangles, and a material id per triangle (same material name =
    same id, no material = -1)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    verts, tris, mats, ids, base = [], [], [], {}, 0
    for obj in objects:
        eval_obj = obj.evaluated_get(depsgraph)
        try:
            mesh = eval_obj.to_mesh()
        except RuntimeError:
            mesh = None
        if mesh is None:
            continue
        if not len(mesh.vertices):
            eval_obj.to_mesh_clear()
            continue
        mesh.calc_loop_triangles()
        nv, nt = len(mesh.vertices), len(mesh.loop_triangles)
        co = np.empty(nv * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        m = np.array(eval_obj.matrix_world, dtype=np.float64)
        verts.append(co.reshape(-1, 3).astype(np.float64) @ m[:3, :3].T + m[:3, 3])
        tv = np.empty(nt * 3, np.int32)
        mesh.loop_triangles.foreach_get("vertices", tv)
        tm = np.zeros(nt, np.int32)
        try:
            mesh.loop_triangles.foreach_get("material_index", tm)
        except Exception:
            pass
        names = [(s.material.name if s.material else None) for s in eval_obj.material_slots]
        lut = np.array([ids.setdefault(n, len(ids)) if n is not None else -1 for n in names] or [-1], np.int64)
        tris.append(tv.reshape(-1, 3).astype(np.int64) + base)
        mats.append(lut[np.clip(tm, 0, len(lut) - 1)])
        base += nv
        eval_obj.to_mesh_clear()
    if not verts:
        raise RuntimeError("no evaluated geometry")
    return np.concatenate(verts) / radius, np.concatenate(tris), np.concatenate(mats)


def blender_camera(cam_obj, radius: float, res: int, fov: float):
    """curve_export.Camera of the REAL Blender camera (R units), so the curves are projected exactly as the render was."""
    m = np.array(cam_obj.matrix_world, dtype=np.float64)
    return curve_export.Camera(m[:3, 3] / radius, m[:3, :3], curve_export.focal_px(res, fov), res)


def exr_rgb_array(exr_path: Path, flip_rows: bool):
    """First three channels of an EXR as float32 (H, W, 3), no remap (used for the normal pass of the hi-res gate)."""
    channels, w, h = _read_exr_channels(exr_path)
    names = list(channels.keys())
    sample = channels[names[0]]
    if sample.ndim == 3 and sample.shape[-1] >= 3:
        arr = sample[..., :3]
    else:
        c0 = _find_channel(names, "R", "X") or names[0]
        c1 = _find_channel(names, "G", "Y") or names[1 % len(names)]
        c2 = _find_channel(names, "B", "Z") or names[2 % len(names)]
        arr = np.stack([channels[c0], channels[c1], channels[c2]], axis=-1)
    return _orient(np.asarray(arr, np.float32), flip_rows)


def exr_mask_array(exr_path: Path, flip_rows: bool):
    channels, w, h = _read_exr_channels(exr_path)
    names = list(channels.keys())
    sample = channels[names[0]]
    arr = sample[..., 0] if sample.ndim == 3 else channels[_find_channel(names, "V", "X", "R") or names[0]]
    return _orient(np.asarray(arr), flip_rows) > 0.5


def render_hires_view(scene, nodes, out_dir: Path, stem: str, res_hr: int, base_res: int, fg_depth_max: float,
                      flip_rows: bool):
    """Second render of the current camera at res_hr. Returns (depth float32 with 1e10 background, mask bool, normal float32).
    The rgb output node is muted for this pass (nothing reads it); leftovers are deleted."""
    rgb_out, normal_out, depth_out, mask_out = nodes
    scene.render.resolution_x = scene.render.resolution_y = res_hr
    _set_output_target(rgb_out, out_dir, f"{stem}_hr_rgb_")
    _set_output_target(normal_out, out_dir, f"{stem}_hr_normal_")
    _set_output_target(depth_out, out_dir, f"{stem}_hr_depth_")
    if mask_out is not None:
        _set_output_target(mask_out, out_dir, f"{stem}_hr_mask_")
    muted = False
    try:
        rgb_out.mute = True
        muted = True
    except Exception:
        pass
    try:
        bpy.ops.render.render(write_still=True)
    finally:
        if muted:
            rgb_out.mute = False
        scene.render.resolution_x = scene.render.resolution_y = base_res
    for p in out_dir.glob(f"{stem}_hr_rgb_*"):
        p.unlink(missing_ok=True)
    d_exr = _finalize_output_file(out_dir, f"{stem}_hr_depth_", out_dir / f"{stem}_hr_depth_tmp.exr")
    n_exr = _finalize_output_file(out_dir, f"{stem}_hr_normal_", out_dir / f"{stem}_hr_normal_tmp.exr")
    m_exr = (_finalize_output_file(out_dir, f"{stem}_hr_mask_", out_dir / f"{stem}_hr_mask_tmp.exr")
             if mask_out is not None else None)
    if d_exr is None:
        raise RuntimeError("hi-res depth pass produced no file")
    depth = exr_to_npy_file(d_exr, None, fg_depth_max, flip_rows=flip_rows)
    mask = depth < 1e8
    if m_exr is not None:
        mask &= exr_mask_array(m_exr, flip_rows)
    normal = exr_rgb_array(n_exr, flip_rows) if n_exr is not None else None
    for p in (d_exr, n_exr, m_exr):
        if p is not None:
            p.unlink(missing_ok=True)
    return depth, mask, normal


def hr_planes(depth, radius: float):
    """depth (H, W) float32, 1e10 = background -> uint8 [1, 2, H, W]: low / high byte of fp16(depth / radius), 0 = background.
    Same plane convention as planes 9 / 10 of the training cache (see gzc_format.py), so existing readers decode it unchanged."""
    z = np.where(depth < 1e8, depth / radius, 0.0).astype("<f2")
    return np.ascontiguousarray(np.moveaxis(z.view(np.uint8).reshape(depth.shape + (2,)), -1, 0))[None]


def render_one_asset(out_dir: Path, args, mesh_path: str = None, blend_file: str = None):
    """Renders exactly one asset (imported from `mesh_path` or `blend_file`)
    into `out_dir`, using the same 60-view Fibonacci pipeline regardless of
    the asset's original size or location -- see compute_bounds /
    normalize_and_center / fit_camera_to_radius, which measure and then
    cancel out both before anything else happens, so a millimeter-scale
    prop and a building-scale asset, on-origin or not, produce visually
    identical framing/lighting/scale conventions in the output renders."""
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[blender_render_asset] resolved out_dir = {out_dir}")

    clear_scene()

    if blend_file:
        bpy.ops.wm.open_mainfile(filepath=blend_file)
    elif mesh_path:
        import_mesh(mesh_path)
    else:
        raise ValueError("Provide either mesh_path or blend_file.")

    objects = get_asset_objects()
    if not objects:
        raise RuntimeError("No mesh objects found in scene after import.")

    setup_object_index(objects)

    center, half_extents, radius = compute_bounds(objects)
    normalize_and_center(objects, center, radius, target_radius=1.0)
    # Re-measure after normalising -- center is now (0,0,0), radius is ~1.0
    center, half_extents, radius = compute_bounds(objects)
    print(f"[blender_render_asset] after normalisation: center=({center.x:.4f}, "
          f"{center.y:.4f}, {center.z:.4f}) radius={radius:.4f} (expected ~0, ~1)")
    if abs(radius - 1.0) > 0.05 or center.length > 0.05:
        print("[blender_render_asset] WARNING: asset is not centred/unit-sized "
              "after normalisation -- framing will be off for this asset.")

    cam_obj = setup_camera()
    light_obj = setup_light(args.light_energy)
    samples = args.samples if args.samples else (64 if args.engine == "cycles" else 16)
    rgb_out, normal_out, depth_out, mask_out = setup_render_settings(
        args.resolution, out_dir, engine=args.engine, samples=samples,
        use_gpu=not args.no_gpu, raytracing=args.eevee_raytracing)

    gizmo_length = radius * 0.6
    camera_distance = radius * args.camera_distance_factor
    fitted_fov = fit_camera_to_radius(cam_obj, radius, camera_distance)

    # Fu7Functest / Co6Funcnet data (optional). Any failure here is written to curves_report.json and never fails the render.
    exporter, curve_err = None, None
    hr_frames, hr_ids, hr_store = [], [], bool(args.hires_gzc and args.hires_res > 0)
    if hr_store:
        try:
            import zstandard  # noqa: F401
        except ImportError:
            hr_store = False
            print("[blender_render_asset] WARNING: --hires_gzc needs the zstandard package in Blender's Python "
                  "(<blender>/<ver>/python/bin/python -m pip install zstandard); hi-res depth will NOT be stored")
    vis_res = args.hires_res if args.hires_res > 0 else args.resolution
    if args.curves:
        try:
            if curve_export is None:
                raise RuntimeError(f"cannot import curve_export.py: {_CURVE_IMPORT_ERROR}")
            cv, ct_, cm = extract_eval_mesh(objects, radius)
            exporter = curve_export.CurveExporter(
                cv, ct_, cm, radius, fitted_fov, vis_res,
                params=dict(crease_deg=args.curve_crease_deg, bez_tol=args.curve_bez_tol, vis_tol=args.curve_vis_tol,
                            max_static_segs=args.curve_max_static_segs, max_contour_segs=args.curve_max_contour_segs),
                log=lambda s: print(f"[blender_render_asset] {s}"))
        except Exception:
            curve_err = traceback.format_exc()
            print(f"[blender_render_asset] WARNING: curve export disabled for this asset:\n{curve_err}")
    # Nothing of the asset can be deeper than this along the view axis; everything
    # beyond it in the depth pass is background (see exr_to_npy_file).
    fg_depth_max = camera_distance + FG_DEPTH_MARGIN * radius
    # None = decide on the first view with detect_row_flip (--row_order auto).
    flip_rows = {"auto": None, "top_down": False, "bottom_up": True}[args.row_order]
    check_verts = sample_world_vertices(objects) if flip_rows is None else None
    print(f"[blender_render_asset] camera FOV fitted to {math.degrees(fitted_fov):.1f} deg "
          f"(radius={radius:.4f}, camera_distance={camera_distance:.4f}) so the object "
          f"stays fully in frame across all views.")
    scene = bpy.context.scene
    # Blender writes its own "main" render output (separate from the
    # compositor File Output nodes) to scene.render.filepath whenever
    # write_still=True. We don't want that file, so point it at a
    # throwaway location inside out_dir; it gets overwritten every frame
    # and is never read by this script.
    scene.render.filepath = str(out_dir / "_scratch_main_render")

    view_angles = fibonacci_sphere(args.n_views)

    for i, (azimuth, elevation) in enumerate(view_angles):
        cam_obj.location = camera_position(azimuth, elevation, camera_distance)
        look_at(cam_obj, center)
        bpy.context.view_layer.update()

        stem = f"view_{i:02d}"
        _set_output_target(rgb_out, out_dir, f"{stem}_rgb_")
        _set_output_target(normal_out, out_dir, f"{stem}_normal_")
        _set_output_target(depth_out, out_dir, f"{stem}_depth_")
        if mask_out is not None:
            _set_output_target(mask_out, out_dir, f"{stem}_mask_")

        bpy.context.scene.frame_set(0)
        # NOTE: write_still=True is required here, not just for the (unused,
        # scratch) main output. On Blender 5.x, the new node-group-based
        # compositor (scene.compositing_node_group) does not reliably run
        # its File Output node sinks to disk when called from a script in
        # background mode with write_still=False -- the render happens but
        # nothing gets flushed to disk, even though the same graph works
        # fine when triggered interactively via "Render Active Scene" in
        # the UI. This is a known Blender 5.0/5.1 regression (see
        # projects.blender.org/blender/blender/issues/150625). Forcing
        # write_still=True makes Blender fully finalize the render
        # pipeline, including the compositor's File Output writes.
        bpy.ops.render.render(write_still=True)

        if i == 0:
            found = sorted(out_dir.glob(f"{stem}_*"))
            print(f"[blender_render_asset] debug: files present after first "
                  f"render for {stem}: {[p.name for p in found]}")
            all_files = sorted(out_dir.iterdir())
            print(f"[blender_render_asset] debug: ALL files in out_dir: "
                  f"{[p.name for p in all_files]}")

        # Each pass currently lands as an intermediate .exr (see
        # setup_render_settings()'s note on why format is left at the
        # default) -- find each one and convert to the final expected file.
        # All four are located first so the row order can be settled (once per
        # asset, from the depth pass) before ANY pass of this view is converted.
        rgb_exr = _finalize_output_file(out_dir, f"{stem}_rgb_", out_dir / f"{stem}_rgb_tmp.exr")
        normal_exr = _finalize_output_file(out_dir, f"{stem}_normal_",
                                            out_dir / f"{stem}_normal_tmp.exr")
        depth_exr = _finalize_output_file(out_dir, f"{stem}_depth_",
                                           out_dir / f"{stem}_depth_tmp.exr")
        mask_exr = (_finalize_output_file(out_dir, f"{stem}_mask_",
                                           out_dir / f"{stem}_mask_tmp.exr")
                    if mask_out is not None else None)

        if flip_rows is None:
            flip_rows = (detect_row_flip(depth_exr, cam_obj, scene, check_verts)
                         if depth_exr is not None else False)

        if rgb_exr is not None:
            exr_to_png_file(rgb_exr, out_dir / f"{stem}_rgb.png", flip_rows=flip_rows)
            rgb_exr.unlink(missing_ok=True)

        if normal_exr is not None:
            exr_to_png_file(normal_exr, out_dir / f"{stem}_normal.png",
                            remap_from=(-1.0, 1.0), flip_rows=flip_rows)
            normal_exr.unlink(missing_ok=True)

        depth_arr = None
        if depth_exr is not None:
            depth_arr = exr_to_npy_file(depth_exr, out_dir / f"{stem}_depth.npy",
                                        fg_depth_max, flip_rows=flip_rows)
            if mask_out is None:
                depth_to_mask_png_file(depth_arr, out_dir / f"{stem}_mask.png")
            depth_exr.unlink(missing_ok=True)
            if i == 0:
                print(f"[blender_render_asset] {stem}: foreground fraction "
                      f"{float((depth_arr < 1e8).mean()):.3f}, foreground depth limit "
                      f"{fg_depth_max:.3f}, flip_rows={flip_rows}")

        if mask_exr is not None:
            exr_to_mask_png_file(mask_exr, out_dir / f"{stem}_mask.png",
                                 depth=depth_arr, flip_rows=flip_rows)
            mask_exr.unlink(missing_ok=True)

        seven_points = compute_seven_points(cam_obj, scene, center, gizmo_length)
        pose = {
            "vec": build_viewpoint_vector(azimuth, elevation, cam_obj, radius),
            "seven_points_px": seven_points,
        }
        with open(out_dir / f"{stem}_pose.json", "w") as f:
            json.dump(pose, f)

        if exporter is not None and curve_err is None:
            try:
                if args.hires_res > 0:
                    depth_v, mask_v, normal_v = render_hires_view(
                        scene, (rgb_out, normal_out, depth_out, mask_out), out_dir, stem, args.hires_res,
                        args.resolution, fg_depth_max, bool(flip_rows))
                    if hr_store:
                        hr_frames.append(gzc_format.compress_block(hr_planes(depth_v, radius))[0])
                        hr_ids.append(i)
                else:
                    from PIL import Image
                    depth_v, mask_v = depth_arr, depth_arr < 1e8
                    normal_v = np.asarray(Image.open(out_dir / f"{stem}_normal.png").convert("RGB"), np.float32) / 255.0 * 2.0 - 1.0
                exporter.add_view(i, blender_camera(cam_obj, radius, vis_res, fitted_fov), depth_v / radius, mask_v, normal_v)
            except Exception:
                curve_err = traceback.format_exc()
                print(f"[blender_render_asset] WARNING: curve export stopped at {stem}:\n{curve_err}")

        print(f"[blender_render_asset] {i+1}/{len(view_angles)}  "
              f"az={math.degrees(azimuth):.1f} el={math.degrees(elevation):.1f}")

    if hr_frames:
        try:
            gzc_format.write_asset_file(
                out_dir / "hr.gzc", out_dir.name.replace(".tmp_render_", ""), args.hires_res, radius, hr_ids, hr_frames, 3,
                [len(hr_ids), 0, 0], ch=2, extra=dict(kind="hr_depth", planes=["depth_lo", "depth_hi"], depth="fp16(depth/R), 0 = background"))
            print(f"[blender_render_asset] hr.gzc: {len(hr_ids)} views at {args.hires_res} px, "
                  f"{(out_dir / 'hr.gzc').stat().st_size / 2 ** 20:.1f} MiB")
        except Exception:
            print(f"[blender_render_asset] WARNING: could not write hr.gzc:\n{traceback.format_exc()}")

    if args.curves:
        rpt_path = out_dir / "curves_report.json"
        if exporter is not None and curve_err is None:
            try:
                rep = exporter.finalize(out_dir / "curves.npz", rpt_path)
                print(f"[blender_render_asset] curves: gate {'PASS' if rep['ok'] else 'FAIL'} "
                      f"(contour median {rep['contour_median_px']:.2f} px, p90 {rep['contour_p90_px']:.2f} px, outline recall "
                      f"{rep['outline_recall_2px']:.2f}, crease F2 {rep['crease_f2']:.2f}) {rep['flags']}")
            except Exception:
                curve_err = traceback.format_exc()
        if curve_err is not None:
            (out_dir / "curves.npz").unlink(missing_ok=True)
            rpt_path.write_text(json.dumps({"ok": False, "error": curve_err}, indent=1), encoding="utf-8")
            print(f"[blender_render_asset] curves: FAILED, see {rpt_path.name} (the renders are unaffected)")

    for scratch in out_dir.glob("_scratch_main_render*"):
        scratch.unlink(missing_ok=True)

    print(f"[blender_render_asset] done: {len(view_angles)} views -> {out_dir}")


_GLB_EXTENSIONS = (".glb", ".gltf")


def main():
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()

    provided = [bool(args.mesh), bool(args.blend_file), bool(args.input_dir)]
    if sum(provided) != 1:
        raise ValueError("Provide exactly one of --mesh, --blend_file, or --input_dir.")

    if args.input_dir:
        input_dir = Path(args.input_dir).resolve()
        glb_paths = sorted(
            p for p in input_dir.iterdir()
            if p.is_file() and p.suffix.lower() in _GLB_EXTENSIONS
        )
        if not glb_paths:
            raise RuntimeError(
                f"No .glb/.gltf files found in {input_dir}.")

        print(f"[blender_render_asset] found {len(glb_paths)} GLB(s) in "
              f"{input_dir}: {[p.name for p in glb_paths]}")

        out_dir.mkdir(parents=True, exist_ok=True)
        for i, glb_path in enumerate(glb_paths, start=1):
            asset_out_dir = out_dir / f"asset{i}"
            print(f"[blender_render_asset] === asset {i}/{len(glb_paths)}: "
                  f"{glb_path.name} -> {asset_out_dir} ===")
            render_one_asset(asset_out_dir, args, mesh_path=str(glb_path))
    else:
        render_one_asset(out_dir, args, mesh_path=args.mesh, blend_file=args.blend_file)


def _finalize_output_file(out_dir: Path, prefix: str, target_path: Path):
    """Blender's CompositorNodeOutputFile writes '<prefix><frame>.<ext>' --
    find that file and rename it to a known, predictable path."""
    candidates = sorted(
        p for p in out_dir.glob(f"{prefix}*")
        if not p.name.endswith((".png", ".npy", ".json"))
    )
    if not candidates:
        print(f"[blender_render_asset] WARNING: no output found for prefix {prefix}")
        return None
    src = candidates[-1]
    src.rename(target_path)
    return target_path


if __name__ == "__main__":
    main()