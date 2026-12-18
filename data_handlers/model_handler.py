# ==========================================================================================
#   MODEL HANDLER
#       Meshes and materials for every format except Angel of Darkness (aod_handler.py), import and export:
#           build_mesh / build_mesh_object   geometry, normals, UV layers, color attributes, per-face materials,
#                                            vertex weights (numpy / foreach_set paths)
#           build_material                   the node graph for any game material (model textures, baked level
#                                            lighting, blend passes)
#       Importers convert their parsed data into these calls' plain inputs (positions, faces in BLENDER winding,
#       per-vertex or per-corner attributes) and never touch bpy meshes directly.
#
#       Materials carry their game data in `material.xrm` (xrm_ui.py): texture name, blend pass, texture maps and
#       the SRM shader fields. Import fills it from the file, export reads it back, so any material can be retargeted
#       from the Material panel without renaming anything.
# ==========================================================================================

import bpy, math, os, random, tempfile, time, traceback, numpy as np
from mathutils import Matrix, Vector

from ..data_format_parsers.lok_srm import SRM, MODES, SR3_BUFFER, SR3, SR3_DEFAULT_TYPE, SRM_MAGIC, SRM_VERSION, SRX_VERTEX, SR3_VERTEX, TEXTURE_NAME_LENGTH
from ..data_format_parsers.lok_bigfile import (GameFiles, SR1, SR2, DEFIANCE, SR1Textures, SR1_PAGE_SIZE, is_bigfile, find_case_insensitive, walk_up, sr1_object_path, drm_path, vrm_path)
from ..data_format_parsers.lok_pcm import SR1Object
from ..data_format_parsers.lok_drm import SR2Object, DefianceObject, DEFIANCE_DRM_VERSION, read_vrm, VRM_BGRA8, VRM_DXT1, VRM_DXT5
from ..data_format_parsers.tr_trm import TRM, TRM_MAGIC, TRM_VERSION, TR_FALLBACK_TEXTURE_ID
from ..xrm_ui import flag_to_maps, maps_to_flag, apply_material_settings
from ..utilities import (BLEND_MODES, FACE_WINDING_REVERSED, GAME_SR3, GAME_SRX, GAME_TRX, MATERIAL_INDEX_BASE, IS_BLENDER_4_1, collect_export_geometry, collect_exportable_meshes, compute_bounding_sphere, get_or_create_collection, set_material_blend_mode, patch_dds_flags, XRM_SPACE_ROOT,
                         ExportReport, fail_import, geometry_limit_error, leave_edit_mode)
from ..io import Reader, Writer, ReadError, record_size, pack_unit_vectors
from .skeleton_handler import (add_vertex_weights, attach_armature, attach_to_bone, build_tr_head_rig, srm_bone_name, build_srm_armature, matching_original_segments, build_lok_segment_armature, bind_lok_segments, lok_bone_segment, build_rig)
from .animation_handler import key_tr_rig_animation, key_tr_moveable_animations, key_lok_animations
from ..data_format_parsers.lok_anim import read_object_animations

TR_BLENDER_SCALE = 1.0 / 1024.0
"""Blender units per TR unit for the Blender-space root (1024 units = one floor square = one metre), as for levels."""

LOK_TAGS = {SR1: "SR1", SR2: "SR2", DEFIANCE: "DEF"}

# ==========================================================================================
# SHARED
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# MESHES
# ------------------------------------------------------------------------------------------

def clean_polygons(polygons: list, vertex_count: int, duplicate_faces: str = "keep") -> tuple[list, np.ndarray, list]:
    """Drop degenerate / out-of-range polygons and handle repeated ones. Returns (polygons, kept mask, source).

    duplicate_faces: 'keep' leaves repeats alone; 'drop' removes polygons on the exact vertex set of an earlier one (strip stitching,
    what Mesh.validate would do); 'split' gives each repeat its own vertex copies. Double-sided geometry (capes, foliage) is stored as two
    faces on the SAME vertices wound opposite ways, and Blender would lose one side. source[i] = input vertex of Blender vertex i."""
    kept = np.zeros(len(polygons), dtype=bool)
    source = list(range(vertex_count))
    seen, out = set(), []
    for index, polygon in enumerate(polygons):
        if len(polygon) < 3 or len(set(polygon)) != len(polygon) or max(polygon) >= vertex_count or min(polygon) < 0: continue
        if duplicate_faces != "keep":
            key = frozenset(polygon)
            if key in seen:
                if duplicate_faces == "drop": continue
                base = len(source)
                source += list(polygon)
                polygon = tuple(range(base, base + len(polygon)))
            else: seen.add(key)
        kept[index] = True
        out.append(polygon)
    return out, kept, source

def color_rgba(values) -> np.ndarray:
    """RGB or RGBA rows -> RGBA float32 rows."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1: array = array.reshape(-1, 3)
    if array.shape[1] == 3: array = np.concatenate([array, np.ones((len(array), 1), dtype=np.float32)], axis=1)
    return array

def build_mesh(name: str, positions, faces, *, normals=None, uvs: dict | None = None, corner_uvs: dict | None = None, colors: dict | None = None, corner_colors: dict | None = None, face_materials=None, materials: list | None = None, duplicate_faces: str = "keep") -> tuple[bpy.types.Mesh, np.ndarray]:
    """Build a mesh. Returns (mesh, source), source[i] = input vertex of Blender vertex i (identity unless faces were split).

    positions       per-vertex xyz
    faces           polygons (triangles, quads...) in BLENDER winding (counter-clockwise from the front)
    normals         per-vertex unit normals, applied as custom split normals (None = Blender computes them)
    uvs             {layer name: per-vertex (u, v)}, already in Blender's bottom-left convention
    corner_uvs      {layer name: per-corner (u, v)}, one row per polygon corner in `faces` order
    colors         {attribute: per-vertex RGB(A)} or {attribute: (values, 'FLOAT_COLOR')} for values past 1.0
    corner_colors  same, per corner
    face_materials  per-face index into `materials`
    duplicate_faces 'keep' / 'drop' / 'split' (see clean_polygons)"""
    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    polygons = [tuple(face) for face in (faces.tolist() if isinstance(faces, np.ndarray) else faces)]
    lengths = np.fromiter((len(p) for p in polygons), dtype=np.int64, count=len(polygons))
    polygons, kept, source = clean_polygons(polygons, len(positions), duplicate_faces)
    source = np.asarray(source, dtype=np.int64)
    corner_kept = np.repeat(kept, lengths)
    totals = lengths[kept]
    loops = np.fromiter((v for polygon in polygons for v in polygon), dtype=np.int64, count=int(totals.sum()))

    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(source))
    mesh.vertices.foreach_set("co", positions[source].ravel())
    mesh.loops.add(len(loops))
    mesh.loops.foreach_set("vertex_index", loops.astype(np.int32))
    mesh.polygons.add(len(polygons))
    mesh.polygons.foreach_set("loop_start", (np.cumsum(totals) - totals).astype(np.int32))
    mesh.polygons.foreach_set("loop_total", totals.astype(np.int32))
    mesh.update(calc_edges=True)

    for layer_name, values in (uvs or {}).items():
        if values is None or not len(values): continue
        mesh.uv_layers.new(name=layer_name).data.foreach_set("uv", np.asarray(values, dtype=np.float32).reshape(-1, 2)[source][loops].ravel())
    for layer_name, values in (corner_uvs or {}).items():
        if values is None or not len(values): continue
        mesh.uv_layers.new(name=layer_name).data.foreach_set("uv", np.asarray(values, dtype=np.float32).reshape(-1, 2)[corner_kept].ravel())

    for attribute, values in (colors or {}).items():
        values, kind = values if isinstance(values, tuple) else (values, 'BYTE_COLOR')
        mesh.color_attributes.new(name=attribute, type=kind, domain='POINT').data.foreach_set("color", color_rgba(values)[source].ravel())
    for attribute, values in (corner_colors or {}).items():
        values, kind = values if isinstance(values, tuple) else (values, 'BYTE_COLOR')
        mesh.color_attributes.new(name=attribute, type=kind, domain='CORNER').data.foreach_set("color", color_rgba(values)[corner_kept].ravel())

    if materials:
        for material in materials: mesh.materials.append(material)
        if face_materials is not None and len(mesh.polygons): mesh.polygons.foreach_set("material_index", np.asarray(face_materials, dtype=np.int32)[kept])

    if normals is not None and len(mesh.polygons):
        unit = np.asarray(normals, dtype=np.float32).reshape(-1, 3)[source]
        length = np.linalg.norm(unit, axis=1, keepdims=True)
        unit = np.where(length > 1e-8, unit / np.maximum(length, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
        mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
        if not IS_BLENDER_4_1: mesh.use_auto_smooth = True
        mesh.normals_split_custom_set_from_vertices(unit.tolist())

    mesh.update()
    return mesh, source

def build_mesh_object(name: str, positions, faces, *, collection: bpy.types.Collection, weights: tuple | None = None, bone_name=lambda bone: f"bone_{bone}", armature: bpy.types.Object | None = None, mesh_name: str | None = None, **mesh_args) -> bpy.types.Object:
    """build_mesh + object + vertex weights + armature binding. `weights` = (bone_indices, bone_weights[, scale]) per vertex."""
    mesh, source = build_mesh(mesh_name or name, positions, faces, **mesh_args)
    obj = bpy.data.objects.new(name, mesh)
    collection.objects.link(obj)
    if weights is not None and len(weights[0]): add_vertex_weights(obj, weights[0], weights[1], source, bone_name, weights[2] if len(weights) > 2 else 1.0 / 255.0)
    if armature is not None: attach_armature(obj, armature)
    return obj

# ------------------------------------------------------------------------------------------
# MATERIALS
# ------------------------------------------------------------------------------------------

# One node layout for every game material:
#   color  = diffuse texture (or a flat color) x optional lighting (baked vertex light, lightmap...)
#   surface = Principled BSDF lit by Blender (normal / specular / emissive maps wired when given),
#             or, with `baked`, an Emission of the color (the game's pre-lit look)
#   blend   = OPAQUE    surface
#             CLIP      alpha-tested at 0.5 (color key / alpha test)
#             ALPHA     alpha-blended by the texture alpha
#             ADDITIVE  Transparent + Emission(color)       (ONE, ONE)
#             SUBTRACT  Transparent tinted by 1 - color     (reverse subtract)
# Image nodes carry an `xrm_role` property (diffuse / normal / specular / emissive / lightmap): exporters read it to know which
# texture slot an image fills, whatever its file is called.

def load_image(path: str) -> bpy.types.Image | None:
    """A texture file as a Blender image (shared between materials), or None when it isn't there."""
    if not path or not os.path.exists(path): return None
    if path.lower().endswith(".dds"): patch_dds_flags(path)
    return bpy.data.images.load(path, check_existing=True)

def image_from_file_bytes(name: str, data: bytes | None, suffix: str = ".dds") -> bpy.types.Image | None:
    """An image file held in memory (a DDS inside an archive) as a PACKED Blender image named `name` (reused when it exists).
    Blender only loads images from disk, so the bytes take a round trip through a temp file that is deleted right after."""
    image = bpy.data.images.get(name)
    if image is not None: return image
    if not data: return None
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
            temp_file.write(data)
            temp_path = temp_file.name
        if suffix.lower() == ".dds": patch_dds_flags(temp_path)
        image = bpy.data.images.load(temp_path, check_existing=False)
        image.name = name
        image.pack()
        return image
    except RuntimeError as error:
        print(f"  WARNING: Could not load the image {name}: {error}")
        return None
    finally:
        if temp_path and os.path.exists(temp_path):
            try: os.remove(temp_path)
            except OSError: pass

def find_texture(folder: str, stem: str, extensions=(".DDS", ".dds", ".PNG", ".png", ".TGA", ".tga")) -> str | None:
    """<folder>/<stem>.<ext>, case-insensitive on the stem (tex_hd holds lower-case files, the tables upper-case names)."""
    if not folder or not os.path.isdir(folder): return None
    for extension in extensions:
        path = os.path.join(folder, stem + extension)
        if os.path.exists(path): return path
    wanted = stem.lower()
    for entry in os.listdir(folder):
        base, extension = os.path.splitext(entry)
        if base.lower() == wanted and extension.lower() in (".dds", ".png", ".tga"): return os.path.join(folder, entry)
    return None

def mix_rgb(nodes, links, blend_type: str, a, b, location) -> bpy.types.NodeSocket:
    """a (op) b on color sockets / values; returns the result socket."""
    node = nodes.new("ShaderNodeMix"); node.data_type = 'RGBA'; node.blend_type = blend_type; node.location = location
    node.inputs[0].default_value = 1.0
    for socket, value in ((node.inputs[6], a), (node.inputs[7], b)):
        if isinstance(value, bpy.types.NodeSocket): links.new(socket, value)
        else: socket.default_value = value
    return node.outputs[2]

def vertex_color_light(name: str, scale: float = 1.0, add: str | None = None):
    """Lighting factor = color attribute `name` (+ attribute `add`) x scale. Pass as build_material(lighting=...)."""
    def build(nodes, links):
        attribute = nodes.new("ShaderNodeVertexColor"); attribute.layer_name = name; attribute.location = (-900, -150)
        socket = attribute.outputs['Color']
        if add:
            second = nodes.new("ShaderNodeVertexColor"); second.layer_name = add; second.location = (-900, -300)
            socket = mix_rgb(nodes, links, 'ADD', socket, second.outputs['Color'], (-650, -200))
        if scale != 1.0:
            socket = mix_rgb(nodes, links, 'MULTIPLY', socket, (scale, scale, scale, 1.0), (-450, -200))
            socket.node.label = "Light Scale" # tweakable per material: the games' overbright factor
        return socket
    return build

def image_node(nodes, links, image, role: str, location, uv_map: str | None = None, interpolation: str | None = None):
    """An Image Texture node tagged with its role; data maps (normal, specular) are read as Non-Color. Images are Channel Packed: the
    games use straight alpha that is often a mask, not coverage, and Blender's Straight mode zeroes the color of alpha 0 texels."""
    node = nodes.new("ShaderNodeTexImage"); node.image = image; node.location = location
    image.alpha_mode = 'CHANNEL_PACKED'
    node["xrm_role"] = role
    node.label = role.capitalize()
    if interpolation: node.interpolation = interpolation
    if role in ("normal", "specular"): image.colorspace_settings.name = 'Non-Color'
    if uv_map:
        uv = nodes.new("ShaderNodeUVMap"); uv.uv_map = uv_map; uv.location = (location[0] - 220, location[1])
        links.new(node.inputs['Vector'], uv.outputs['UV'])
    return node

def build_material(name: str, *, images: dict | None = None, blend: str = "OPAQUE", baked: bool = False, lighting=None, color=None, backface_culling: bool = False, interpolation: str | None = None, uv_maps: dict | None = None, gloss_in_specular_alpha: bool = False, settings: dict | None = None, viewport_color=None) -> bpy.types.Material:
    """Create a material (always new; callers cache by their own key). See the section comment for the layout.

    images    {role: Image}, roles 'diffuse', 'normal', 'specular', 'emissive', 'lightmap' (lightmap multiplies the lighting)
    lighting  callable(nodes, links) -> color socket (see vertex_color_light), multiplied into the color
    color    flat RGBA used when there is no diffuse image
    uv_maps   {role: UV layer name} for images that don't use the active layer (lightmaps)
    settings  XRM material settings to store on it (xrm_ui.apply_material_settings)"""
    images = {role: image for role, image in (images or {}).items() if image is not None}
    uv_maps = uv_maps or {}

    material = bpy.data.materials.new(name)
    material.use_nodes = True
    material.use_backface_culling = backface_culling
    nodes, links = material.node_tree.nodes, material.node_tree.links
    for node in list(nodes): nodes.remove(node)
    output = nodes.new("ShaderNodeOutputMaterial"); output.location = (1100, 0)

    diffuse = image_node(nodes, links, images["diffuse"], "diffuse", (-900, 300), uv_maps.get("diffuse"), interpolation) if "diffuse" in images else None
    color_socket = diffuse.outputs['Color'] if diffuse else None
    alpha_socket = diffuse.outputs['Alpha'] if diffuse else None

    light = lighting(nodes, links) if lighting else None
    if "lightmap" in images:
        lightmap = image_node(nodes, links, images["lightmap"], "lightmap", (-900, -450), uv_maps.get("lightmap", "UV_02"))
        light = mix_rgb(nodes, links, 'MULTIPLY', light, lightmap.outputs['Color'], (-450, -350)) if light is not None else lightmap.outputs['Color']
    if light is not None: color_socket = mix_rgb(nodes, links, 'MULTIPLY', color_socket if color_socket is not None else (color or (1.0, 1.0, 1.0, 1.0)), light, (-150, 150))

    if blend in ("ADDITIVE", "SUBTRACT"): surface = None # the pass replaces the surface (see below)
    elif baked:
        surface = nodes.new("ShaderNodeEmission"); surface.location = (350, 150)
        if color_socket is not None: links.new(surface.inputs['Color'], color_socket)
        elif color is not None: surface.inputs['Color'].default_value = color
    else:
        surface = nodes.new("ShaderNodeBsdfPrincipled"); surface.location = (300, 250)
        if color_socket is not None: links.new(surface.inputs['Base Color'], color_socket)
        elif color is not None: surface.inputs['Base Color'].default_value = color
        if 'Specular IOR Level' in surface.inputs and "specular" not in images: surface.inputs['Specular IOR Level'].default_value = 0.0

        if "normal" in images:
            normal = image_node(nodes, links, images["normal"], "normal", (-900, 0), uv_maps.get("normal"), interpolation)
            normal_map = nodes.new("ShaderNodeNormalMap"); normal_map.location = (-450, 0)
            if uv_maps.get("normal"): normal_map.uv_map = uv_maps["normal"]
            links.new(normal_map.inputs['Color'], normal.outputs['Color']); links.new(surface.inputs['Normal'], normal_map.outputs['Normal'])

        if "specular" in images:
            specular = image_node(nodes, links, images["specular"], "specular", (-900, -250), uv_maps.get("specular"), interpolation)
            tint = surface.inputs.get('Specular Tint') or surface.inputs.get('Specular') # 4.x color socket; 3.x scalar
            if tint is not None: links.new(tint, specular.outputs['Color'])
            if gloss_in_specular_alpha: # SR / Defiance _S: gloss in alpha = 1 - roughness
                invert = nodes.new("ShaderNodeInvert"); invert.location = (-450, -300)
                links.new(invert.inputs['Color'], specular.outputs['Alpha']); links.new(surface.inputs['Roughness'], invert.outputs['Color'])

        if "emissive" in images:
            emissive = image_node(nodes, links, images["emissive"], "emissive", (-900, -550), uv_maps.get("emissive"), interpolation)
            socket = surface.inputs.get('Emission Color') or surface.inputs.get('Emission')
            if socket is not None: links.new(socket, emissive.outputs['Color'])
            if 'Emission Strength' in surface.inputs: surface.inputs['Emission Strength'].default_value = 1.0

    final = surface.outputs[0] if surface is not None else None
    if blend in ("ADDITIVE", "SUBTRACT"):
        transparent = nodes.new("ShaderNodeBsdfTransparent"); transparent.location = (650, -100)
        source = color_socket if color_socket is not None else (color or (1.0, 1.0, 1.0, 1.0))
        if blend == "ADDITIVE":
            emission = nodes.new("ShaderNodeEmission"); emission.location = (650, 150)
            if isinstance(source, bpy.types.NodeSocket): links.new(emission.inputs['Color'], source)
            else: emission.inputs['Color'].default_value = source
            add = nodes.new("ShaderNodeAddShader"); add.location = (900, 0)
            links.new(add.inputs[0], transparent.outputs[0]); links.new(add.inputs[1], emission.outputs[0])
            final = add.outputs[0]
        else:
            invert = nodes.new("ShaderNodeInvert"); invert.location = (650, 150)
            if isinstance(source, bpy.types.NodeSocket): links.new(invert.inputs['Color'], source)
            else: invert.inputs['Color'].default_value = source
            links.new(transparent.inputs['Color'], invert.outputs['Color'])
            final = transparent.outputs[0]
    elif blend in ("ALPHA", "CLIP") and alpha_socket is not None:
        factor = alpha_socket
        if blend == "CLIP":
            cut = nodes.new("ShaderNodeMath"); cut.operation = 'GREATER_THAN'; cut.inputs[1].default_value = 0.5; cut.location = (350, -200)
            links.new(cut.inputs[0], alpha_socket); factor = cut.outputs[0]
        transparent = nodes.new("ShaderNodeBsdfTransparent"); transparent.location = (650, -150)
        mix = nodes.new("ShaderNodeMixShader"); mix.location = (900, 0)
        links.new(mix.inputs[0], factor); links.new(mix.inputs[1], transparent.outputs[0]); links.new(mix.inputs[2], final)
        final = mix.outputs[0]
    links.new(output.inputs['Surface'], final)

    set_material_blend_mode(material, {"CLIP": "OPAQUE", "SUBTRACT": "ADDITIVE"}.get(blend, blend))
    if blend == "CLIP" and hasattr(material, "blend_method"): material.blend_method = 'CLIP'
    if viewport_color is not None: material.diffuse_color = viewport_color
    if settings: apply_material_settings(material, **settings)
    return material

def random_viewport_color(seed: str) -> tuple:
    """A stable pastel per name, so submeshes are told apart in Solid view and re-imports keep their colors."""
    rng = random.Random(seed)
    return (rng.uniform(0.4, 1.0), rng.uniform(0.4, 1.0), rng.uniform(0.4, 1.0), 1.0)

# ------------------------------------------------------------------------------------------
# SHADER PASSES (TRM / SRM)
# ------------------------------------------------------------------------------------------

def face_shader_modes(face_count: int, shaders: list) -> tuple[np.ndarray, np.ndarray]:
    """(shader index, blend mode index) per triangle from the shaders' index ranges (INDEX units: / 3 for triangles).
    Triangles no range covers stay on shader 0, opaque."""
    shader_of = np.zeros(face_count, dtype=np.int64)
    mode_of = np.zeros(face_count, dtype=np.int64)
    for shader_index, shader in enumerate(shaders):
        for mode_index, mode in enumerate(BLEND_MODES):
            start, length = shader["ranges"][mode]
            if length:
                shader_of[start // 3:min((start + length) // 3, face_count)] = shader_index
                mode_of[start // 3:min((start + length) // 3, face_count)] = mode_index
    return shader_of, mode_of

def material_label(texture: str, blend_mode: str, shader_type: int = 0, draw_group: int = 0, env_map: str = "") -> str:
    """A readable material name. Only for people: exporters read material.xrm."""
    label = texture or "untextured"
    if blend_mode != "OPAQUE": label += f" {blend_mode.capitalize()}"
    if shader_type == 2 and draw_group: label += f" Group {draw_group}"
    if env_map: label += f" Env {env_map}"
    return label

# ==========================================================================================
# TOMB RAIDER I-V
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# TRM IMPORT
# ------------------------------------------------------------------------------------------

def trm_material(texture: str, mode: str, tex_dir: str, cache: dict, import_textures: bool = True, viewport_colors: bool = False) -> bpy.types.Material:
    """The material for (texture id, blend pass), cached by the caller (a level shares one cache across its models). TRM textures are
    TEX\\<id>.DDS; a TRM's opaque pass ignores texture alpha."""
    key = (texture, mode)
    if key not in cache:
        image = load_image(os.path.join(tex_dir, f"{texture}.DDS")) if import_textures else None
        if import_textures and image is None: print(f"  WARNING: Texture not found: {os.path.join(tex_dir, texture)}.DDS")
        name = material_label(texture, mode)
        cache[key] = build_material(name, images={"diffuse": image} if image else None, blend=mode, settings={"texture": texture, "blend_mode": mode, "maps": {"D"}},
                                    viewport_color=random_viewport_color(name) if viewport_colors else None)
    return cache[key]

def build_trm_object(chunk: dict, name: str, collection: bpy.types.Collection, tex_dir: str, cache: dict, recalculate_normals: bool = False,
                     import_textures: bool = True, viewport_colors: bool = False, armature=None) -> bpy.types.Object:
    """A parsed TRM chunk as a mesh object: material per (texture, pass), `bone_<i>` weights."""
    faces = chunk["faces"]
    _, mode_of = face_shader_modes(len(faces), chunk["shaders"])
    vertex_material = chunk["material_index"]
    textures = chunk["textures"]
    keys = [(textures[min(max(vertex_material[face[0]] - 1, 0), len(textures) - 1)] if textures else "", BLEND_MODES[mode]) for face, mode in zip(faces, mode_of.tolist())]
    slots = list(dict.fromkeys(keys))
    materials = [trm_material(texture, mode, tex_dir, cache, import_textures, viewport_colors) for texture, mode in slots]
    slot_of = {key: index for index, key in enumerate(slots)}
    return build_mesh_object(name, chunk["vertices"], faces, collection=collection, normals=None if recalculate_normals else chunk["normals"],
                             uvs={"UV_01": chunk["uv_map"]}, materials=materials, face_materials=[slot_of[key] for key in keys],
                             weights=(chunk["bone_indices"], chunk["bone_weights"]), armature=armature)


def tr_bones_used(chunk: dict) -> int:
    """1 + the highest `bone_<i>` a TRM vertex is weighted to (0 for an unskinned model)."""
    indices, weights = np.asarray(chunk["bone_indices"]), np.asarray(chunk["bone_weights"])
    used = indices[weights > 0]
    return int(used.max()) + 1 if used.size else 0

def tr_space_root(name: str, collection: bpy.types.Collection, scale: float) -> bpy.types.Object:
    """The `<name>_Root` empty that stands TR's Y-down axes up in Blender and scales them (marked XRM_SPACE_ROOT: exporting from under it
    writes the original coordinates)."""
    root = bpy.data.objects.new(f"{name}_Root", None)
    root.empty_display_type, root.empty_display_size = 'ARROWS', 0.25
    root.rotation_euler = (-math.pi / 2.0, 0.0, 0.0) # raw (x, y down, z) -> Blender (x, z, -y)
    root.scale = (scale, scale, scale)
    root[XRM_SPACE_ROOT] = True
    collection.objects.link(root)
    return root

def import_tr_model(file_path: str, recalculate_normals: bool = False, assign_material_colors: bool = True, import_textures: bool = True,
                    import_head_expressions: bool = False, blender_space: bool = False, scale: float = TR_BLENDER_SCALE,
                    rig_from_level: bool = False, import_animations: bool = False, root_motion: bool = False) -> set[str]:
    """Import a TRM (and, for rigged heads, its face rig and idle animation).

    blender_space     put everything under a root empty that turns TR's Y-down axes Z-up and applies `scale`; the root is marked
                      XRM_SPACE_ROOT so exporting from under it writes the original coordinates
    rig_from_level    find the object in the game's levels (TR_NAMES + <LEVEL>.MAP) and skin the model to its mesh-tree skeleton
                      (bones `bone_<i>`, at the bind layout the TRM is authored in)
    import_animations with that skeleton, every animation of the object as an Action
    root_motion       the root also travels by the animations' speeds"""
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    chunk = TRM(file_path).mesh_data[0]
    name = os.path.splitext(os.path.basename(file_path))[0]
    collection = get_or_create_collection(name)
    tex_dir = os.path.join(os.path.dirname(os.path.dirname(file_path)), "TEX")

    root = tr_space_root(name, collection, scale) if blender_space else None

    arm_obj = None
    if rig_from_level and chunk.get("head_rig"): print("\nNOTE: A rigged head; Its bones are the face rig, not a level skeleton.")
    elif rig_from_level:
        from .level_handler import find_tr_level_moveable # level_handler builds on this module
        found = find_tr_level_moveable(file_path, max(1, tr_bones_used(chunk)))
        if found is None: print(f"\nNOTE: No level in {os.path.join(os.path.dirname(os.path.dirname(file_path)), 'DATA')} has an object drawn by {name}.TRM; Importing it unrigged.")
        else:
            level, moveable, level_path = found
            print("\nGenerating armature bones...")
            print(f"  Level: {os.path.basename(level_path)}")
            print(f"  Object ID: {moveable[0]}")
            print(f"  Joint Count: {moveable[1]}")
            arm_obj, heads = build_rig(level, moveable, collection, f"{name}_Rig", pose_first_frame=False)
            arm_obj["tr_level"] = os.path.basename(level_path)
            print("\nBONE GENERATION SUCCESSFUL!")
            if import_animations:
                print("\nBuilding animations...")
                key_tr_moveable_animations(arm_obj, level, moveable, heads, name, root_motion)

    print("\nBuilding Mesh 1 of 1...")
    print(f"  Mesh Name: {name}")
    obj = build_trm_object(chunk, name, collection, tex_dir, {}, recalculate_normals, import_textures, assign_material_colors, armature=arm_obj)
    if chunk.get("head_rig"):
        if import_head_expressions:
            rig = chunk["head_rig"]
            arm_obj = build_tr_head_rig(rig, collection, obj, name)
            if rig["frames"] > 0:
                key_tr_rig_animation(arm_obj, rig, rig["anim"], rig["start"], f"{name}_IDLE")
                bpy.context.scene.frame_start, bpy.context.scene.frame_end = rig["start"], rig["start"] + rig["frames"] - 1
        else: print("  NOTE: A rigged head; Turn on 'Import Face Rig' to build its armature and face animation.")
    if root is not None: (arm_obj or obj).parent = root
    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ------------------------------------------------------------------------------------------
# LARA: outfit, hands, holsters, head and hair on one skeleton
# ------------------------------------------------------------------------------------------

# The remasters draw Lara from separate models: an outfit (plus hands / holsters) skinned to her 15-bone body, a rigged head whose skin
# bones stand for her body bones (neck and shoulders) plus a face rig, and a hair chain the game simulates from a point on her head.
# Imported one by one they each get a skeleton of their own and don't move together; here they share hers.

LARA_HAIR_HANG = math.radians(-110.0)
"""The hair chain is authored along +Z (her facing); turned about X so it hangs down and back from the head at rest (the game swings it)."""

def tr_lara_part_kind(stem: str) -> str | None:
    """"BODY" (outfits, hands, holsters: skinned to Lara's body), "HEAD" (a rigged Lara head), "HAIR", or None for other models."""
    from .level_handler import tr_trm_owner, LARA_HEADS
    if stem.upper() in LARA_HEADS: return "HEAD"
    return {"HAIR": "HAIR", "LARA": "BODY"}.get(tr_trm_owner(stem.upper()))

def tr_lara_rig_of(obj: bpy.types.Object | None) -> bpy.types.Object | None:
    """The Lara skeleton `obj` is (or hangs under), else None."""
    while obj is not None:
        if obj.type == 'ARMATURE' and obj.get("tr_lara"): return obj
        obj = obj.parent
    return None

def tr_head_body_slots(rig: dict, body_bones: int) -> list[int]:
    """Per head skin bone: the body bone it ends up on when the face rig isn't built (the nearest joint up its links that stands for a body
    bone; Lara's head bone when none does)."""
    from .skeleton_handler import tr_rig_body_joints
    body = tr_rig_body_joints(rig, body_bones)
    slots = []
    for joint in range(rig["num_bones"]):
        seen, current = set(), joint
        while current >= 0 and current not in body and current not in seen:
            seen.add(current)
            current = rig["links"][current]
        slots.append(body.get(current, body_bones - 1))
    return slots

def import_tr_lara(paths: list[str], recalculate_normals: bool = False, assign_material_colors: bool = True, import_textures: bool = True,
                   import_head_expressions: bool = True, blender_space: bool = False, scale: float = TR_BLENDER_SCALE,
                   import_animations: bool = False, root_motion: bool = False, add_head_and_hair: bool = True,
                   target: bpy.types.Object | None = None) -> set[str]:
    """Lara's part TRMs (tr_lara_part_kind) on one skeleton: her body bones from a level, every outfit / hand / holster skinned to it, a head
    whose face rig follows her body (or, without the face rig, skinned straight to her body bones), and hair hanging from her head bone where
    the game attaches it. With an outfit among `paths` and `add_head_and_hair`, the head and hair the game draws with that outfit are added
    when not picked. `target`: an existing Lara skeleton to add the parts to (used when no outfit is picked)."""
    from .level_handler import (find_tr_level_moveable, tr_find_item, tr_lara_outfit_parts, tr_lara_hair_offsets, tr_is_classic_trilogy,
                                LARA_HEAD_BONE)
    paths = list(dict.fromkeys(paths))
    stems = {path: os.path.splitext(os.path.basename(path))[0].upper() for path in paths}
    kinds = {path: tr_lara_part_kind(stems[path]) for path in paths}
    outfit = next((p for p in paths if kinds[p] == "BODY" and stems[p].startswith("OUTFIT_") and not stems[p].startswith("OUTFIT_HANDS")), None)
    print(f"\nIMPORTING LARA: {', '.join(stems[p] for p in paths)}...\n")
    if add_head_and_hair and outfit:
        for stem, kind in zip(tr_lara_outfit_parts(outfit), ("HEAD", "HAIR")):
            if stem is None or any(kinds[p] == kind for p in paths): continue
            found = tr_find_item(outfit, stem)
            if found is None:
                print(f"WARNING: {stem} (drawn with {stems[outfit]}) wasn't found next to it.")
                continue
            print(f"NOTE: {stems[outfit]} is drawn with {stem}; Adding it.")
            paths.append(found)
            stems[found], kinds[found] = stem, kind
    classic_trilogy = tr_is_classic_trilogy(outfit or paths[0])

    if outfit is None and target is not None:
        arm_obj = target
        collection = target.users_collection[0]
        print(f"Adding to '{target.name}'...")
    else:
        name = stems[outfit] if outfit else "LARA"
        found = find_tr_level_moveable(outfit or paths[0], 15, owner="LARA")
        if found is None: return fail_import(f"No level next to {os.path.dirname(paths[0])} carries Lara; Turn off 'Assemble Lara' to import the parts one by one.")
        level, moveable, level_path = found
        collection = get_or_create_collection(name)
        print("\nGenerating armature bones...")
        print(f"  Level: {os.path.basename(level_path)}")
        print(f"  Object ID: {moveable[0]}")
        print(f"  Joint Count: {moveable[1]}")
        arm_obj, heads = build_rig(level, moveable, collection, f"{name}_Rig", pose_first_frame=False)
        arm_obj["tr_level"], arm_obj["tr_lara"] = os.path.basename(level_path), True
        print("\nBONE GENERATION SUCCESSFUL!")
        if import_animations:
            print("\nBuilding animations...")
            key_tr_moveable_animations(arm_obj, level, moveable, heads, name, root_motion)
        if blender_space: arm_obj.parent = tr_space_root(name, collection, scale)

    body_bones = len(arm_obj.data.bones)
    head_bone = arm_obj.data.bones.get(LARA_HEAD_BONE)
    cache: dict = {}
    order = {"BODY": 0, "HEAD": 1, "HAIR": 2}
    parts = sorted((path for path in paths if kinds[path] is not None), key=lambda p: order[kinds[p]])
    for part, path in enumerate(parts):
        stem, kind = stems[path], kinds[path]
        print(f"\nBuilding Mesh {part + 1} of {len(parts)}...")
        print(f"  Mesh Name: {stem}")
        chunk = TRM(path, verbose=False).mesh_data[0]
        print(f"  Vertex Count: {len(chunk['vertices'])}")
        print(f"  Face Count: {len(chunk['faces'])}")
        tex_dir = os.path.join(os.path.dirname(os.path.dirname(path)), "TEX")

        def build(part_chunk: dict, object_name: str, armature) -> bpy.types.Object:
            return build_trm_object(part_chunk, object_name, collection, tex_dir, cache, recalculate_normals, import_textures,
                                    assign_material_colors, armature=armature)

        if kind == "BODY":
            build(chunk, stem, arm_obj)
        elif kind == "HEAD":
            rig = chunk.get("head_rig")
            if rig and import_head_expressions:
                obj = build(chunk, stem, None)
                head_arm = build_tr_head_rig(rig, collection, obj, stem, follow=arm_obj)
                if rig["frames"] > 0: key_tr_rig_animation(head_arm, rig, rig["anim"], rig["start"], f"{stem}_IDLE")
            elif rig:
                slots = tr_head_body_slots(rig, body_bones)
                remapped = dict(chunk, bone_indices=[[slots[b] if 0 <= b < len(slots) else body_bones - 1 for b in row] for row in chunk["bone_indices"]])
                build(remapped, stem, arm_obj)
                print(f"  NOTE: No face rig; Its skin bones were moved onto Lara's body bones {sorted(set(slots))}.")
            else: build(chunk, stem, arm_obj)
        elif kind == "HAIR":
            if head_bone is None: continue
            hair = find_tr_level_moveable(path, max(1, tr_bones_used(chunk)))
            for copy, offset in enumerate(tr_lara_hair_offsets(stem, stems[outfit] if outfit else None, classic_trilogy)):
                label = stem if copy == 0 else f"{stem}_{copy + 1}"
                local = Matrix.Translation(head_bone.head_local + Vector(offset)) @ Matrix.Rotation(LARA_HAIR_HANG, 4, 'X')
                if hair is None:
                    obj = build(chunk, label, None)
                    attach_to_bone(obj, arm_obj, LARA_HEAD_BONE, local)
                    print(f"  NOTE: No level carries the hair object; '{label}' is attached to the head unrigged.")
                    continue
                hair_arm, _ = build_rig(hair[0], hair[1], collection, f"{label}_Rig", pose_first_frame=False)
                hair_arm["tr_level"] = os.path.basename(hair[2])
                build(chunk, label, hair_arm)
                attach_to_bone(hair_arm, arm_obj, LARA_HEAD_BONE, local)
                print(f"  '{label}' hangs from the head at {tuple(int(v) for v in offset)}")
    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ------------------------------------------------------------------------------------------
# TR I-V ANIMATIONS ONTO AN EXISTING SKELETON
# ------------------------------------------------------------------------------------------

def tr_animation_numbers(text: str) -> set[int] | None:
    """"0-20, 38" -> {0..20, 38}; empty -> None (every animation). Raises ValueError on anything else."""
    numbers = set()
    for part in text.replace(";", ",").split(","):
        part = part.strip()
        if not part: continue
        if "-" in part:
            first, last = (int(v) for v in part.split("-", 1))
            numbers.update(range(min(first, last), max(first, last) + 1))
        else: numbers.add(int(part))
    return numbers or None

def tr_rig_bone_count(arm_obj: bpy.types.Object) -> int:
    """How many consecutive bone_<i> bones (from bone_0) the armature has: the mesh-tree joints of a level skeleton."""
    count = 0
    while f"bone_{count}" in arm_obj.data.bones: count += 1
    return count

def import_tr_animations(file_path: str, arm_obj: bpy.types.Object | None, object_name: str = "", root_motion: bool = False,
                         numbers: str = "") -> set[str]:
    """Key an object's animations from a Tomb Raider I-V level onto an existing level skeleton (a .TRM's "Skeleton From Level", an
    assembled Lara, a level entity's rig). `file_path`: a level (the object is `object_name`, a name like LARA / DOG or a number, else the
    one the armature was built for), or a .TRM (its object, from the level its skeleton is taken from). Actions are named
    <OBJECT>_<LEVEL>_ANIM_<k>, so several levels' sets can sit side by side. `numbers`: which animations (tr_animation_numbers)."""
    from .level_handler import read_any_tr_level, find_tr_level_moveable, tr_trm_owner, TR_LEVEL_EXTENSIONS
    from ..data_format_parsers.tr_level import moveable_skeleton
    from ..tr_names import TR_NAMES
    print(f"\nIMPORTING ANIMATIONS: {file_path}...\n")
    if arm_obj is not None and arm_obj.get("tr_follows") and tr_lara_rig_of(arm_obj.parent) is not None:
        arm_obj = tr_lara_rig_of(arm_obj.parent) # a Lara head rig -> Lara
    if arm_obj is None or arm_obj.type != 'ARMATURE' or "bone_0" not in arm_obj.data.bones:
        return fail_import("Select a Tomb Raider skeleton (bone_<i> bones: a .TRM imported with Skeleton From Level, or a level entity's rig).")
    try: only = tr_animation_numbers(numbers)
    except ValueError: return fail_import(f"Animations '{numbers}': use numbers and ranges like 0-20, 38.")
    bone_count = tr_rig_bone_count(arm_obj)
    stem, extension = os.path.splitext(os.path.basename(file_path))
    extension = extension.upper()
    if extension == ".TRM":
        found = find_tr_level_moveable(file_path, bone_count)
        if found is None: return fail_import(f"No level in the game's DATA carries the object {stem.upper()} draws.")
        level, moveable, level_path = found
    elif extension in TR_LEVEL_EXTENSIONS:
        try: level = read_any_tr_level(file_path)
        except (OSError, ValueError, ReadError) as error: return fail_import(f"{os.path.basename(file_path)}: {error}")
        level_path = file_path
        names = [(name or "").upper() for name in TR_NAMES.get(level["game"], [])]
        wanted = object_name.strip().upper()
        if not wanted: object_id = arm_obj.get("tr_object_id")
        elif wanted.isdigit(): object_id = int(wanted)
        else:
            wanted = tr_trm_owner(wanted) or wanted # an outfit / hand / hair model's name -> LARA / HAIR
            object_id = names.index(wanted) if wanted in names else None
        if object_id is None: return fail_import(f"Which object? Type its name (LARA, DOG, ...) or number in Object; {arm_obj.name} doesn't say.")
        moveable = next((m for m in level["moveables"] if m[0] == object_id), None)
        if moveable is None:
            label = names[object_id] if object_id < len(names) and names[object_id] else f"object {object_id}"
            return fail_import(f"{os.path.basename(file_path)} doesn't carry {label}.")
    else: return fail_import(f"{os.path.basename(file_path)}: pick a level (.PHD / .TR2 / .TR4 / .TRC) or a .TRM.")

    names = TR_NAMES.get(level["game"], [])
    label = (names[moveable[0]] if moveable[0] < len(names) and names[moveable[0]] else f"OBJECT_{moveable[0]}").upper()
    if moveable[1] != bone_count: return fail_import(f"{label} has {moveable[1]} joints but {arm_obj.name} has {bone_count} bone_<i> bones: not the same skeleton.")
    level_name = os.path.splitext(os.path.basename(level_path))[0].upper()
    print(f"Level: {os.path.basename(level_path)}")
    print(f"Object: {label}")
    print(f"Armature: {arm_obj.name}")
    print("\nBuilding animations...")
    heads = []
    for node in moveable_skeleton(level, moveable):
        heads.append((heads[node["parent"]] if node["parent"] >= 0 else Vector()) + Vector(node["offset"]))
    actions = key_tr_moveable_animations(arm_obj, level, moveable, heads, f"{label}_{level_name}", root_motion, only)
    if not actions: return fail_import(f"{label} has no animations{f' numbered {numbers}' if numbers.strip() else ''} in {os.path.basename(level_path)}.")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

# ------------------------------------------------------------------------------------------
# TRM EXPORT
# ------------------------------------------------------------------------------------------

def resolve_tr_texture_id(texture: str, report: ExportReport) -> int:
    """TRM textures are numeric DDS ids (512 = TEX\\512.DDS), stored in 16 bits."""
    if texture.isdecimal() and int(texture) <= 0xFFFF: return int(texture)
    report.warn(f"Texture '{texture}' isn't a TRM texture id (a number up to 65535); Writing {TR_FALLBACK_TEXTURE_ID}. Set it in the material's XRM panel.")
    return TR_FALLBACK_TEXTURE_ID

def byte_uvs(uvs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Blender UVs as the formats' U and V bytes (V flipped). Rounded: n / 255 doesn't survive Blender's 32-bit floats exactly, so cutting
    the fraction off would move most imported V's down by one on every round trip."""
    u, v = np.rint(uvs[:, 0] * 255.0).astype(np.int64), np.rint((1.0 - uvs[:, 1]) * 255.0).astype(np.int64)
    return (u % 256).astype(np.uint8), (v % 256).astype(np.uint8)

def pack_trm_vertices(geometry: dict, is_hd_model: bool) -> bytes:
    """Default 24 bytes: pos, normal, material, bones[3], U byte, weights[3], V byte. HD (Challenge Mode update) 30: bones, weights, uv floats."""
    count = len(geometry["positions"])
    uvs = geometry["uvs"].astype(np.float64)
    if is_hd_model:
        dtype = np.dtype([("pos", "<f4", 3), ("normal", "u1", 3), ("material", "u1"), ("bones", "u1", 3), ("weights", "u1", 3), ("uv", "<f4", 2)])
        records = np.zeros(count, dtype)
        records["uv"] = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=1)
    else:
        dtype = np.dtype([("pos", "<f4", 3), ("normal", "u1", 3), ("material", "u1"), ("bones", "u1", 3), ("u", "u1"), ("weights", "u1", 3), ("v", "u1")])
        records = np.zeros(count, dtype)
        records["u"], records["v"] = byte_uvs(uvs)
    records["pos"], records["normal"] = geometry["positions"], pack_unit_vectors(geometry["normals"])
    records["material"] = (geometry["texture_index"] + MATERIAL_INDEX_BASE[GAME_TRX]).astype(np.uint8)
    records["bones"], records["weights"] = geometry["bone_indices"], geometry["bone_weights"]
    return records.tobytes()

def export_tr_model(self, context, file_path: str, reference_trm_path: str, is_head_model: bool = False, is_hd_model: bool = False) -> set[str]:
    """Export every visible mesh, merged, to a TRM: one shader whose three ranges cover the opaque / alpha / additive runs, numeric texture
    ids from the materials' XRM texture. Head models copy the skin rig (and its idle animation) from the reference TRM."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    leave_edit_mode()
    meshes = collect_exportable_meshes(context)
    if not meshes: return report.error("No visible mesh objects found in the scene to export.")

    reference = None # its texture order is kept; a head copies its skin rig
    if reference_trm_path and os.path.exists(reference_trm_path):
        try: reference = TRM(reference_trm_path, verbose=False).mesh_data[0]
        except (ValueError, OSError, ReadError) as error: report.warn(f"The reference TRM is unreadable ({error}); The texture order starts fresh.")

    head_blob = None
    if is_head_model:
        if reference is None: return report.error("A head model needs a readable reference TRM to copy the face rig from.")
        head_blob = reference.get("rig_blob")
        if not head_blob: return report.error("The reference TRM has no face rig. Is it a head model?")

    print(f"Mesh Count: {len(meshes)}")
    print(f"Model Type: {'Head' if is_head_model else 'HD' if is_hd_model else 'Standard'}")
    print("\nCollecting mesh data...")
    geometry = collect_export_geometry(meshes, GAME_TRX, report, texture_order=reference["textures"] if reference else ())
    problem = geometry_limit_error(geometry)
    if problem: return report.error(problem)
    ranges = geometry["chunks"][0]["ranges"]
    print(f"  Vertex Count: {len(geometry['positions'])}")
    print(f"  Face Count: {len(geometry['faces'])}")
    for mode in BLEND_MODES:
        if ranges[mode][1]: print(f"    {mode.capitalize()}: {ranges[mode][1] // 3}")
    print(f"  Texture Count: {len(geometry['textures'])}")

    # Built in memory first: the file may be the reference itself, which a failure halfway through writing would destroy.
    try:
        writer = Writer(None)
        writer.write_bytes(TRM_MAGIC + bytes([TRM_VERSION]))
        writer.uint32(1)
        writer.uint32(0)                    # shader type
        writer.vec4f((0.0, 0.0, 0.0, 0.0))  # shader params
        for mode in BLEND_MODES: writer.uint32(ranges[mode][0]); writer.uint32(ranges[mode][1])
        writer.uint32(len(geometry["textures"]))
        for name in geometry["textures"]: writer.ushort(resolve_tr_texture_id(name, report))
        writer.align(4)
        if head_blob is not None: writer.write_bytes(head_blob) # the game always reads u32 num_bones here
        else: writer.uint32(0)
        writer.uint32(len(geometry["faces"]) * 3)               # index count first (the opposite of SRM)
        writer.uint32(len(geometry["positions"]))
        writer.write_bytes(geometry["faces"][:, ::-1].astype("<u2").tobytes()) # stored reversed
        writer.align(4)
        writer.write_bytes(pack_trm_vertices(geometry, is_hd_model))
        writer.save(file_path)
    except Exception as error:
        traceback.print_exc()
        return report.error(str(error))

    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

# ==========================================================================================
# LEGACY OF KAIN: SOUL REAVER I-II / DEFIANCE REMASTERED (SRM)
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# SRM IMPORT
# ------------------------------------------------------------------------------------------

def srm_material_settings(chunk: dict, shader: dict, texture_index: int, mode: str, game: str) -> dict:
    textures, flags = chunk["textures"], chunk["texture_flags"]
    texture = textures[texture_index] if 0 <= texture_index < len(textures) else ""
    settings = {"texture": texture, "blend_mode": mode, "maps": flag_to_maps(flags[texture_index]) if 0 <= texture_index < len(flags) else {"D", "N", "S"}, "shader_type": shader["type"], "draw_group": shader.get("draw_group", 0)}
    if game == GAME_SR3:
        settings.update(shader_flag=shader["flag"], shader_param=shader["param"], uv_scroll=tuple(shader["uv_scroll"]), env_map=shader["env_map"])
    return settings

def settings_key(settings: dict) -> tuple:
    return tuple(sorted((key, tuple(sorted(value)) if isinstance(value, set) else value) for key, value in settings.items()))

def srm_material(settings: dict, texture_lookup, cache: dict, import_textures: bool, viewport_colors: bool) -> bpy.types.Material:
    """The material for one shader setting (cached per import, so LODs share them). `texture_lookup(stem)` returns the image for
    `<texture>_<D/N/S/E>` (a folder of loose files, or Defiance's bigfilehd.dat; see srm_texture_lookup)."""
    key = settings_key(settings)
    if key in cache: return cache[key]
    images = {}
    if import_textures and settings["texture"]:
        for role, suffix in (("diffuse", "D"), ("normal", "N"), ("specular", "S"), ("emissive", "E")):
            if suffix in settings["maps"]:
                image = texture_lookup(f"{settings['texture']}_{suffix}")
                if image is not None: images[role] = image
                elif suffix == "D": print(f"  WARNING: Texture not found: {settings['texture']}_D")
    name = material_label(settings["texture"], settings["blend_mode"], settings["shader_type"], settings["draw_group"], settings.get("env_map", ""))
    cache[key] = build_material(name, images=images, blend=settings["blend_mode"], gloss_in_specular_alpha=True, settings=settings, viewport_color=random_viewport_color(name) if viewport_colors else None)
    return cache[key]

def build_srm_object(chunk: dict, name: str, collection: bpy.types.Collection, game: str, texture_lookup, cache: dict, recalculate_normals: bool = False,
                     import_textures: bool = True, viewport_colors: bool = False, armature: bpy.types.Object | None = None) -> bpy.types.Object:
    """One SRM chunk (LOD) as a mesh object: a material per distinct shader setting, `bone_<segment>` / `face_<i>` weights."""
    faces = chunk["faces"]
    shader_of, mode_of = face_shader_modes(len(faces), chunk["shaders"])
    first_vertex = np.asarray([face[0] for face in faces], dtype=np.int64)
    vertex_material = np.asarray(chunk["material_index"], dtype=np.int64)

    materials, slot_of, face_materials = [], {}, np.zeros(len(faces), dtype=np.int64)
    for face_index, (shader_index, mode_index) in enumerate(zip(shader_of.tolist(), mode_of.tolist())):
        shader = chunk["shaders"][shader_index] if chunk["shaders"] else {"type": 0, "draw_group": 0, "texture_index": None}
        texture_index = shader["texture_index"] if game == GAME_SR3 and shader["texture_index"] is not None else int(vertex_material[first_vertex[face_index]]) - MATERIAL_INDEX_BASE[game]
        key = (shader_index, mode_index, texture_index)
        if key not in slot_of:
            settings = srm_material_settings(chunk, shader, texture_index, BLEND_MODES[mode_index], game)
            slot_of[key] = len(materials)
            materials.append(srm_material(settings, texture_lookup, cache, import_textures, viewport_colors))
        face_materials[face_index] = slot_of[key]

    # Several shader records can share one setting (Defiance splits runs of the same texture); keep one slot per material.
    unique = list(dict.fromkeys(materials))
    remap = np.asarray([unique.index(material) for material in materials], dtype=np.int64)
    return build_mesh_object(name, chunk["vertices"], faces, collection=collection, normals=None if recalculate_normals else chunk["normals"], uvs={"UV_01": chunk["uv_map"]}, materials=unique, face_materials=remap[face_materials] if len(materials) else None, weights=(chunk["bone_indices"], chunk["bone_weights"]), bone_name=lambda bone, chunk=chunk: srm_bone_name(chunk, bone), armature=armature)

def srm_object_name(file_path: str) -> str:
    """RAZIEL_1.SRM -> raziel (the original object the remastered model replaces)."""
    stem = os.path.basename(file_path).split(".")[0]
    base, _, number = stem.rpartition("_")
    return (base if base and number.isdigit() else stem).lower()

def srm_install(file_path: str, game: str) -> "LoKGame | None":
    """The game install an SRM sits in (walking up to the folder holding BIGFILE.DAT / bigfile.x64.dat), opened on its BIGFILE."""
    archive_name = "bigfile.x64.dat" if game == GAME_SR3 else "BIGFILE.DAT"
    game_dir = walk_up(file_path, lambda folder: find_case_insensitive(folder, archive_name) is not None)
    if game_dir is None: return None
    try: return LoKGame(find_case_insensitive(game_dir, archive_name))
    except (OSError, ValueError, ReadError) as error:
        print(f"WARNING: Could not read {archive_name}: {error}")
        return None

def srm_texture_lookup(file_path: str, game: str, install: "LoKGame | None"):
    """Where an SRM's textures come from: the TEX (Soul Reaver) / TEX_HD (Defiance, extracted) folder beside the model's folder, then the
    install (Soul Reaver TEX\\, Defiance tex_hd/ in bigfilehd.dat or mods\\)."""
    tex_dir = os.path.join(os.path.dirname(os.path.dirname(file_path)), "TEX_HD" if game == GAME_SR3 else "TEX")
    def lookup(stem: str):
        image = load_image(find_texture(tex_dir, stem))
        if image is None and install is not None: image = install.srm_texture(stem)
        return image
    return lookup

def import_sr_model(file_path: str, game: str, import_skeleton: bool = True, import_lods: bool = True, recalculate_normals: bool = False, assign_material_colors: bool = True, import_textures: bool = True) -> set[str]:
    """Import an SRM (every LOD) with one material per distinct shader setting. When the model sits in a game install, its original
    model (same name, read from the BIGFILE) gives the armature its parents (SRMs store none; bone names and rests match it)."""
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    model = SRM(file_path, game, import_lods)
    if not model.mesh_data: return fail_import("No mesh data in the SRM.")

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    collection = get_or_create_collection(base_name)
    install = srm_install(file_path, game)
    try:
        armature = None
        if import_skeleton:
            original = install.read_object(srm_object_name(file_path)) if install is not None else None
            segments = matching_original_segments(model.mesh_data, original.models) if original is not None else None
            armature = build_srm_armature(model.mesh_data, base_name, collection, segments)
            armature["lok_object"] = srm_object_name(file_path)
            if install is not None: armature["lok_game"] = install.game
        lookup, cache = srm_texture_lookup(file_path, game, install), {}

        for i, chunk in enumerate(model.mesh_data):
            print(f"\nBuilding Mesh {i + 1} of {len(model.mesh_data)}...")
            obj = build_srm_object(chunk, f"{base_name}_LOD_{chunk['lod_level']}", collection, game, lookup, cache, recalculate_normals,
                                   import_textures, assign_material_colors, armature)
            print(f"  Mesh Name: {obj.name}")
            print(f"  Material Count: {len(obj.data.materials)}")
    finally:
        if install is not None: install.close()

    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ------------------------------------------------------------------------------------------
# SRM EXPORT
# ------------------------------------------------------------------------------------------

def srm_chunk_key(game: str):
    """Which faces share a shader record. Defiance: every distinct material setting (its buffer names one texture). SR I-II: one per (type,
    draw group): texturing comes from the vertex MaterialIndex, and the game keeps at most 3 chunks."""
    if game == GAME_SR3:
        def key(settings):
            shader_type = settings["shader_type"] if settings["initialized"] else SR3_DEFAULT_TYPE
            return (settings["texture"], settings["blend_mode"], shader_type, settings["draw_group"], settings["shader_flag"], round(settings["shader_param"], 6), tuple(round(v, 6) for v in settings["uv_scroll"]), settings["env_map"])
        return key
    return lambda settings: (settings["shader_type"], settings["draw_group"] if settings["shader_type"] == 2 else 0)

def srm_palette_resolver(chunk: dict | None):
    """Vertex group name -> palette index for one reference LOD: `bone_<segment>` (or the older `seg_<segment>`) through its joints mask,
    `face_<i>` after the joints. Groups of segments the reference doesn't mask resolve to None (the exporter warns about them)."""
    joints = chunk["joints"] if chunk else []
    packed = {segment: index for index, segment in enumerate(joints)}
    face_bones = chunk["num_face_bones"] if chunk else 0
    def resolve(name: str):
        segment = lok_bone_segment(name)
        if segment is not None: return packed.get(segment)
        stem, _, number = name.split(".")[0].partition("_")
        if stem == "face" and number.isdigit() and int(number) < face_bones: return len(joints) + int(number)
        return None
    return resolve

def pack_srm_vertices(geometry: dict, game: str) -> bytes:
    """The vertex block as bytes (SRX_VERTEX / SR3_VERTEX layouts), built with numpy."""
    count = len(geometry["positions"])
    normals, tangents = pack_unit_vectors(geometry["normals"]), pack_unit_vectors(geometry["tangents"])
    material = (geometry["texture_index"] + MATERIAL_INDEX_BASE[game]).astype(np.uint8)
    uvs = geometry["uvs"].astype(np.float64)
    if game == GAME_SR3:
        dtype = np.dtype([("pos", "<f4", 3), ("tangent", "u1", 3), ("flag", "u1"), ("normal", "u1", 3), ("material", "u1"), ("bones", "u1", 4), ("weights", "u1", 4), ("uv", "<f4", 2)])
        records = np.zeros(count, dtype)
        records["uv"] = np.stack([uvs[:, 0], 1.0 - uvs[:, 1]], axis=1)
    else:
        dtype = np.dtype([("pos", "<f4", 3), ("tangent", "u1", 3), ("flag", "u1"), ("normal", "u1", 3), ("material", "u1"), ("bones", "u1", 3), ("u", "u1"), ("weights", "u1", 3), ("v", "u1"), ("runtime", "u1", 4)])
        records = np.zeros(count, dtype)
        records["u"], records["v"] = byte_uvs(uvs)
    assert dtype.itemsize == record_size(SR3_VERTEX if game == GAME_SR3 else SRX_VERTEX)
    records["pos"], records["tangent"], records["normal"], records["material"] = geometry["positions"], tangents, normals, material
    records["flag"] = 2 # Trailing tangent byte: only 0 or 2 in shipped files (likely bitangent sign); 2 is the common value
    records["bones"], records["weights"] = geometry["bone_indices"], geometry["bone_weights"]
    return records.tobytes()

def encode_shader(game: str, shader_type: int, ranges: dict, texture_index: int = 0, draw_group: int = 0, flag: int = 1, uv_scroll=(0.0, 0.0), param: float = 2.0, env_map: str = "") -> bytes:
    """Inverse of lok_srm.decode_shader. SR I-II stores the draw group as params[0]."""
    writer = Writer(None)
    writer.uint32(shader_type)
    if game == SR3: writer.write(SR3_BUFFER, texture_index, flag & 0xFFFFFFFF, uv_scroll[0], uv_scroll[1], param, env_map.encode("ascii", "ignore")[:15], draw_group)
    else: writer.vec4f((float(draw_group), 0.0, 0.0, 0.0))
    writer.write("6I", *[value for mode in MODES for value in ranges.get(mode, (0, 0))])
    return bytes(writer.file)

def write_srm_chunk(writer: Writer, game: str, geometry: dict, skeleton_blob: bytes) -> None:
    textures = geometry["textures"]
    writer.uint32(len(geometry["chunks"]))
    for chunk in geometry["chunks"]:
        s = chunk["settings"]
        if game == GAME_SR3:
            shader_type = s["shader_type"] if s["initialized"] else SR3_DEFAULT_TYPE
            writer.write_bytes(encode_shader(game, shader_type, chunk["ranges"], texture_index=chunk["textures"][0], draw_group=s["draw_group"], flag=s["shader_flag"], uv_scroll=s["uv_scroll"], param=s["shader_param"], env_map=s["env_map"]))
        else: writer.write_bytes(encode_shader(game, s["shader_type"], chunk["ranges"], draw_group=s["draw_group"] if s["shader_type"] == 2 else 0))

    writer.uint32(len(textures))
    for name, maps in zip(textures, geometry["texture_maps"]):
        writer.fixed_string(name, TEXTURE_NAME_LENGTH)
        writer.ubyte(maps_to_flag(maps) or 7)

    writer.write_bytes(skeleton_blob)
    writer.uint32(len(geometry["positions"]))
    writer.uint32(len(geometry["faces"]) * 3) # index count
    writer.write_bytes(pack_srm_vertices(geometry, game))
    faces = geometry["faces"][:, ::-1] if FACE_WINDING_REVERSED[game] else geometry["faces"]
    writer.write_bytes(faces.astype("<u2").tobytes())

def export_sr_model(self, context, file_path: str, reference_srm_path: str, game: str, export_lods: bool = True) -> set[str]:
    """Export the scene to an SRM. SR I-II merges every visible mesh into one chunk; Defiance writes each as its own LOD (ordered by the
    `_LOD_<n>` suffix). The skeleton block (bind offsets, joints mask, face bones) is copied from the reference's matching LOD."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    leave_edit_mode()
    if not os.path.exists(reference_srm_path): return report.error(f"The reference SRM doesn't exist: {reference_srm_path}")
    try: reference = SRM(reference_srm_path, game, verbose=False).mesh_data
    except Exception as error: return report.error(f"Could not read the reference SRM: {error}")

    is_defiance = game == GAME_SR3
    meshes = collect_exportable_meshes(context, sort_by_lod=is_defiance)
    if not meshes: return report.error("No visible mesh objects found in the scene to export.")
    groups = [[obj] for obj in meshes][:None if export_lods else 1] if is_defiance else [meshes]

    print(f"Mesh Count: {len(groups)}")
    chunks = []
    for lod, group in enumerate(groups):
        print(f"\nCollecting Mesh {lod + 1} of {len(groups)}...")
        print(f"  Objects: {', '.join(obj.name for obj in group)}")
        ref = reference[min(lod, len(reference) - 1)]
        geometry = collect_export_geometry(group, game, report, srm_chunk_key(game), bone_resolver=srm_palette_resolver(ref), texture_order=ref["textures"])
        if not len(geometry["positions"]):
            report.warn(f"{', '.join(obj.name for obj in group)}: no faces, left out.")
            continue
        problem = geometry_limit_error(geometry)
        if problem: return report.error(problem)
        print(f"  Vertex Count: {len(geometry['positions'])}")
        print(f"  Face Count: {len(geometry['faces'])}")
        print(f"  Texture Count: {len(geometry['textures'])}")
        print(f"  Shader Count: {len(geometry['chunks'])}")
        for k, chunk in enumerate(geometry["chunks"]):
            s = chunk["settings"]
            faces = ", ".join(f"{run[1] // 3} {mode.capitalize()}" for mode, run in chunk["ranges"].items() if run[1])
            texture = f" | Texture: {geometry['textures'][chunk['textures'][0]]}" if is_defiance else ""
            print(f"    Shader {k + 1}: (Type: {s['shader_type']} | Draw Group: {s['draw_group']}{texture} | Faces: {faces})")
        if not is_defiance and len(geometry["chunks"]) > 3: report.warn(f"{len(geometry['chunks'])} shaders: Soul Reaver keeps at most 3. Use fewer (shader type, draw group) combinations.")
        for name in geometry["textures"]:
            if len(name) > TEXTURE_NAME_LENGTH: report.warn(f"Texture '{name}' is longer than {TEXTURE_NAME_LENGTH} characters and is cut short. Set a shorter one in the material's XRM panel.")
        chunks.append((geometry, ref["skeleton_blob"]))

    if not chunks: return report.error("Every mesh was empty; there is nothing to export.")

    # Built in memory first: the file may be the reference itself, which a failure halfway through writing would destroy.
    try:
        writer = Writer(None)
        writer.write_bytes(SRM_MAGIC + bytes([SRM_VERSION[game]]))
        if is_defiance:
            writer.uint32(len(chunks))
            writer.vec4f(compute_bounding_sphere([obj for group in groups for obj in group]))
        for geometry, blob in chunks: write_srm_chunk(writer, game, geometry, blob)
        writer.save(file_path)
    except Exception as error:
        traceback.print_exc()
        return report.error(str(error))

    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time)

# ==========================================================================================
# LEGACY OF KAIN: ORIGINAL GAME DATA
# ==========================================================================================

# The original games' objects as the remasters still ship them (lok_pcm.py, lok_drm.py), read through lok_bigfile.GameFiles from either
# an extracted tree of loose files or a BIGFILE plus a name, never one in place of the other:
#   Soul Reaver     \kain2\object\<name>\<name>.pcm; texture pages from TEXTURES.BIG / MOVIES.BIG / BONUS.BIG in the install
#   Soul Reaver 2   PCEnglish\<name>.drm + <name>.vrm
#   Defiance        PCEnglish\<name>.x64.drm + <name>.x64.vrm; intro names from \SR3\PCEnglish\objectlist.txt
# Geometry stays in raw game units, Z up, in the files' own winding (counter-clockwise from the front, already Blender's: the vertex
# normals agree with it on 77-94% of corners and floors face +Z). Vertex normals come from the engine's fixed table (lok_pcm.LOK_NORMALS).
# Every segment becomes a `bone_<segment>` bone (skeleton_handler), the names the remastered SRMs use too.
#
# The remaster's own data (LoKGame.hd_*, srm*): Soul Reaver I-II read loose files from the install (TEX\, AREA\TEX_HD.MAP, OBJECT\<NAME>_1.SRM);
# Defiance reads bigfilehd.dat (tex.map, tex_hd/<name>.dds, object/<name>_1.srm), a DefianceRMLoader mods\ file winning over the archive.


# ------------------------------------------------------------------------------------------
# GAME FILES
# ------------------------------------------------------------------------------------------

def lok_game_of(path: str) -> str | None:
    """The game a picked LOOSE file belongs to (.pcm Soul Reaver; .drm by its DRM version). BIGFILEs say it themselves (GameFiles)."""
    if is_bigfile(path): return None
    lower = path.lower()
    if lower.endswith(".pcm"): return SR1
    if lower.endswith(".drm"):
        try:
            with open(path, "rb") as f: version = Reader(f.read(4)).uint32()
        except OSError: return DEFIANCE if lower.endswith(".x64.drm") else SR2
        return DEFIANCE if version == DEFIANCE_DRM_VERSION else SR2
    return None

class LoKGame:
    """Everything one Legacy of Kain import reads, each piece loaded once: the original files (GameFiles: loose tree or BIGFILE), their
    textures, and the remaster's HD textures and models. `picked` is the file chosen in the browser; `game` is needed only for a loose
    file whose extension doesn't say it."""

    def __init__(self, picked: str, game: str | None = None):
        self.files = GameFiles(picked, game or lok_game_of(picked))
        self.game = self.files.game
        self.tag = LOK_TAGS.get(self.game, "LOK")
        self.defiance = self.game == DEFIANCE
        self.objects, self.vrms = {}, {}
        self.sr1_pages = None
        self.hd_names = None
        self.sr1_hd = None

    def close(self): self.files.close()

    # -- original data ---------------------------------------------------------------------

    def object_path(self, name: str) -> str: return sr1_object_path(name) if self.game == SR1 else drm_path(name, self.defiance)

    def parse_object(self, data: bytes, name: str):
        if self.game == SR1: return SR1Object(data, name)
        return DefianceObject(data, name) if self.defiance else SR2Object(data, name)

    def read_object(self, name: str):
        """A parsed original object by name (None when the source doesn't have it or it doesn't parse)."""
        name = name.lower()
        if name not in self.objects:
            parsed = None
            data = self.files.read(self.object_path(name))
            if data is not None:
                try: parsed = self.parse_object(data, name)
                except (ValueError, IndexError, KeyError, ReadError) as error: print(f"  WARNING: Could not read the object {name}: {error}")
            self.objects[name] = parsed
        return self.objects[name]

    def page_textures(self) -> SR1Textures:
        if self.sr1_pages is None:
            self.sr1_pages = SR1Textures(self.files.game_dir)
            if not any(self.sr1_pages.archives): print(f"  WARNING: No TEXTURES.BIG in {self.files.game_dir}; Importing untextured.")
        return self.sr1_pages

    def vrm_images(self, name: str, vrm: bytes | None = None) -> dict:
        """Soul Reaver 2 / Defiance: a .drm's textures (its .vrm) as {image id: Image}."""
        name = name.lower()
        if name not in self.vrms:
            if vrm is None: vrm = self.files.read(vrm_path(name, self.defiance))
            if vrm is None: print(f"  WARNING: No {name}.vrm found; {name} is untextured.")
            self.vrms[name] = vrm_images(read_vrm(vrm), f"{self.tag}_{name}") if vrm else {}
        return self.vrms[name]

    # -- remaster data ---------------------------------------------------------------------

    def remaster_bytes(self, soul_reaver_path: str, defiance_name: str) -> bytes | None:
        """A file of the remaster's: Soul Reaver I-II loose under the install, Defiance from bigfilehd.dat (mods\\ first)."""
        if self.defiance: return self.files.read_defiance_hd(defiance_name)
        path = self.files.remaster_file(soul_reaver_path)
        if not path: return None
        with open(path, "rb") as f: return f.read()

    def hd_image(self, soul_reaver_path: str, defiance_name: str, name: str) -> bpy.types.Image | None:
        """An HD texture (DDS) as an image: loaded from the install (Soul Reaver), unpacked from bigfilehd.dat (Defiance)."""
        image = bpy.data.images.get(name)
        if image is not None: return image
        if self.defiance: return image_from_file_bytes(name, self.files.read_defiance_hd(defiance_name))
        image = load_image(self.files.remaster_file(soul_reaver_path))
        if image is not None: image.name = name
        return image

    def srm_texture(self, stem: str) -> bpy.types.Image | None:
        """A remastered model's texture `<texture>_<D/N/S/E>`: TEX\\<stem>.DDS (Soul Reaver), tex_hd/<stem>.dds (Defiance)."""
        return self.hd_image(f"TEX\\{stem}.DDS", f"tex_hd/{stem.lower()}.dds", f"{self.tag}_{stem}")

    def srm(self, name: str) -> SRM | None:
        """The remastered model of object `name` (OBJECT\\<NAME>_1.SRM / object/<name>_1.srm), LOD 0 only, or None."""
        data = self.remaster_bytes(f"OBJECT\\{name.upper()}_1.SRM", f"object/{name.lower()}_1.srm")
        if data is None: return None
        try: return SRM(f"{name}_1.srm", GAME_SR3 if self.defiance else GAME_SRX, False, data=data, verbose=False)
        except (ValueError, IndexError, ReadError) as error:
            print(f"  WARNING: Could not read {name}_1.srm: {error}")
            return None

# ------------------------------------------------------------------------------------------
# TEXTURES / MATERIALS
# ------------------------------------------------------------------------------------------

def sr1_page_image(textures: SR1Textures, page: int) -> bpy.types.Image | None:
    """A Soul Reaver texture page as a packed Blender image (pixels flipped to Blender's bottom-up rows)."""
    name = f"SR1_page_{page}"
    image = bpy.data.images.get(name)
    if image is not None: return image
    rgba = textures.page_rgba(page)
    if rgba is None: return None
    pixels = np.frombuffer(rgba, dtype=np.uint8).reshape(SR1_PAGE_SIZE, SR1_PAGE_SIZE, 4)[::-1].astype(np.float32) / 255.0
    image = bpy.data.images.new(name, SR1_PAGE_SIZE, SR1_PAGE_SIZE, alpha=True)
    image.pixels.foreach_set(pixels.ravel())
    image.pack()
    return image

def vrm_images(images: list[dict], prefix: str) -> dict[int, bpy.types.Image]:
    """VRM images as packed Blender images, keyed by image id (compressed ones go through a DDS wrapper, like CHR textures)."""
    from .aod_handler import aod_image_from_embedded # aod_handler imports this module: resolved at call time
    out = {}
    for image in images:
        fmt = {VRM_DXT1: "DXT1", VRM_DXT5: "DXT5", VRM_BGRA8: "A8R8G8B8"}.get(image["format"])
        if fmt is None: continue
        name = f"{prefix}_{image['id']}"
        out[image["id"]] = bpy.data.images.get(name) or aod_image_from_embedded(name, {"width": image["width"], "height": image["height"], "format": fmt, "data": image["data"]})
    return out

def build_page_material(name: str, image, light_scale: float = 1.0, baked: bool | None = None) -> bpy.types.Material:
    """Texture x vertex color ("Col") x light_scale, alpha-tested (Soul Reaver: texels without the A1R5G5B5 alpha bit are transparent).
    Terrain (light_scale 2: PSX-style vertex colors, 128 = neutral) is baked, emitted as the game's color; objects are lit by Blender.
    Shared by name across imports."""
    material = bpy.data.materials.get(name)
    if material is not None: return material
    interpolation = ('Closest' if image.size[0] <= 256 else 'Linear') if image is not None else 'Closest'
    return build_material(name, images={"diffuse": image} if image is not None else None, blend="CLIP", baked=(light_scale != 1.0) if baked is None else baked, lighting=vertex_color_light("Col", light_scale), interpolation=interpolation)

# ------------------------------------------------------------------------------------------
# MESHES
# ------------------------------------------------------------------------------------------

def build_lok_mesh(name: str, vertices: list, faces: list, corner_uvs: np.ndarray, keys: list, material_of, corner_colors: np.ndarray | None = None,
                   normals: list | None = None) -> tuple[bpy.types.Mesh, list[int]]:
    """Triangles in the files' winding with per-corner UVs (F x 3 x 2, Blender convention), a material key per face (`material_of(key)`
    builds each distinct one) and optional per-corner RGB(A) "Col". A triangle on the same three vertices as an earlier one (double-
    sided cloth, capes) gets its own copies of them, since Blender merges such faces. Returns the mesh and, per Blender vertex, its source."""
    slots = list(dict.fromkeys(keys))
    if corner_colors is None: corner_colors = np.ones((len(faces), 3, 4), dtype=np.float32)
    mesh, source = build_mesh(name, vertices, [tuple(face["indices"]) for face in faces], normals=normals,
                              corner_uvs={"UV_01": np.asarray(corner_uvs, dtype=np.float32).reshape(-1, 2)},
                              corner_colors={"Col": np.asarray(corner_colors, dtype=np.float32).reshape(len(faces) * 3, -1)},
                              materials=[material_of(key) for key in slots], face_materials=[slots.index(k) for k in keys], duplicate_faces="split")
    return mesh, source.tolist()

def sr1_page_uv(u: int, v: int) -> tuple[float, float]:
    return ((u + 0.5) / SR1_PAGE_SIZE, 1.0 - (v + 0.5) / SR1_PAGE_SIZE)

def build_sr1_mesh(name: str, vertices: list, faces: list, lok: LoKGame, material_prefix: str, vertex_colors: list | None = None, light_scale: float = 1.0, normals: list | None = None, baked: bool | None = None) -> tuple[bpy.types.Mesh, list[int]]:
    """Soul Reaver triangles with {page, uvs} or a flat color per face, textured from the archives' pages."""
    uv = np.zeros((len(faces), 3, 2), dtype=np.float32)
    colors = np.ones((len(faces), 3, 4), dtype=np.float32)
    keys = []
    for i, face in enumerate(faces):
        if vertex_colors is not None:
            for k, v in enumerate(face["indices"]):
                if v < len(vertex_colors): colors[i, k, :3] = [c / 255.0 for c in vertex_colors[v]]
        if "uvs" in face:
            for k, (u, v) in enumerate(face["uvs"]): uv[i, k] = sr1_page_uv(u, v)
            keys.append(face["page"])
        else:
            if vertex_colors is None:
                c = face.get("color", 0xFFFFFF)
                colors[i, :, :3] = ((c & 255) / 255.0, ((c >> 8) & 255) / 255.0, ((c >> 16) & 255) / 255.0)
            keys.append(None)
    textures = lok.page_textures()
    def material_of(key):
        if key is None: return build_page_material(f"{material_prefix}_untextured", None, light_scale, baked)
        return build_page_material(f"{material_prefix}_page_{key}", sr1_page_image(textures, key), light_scale, baked)
    return build_lok_mesh(name, vertices, faces, uv, keys, material_of, colors, normals)

def build_drm_mesh(name: str, vertices: list, uvs: list, faces: list, images: dict, material_prefix: str, flip_v: bool = False, vertex_colors: list | None = None, light_scale: float = 1.0, normals: list | None = None, baked: bool | None = None) -> tuple[bpy.types.Mesh, list[int]]:
    """Soul Reaver 2 / Defiance triangles with per-vertex UVs and a per-face texture id (`images`: {id: Image}). Environment-mapped faces
    (their UVs are generated, see lok_drm.ENV_MAPPED_UV) get their own `_env` material so they can be told apart."""
    corner_uv = np.array([uvs[v] if v < len(uvs) else (0.0, 0.0) for face in faces for v in face["indices"]], dtype=np.float32).reshape(-1, 3, 2)
    if flip_v: corner_uv[..., 1] = 1.0 - corner_uv[..., 1]
    colors = None
    if vertex_colors is not None:
        colors = np.array([vertex_colors[v] if v < len(vertex_colors) else (255, 255, 255) for face in faces for v in face["indices"]], dtype=np.float32).reshape(-1, 3, 3) / 255.0
    def material_of(key):
        texture, env = key
        return build_page_material(f"{material_prefix}_tex_{texture}{'_env' if env else ''}", images.get(texture), light_scale, baked)
    keys = [(face["texture"], face.get("env_mapped", False)) for face in faces]
    return build_lok_mesh(name, vertices, faces, corner_uv, keys, material_of, colors, normals)

def build_lok_model_mesh(name: str, model: dict, lok: LoKGame, object_name: str) -> tuple[bpy.types.Mesh, list[int]]:
    """One model of an original object, with the game's vertex normals. Soul Reaver 2 / Defiance model UVs run top-down on their VRM
    image, so V is flipped for Blender."""
    prefix = f"{lok.tag}_{object_name}"
    if lok.game == SR1: return build_sr1_mesh(name, model["vertices"], model["faces"], lok, prefix, normals=model["normals"])
    return build_drm_mesh(name, model["vertices"], model["uvs"], model["faces"], lok.vrm_images(object_name), prefix, True, normals=model["normals"])

# ------------------------------------------------------------------------------------------
# OBJECT IMPORT
# ------------------------------------------------------------------------------------------

def import_lok_object(file_path: str, object_name: str = "", game: str | None = None, import_skeleton: bool = True, import_animations: bool = False, root_motion: bool = False) -> set[str]:
    """An original object: the picked loose file (.pcm / .drm / .x64.drm), or `object_name` from a picked BIGFILE. Every model with
    faces becomes a mesh; with `import_skeleton`, each gets an armature of `bone_<segment>` bones and rigid weights, and with
    `import_animations` the object's animations become Actions on the first armature they fit."""
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    lok = LoKGame(file_path, game)
    try:
        data, name = lok.files.read_picked(object_name, lok.object_path)
        if data is None: return fail_import(f"{object_name or file_path} wasn't found in {os.path.basename(file_path)}.")
        print("Parsing model data...\n")
        parsed = lok.parse_object(data, name)
        label = parsed.name or name
        print(f"Object Name: {label}")
        print(f"Mesh Count: {len(parsed.models)}")
        collection = bpy.data.collections.new(label); bpy.context.scene.collection.children.link(collection)
        animations = parsed.animations if import_skeleton and import_animations else []
        for m, model in enumerate(parsed.models):
            print(f"\nBuilding Mesh {m + 1} of {len(parsed.models)}...")
            if not model["faces"]:
                print("  NOTE: No faces, left out.")
                continue
            model_label = f"{label}_{m}" if len(parsed.models) > 1 else label
            print(f"  Mesh Name: {model_label}")
            print(f"  Vertex Count: {len(model['vertices'])}")
            print(f"  Face Count: {len(model['faces'])}")
            print(f"  Segment Count: {len(model['segments'])}")
            if model.get("virtual_segments"): print(f"  Virtual Segment Count: {len(model['virtual_segments'])}")
            mesh, source = build_lok_model_mesh(model_label, model, lok, name)
            mesh_obj = bpy.data.objects.new(model_label, mesh)
            collection.objects.link(mesh_obj)
            mesh_obj["lok_game"], mesh_obj["lok_object"], mesh_obj["lok_model"] = lok.game, label, m
            if import_skeleton and model["segments"]:
                print("  Generating armature bones...")
                arm_obj = build_lok_segment_armature(f"{model_label}_Armature", model["segments"], collection)
                arm_obj["lok_game"], arm_obj["lok_object"], arm_obj["lok_model"] = lok.game, name, m
                print("  Inserting model weights...")
                bind_lok_segments(mesh_obj, arm_obj, model["vertex_segment"], source)
                if animations and any(a.get("segment_count") == len(model["segments"]) for a in animations):
                    print("\nBuilding animations...")
                    actions = key_lok_animations(arm_obj, model["segments"], animations, label, root_motion)
                    print(f"Animation Count: {len(actions)}")
                    animations = []
    finally: lok.close()
    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

def import_sr1_object(file_path: str, object_name: str = "", import_skeleton: bool = True, import_animations: bool = False, root_motion: bool = False) -> set[str]:
    return import_lok_object(file_path, object_name, SR1, import_skeleton, import_animations, root_motion)

def import_sr2_object(file_path: str, object_name: str = "", import_skeleton: bool = True, import_animations: bool = False, root_motion: bool = False) -> set[str]:
    """Soul Reaver 2 or Defiance (the DRM version / the BIGFILE says which)."""
    return import_lok_object(file_path, object_name, None, import_skeleton, import_animations, root_motion)

def import_lok_animations(file_path: str, arm_obj: bpy.types.Object, object_name: str = "", root_motion: bool = False, name_filter: str = "") -> set[str]:
    """Key an original object's animations onto an existing bone_<segment> armature (an original object's, or a remastered SRM's: they
    share bone names and rests). The object comes from the picked loose file, or from a picked BIGFILE by name (default: the object
    the armature was imported from)."""
    print(f"\nIMPORTING ANIMATIONS: {file_path}...\n")
    if arm_obj is None or arm_obj.type != 'ARMATURE' or not any(lok_bone_segment(bone.name) is not None for bone in arm_obj.data.bones):
        return fail_import("Select a Legacy of Kain armature (bone_<segment> bones) first.")
    lok = LoKGame(file_path)
    try:
        object_name = object_name or str(arm_obj.get("lok_object", ""))
        data, name = lok.files.read_picked(object_name, lok.object_path)
        if data is None: return fail_import(f"{object_name or file_path} wasn't found in {os.path.basename(file_path)}.")
        try: parsed = lok.parse_object(data, name)
        except (ValueError, IndexError, KeyError, ReadError) as error: return fail_import(f"{name}: {error}")
    finally: lok.close()
    print(f"Object Name: {parsed.name or name}")
    print(f"Armature: {arm_obj.name}")
    highest = max(lok_bone_segment(bone.name) or 0 for bone in arm_obj.data.bones)
    model = next((m for m in parsed.models if len(m["segments"]) > highest), None)
    if model is None: return fail_import(f"{name}'s models have fewer segments than {arm_obj.name} has bones.")
    print("\nBuilding animations...")
    actions = key_lok_animations(arm_obj, model["segments"], read_object_animations(parsed, len(model["segments"])), parsed.name or name, root_motion, name_filter)
    if not actions: return fail_import(f"{name} has no animations{f' with {name_filter} in their name' if name_filter else ''} for {arm_obj.name}.")
    print(f"Animation Count: {len(actions)}")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}
