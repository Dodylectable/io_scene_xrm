# ==========================================================================================
#   ANGEL OF DARKNESS HANDLER: .CHR / .MAP / .TMT / .MSH / .GMX
#       Everything Blender-side for Tomb Raider: Angel of Darkness and its remaster:
#       building imported models and levels into the scene, and writing models back out.
#
#       The format layer it sits on is split by concern:
#           aod_common.py : constants, name hash, hierarchy decode, quantisers, path rules
#           aod_chr.py    : the model parser (also used to read an export REFERENCE)
#           aod_map.py    : the texture name list
#           aod_tmt.py    : morph targets
#           aod_msh.py    : the remaster's static meshes / rooms (geometry blocks)
#           aod_gmx.py    : levels (the GMX WAD, HD replacement names)
#           aod_rmx.py    : a level's rooms and nodes
#           aod_zone.py   : a level's zone modules (materials, meshes, mesh groups, geometry)
#
#       What makes AoD different and why it isn't in model_handler.py:
#         - Positions are int16 fractions of a 2048-unit radius around a BONE ANCHOR so
#           geometry only makes sense relative to the skeleton it was authored against;
#         - geometry comes in two flavours: one dual-weighted skin block, plus N rigged
#           blocks that each follow a single bone;
#         - the renderer is strip-based, and submesh runs address a shared 16-bit index
#           buffer;
#         - textures are named in a companion .MAP the engine reads from Game/AREA, not
#           from the model itself.
#
#       EXPORT STRATEGY: everything is authored from the scene: the skeleton from the
#       armature's AoD data, the geometry, the materials and the texture list. A reference
#       .CHR is only needed for an armature without that data; otherwise it's optional, and
#       seeds the materials, the block order and the skin of a scene without one.
#
#       CREDIT: The name hash and the bone hierarchy decode come from Nakamichi680's TRAODAE research: https://github.com/Nakamichi680/TRAODAE
# ==========================================================================================

import bpy, bmesh, math, os, tempfile, time, traceback, types, numpy as np
from collections import defaultdict
from mathutils import Matrix, Quaternion, Vector

from ..data_format_parsers.aod_chr import CHR
from ..data_format_parsers.aod_tmt import TMT, TMT_RECORD, read_aod_tmt_hash
from ..data_format_parsers.aod_msh import MSH, msh_weapon_texture_slots, msh_synthetic_flags, MSH_VERSION, MSH_HEADER_SIZE, MSH_SYNTHETIC_MATERIALS, MSH_PRIMITIVE_TRIANGLE_LIST
from ..data_format_parsers.aod_map import read_aod_map_names, check_aod_hd_dds, estimate_aod_tile_usage, aod_levels_using_model
from ..data_format_parsers.aod_gmx import AoDLevel, aod_hd_mesh_file_name, aod_hd_room_file_name, GMXArchive
from ..data_format_parsers.aod_rmx import read_actor_db, AOD_NODE_TYPE_NAMES, NODE_OBJECT, NODE_LIGHT, NODE_CHARLOC, NODE_TRIGGER, NODE_WAYPOINT, NODE_ACTOR, NODE_WATER, NODE_EMITTER, NODE_CAMERA, NODE_SCENERY
from ..data_format_parsers.aod_zone import aod_material_blend, BLEND_NAMES, BLEND_COPY, BLEND_ALPHA, BLEND_ADD, BLEND_CUT, BLEND_SUB, BLEND_COPY_DOUBLE
from ..data_format_parsers.aod_cal import read_cal, read_cal_tracks, read_cal_parent_tracks, read_cal_root_motion, mirror_tracks, CAL_VERSION, CAL_BONE_NO_TRACK

from ..aod_common import AOD_BLOCK_ATTACHED, AOD_BONE_BIND_TRANSLATION_OFFSET, AOD_BONE_NAME_LEN, AOD_BONE_STRIDE, AOD_DEFAULT_MAT_FLAGS, AOD_HD_PRELOADED_MAPS, AOD_HD_TILE_MIPS, AOD_HD_TILE_SIZE, AOD_HD_TILE_USABLE, AOD_INDEX_CEILING, AOD_MAP_NAME_LEN, AOD_MATERIAL_MAX_TEXTURES, AOD_MAX_RUN_TRIS, AOD_NO_TEXTURE, AOD_RUN_MAX_INDICES, AOD_MAP_ENTRY_SIZE, AOD_TMT_MAGIC, AOD_TMT_HEADER_SIZE, AOD_TMT_UNKNOWN, AOD_TEXTURE_ALIGN, AoDFaceType, aod_area_map_path, aod_game_root, aod_texture_dir, compute_aod_abs_translations, compute_aod_stack_flags, get_hash_value, aod_object_hash, aod_block_object_name, normalize_aod_texture_name, pack_aod_position, pack_aod_uv, pack_aod_weight, pack_snorm_byte, resolve_aod_map_path, resolve_aod_output_map_paths
from ..utilities import export_matrix, collapse_outliner_after_import, collect_exportable_meshes, get_attached_skeleton, get_or_create_collection, loop_normals, world_positions, ExportReport, fail_import, leave_edit_mode
from ..io import Reader, Writer, ReadError, record_size
from ..xrm_ui import suffix_role, strip_role_suffix, material_settings, ROLE_TO_MAP, AOD_BONE_FLAG_COLLISION, assign_node_action
from .model_handler import build_mesh, build_mesh_object, build_material, vertex_color_light, load_image, random_viewport_color
from .skeleton_handler import build_armature, child_tail
from .animation_handler import write_action, write_object_rotation_keys

AOD_TEXTURE_ROLES = ("diffuse", "specular", "normal")
"""What a material's texture slots hold, in order (a 4th slot is spare). Embedded textures have no name to read a role from."""

AOD_MAP_LETTERS = (("diffuse", "D"), ("specular", "S"), ("normal", "N"))
"""A CHR material's texture slots in order, with the panel's texture map letter and .MAP suffix of each."""

AOD_BONE_ABSOLUTE_BIND_OFFSET = 80 + 64
"""Offset inside a bone entry of absoluteBind (right after bindPose; then preTransform / postTransform, all zero in every shipped file:
runtime scratch)."""

AOD_BONE_MOVED_TOLERANCE = 1e-3
"""A rest-pose bone head this far (game units) from its reference bind counts as moved and gets its bind rewritten on export."""

AOD_CORNER_NORMAL_TOLERANCE = 0.01
"""Corners of one vertex whose normals are this close (and whose UVs match) export as one vertex: about one step of the byte the file
stores a normal component in (1/127), so merging them changes nothing visible. Blender keeps imported normals in a slightly lossy form
and an untouched vertex's corners come back a little apart; rounding them instead split the corners that straddled a rounding step
(LARA_FACE 5968 -> 5999 vertices), and a block whose vertex count changes no longer fits the shipped .TMTs (the cutscene ones included)."""

AOD_CORNER_UV_TOLERANCE = 1e-5
"""Corners of one vertex whose UVs are this close count as the same UV (a seam's two sides are much further apart)."""

AOD_DEGENERATE_AREA = 1e-8
"""A triangle this small has no direction, so Blender can't hold a normal on its corners and returns an arbitrary one."""

AOD_UNRELIABLE_NORMAL_LENGTH = 0.9
"""Blender's corner normals are unit length except where it couldn't hold the imported one (thin slivers as well as zero-area
triangles), where it returns a shorter, arbitrary vector (0.08 - 0.78 in the shipped blocks). Such a corner, or one on a zero-area
triangle, takes the normal of its vertex's other corners (same UV) instead of splitting the vertex: LARA_GLASSES, LARA_SHARD and
LARA_FLAK_CLOTH_S have some."""

MSH_VERTEX_DTYPE = np.dtype([("position", "<f4", 3), ("uv_1", "<f4", 2), ("uv_2", "<f4", 2), ("normal", "u1", 3), ("tangent", "u1", 3),
                             ("bitangent", "u1", 3), ("color", "u1", 3)])

MSH_RUN = "3Ii3IBBH8f"
"""Run record: nprimitive (1), nindices, iindices, imaterial, itexture_bump (0), imin, imax, type, clipped, id, bbox min xyzw, bbox max xyzw."""

AOD_LEVEL_DEFAULT_SCALE = 1.0 / 400.0
"""Lara's skeleton is ~700 units tall (LARA_HD.CHR head joint at z = 660)."""

AOD_LIGHT_SCALE = 2.0
"""Game shading multiplies by this. The remaster's room shader is diffuse * vertex color * lightmap with no overbright, which reads
far too dark once Blender displays it (vertex colors average ~0.4, lightmaps ~0.4); 2x is the classic modulate-2x look. Exposed as the
'Light Scale' value node in every material."""

AOD_BLEND = {BLEND_COPY: "OPAQUE", BLEND_COPY_DOUBLE: "OPAQUE", BLEND_CUT: "CLIP", BLEND_ALPHA: "ALPHA", BLEND_ADD: "ADDITIVE", BLEND_SUB: "SUBTRACT"}

# ==========================================================================================
# CHARACTERS (.CHR / .MAP / .TMT) AND STATIC MESHES (.MSH): IMPORT
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# IMPORT - SKELETON
# ------------------------------------------------------------------------------------------

def build_aod_skeleton(model: CHR, collection: bpy.types.Collection) -> bpy.types.Object:
    """The armature from the CHR's flat bone array.

    Bones sit at their ABSOLUTE bind translations (accumulated down the hierarchy in the parser) because that is the space every vertex in
    the file is anchored in. Tails point at the first child so the rig is readable; a childless bone gets a stub tail. Every bone keeps its
    game data (flags, collision sphere, bind rotation and correction) in `bone.xrm_aod` and the header in `armature.xrm_aod`, which is what
    the exporter writes the skeleton from. The attachment nodes (eyes, props) become Empties (build_aod_attachment_nodes)."""
    heads, parents = model.abs_translations, model.bone_parents
    bones = [{"name": bone.get("name", f"bone_{i}"), "head": heads[i], "tail": child_tail(heads, parents, i, (0.0, 5.0, 0.0)),
              "parent": parents[i] if i != 0 else -1} for i, bone in enumerate(model.skeleton)]
    arm_obj = build_armature("Armature", collection, bones)
    arm_obj["aod_chr"] = os.path.splitext(os.path.basename(model.model_file))[0].upper() if getattr(model, "model_file", None) else ""
    arm_obj["aod_chr_path"] = os.path.abspath(model.model_file) if getattr(model, "model_file", None) else "" # morph-only export's default reference
    aod_skeleton_to_props(arm_obj, model)
    aod_bone_data_from_chr(arm_obj, model)
    model.log("\nGenerating armature bones...")
    model.log(f"  Bone Count: {len(bones)}")
    model.log("\nBONE GENERATION SUCCESSFUL!")
    return arm_obj

def aod_bone_data_from_chr(arm_obj: bpy.types.Object, model: CHR) -> int:
    """Fill the armature's AoD bone data (Bone > Angel of Darkness) and header (Armature > Angel of Darkness) from a CHR, by bone name.
    The bind correction is the file's inverse bind times the accumulated bind (identity unless the character was authored at another
    pose). Returns how many bones matched."""
    skeleton = arm_obj.data.xrm_aod
    skeleton.enabled, skeleton.skeleton_flags = True, model.skeleton_flags
    skeleton.chains.clear()
    bone_names = {bone["id"]: bone["name"] for bone in model.skeleton}
    for parent_id in model.chain_parents:
        skeleton.chains.add().bone = bone_names.get(parent_id, "")

    locals_ = [np.array(bone["bind_pose"], dtype=np.float64) for bone in model.skeleton]
    worlds = aod_bind_worlds(locals_, [int(p) if i else -1 for i, p in enumerate(model.bone_parents)])
    matched = 0
    for i, bone in enumerate(model.skeleton):
        target = arm_obj.data.bones.get(bone["name"])
        if target is None: continue
        data = target.xrm_aod
        data.order = i
        data.set_flag_bits(int(bone["flags"]))
        if bone["flags"] & AOD_BONE_FLAG_COLLISION:
            data.sphere_origin, data.sphere_radius = bone["sphere"]["origin"][:3], bone["sphere"]["radius"]
        data.bind_rotation = [float(v) for row in locals_[i][:3, :3] for v in row]
        data.bind_correction = [float(v) for v in (np.array(bone["absolute_bind"], dtype=np.float64) @ worlds[i]).ravel()]
        matched += 1
    return matched

def aod_node_pivot(node: dict, worlds: list) -> Vector:
    """Where an attachment node turns, in model space: the game poses a node as rotation about its pivot, then the bind offset and the
    translation, on top of its parent bone, so the pivot lands at (pivot + bind offset + translation) x the parent's bind (row vectors)."""
    point = np.append(np.add(np.add(node["pivot"], node["bind_offset"]), node["translation"]), 1.0)
    parent = node["parent"]
    if 0 <= parent < len(worlds): point = point @ worlds[parent]
    return Vector(point[:3])

def build_aod_attachment_nodes(model: CHR, arm_obj: bpy.types.Object, collection: bpy.types.Collection) -> list[bpy.types.Object | None]:
    """One Empty per attachment node (Lara's eyes, props), named after the node, parented to its chain's bone and placed on the node's
    pivot, so turning the Empty turns whatever it carries the way the game does. The node's data lives in `object.xrm_aod_node`. Returns
    the Empties in node order (None for a node whose bone isn't on the armature)."""
    locals_ = [np.array(bone["bind_pose"], dtype=np.float64) for bone in model.skeleton]
    worlds = aod_bind_worlds(locals_, [int(p) if i else -1 for i, p in enumerate(model.bone_parents)])
    chain_order = defaultdict(int)
    empties = []
    for node in model.attachments:
        parent = node["parent"]
        bone = arm_obj.data.bones.get(model.skeleton[parent]["name"]) if 0 <= parent < len(model.skeleton) else None
        if bone is None:
            model.log(f"WARNING: The attachment node {node['name']} hangs off a bone (ID {node['parent_id']:08X}) that isn't in the skeleton; Skipping it.")
            empties.append(None)
            continue
        empty = bpy.data.objects.new(node["name"], None)
        empty.empty_display_type, empty.empty_display_size = 'SPHERE', 4.0
        collection.objects.link(empty)
        empty.parent, empty.parent_type, empty.parent_bone = arm_obj, 'BONE', bone.name
        empty.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))).inverted() # the Empty's location is armature space
        empty.rotation_mode = 'QUATERNION'
        pivot = aod_node_pivot(node, worlds)
        empty.location = pivot

        data = empty.xrm_aod_node
        data.enabled, data.chain, data.order, data.stack_flags = True, node["chain"], chain_order[node["chain"]], node["flags"]
        chain_order[node["chain"]] += 1
        data.pivot, data.scale_pivot, data.bind_offset, data.offset = node["pivot"], node["scale_pivot"], node["bind_offset"], node["offset"]
        data.pre_rotation = [float(v) for row in node["matrix"] for v in row]
        data.rotation, data.translation, data.scale = node["rotation"], node["translation"], node["scale"]
        data.rest_location = pivot
        empties.append(empty)
    if model.attachments:
        model.log("\nGenerating attachment nodes...")
        for empty in empties:
            if empty is not None: model.log(f"  {empty.name}")
    return empties

def aod_skeleton_to_props(arm_obj: bpy.types.Object, model: CHR) -> None:
    """Keep the CHR's bone table on the armature (names in file order, flags, parents, bind and inverse absolute bind matrices as stored:
    row-major, row vectors) so animations can be applied later without the CHR. The exporter also uses it to write unmoved bones' binds
    back bit for bit."""
    table = aod_skeleton_from_chr(model)
    arm_obj["aod_bone_names"], arm_obj["aod_bone_flags"], arm_obj["aod_bone_parents"] = table["names"], table["flags"], table["parents"]
    arm_obj["aod_bind_local"], arm_obj["aod_bind_inverse"] = table["bind_local"], table["bind_inverse"]
    arm_obj["aod_attachment_names"] = [node["name"] for node in table["attachments"]]
    arm_obj["aod_attachment_ids"] = [f"{node['id']:08X}" for node in table["attachments"]] # name hashes exceed int properties
    arm_obj["aod_attachment_parents"] = [node["parent"] for node in table["attachments"]]

# ------------------------------------------------------------------------------------------
# IMPORT: GEOMETRY
# ------------------------------------------------------------------------------------------

def process_aod_face_data(indices: list[int], submesh_runs: list[dict], vertex_offset: int = 0) -> tuple[list[tuple], list[int]]:
    """Decode a block's shared index buffer into triangles, following each run's primitive type.

    Returns (faces, per-face material index). Winding is flipped on the way out because the game stores the opposite order to Blender's.

    Degenerate triangles are dropped rather than emitted: strips stitch their sub-strips together with repeated vertices and Blender refuses zero-area polygons anyway.
    Point and line primitives never appear in the shipped models so they're counted and skipped rather than silently pretending to be geometry."""
    faces, material_indices = [], []
    skipped_primitives = 0

    for run in submesh_runs:
        offset       = run.get("indices_start", 0)
        count        = run.get("face_count", 0)
        face_type    = run.get("face_type", AoDFaceType.TRIANGLE_STRIP)
        material_idx = run.get("material_index", 0)

        run_indices = indices[offset:offset + count]
        if not run_indices: continue

        if face_type in (AoDFaceType.POINT_LIST, AoDFaceType.LINE_LIST, AoDFaceType.LINE_STRIP):
            skipped_primitives += 1
            continue

        if face_type == AoDFaceType.TRIANGLE_LIST:
            for i in range(0, len(run_indices) - 2, 3):
                v1, v2, v3 = run_indices[i], run_indices[i + 1], run_indices[i + 2]
                faces.append((v1 + vertex_offset, v3 + vertex_offset, v2 + vertex_offset))
                material_indices.append(material_idx)

        elif face_type == AoDFaceType.TRIANGLE_STRIP:
            for i in range(len(run_indices) - 2):
                v1, v2, v3 = run_indices[i], run_indices[i + 1], run_indices[i + 2]
                if v1 == v2 or v2 == v3 or v1 == v3: continue # Degenerate stitch

                # Strips alternate winding every step, so the flip alternates with them.
                if i % 2 == 0: faces.append((v1 + vertex_offset, v3 + vertex_offset, v2 + vertex_offset))
                else:          faces.append((v1 + vertex_offset, v2 + vertex_offset, v3 + vertex_offset))
                material_indices.append(material_idx)

        elif face_type == AoDFaceType.TRIANGLE_FAN:
            center = run_indices[0] + vertex_offset
            for i in range(1, len(run_indices) - 1):
                v2, v3 = run_indices[i] + vertex_offset, run_indices[i + 1] + vertex_offset
                if center == v2 or v2 == v3 or center == v3: continue

                faces.append((center, v3, v2))
                material_indices.append(material_idx)

    if skipped_primitives: print(f"  NOTE: Skipped {skipped_primitives} point / line run(s); There's no Blender geometry to build from them.")
    return faces, material_indices

def build_aod_meshes(model: CHR, arm_obj: bpy.types.Object, collection: bpy.types.Collection, materials: "AoDMaterials",
                     recalculate_normals: bool = False, nodes: list | None = None) -> list[bpy.types.Object]:
    """Build every block of the model, skinned to the armature. Returns the created objects. A block that follows an attachment node (an eye)
    is parented to the node's Empty from `nodes` instead of being weighted, and keeps its model-space position.

    Each object keeps its block's hash in `aod_hash` and is named `Mesh_<NAME>` / `Skin_<NAME>` when the hash's original name is known
    (AOD_NAMES), else `Mesh_<hash>` / `Skin_<id>`. The exporter and .TMT import reuse `aod_hash` while the object keeps that name; a renamed
    object (or one without the property) gets its hash from the name (hex after the prefix, else the hash of the name), see aod_object_hash. Repeated triangles are KEPT (a .TMT addresses
    the block's vertices by index, so the vertex count has to stay the file's)."""
    anchors = np.asarray(model.abs_translations, dtype=np.float32).reshape(-1, 3)
    bone_names = [bone.get("name", f"bone_{i}") for i, bone in enumerate(model.skeleton)]
    nodes = nodes or []
    created = []
    total = sum(1 for skin in model.mesh1 if skin.get("vertex_count", 0)) + sum(1 for rigged in model.mesh2 if rigged.get("vertices"))

    def anchored(positions, bones) -> np.ndarray:
        """Positions are stored relative to their bone's anchor (an attachment node or unknown bone anchors at the origin)."""
        bones = np.asarray(bones, dtype=np.int64)
        offset = np.zeros((len(bones), 3), dtype=np.float32)
        valid = (bones >= 0) & (bones < len(anchors))
        offset[valid] = anchors[bones[valid]]
        return np.asarray(positions, dtype=np.float32).reshape(-1, 3)[:len(bones)] + offset

    def padded(values, count: int, width: int, fill) -> np.ndarray:
        out = np.tile(np.asarray(fill, dtype=np.float32), (count, 1))
        given = np.asarray(values[:count], dtype=np.float32).reshape(-1, width)
        out[:len(given)] = given
        return out

    def create_object(name, positions, normals, uvs, faces, face_materials, bone_indices, bone_weights, block_hash=None, node=None):
        model.log(f"\nBuilding Mesh {len(created) + 1} of {total}...")
        model.log(f"  Mesh Name: {name}")
        slots = list(dict.fromkeys(face_materials))
        slot_of = {index: slot for slot, index in enumerate(slots)}
        obj = build_mesh_object(name, positions, faces, collection=collection, normals=None if recalculate_normals else normals,
                                uvs={"UV_01": uvs}, materials=[materials.get(index) for index in slots],
                                face_materials=[slot_of[index] for index in face_materials], weights=None if node is not None else (bone_indices, bone_weights, 1.0),
                                bone_name=lambda b: bone_names[b] if 0 <= b < len(bone_names) else f"bone_{b}", armature=None if node is not None else arm_obj)
        if node is not None:
            obj.parent = node
            obj.matrix_parent_inverse = Matrix.Translation(node.location).inverted() # the node's rest frame is armature space moved to its pivot
        if isinstance(block_hash, int): obj["aod_hash"] = f"{block_hash:08X}" # reused while the object keeps this name; a rename re-hashes it
        created.append(obj)
        return obj

    # MESH1, the dual-weighted skin: each vertex stores one position per influencing bone, each anchored to its own bone, so the rest
    # position is the weighted blend of the two, exactly what the engine's skinning computes.
    for skin in model.mesh1:
        count = skin.get("vertex_count", 0)
        if count == 0: continue
        skin_id = skin.get("skin_id", 0)
        pairs = np.asarray(skin["bone_indices"], dtype=np.int64).reshape(-1, 2)[:count]
        weight = np.asarray(skin["bone_weights"], dtype=np.float32)[:count, None]
        positions = anchored(skin["primary_vertices"], pairs[:, 0]) * weight + anchored(skin["secondary_vertices"], pairs[:, 1]) * (1.0 - weight)
        normals = (np.asarray(skin["primary_normals"], dtype=np.float32)[:count] * weight
                   + np.asarray(skin["secondary_normals"], dtype=np.float32)[:count] * (1.0 - weight))
        weights = np.concatenate([weight, 1.0 - weight], axis=1)
        faces, face_materials = process_aod_face_data(skin.get("faces", []), skin.get("submeshes", []))
        create_object(aod_block_object_name("Skin_", skin_id) if isinstance(skin_id, int) else f"Skin_{skin_id}", positions, normals,
                      padded(skin["uv_map"], count, 2, (0.0, 0.0)), faces, face_materials, pairs.tolist(), weights.tolist(), skin_id)

    # MESH2, rigged submeshes: one bone each, or (attached) an attachment node, in model space. aod_block_order keeps the file's block order.
    for block_order, rigged in enumerate(model.mesh2):
        raw = rigged.get("vertices", [])
        if not raw: continue
        mesh_hash, bone, count = rigged.get("mesh_id", 0), rigged.get("parent_bone", 0), len(raw)
        node_index, node = rigged.get("anim_bone", -1), None
        if rigged.get("flags", 0) & AOD_BLOCK_ATTACHED and 0 <= node_index < len(model.attachments):
            bone, node = -1, nodes[node_index] if node_index < len(nodes) else None
        faces, face_materials = process_aod_face_data(rigged.get("faces", []), rigged.get("submesh_runs", []))
        obj = create_object(aod_block_object_name("Mesh_", mesh_hash) if isinstance(mesh_hash, int) else f"Mesh_{mesh_hash}", anchored(raw, [bone] * count),
                            padded(rigged.get("normals", []), count, 3, (0.0, 0.0, 1.0)), padded(rigged.get("uv_map", []), count, 2, (0.0, 0.0)),
                            faces, face_materials, [[max(bone, 0)]] * count, [[1.0]] * count, mesh_hash, node)
        obj["aod_block_order"] = block_order

    return created

# ------------------------------------------------------------------------------------------
# IMPORT: TEXTURES
# ------------------------------------------------------------------------------------------
# Two very different sources behind one entry point:

#   REMASTER: The CHR carries 1x1 stubs. The real textures are .DDS files in Game/TEX (named by Game/AREA/<model>.MAP) and a material's texture indices are slots in it.
#   ORIGINAL: The pixel data is embedded in the CHR itself (DXT1/3/5 or D3DFMT_A8R8G8B8).
#
# Which one applies is decided by the FILE CONTENT (Does the embedded block hold real pixels, is there an AREA .MAP) rather than by the filename so a renamed or in-progress custom model still resolves correctly.

def build_dds_header(width: int, height: int, texture_format: str) -> bytes:
    """Build a minimal 128-byte DDS prefix for a single 2D surface with no mipmaps.

    Supports the FourCC variants DXT1/DXT3/DXT5 and uncompressed 32-bit BGRA. This is the least Blender's DDS loader will accept; Claiming mipmaps or extra surfaces we don't have would only make it reject the file."""
    flags = 0x1 | 0x2 | 0x4 | 0x1000 # CAPS | HEIGHT | WIDTH | PIXELFORMAT

    if texture_format in ('DXT1', 'DXT3', 'DXT5'):
        block_bytes = 8 if texture_format == 'DXT1' else 16
        pitch    = max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * block_bytes
        flags   |= 0x80000 # LINEARSIZE
        pf_flags = 0x4     # DDPF_FOURCC
        fourcc   = texture_format.encode('ascii')
        rgb_bits = 0
        r_mask = g_mask = b_mask = a_mask = 0
    else:
        pitch    = width * 4 # Bytes per scanline
        flags   |= 0x8       # PITCH
        pf_flags = 0x41      # DDPF_RGB | DDPF_ALPHAPIXELS
        fourcc   = b'\x00' * 4
        rgb_bits = 32
        # A B, G, R, A byte stream packs into the DWORD 0xAARRGGBB on a little-endian machine.
        r_mask, g_mask, b_mask, a_mask = 0x00FF0000, 0x0000FF00, 0x000000FF, 0xFF000000

    header = Writer(None)
    header.write_bytes(b'DDS ')
    header.write('7I', 124, flags, height, width, pitch, 0, 0) # size, flags, h, w, pitch, depth, mips
    header.write_bytes(b'\x00' * 44)                           # 11 reserved DWORDs
    header.vec2ui((32, pf_flags))                              # DDS_PIXELFORMAT.dwSize, flags
    header.write_bytes(fourcc)
    header.write('5I', rgb_bits, r_mask, g_mask, b_mask, a_mask)
    header.vec4ui((0x1000, 0, 0, 0))                           # DDSCAPS_TEXTURE, caps2/3/4
    header.uint32(0)                                           # reserved2

    return bytes(header.file)

def aod_image_from_embedded(name: str, embedded: dict) -> bpy.types.Image | None:
    """Build a Blender Image from an embedded CHR texture (original game only).

    Compressed payloads get a DDS header wrapped around them and go through Blender's loader; Uncompressed ones are decoded here.
    Either way the result is PACKED into the .blend so the imported scene stays portable and the temp file can go away immediately."""
    width, height = embedded["width"], embedded["height"]
    texture_format = (embedded["format"] or "A8R8G8B8").upper()
    raw = embedded["data"]

    if width == 0 or height == 0 or not raw:
        print(f"  WARNING: The embedded texture '{name}' is empty, skipping it.")
        return None

    # Reuse a cached image of matching size rather than duplicating pixel data.
    existing = bpy.data.images.get(name)
    if existing and existing.size[0] == width and existing.size[1] == height: return existing

    # ---------- COMPRESSED (DXT1/3/5) ----------
    if texture_format in ('DXT1', 'DXT3', 'DXT5'):
        block_bytes = 8 if texture_format == 'DXT1' else 16
        expected    = max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * block_bytes

        if len(raw) < expected:
            print(f"  WARNING: The {texture_format} texture '{name}' is truncated ({len(raw)} of {expected} bytes), skipping it.")
            return None

        blob = build_dds_header(width, height, texture_format) + raw[:expected]

        # Blender's image API won't take DDS bytes in memory so round-trip a temp file and pack() the result after which the file on disk is no longer needed.
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.dds', delete=False) as temp_file:
                temp_file.write(blob)
                temp_path = temp_file.name

            image = bpy.data.images.load(temp_path, check_existing=False)
            image.name = name
            image.pack()
            return image

        except Exception as e:
            print(f"  WARNING: Could not decode the {texture_format} texture '{name}': {e}")
            return None

        finally:
            if temp_path and os.path.exists(temp_path):
                try: os.unlink(temp_path)
                except OSError: pass

    # ---------- UNCOMPRESSED ----------
    expected = width * height * 4
    if len(raw) < expected:
        print(f"  WARNING: The embedded texture '{name}' is truncated ({len(raw)} of {expected} bytes), skipping it.")
        return None

    image = bpy.data.images.new(name, width=width, height=height, alpha=True)
    pixels = np.frombuffer(raw[:expected], dtype=np.uint8).reshape((height, width, 4))

    if texture_format in ('A8R8G8B8', 'X8R8G8B8'): pixels = pixels[:, :, [2, 1, 0, 3]] # D3D stores these as (B, G, R, A) in memory
    elif texture_format not in ('RGBA', ''): print(f"  WARNING: Unhandled uncompressed format '{texture_format}' for '{name}', assuming RGBA.")

    pixels = np.flipud(pixels) # Blender's origin is bottom-left; game textures are top-down
    image.pixels.foreach_set((pixels.astype(np.float32) / 255.0).ravel())
    image.pack()
    image.update()
    return image

class AoDMaterials:
    """The CHR's material table as Blender materials, made on first use and shared by every block of one import.

    Each is named `<model>_mat_<index>` (readable only: the exporter reads `material.xrm`, source_model + source_index, to re-emit the
    reference slot) and keeps the CHR's render flags in xrm.aod_flags. Image nodes are tagged with their slot's role, so swapping an image
    keeps it in its .MAP slot whatever the file is called."""

    def __init__(self, file_path: str, model: CHR, import_textures: bool, viewport_colors: bool):
        self.model = model
        self.base_name = os.path.splitext(os.path.basename(file_path))[0]
        self.viewport_colors = viewport_colors
        self.tex_dir = aod_texture_dir(file_path)
        self.cache: dict[int, bpy.types.Material] = {}
        self.map_names: list[str] = []

        # Content first, file name second: real embedded pixels mean the original game, an AREA .MAP the remaster; '_HD' only breaks a tie.
        map_path = aod_area_map_path(file_path)
        self.is_remaster = not model.has_embedded_pixels and (os.path.exists(map_path) or "_HD" in self.base_name.upper())
        model.log("\nBuilding materials...")
        model.log(f"  Game: {'Remastered' if self.is_remaster else 'Original'}")

        # The .MAP names always go into the material panels (the exporters read nothing else); images only load when asked for.
        self.textured = False
        self.load_images = import_textures
        if self.is_remaster:
            self.map_names = read_aod_map_names(map_path) or []
            if not self.map_names: model.log(f"  WARNING: No .MAP at {map_path}; The materials get no texture names.")
            else:
                model.log(f"  Texture Count: {len(self.map_names)} ({os.path.basename(map_path)})")
                self.textured = True
                if import_textures and not os.path.isdir(self.tex_dir):
                    model.log(f"  WARNING: No TEX folder at {self.tex_dir}; The materials stay untextured.")
                    self.load_images = False
        elif not import_textures: pass
        elif not model.embedded_textures: model.log("  WARNING: No embedded textures; The materials stay untextured.")
        else: self.textured = True

    def texture(self, texture_index: int, slot: int) -> tuple | None:
        """(.MAP name or None, role, image or None) behind one of a material's texture indices."""
        if self.is_remaster:
            if not 0 <= texture_index < len(self.map_names):
                self.model.log(f"  WARNING: Texture {texture_index} is past the end of the .MAP ({len(self.map_names)} entries).")
                return None
            name = self.map_names[texture_index]
            image = load_image(os.path.join(self.tex_dir, f"{name}.DDS")) if self.load_images else None
            if image is None and self.load_images: self.model.log(f"  WARNING: Texture not found: {os.path.join(self.tex_dir, name)}.DDS")
            # The slot is the role (the game binds diffuse, specular, normal in that order), whatever the name's suffix says.
            return name, AOD_TEXTURE_ROLES[slot] if slot < len(AOD_TEXTURE_ROLES) else suffix_role(name), image
        if not 0 <= texture_index < len(self.model.embedded_textures):
            self.model.log(f"  WARNING: Texture {texture_index} is past the end of the embedded textures ({len(self.model.embedded_textures)}).")
            return None
        image = aod_image_from_embedded(f"{self.base_name}_tex_{texture_index}", self.model.embedded_textures[texture_index])
        return None, AOD_TEXTURE_ROLES[slot] if slot < len(AOD_TEXTURE_ROLES) else None, image

    def get(self, index: int) -> bpy.types.Material:
        material = self.cache.get(index)
        if material is None: material = self.cache[index] = self.build(index)
        return material

    def build(self, index: int) -> bpy.types.Material:
        name = f"{self.base_name}_mat_{index}"
        entry = self.model.materials[index] if 0 <= index < len(self.model.materials) else {"flags": -1, "texture_indices": []}
        images, names = {}, {}
        for slot, texture_index in enumerate(entry["texture_indices"] if self.textured else ()):
            if texture_index >= 0x80000000: continue # unused slot (a remaster CHR has dozens)
            resolved = self.texture(texture_index, slot)
            if resolved is None: continue
            texture_name, role, image = resolved
            if role is None and slot == 0: role = "diffuse"
            if role is None or role in names:
                self.model.log(f"  WARNING: Texture '{texture_name}' has no recognised role suffix; Leaving it off '{name}'.")
                continue
            names[role], images[role] = texture_name, image

        # The panel's texture is the diffuse's base, and each map's .MAP name field gets the file's entry (a shared normal / specular
        # included), so the export writes the same names back. Texture and maps come first: setting them fills the fields with
        # <texture>_<letter>, which the file's own names then replace.
        first = names.get("diffuse") or next((name for name in names.values() if name), None)
        texture = strip_role_suffix(first) if first else None
        settings = {"aod_flags": entry["flags"], "source_index": index, "source_model": self.base_name, "texture": texture}
        if names: settings["maps"] = {ROLE_TO_MAP[role] for role in names}
        for role in AOD_TEXTURE_ROLES:
            if names.get(role): settings[f"aod_{role}_name"] = names[role]
        # Alpha-tested: hair, lashes and straps cut out with the diffuse alpha.
        return build_material(name, images=images, blend="CLIP", settings=settings, viewport_color=random_viewport_color(name) if self.viewport_colors else None)

# ------------------------------------------------------------------------------------------
# IMPORT - ENTRY POINTS
# ------------------------------------------------------------------------------------------

def build_aod_character(file_path: str, collection: bpy.types.Collection, recalculate_normals: bool = False, assign_material_colors: bool = True,
                        import_textures: bool = True, verbose: bool = True) -> bpy.types.Object | None:
    """A .CHR's armature and meshes in `collection` (which must be in the view layer). Returns the armature, None without a skeleton.
    verbose: off for the characters of a level, whose prints would bury the level's own."""
    model = CHR(file_path, verbose=verbose)
    if not model.skeleton: return None
    armature = build_aod_skeleton(model, collection)
    nodes = build_aod_attachment_nodes(model, armature, collection)
    materials = AoDMaterials(file_path, model, import_textures, assign_material_colors)
    build_aod_meshes(model, armature, collection, materials, recalculate_normals, nodes)
    model.log(f"\nMaterial Count: {len(materials.cache)}")
    return armature

def import_aod_model(file_path: str, recalculate_normals: bool = False, assign_material_colors: bool = True, import_textures: bool = True):
    """Import a .CHR (original or remastered) and build it in Blender."""
    print(f"\nIMPORTING MODEL: {file_path}...\n")
    collection = get_or_create_collection(os.path.splitext(os.path.basename(file_path))[0])
    if build_aod_character(file_path, collection, recalculate_normals, assign_material_colors, import_textures) is None:
        return fail_import(f"No skeleton data in {os.path.basename(file_path)}.")
    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ------------------------------------------------------------------------------------------
# IMPORT: ANIMATIONS (.CAL, on their own or inside a level / cutscene .GMX)
# ------------------------------------------------------------------------------------------

def aod_row_matrix(values, index: int) -> Matrix:
    """Bone `index`'s 4x4 from a flat row-major, row-vector table, in column form."""
    rows = values[16 * index:16 * index + 16]
    return Matrix((rows[0:4], rows[4:8], rows[8:12], rows[12:16])).transposed()

def aod_skeleton_from_chr(model: CHR) -> dict:
    """A CHR's bone table (names in file order, flags, parents, bind and inverse absolute bind matrices as stored: row-major, row vectors)."""
    return {"chr": os.path.splitext(os.path.basename(model.model_file))[0].upper() if getattr(model, "model_file", None) else "",
            "names": [bone.get("name", f"bone_{i}") for i, bone in enumerate(model.skeleton)],
            "flags": [int(bone["flags"]) for bone in model.skeleton],
            "parents": [int(p) if i else -1 for i, p in enumerate(model.bone_parents)],
            "bind_local": [float(v) for bone in model.skeleton for row in bone["bind_pose"] for v in row],
            "bind_inverse": [float(v) for bone in model.skeleton for row in bone["absolute_bind"] for v in row],
            "attachments": [{"name": node["name"], "id": node["id"], "parent": node["parent"]} for node in model.attachments]}

def aod_char_dirs(file_path: str) -> list[str]:
    """The DATA\\CHAR folder near an animation source (a level / cutscene .GMX or a loose .CAL): the first one found going up."""
    folder = os.path.dirname(os.path.abspath(file_path))
    for _ in range(4):
        for candidate in (os.path.join(folder, "CHAR"), os.path.join(folder, "DATA", "CHAR")):
            if os.path.isdir(candidate): return [candidate]
        folder = os.path.dirname(folder)
    return []

def aod_skeleton_table(arm_obj: bpy.types.Object, file_path: str = "") -> dict | None:
    """The bone table animations are decoded against. Armatures imported since 2026-11-11 carry it (aod_skeleton_to_props); for older or
    hand-made ones it comes from the game's DATA\\CHAR: the armature's `aod_chr` if set, else the CHR sharing the most bone names with it
    (HD first). Keys only reach bones whose names the armature has, so a partial or renamed rig takes what matches."""
    if "aod_bone_flags" in arm_obj:
        attachments = [{"name": name, "id": int(node_id, 16), "parent": parent} for name, node_id, parent
                       in zip(arm_obj.get("aod_attachment_names", []), arm_obj.get("aod_attachment_ids", []), arm_obj.get("aod_attachment_parents", []))]
        return {"chr": str(arm_obj.get("aod_chr", "")), "names": list(arm_obj["aod_bone_names"]), "flags": list(arm_obj["aod_bone_flags"]),
                "parents": list(arm_obj["aod_bone_parents"]), "bind_local": list(arm_obj["aod_bind_local"]),
                "bind_inverse": list(arm_obj["aod_bind_inverse"]), "attachments": attachments}
    bone_names = {bone.name for bone in arm_obj.data.bones}
    wanted = str(arm_obj.get("aod_chr", "")).upper()
    best, best_key = None, None
    for char_dir in aod_char_dirs(file_path):
        for entry in sorted(os.listdir(char_dir)):
            stem, extension = os.path.splitext(entry)
            if extension.upper() != ".CHR": continue
            try: model = CHR(os.path.join(char_dir, entry), decode_geometry=False, verbose=False)
            except Exception: continue
            names = [bone.get("name", "") for bone in model.skeleton]
            shared = len(bone_names.intersection(names))
            # ties (outfits share Lara's 62 bones) go to the CHR with exactly the armature's bone count, then the shortest name (LARA_HD
            # over LARAC1_HD), so the matching .CAL is found by name
            key = (stem.upper() == wanted, shared, stem.upper().endswith("_HD"), -abs(len(names) - len(bone_names)), -len(stem))
            if shared and (best_key is None or key > best_key): best, best_key = model, key
    if best is None or (not best_key[0] and best_key[1] < max(1, len(bone_names) // 2)): return None
    table = aod_skeleton_from_chr(best)
    print(f"Bone Table: {table['chr']}.CHR ({best_key[1]} of the armature's {len(bone_names)} bones match)")
    return table

def aod_tracked_bones(skeleton: dict) -> list[int]:
    """File indices of the bones that have a track, in track order."""
    return [i for i, flags in enumerate(skeleton["flags"]) if not flags & CAL_BONE_NO_TRACK]

def aod_animation_sets(file_path: str, skeleton: dict, set_name: str = "") -> list[tuple[str, dict]]:
    """[(label, parsed CAL)] to apply to `arm_obj`: a loose .CAL as is; from a .GMX, `<set name>.CAL` when given, else `<CHR>.CAL` and
    `<CHR>_<GMX name>.CAL` (CHR name without _HD), else every animation set in the archive whose animations fit the skeleton."""
    if os.path.splitext(file_path)[1].upper() == ".CAL":
        with open(file_path, "rb") as cal_file: return [(os.path.basename(file_path), read_cal(cal_file.read()))]
    archive = GMXArchive(file_path)
    level = os.path.splitext(os.path.basename(file_path))[0].upper()
    base = skeleton["chr"].upper().replace("_HD", "")
    names = [set_name.upper() if set_name.upper().endswith(".CAL") else f"{set_name.upper()}.CAL"] if set_name else [f"{base}.CAL", f"{base}_{level}.CAL"]
    sets = [(name, read_cal(archive.read(name))) for name in names if (base or set_name) and archive.has(name)]
    if sets or set_name: return sets

    tracked = len(aod_tracked_bones(skeleton))
    for name_hash, (offset, size) in archive.entries.items():
        blob = archive.data[offset:offset + size]
        if len(blob) < 24 or Reader(blob).seek(4).uint32() != CAL_VERSION: continue
        try: cal = read_cal(blob)
        except (ValueError, ReadError): continue
        if any(a["skeleton_track_count"] == tracked for a in cal["animations"]): sets.append((f"{name_hash:08X}.CAL", cal))
    return sets

def aod_root_motion(velocities: list[tuple[float, float, float, float]]) -> list[Matrix]:
    """Per frame, where the character stands: frame 0 at the origin; each frame turns the heading by its turn (degrees about Z), then moves
    by its velocity turned by the new heading (read_cal_root_motion)."""
    position, heading, out = Vector(), 0.0, []
    for vx, vy, vz, turn in velocities:
        out.append(Matrix.Translation(position) @ Matrix.Rotation(heading, 4, 'Z'))
        heading += math.radians(turn)
        position = position + Matrix.Rotation(heading, 3, 'Z') @ Vector((vx, vy, vz))
    return out

def key_aod_animation(arm_obj: bpy.types.Object, skeleton: dict, animation: dict, tracks: list[list[tuple]],
                      node_tracks: dict[int, list[tuple]] | None = None, root_motion: list[Matrix] | None = None) -> bpy.types.Action:
    """One animation -> an Action. Per frame: tracked bones pose as parent * T(bind + offset) * R(q) * S, the rest keep their bind; a bone
    deforms by world * inverse absolute bind, so its pose in armature space is that times its rest (basis as in every other rig here).
    An attachment node with a parent track in `node_tracks` (node ID -> frames) turns by the track's rotation about its pivot on top of its
    parent's deformation (the game uses only the rotation); without one it follows the parent. Node Empties (build_aod_attachment_nodes) get
    those keys in the same Action, in a slot named after the Empty; armatures imported before the Empties keep them on attachment bones.
    `root_motion` (aod_root_motion): per frame, the character's own placement, applied to the skeleton's root bones."""
    names, parents = skeleton["names"], skeleton["parents"]
    bind_local, bind_inverse = skeleton["bind_local"], skeleton["bind_inverse"]
    count = len(names)
    local_bind = [aod_row_matrix(bind_local, i) for i in range(count)]
    inverse_bind = [aod_row_matrix(bind_inverse, i) for i in range(count)]
    track_of = {bone: k for k, bone in enumerate(aod_tracked_bones(skeleton)) if k < len(tracks)}
    bones = arm_obj.data.bones
    present = [i for i in range(count) if names[i] in bones]
    rest = {i: bones[names[i]].matrix_local.copy() for i in present}
    index_of = {name: i for i, name in enumerate(names)}
    def blender_parent_of(i: int):
        parent = bones[names[i]].parent
        while parent is not None and parent.name not in index_of: parent = parent.parent # a hand-made rig may have extra bones in between
        return index_of[parent.name] if parent is not None and index_of[parent.name] in rest else None
    blender_parent = {i: blender_parent_of(i) for i in present}
    # attachment bones with a track take the indices after the skeleton's
    attachments = skeleton.get("attachments", [])
    all_names = list(names) + [node["name"] for node in attachments]
    attachment_tracks = {}
    for k, node in enumerate(attachments):
        if node["name"] in bones and node["parent"] in rest and node["id"] in (node_tracks or {}):
            i = count + k
            present.append(i)
            rest[i], blender_parent[i], attachment_tracks[i] = bones[node["name"]].matrix_local.copy(), node["parent"], node_tracks[node["id"]]
    rest_local_inverse = {i: ((rest[blender_parent[i]].inverted() @ rest[i]) if blender_parent[i] is not None else rest[i]).inverted() for i in present}

    samples = {all_names[i]: [] for i in present}
    for frame in range(animation["frame_count"]):
        world, pose = [], {}
        for i in range(count):
            if i in track_of:
                tx, ty, tz, qx, qy, qz, sx, sy, sz, qw = tracks[track_of[i]][frame]
                bind_translation = local_bind[i].translation
                local = (Matrix.Translation((bind_translation.x + tx, bind_translation.y + ty, bind_translation.z + tz))
                         @ Quaternion((qw, qx, qy, qz)).normalized().to_matrix().to_4x4() @ Matrix.Diagonal((sx, sy, sz, 1.0)))
            else: local = local_bind[i]
            if 0 <= parents[i] < i: world.append(world[parents[i]] @ local)
            else: world.append((root_motion[frame] @ local) if root_motion else local)
        for i in present:
            if i < count: pose[i] = world[i] @ inverse_bind[i] @ rest[i]
        for i in present:
            if i < count: continue
            _, _, _, qx, qy, qz, _, _, _, qw = attachment_tracks[i][frame]
            head = rest[i].translation
            turn = Matrix.Translation(head) @ Quaternion((qw, qx, qy, qz)).normalized().to_matrix().to_4x4() @ Matrix.Translation(-head)
            parent_deform = pose[blender_parent[i]] @ rest[blender_parent[i]].inverted()
            pose[i] = parent_deform @ turn @ rest[i]
        for i in present:
            parent_index = blender_parent[i]
            pose_local = (pose[parent_index].inverted() @ pose[i]) if parent_index is not None else pose[i]
            loc, quat, scale = (rest_local_inverse[i] @ pose_local).decompose()
            series = samples[all_names[i]]
            if series: quat.make_compatible(series[-1][1])
            series.append((loc, quat, scale))
    action = write_action(arm_obj, animation["name"], 0, samples)
    action["aod_animation_id"] = f"{animation['id']:08X}" # a name hash (exceeds int properties)
    action.use_frame_range = True
    action.frame_start, action.frame_end = 0, max(1, animation["frame_count"] - 1)

    node_empties = aod_node_empties(arm_obj)
    for node in attachments:
        empty, frames = node_empties.get(node["name"]), (node_tracks or {}).get(node["id"])
        if empty is None or frames is None: continue
        rotations = []
        for frame in range(animation["frame_count"]):
            _, _, _, qx, qy, qz, _, _, _, qw = frames[frame]
            rotation = Quaternion((qw, qx, qy, qz)).normalized()
            if rotations: rotation.make_compatible(rotations[-1])
            rotations.append(rotation)
        write_object_rotation_keys(empty, action, rotations)
    return action

def aod_node_armature(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The armature above an object in its parent chain (through Empties, other objects), or None."""
    parent = obj.parent
    while parent is not None and parent.type != 'ARMATURE': parent = parent.parent
    return parent

def aod_top_parent(obj: bpy.types.Object) -> bpy.types.Object:
    while obj.parent is not None: obj = obj.parent
    return obj

def aod_armature_node_list(arm_obj: bpy.types.Object) -> list[bpy.types.Object]:
    """The armature's attachment node Empties, however they're parented: bone-parented as imported, re-parented under the armature, under
    the same root Empty, or (with one armature in the scene) loose."""
    scene = bpy.context.scene
    armatures = [obj for obj in scene.objects if obj.type == 'ARMATURE']
    root = aod_top_parent(arm_obj)
    found = []
    for obj in scene.objects:
        if obj.type != 'EMPTY' or not obj.xrm_aod_node.enabled: continue
        owner = aod_node_armature(obj)
        if owner is arm_obj or (owner is None and ((root is not arm_obj and aod_top_parent(obj) is root) or armatures == [arm_obj])): found.append(obj)
    return found

def aod_node_empties(arm_obj: bpy.types.Object) -> dict[str, bpy.types.Object]:
    """The armature's attachment node Empties by node name (the Empty's name without Blender's .001)."""
    return {empty.name.split(".")[0]: empty for empty in aod_armature_node_list(arm_obj)}

def import_aod_animations(file_path: str, arm_obj: bpy.types.Object, set_name: str = "", name_filter: str = "", include_mirrored: bool = False,
                          root_motion: bool = False) -> set[str]:
    """Apply a character's animations (.CAL, or the set(s) for it inside a level / cutscene .GMX) to an armature imported from its CHR,
    one Action per animation. root_motion: the skeleton also travels and turns as the animation moves the character."""
    print(f"\nIMPORTING ANIMATIONS: {file_path}...\n")
    if arm_obj is None or arm_obj.type != 'ARMATURE': return fail_import("Select an armature.")
    skeleton = aod_skeleton_table(arm_obj, file_path)
    if skeleton is None: return fail_import("The armature's bones match no character in the game's DATA\\CHAR (import the character's .CHR, or keep its bone names).")
    missing = [name for name in skeleton["names"] if name not in arm_obj.data.bones]
    if missing: print(f"WARNING: {len(missing)} of {skeleton['chr'] or 'the CHR'}'s bones aren't on the armature and stay unkeyed: {', '.join(missing[:12])}{' ...' if len(missing) > 12 else ''}")
    try: sets = aod_animation_sets(file_path, skeleton, set_name)
    except (OSError, ValueError, ReadError) as error: return fail_import(f"{os.path.basename(file_path)}: {error}")
    if not sets: return fail_import(f"No animation set for {arm_obj.get('aod_chr', arm_obj.name)} in {os.path.basename(file_path)}.")

    print(f"Armature: {arm_obj.name}")
    print(f"Animation Set Count: {len(sets)}")
    tracked = aod_tracked_bones(skeleton)
    tracked_names = [skeleton["names"][i] for i in tracked]
    node_empties = aod_node_empties(arm_obj)
    node_ids = {node["id"] for node in skeleton.get("attachments", []) if node["name"] in arm_obj.data.bones or node["name"] in node_empties}
    imported, skipped, mirrored, filtered, first = 0, 0, 0, 0, None
    for label, cal in sets:
        print(f"\nBuilding animations ({label})...")
        for animation in cal["animations"]:
            if name_filter and name_filter.upper() not in animation["name"].upper():
                filtered += 1
                continue
            if animation["mirrored"] and not include_mirrored:
                mirrored += 1
                continue
            if animation["skeleton_track_count"] != len(tracked):
                skipped += 1
                continue
            tracks = read_cal_tracks(cal, animation, len(tracked))
            if animation["mirrored"]: tracks = mirror_tracks(tracks, tracked_names)
            # A mirrored animation's parent tracks would need their left / right nodes swapped too; its attachments keep their rest.
            node_tracks = {} if animation["mirrored"] else read_cal_parent_tracks(cal, animation, node_ids)
            motion = aod_root_motion(read_cal_root_motion(cal, animation)) if root_motion else None
            action = key_aod_animation(arm_obj, skeleton, animation, tracks, node_tracks, motion)
            first = first or action
            imported += 1
    if first is not None:
        arm_obj.animation_data.action = first
        for empty in node_empties.values(): assign_node_action(empty, first)
    print(f"\nAnimation Count: {imported}")
    if mirrored: print(f"NOTE: {mirrored} mirrored animations (_MIRROR: the game plays another animation reflected) were skipped; Turn on 'Include Mirrored' to build them.")
    if filtered: print(f"NOTE: {filtered} animations didn't match the name filter.")
    if skipped: print(f"NOTE: {skipped} animations are for a different skeleton (their track count doesn't match this CHR's {len(tracked)} tracked bones).")
    if not imported: return fail_import(f"None of the animations in {os.path.basename(file_path)} could be applied to {arm_obj.name}.")
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

def import_aod_morph(file_path: str):
    """Import a .TMT and apply it to its linked submesh as Shape Keys.

    The link is by HASH so the .CHR has to be imported first; The morphs have no geometry of their own. (only per-vertex deltas that are meaningless without the base mesh)
    The vertex counts have to match exactly which is the same equality the runtime enforces."""
    print(f"\nIMPORTING MORPH TARGETS: {file_path}...\n")

    try: morph = TMT(file_path=file_path)
    except (ValueError, OSError, ReadError) as error: return fail_import(f"{os.path.basename(file_path)}: {error}")

    target_name = aod_block_object_name("Mesh_", morph.linked_submesh_hash)
    obj = next((o for o in bpy.data.objects if o.type == 'MESH' and aod_object_hash(o, "Mesh_") == morph.linked_submesh_hash), None)
    obj = obj or bpy.data.objects.get(target_name) or bpy.data.objects.get(f"Mesh_{morph.linked_submesh_hash:X}")

    if obj is None: return fail_import(f"The submesh '{target_name}' isn't in the scene. Import the character's .CHR first; The morphs attach to one of its submeshes.")
    if obj.type != 'MESH': return fail_import(f"'{target_name}' isn't a mesh.")

    mesh = obj.data
    if len(mesh.vertices) != morph.vertex_count: return fail_import(f"The vertex counts don't match: the .TMT expects {morph.vertex_count}, '{obj.name}' has {len(mesh.vertices)}.")

    print(f"\nBuilding Mesh '{obj.name}'...")

    if not mesh.shape_keys: obj.shape_key_add(name="Basis")
    key_blocks = mesh.shape_keys.key_blocks
    obj["aod_tmt_hash"] = f"{morph.tmt_hash:08X}" # the file's own hash, which nothing in the scene can rebuild; the exporters write it back

    # Shape key coordinates are ABSOLUTE, while the file stores deltas from the base, so each key is basis + delta. foreach_get/set moves the whole array in one call instead of touching thousands of Python-side vectors.
    basis = np.empty(morph.vertex_count * 3, dtype=np.float32)
    key_blocks["Basis"].data.foreach_get("co", basis)

    for morph_index, target in enumerate(morph.morph_targets):
        key_name = f"Key {morph_index + 1}"
        key = key_blocks.get(key_name) or obj.shape_key_add(name=key_name)
        print(f"  Inserting Shape Key '{key_name}'...")

        deltas = np.asarray(target["vertices"], dtype=np.float32).ravel()
        key.data.foreach_set("co", basis + deltas)

    mesh.update()
    print("\nMORPH BUILDING COMPLETE!")
    return {'FINISHED'}

def build_msh_material(base_name: str, imaterial: int, weapons: list[str], tex_dir: str, viewport_colors: bool) -> bpy.types.Material:
    """`<mesh>_wpn_<k>`: the game's synthetic material k, textured by WEAPONS.MAP entries 3k (diffuse), 3k+1 (specular), 3k+2
    (normal); `<mesh>_zone_<n>`: an original GMX zone material (room meshes only: those need the GMX to resolve, so they stay untextured).
    xrm.msh_material keeps the run's imaterial for export."""
    name = f"{base_name}_wpn_{imaterial}" if imaterial >= 0 else f"{base_name}_zone_{-imaterial}"
    images, names = {}, {}
    slots = msh_weapon_texture_slots(imaterial) if weapons else None
    if slots is not None:
        for role, slot in zip(AOD_TEXTURE_ROLES, slots):
            if slot >= len(weapons) or not weapons[slot]: continue
            names[role] = weapons[slot]
            images[role] = load_image(os.path.join(tex_dir, f"{weapons[slot]}.DDS"))
            if images[role] is None: print(f"  WARNING: Texture not found: {os.path.join(tex_dir, weapons[slot])}.DDS")

    settings = {"msh_material": imaterial, "texture": strip_role_suffix(names["diffuse"]) if names.get("diffuse") else None}
    if names: settings["maps"] = {ROLE_TO_MAP[role] for role in names}
    return build_material(name, images=images, blend="CLIP", settings=settings, viewport_color=random_viewport_color(name) if viewport_colors else None)

def import_aod_msh(file_path: str, recalculate_normals: bool = False, assign_material_colors: bool = True, import_textures: bool = True):
    """Import a .MSH (remaster static mesh / room). The file name is the GMX ShapeHash (or room BindHash) in decimal; it's kept on the
    object as `aod_shape_hash`. UV_02 holds the lightmap UVs (only original GMX room materials sample them); "Col" the vertex color (room
    meshes use it; static meshes get it replaced at load by 1.5 x the SD mesh's average color)."""
    print(f"\nIMPORTING MODEL: {file_path}...\n")

    model = MSH(file_path=file_path)
    if not model.mesh_data: return fail_import(f"No mesh data in {os.path.basename(file_path)}.")

    chunk = model.mesh_data[0]
    runs = chunk["runs"]
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    collection = get_or_create_collection(base_name)
    print("\nBuilding Mesh 1 of 1...")
    print(f"  Mesh Name: {base_name}")

    weapons, tex_dir = [], None
    if import_textures:
        game_root = aod_game_root(file_path) # Game/DATA/MESHES/<hash>.MSH -> Game/
        weapons, tex_dir = read_aod_map_names(os.path.join(game_root, "AREA", "WEAPONS.MAP")) or [], os.path.join(game_root, "TEX")
        if not weapons: print(f"  WARNING: No AREA\\WEAPONS.MAP under {game_root}; The materials stay untextured.")

    keys = [runs[run_index]["imaterial"] for run_index in chunk["face_run"]]
    slots = list(dict.fromkeys(keys))
    slot_of = {key: slot for slot, key in enumerate(slots)}
    materials = [build_msh_material(base_name, key, weapons, tex_dir, assign_material_colors) for key in slots]
    print(f"  Material Count: {len(materials)}")

    uvs = {} # MSH UVs aren't V-flipped at parse time
    for layer_name, key in (("UV_01", "uv_map_1"), ("UV_02", "uv_map_2")):
        uv = np.asarray(chunk.get(key, []), dtype=np.float32).reshape(-1, 2).copy()
        if len(uv):
            uv[:, 1] = 1.0 - uv[:, 1]
            uvs[layer_name] = uv
    colors = chunk.get("colors", [])

    obj = build_mesh_object(base_name, chunk["vertices"], chunk["faces"], collection=collection, normals=None if recalculate_normals else chunk["normals"],
                            uvs=uvs, colors={"Col": colors} if len(colors) else None, materials=materials, face_materials=[slot_of[key] for key in keys])
    if base_name.isdigit(): obj["aod_shape_hash"] = base_name # a string: hashes pass 2^31, Blender int properties are 32-bit

    # The file's tangent frames don't follow UV1 (no consistent relation in the shipped files), so they can't be recomputed: they're kept
    # as point attributes for the exporter, which falls back to UV tangents where they're missing.
    for attribute, key in (("msh_tangent", "tangents"), ("msh_bitangent", "bitangents")):
        values = np.asarray(chunk[key], dtype=np.float32).reshape(-1, 3)
        if len(values) == len(obj.data.vertices): obj.data.attributes.new(attribute, 'FLOAT_VECTOR', 'POINT').data.foreach_set("vector", values.ravel())

    print("\nMODEL BUILDING COMPLETE!")
    return {'FINISHED'}

# ==========================================================================================
# CHARACTERS (.CHR / .MAP / .TMT): EXPORT
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# EXPORT - THE REFERENCE MODEL
# ------------------------------------------------------------------------------------------

class AoDExportReference:
    """Everything an export reuses: the reference .CHR the user picked (optional) and the skeleton.

    With a reference: its materials and .MAP seed the material table (a remaster's .MAP lives in Game/AREA, not beside the .CHR), its block
    order and block metadata are kept, and its skin block stands in when the scene has no Skin_ object. Without one (`model` None) all of
    that comes from the scene: the materials in their imported slot order, the blocks in their imported order (aod_block_order).
    The skeleton comes from the armature when it carries AoD bone data (use_skeleton), else from the reference's bytes (`prefix_bytes`,
    patched by apply_aod_custom_proportions)."""
    def __init__(self, path: str | None, base_name: str, report: ExportReport):
        self.path  = path or ""
        self.model = CHR(path, decode_geometry=False, verbose=False) if path else None # Reference reads need bytes, not meshes
        self.base_name = os.path.splitext(os.path.basename(path))[0] if path else base_name
        self.skeleton: dict | None = None

        model = self.model
        self.prefix_bytes       = model.prefix_bytes if model else b""
        self.abs_translations   = list(model.abs_translations) if model else []
        self.bone_names         = list(model.bone_names) if model else []
        self.bone_parents       = list(model.bone_parents) if model else []
        self.bone_name_to_index = dict(model.bone_name_to_index) if model else {}
        self.materials          = model.materials if model else []
        self.rigged_meta        = {block["mesh_id"]: block for block in model.mesh2} if model else {}
        self.rigged_order       = list(model.rigged_order) if model else []
        self.node_bone_names    = aod_legacy_attachment_bone_names(model) if model else [] # attachment BONES of armatures imported before the node Empties
        self.node_index         = {} # node Empty name -> node index, when the skeleton comes from the armature

        self.map_path  = resolve_aod_map_path(path) if path else ""
        self.map_names = (read_aod_map_names(self.map_path) or []) if path else []

        if path and not self.map_names: report.warn(f"No readable .MAP at {self.map_path}; The texture indices are rebuilt from scratch.")

        # Render flags keyed by diffuse texture name, so a brand new material that happens to use a known texture inherits sensible flags instead of the generic default.
        # First flag seen wins: Some materials share a diffuse but differ (A matte and a two-sided variant) and exact per-material flags are preserved through the `_mat_<g>` path anyway.
        self.material_flags_by_diffuse = {}
        for material in self.materials:
            indices = material["texture_indices"]
            diffuse = indices[0] if indices else AOD_NO_TEXTURE

            if diffuse != AOD_NO_TEXTURE and 0 <= diffuse < len(self.map_names): self.material_flags_by_diffuse.setdefault(self.map_names[diffuse], material["flags"])

    def node_index_of(self, empty: bpy.types.Object) -> int | None:
        """An attachment node Empty's node index: its place in the generated chains, else the reference's node of the same name."""
        if self.node_index: return self.node_index.get(empty.name)
        name = empty.name.split(".")[0]
        return next((i for i, node in enumerate(self.model.attachments) if node["name"] == name), None) if self.model else None

    def use_skeleton(self, skeleton: dict) -> None:
        """Write the skeleton built from the armature (build_aod_skeleton_out) instead of the reference's."""
        self.skeleton = skeleton
        self.prefix_bytes = skeleton["prefix_bytes"]
        self.abs_translations, self.bone_names, self.bone_parents = skeleton["abs_translations"], skeleton["names"], skeleton["parents"]
        self.bone_name_to_index = {name: i for i, name in enumerate(skeleton["names"])}
        self.node_bone_names, self.node_index = [], {empty.name: i for i, empty in enumerate(skeleton["nodes"])}

def aod_legacy_attachment_bone_names(model: CHR) -> list[str]:
    """The bone names armatures imported before the node Empties gave the attachment nodes (suffixed when a skeleton bone has the name)."""
    taken = set(model.bone_names)
    return [node["name"] if node["name"] not in taken else f"{node['name']}_ATTACHMENT" for node in model.attachments]

# ------------------------------------------------------------------------------------------
# EXPORT - THE SKELETON, FROM THE ARMATURE
# ------------------------------------------------------------------------------------------
# Header (48 bytes), attachment chains, then the bone array (448 bytes a bone), all from the armature's AoD data (Bone / Armature > Angel
# of Darkness) and its node Empties. The bind translation of a bone is its head minus its parent's (the anchor space the importer
# accumulates); its rotation and correction are the bone's stored ones. Unmoved bones write the imported bind bytes back exactly.

AOD_HEADER_SIZE = 48
AOD_NODE_FAR = 150.0
"""Distance (game units) between a node block's centre and its node's pivot past which the export warns. Lara's eyes sit 3-4 units
from their pivots; the farthest shipped block is Lara's shotgun, 82 units from its pivot."""

def aod_export_armature(context) -> bpy.types.Object | None:
    """The armature an AoD export writes: the active object's (or the active object itself), else the scene's first one."""
    obj = context.active_object
    if obj is not None:
        arm = obj if obj.type == 'ARMATURE' else get_attached_skeleton(obj)
        if arm is None and obj.parent is not None and obj.parent.type == 'EMPTY' and obj.parent.xrm_aod_node.enabled: arm = aod_node_armature(obj.parent)
        if arm is not None and arm.type == 'ARMATURE': return arm
    return next((obj for obj in context.scene.objects if obj.type == 'ARMATURE'), None)

def aod_bone_file_order(arm_obj: bpy.types.Object) -> list[bpy.types.Bone]:
    """Depth first, children by File Order (new bones after their siblings, by name): an order the push / pop flags can express, and the
    imported order when the hierarchy is unchanged."""
    def key(bone): return (bone.xrm_aod.order < 0, bone.xrm_aod.order, bone.name)
    ordered = []
    def visit(bone):
        ordered.append(bone)
        for child in sorted(bone.children, key=key): visit(child)
    for root in sorted((bone for bone in arm_obj.data.bones if bone.parent is None), key=key): visit(root)
    return ordered

def aod_padded_name(name: str, size: int) -> bytes:
    data = name.encode("latin-1", "replace")[:size - 1]
    return data + b"\0" * (size - len(data))

def build_aod_skeleton_out(arm_obj: bpy.types.Object, report: ExportReport) -> dict:
    """Header + attachment chains + bone array from the armature. Returns {prefix_bytes (texture offset 0, patched by the writer), names,
    parents, abs_translations, nodes (the node Empties in node order), skeleton_offset, mesh_offset}."""
    bones = aod_bone_file_order(arm_obj)
    names = [bone.name for bone in bones]
    index = {name: i for i, name in enumerate(names)}
    parents = [index[bone.parent.name] if bone.parent is not None else -1 for bone in bones]
    extra_roots = [names[i] for i in range(1, len(parents)) if parents[i] < 0]
    if extra_roots:
        report.warn(f"The armature has more than one root bone; {', '.join(extra_roots[:6])} {'is' if len(extra_roots) == 1 else 'are'} written as children of {names[0]} (the game has one root).")
        parents = [0 if i and p < 0 else p for i, p in enumerate(parents)]
    long_names = [name for name in names if len(name.encode("latin-1", "replace")) > 63]
    if long_names: report.warn(f"Bone names are stored in 64 bytes; {', '.join(long_names[:4])} {'is' if len(long_names) == 1 else 'are'} cut short (and hash differently).")

    # -- binds: the stored bytes for bones that didn't move, else rebuilt --
    stored_index = {name: k for k, name in enumerate(arm_obj.get("aod_bone_names", []))}
    stored_local, stored_inverse = list(arm_obj.get("aod_bind_local", [])), list(arm_obj.get("aod_bind_inverse", []))
    def stored_matrix(values, k): return np.array(values[16 * k:16 * k + 16], dtype=np.float64).reshape(4, 4) if len(values) >= 16 * (k + 1) else None
    locals_, reused = [], []
    for i, bone in enumerate(bones):
        rotation = np.array(bone.xrm_aod.bind_rotation, dtype=np.float64).reshape(3, 3)
        translation = np.array(bone.head_local - (bones[parents[i]].head_local if parents[i] >= 0 else Vector()), dtype=np.float64)
        local = np.identity(4)
        local[:3, :3], local[3, :3] = rotation, translation
        k = stored_index.get(bone.name)
        old = stored_matrix(stored_local, k) if k is not None else None
        if old is not None and np.allclose(old[:3, :3], rotation, atol=1e-6) and np.max(np.abs(old[3, :3] - translation)) < AOD_BONE_MOVED_TOLERANCE:
            local = old
            reused.append(k)
        else: reused.append(None)
        locals_.append(local)
    worlds = aod_bind_worlds(locals_, parents)
    stored_parents = list(arm_obj.get("aod_bone_parents", []))
    stored_worlds = aod_bind_worlds([stored_matrix(stored_local, k) for k in range(len(stored_index))], stored_parents) if stored_index and len(stored_local) >= 16 * len(stored_index) else []
    moved = [names[i] for i in range(len(bones)) if reused[i] is None]
    print("\nCollecting skeleton data...")
    print(f"  Bone Count: {len(bones)}")
    if moved and stored_index: print(f"  NOTE: {len(moved)} bone(s) are new or moved in the rest pose; Writing their new bind: {', '.join(moved[:8])}{' ...' if len(moved) > 8 else ''}")

    # -- attachment nodes: per chain, in order --
    skeleton = arm_obj.data.xrm_aod
    empties = aod_armature_node_list(arm_obj)
    chain_count = max([len(skeleton.chains)] + [empty.xrm_aod_node.chain + 1 for empty in empties])
    chains = []
    for c in range(chain_count):
        members = sorted((e for e in empties if e.xrm_aod_node.chain == c), key=lambda e: (e.xrm_aod_node.order, e.name))
        bone_name = skeleton.chains[c].bone if c < len(skeleton.chains) and skeleton.chains[c].bone else (members[0].parent_bone if members else "")
        strays = [e.name for e in members if e.parent is arm_obj and e.parent_type == 'BONE' and e.parent_bone != bone_name]
        if strays: report.warn(f"Attachment chain {c} hangs off {bone_name or '(no bone)'}, but {', '.join(strays)} {'is' if len(strays) == 1 else 'are'} parented to another bone; the chain's bone wins in game.")
        if bone_name and bone_name not in index: report.warn(f"Attachment chain {c}'s bone {bone_name} isn't in the armature.")
        chains.append((bone_name, members))

    writer = Writer(None)
    writer.write_bytes(b"\0" * AOD_HEADER_SIZE)
    nodes = []
    for bone_name, members in chains:
        writer.uint32(len(members)); writer.uint32(get_hash_value(bone_name) if bone_name else 0)
        parent_world = worlds[index[bone_name]] if bone_name in index else np.identity(4)
        for empty in members:
            data = empty.xrm_aod_node
            node_name = empty.name.split(".")[0]
            writer.write_bytes(node_name.encode("latin-1", "replace") + b"\0"); writer.align(4)
            writer.uint32(get_hash_value(node_name)); writer.uint32(data.stack_flags); writer.align(16)
            # Moving the Empty moves its pivot with it: where it sits at rest (armature space, however it's parented) against where it was
            # imported, less what its bone moved (the pivot is stored relative to the bone).
            moved_by = np.array(aod_node_rest_matrix(empty, arm_obj).translation, dtype=np.float64) - np.array(data.rest_location, dtype=np.float64)
            k = stored_index.get(bone_name)
            if bone_name in index and k is not None and k < len(stored_worlds): moved_by -= worlds[index[bone_name]][3, :3] - stored_worlds[k][3, :3]
            shift = moved_by @ np.linalg.inv(parent_world[:3, :3]) if np.max(np.abs(moved_by)) > AOD_BONE_MOVED_TOLERANCE else np.zeros(3)
            for vector in (np.add(data.pivot, shift), np.add(data.scale_pivot, shift), data.bind_offset, data.offset): writer.vec4f((*map(float, vector), 1.0))
            for row in range(4): writer.vec4f(tuple(data.pre_rotation[4 * row:4 * row + 4]))
            writer.vec4f(tuple(data.rotation)); writer.vec4f((*data.translation, 1.0)); writer.vec4f((*data.scale, 1.0))
            nodes.append(empty)

    skeleton_offset = writer.tell()
    stack = compute_aod_stack_flags(parents)
    for i, bone in enumerate(bones):
        data = bone.xrm_aod
        writer.uint32(stack[i] | data.flag_bits())
        writer.write_bytes(aod_padded_name(bone.name, AOD_BONE_NAME_LEN))
        writer.uint32(get_hash_value(bone.name)); writer.uint32(0); writer.uint32(0) # index and matrix index are filled at run time
        k = reused[i]
        exact = k is not None and k < len(stored_worlds) and np.array_equal(worlds[i], stored_worlds[k]) and stored_matrix(stored_inverse, k) is not None
        inverse = stored_matrix(stored_inverse, k) if exact else np.array(data.bind_correction, dtype=np.float64).reshape(4, 4) @ np.linalg.inv(worlds[i])
        for matrix in (locals_[i], inverse):
            for row in matrix: writer.vec4f(tuple(float(v) for v in row))
        writer.write_bytes(b"\0" * 128) # pre / post transform: filled at run time
        if data.collision: writer.vec4f((*data.sphere_origin, 1.0)); writer.float32(data.sphere_radius)
        else: writer.vec4f((0.0, 0.0, 0.0, 1.0)); writer.float32(0.0)
        writer.write_bytes(b"\0" * 12)
        writer.write_bytes(b"\0" * 8) # physics word and parent: filled at run time
        writer.write_bytes(b"\0" * 72)
    mesh_offset = writer.tell()

    for position, value in ((8, skeleton_offset), (12, AOD_HEADER_SIZE), (16, mesh_offset), (20, len(bones)), (24, chain_count), (28, skeleton.skeleton_flags)):
        writer.write_at(position, "I", value)

    local_translations = [tuple(local[3, :3]) for local in locals_]
    print(f"  Attachment Chain Count: {chain_count}")
    print(f"  Attachment Node Count: {len(nodes)}")
    return {"prefix_bytes": bytes(writer.file), "names": names, "parents": parents, "abs_translations": compute_aod_abs_translations(local_translations, parents),
            "nodes": nodes, "skeleton_offset": skeleton_offset, "mesh_offset": mesh_offset, "moved": moved if stored_index else []}

# ------------------------------------------------------------------------------------------
# EXPORT - BLENDER-SIDE GEOMETRY COLLECTION
# ------------------------------------------------------------------------------------------

def aod_node_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The attachment node Empty an object is parented to (an eye, a prop), or None."""
    parent = obj.parent
    return parent if parent is not None and parent.type == 'EMPTY' and parent.xrm_aod_node.enabled else None

def aod_node_rest_matrix(node: bpy.types.Object, arm: bpy.types.Object | None = None) -> Matrix:
    """An attachment node Empty at rest, in armature space (game units). Bone-parented: its location carried by the bone's REST matrix
    (whatever parent inverse "keep transform" left), so moving the bone in the rest pose moves the node with it. Parented any other way
    (to the root Empty, the armature object, nothing): where it sits relative to the armature. Its rotation is animation (the eyes
    turning) and is left out."""
    parent = node.parent
    bone = parent.data.bones.get(node.parent_bone) if parent is not None and parent.type == 'ARMATURE' and node.parent_type == 'BONE' else None
    if bone is not None:
        rest = bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0)) @ node.matrix_parent_inverse @ Matrix.Translation(node.location)
        return Matrix.Translation(rest.translation)
    arm = arm or aod_node_armature(node) or aod_export_armature(bpy.context)
    world = node.matrix_world.translation
    return Matrix.Translation(arm.matrix_world.inverted() @ world if arm is not None else world)

def aod_armature_space_matrix(obj: bpy.types.Object) -> Matrix:
    """Matrix bringing an object's local coordinates into the skeleton's space, where the bone anchors live: what the viewport shows,
    relative to the armature. Identity in the common round trip (nothing transformed).
    A mesh on a node Empty is taken relative to the Empty (however it was parented) and placed at the Empty's rest, so a posed eye
    exports straight. A mesh attached to no armature is placed relative to the exported one, so a mesh moved by its object transform
    (an eye modelled at the origin and moved onto the head) keeps that move."""
    node = aod_node_of(obj)
    if node is not None: return aod_node_rest_matrix(node) @ node.matrix_world.inverted() @ obj.matrix_world
    arm = get_attached_skeleton(obj) or aod_export_armature(bpy.context)
    if arm is None: return obj.matrix_world.copy()

    return arm.matrix_world.inverted() @ obj.matrix_world

def aod_vertex_influences(obj: bpy.types.Object, vertex, name_to_index: dict) -> list[tuple[int, float]]:
    """[(bone index, weight), ...] strongest first. Vertex group names resolve through the
    reference skeleton (the importer names groups after bones); a bare number still works."""
    influences = []

    for group in vertex.groups:
        group_name = obj.vertex_groups[group.group].name
        bone_index = name_to_index.get(group_name)

        if bone_index is None:
            try: bone_index = int(group_name)
            except ValueError: continue

        if group.weight > 0.0: influences.append((bone_index, group.weight))

    influences.sort(key=lambda influence: influence[1], reverse=True)
    return influences

def aod_loop_frames(obj: bpy.types.Object, report: ExportReport) -> tuple[list, list, list]:
    """Per-loop (normal, tangent, binormal). Tangents need a UV layer; Without one we write a flat frame rather than failing the export.
    AoD stores a full frame per vertex so the field can't simply be omitted."""
    mesh = obj.data
    normals   = [Vector(normal) for normal in loop_normals(mesh)]
    tangents  = [Vector((1.0, 0.0, 0.0))] * len(mesh.loops)
    binormals = [Vector((0.0, 1.0, 0.0))] * len(mesh.loops)

    if mesh.uv_layers.active:
        try:
            mesh.calc_tangents()
            tangents  = [Vector(loop.tangent) for loop in mesh.loops]
            binormals = [Vector(loop.bitangent) for loop in mesh.loops]
        except RuntimeError as error: report.warn(f"'{obj.name}': Blender can't calculate its tangents ({str(error).strip()}); Flat tangents are written.")

    return normals, tangents, binormals

def collect_aod_object_corners(obj: bpy.types.Object, name_to_index: dict, skinned: bool, report: ExportReport):
    """Flatten an object into game-ready vertices, one per LOOP (corner), corners that agree merged. Returns (out_vertices, triangles, per-triangle material slot).

    Corner-based emission is mandatory, not a preference: normals, UVs and tangents live on loops so a hard edge or a UV seam genuinely needs distinct output vertices.
    Corners of the same vertex (and bones) then merge when their normals and UVs agree within AOD_CORNER_NORMAL_TOLERANCE / AOD_CORNER_UV_TOLERANCE,
    and the vertices are written in the mesh's own vertex order (the corners of one vertex next to each other). The importer makes one
    Blender vertex per file vertex, so an untouched block comes back with the same vertices in the same order, which is what lets the
    shipped .TMTs (they address the block's vertices by index) keep working on a re-exported character.

    Triangle winding is REVERSED here (Blender -> game) which is the mirror of what process_aod_face_data does on the way in. A mirrored
    object (negative scale) already turns its triangles over, so its own winding is kept."""
    mesh = obj.data
    mesh.calc_loop_triangles()

    to_reference   = aod_armature_space_matrix(obj)
    linear         = to_reference.to_3x3()
    normal_matrix  = linear.inverted_safe().transposed() # normals stay square to the surface under an uneven scale
    mirrored       = linear.determinant() < 0.0
    normals, tangents, binormals = aod_loop_frames(obj, report)
    uv_data = mesh.uv_layers.active.data if mesh.uv_layers.active else None

    influences = {v.index: aod_vertex_influences(obj, v, name_to_index) for v in mesh.vertices}

    out_vertices, triangles, triangle_material = [], [], []
    cache = {}
    warned_multiweight = False

    def emit_loop(loop_index, vertex_index, unreliable):
        nonlocal warned_multiweight

        position = to_reference @ mesh.vertices[vertex_index].co
        normal   = (normal_matrix @ normals[loop_index]).normalized()
        tangent  = (linear @ tangents[loop_index]).normalized()
        binormal = (linear @ binormals[loop_index]).normalized()
        uv       = tuple(uv_data[loop_index].uv) if uv_data else (0.0, 0.0)

        vertex_influences = influences[vertex_index]
        weight = 1.0

        if skinned:
            # The skin block stores exactly two influences. An unweighted vertex falls back to bone 0, A single-weight one doubles its bone so both anchors agree.
            if len(vertex_influences) == 0: bones = (0, 0)
            elif len(vertex_influences) == 1: bones = (vertex_influences[0][0], vertex_influences[0][0])
            else:
                (bone_1, weight_1), (bone_2, weight_2) = vertex_influences[0], vertex_influences[1]

                if len(vertex_influences) > 2 and not warned_multiweight:
                    report.warn(f"'{obj.name}': some vertices have more than 2 bone weights; only the strongest 2 are kept (the AoD skin block stores 2).")
                    warned_multiweight = True

                bones = (bone_1, bone_2)
                total = weight_1 + weight_2
                weight = (weight_1 / total) if total > 0 else 1.0

            key = (vertex_index, bones, pack_aod_weight(weight))
        else:
            bones = (vertex_influences[0][0] if vertex_influences else 0,)
            key = (vertex_index,)

        # Compared with a tolerance, not rounded: two nearly equal normals can round to different values.
        candidates = cache.setdefault(key, [])
        for cached_normal, cached_uv, cached_index in candidates:
            if ((unreliable or (cached_normal - normal).length <= AOD_CORNER_NORMAL_TOLERANCE) and abs(cached_uv[0] - uv[0]) <= AOD_CORNER_UV_TOLERANCE
                    and abs(cached_uv[1] - uv[1]) <= AOD_CORNER_UV_TOLERANCE): return cached_index

        out_index = len(out_vertices)
        candidates.append((normal, uv, out_index))
        out_vertices.append({
            "position": tuple(position), "bones": bones, "weight": weight,
            "normal": (normal.x, normal.y, normal.z),
            "tangent": (tangent.x, tangent.y, tangent.z),
            "binormal": (binormal.x, binormal.y, binormal.z),
            "uv": uv,
            "source_vertex": vertex_index, # Shape keys are indexed by the ORIGINAL vertex
        })
        return out_index

    # Corners with a real normal first, so the ones Blender couldn't hold a normal on find their vertex's real normal to join.
    corners = [[None] * 3 for _ in mesh.loop_triangles]
    for unreliable_pass in (False, True):
        for i, triangle in enumerate(mesh.loop_triangles):
            for k, (loop, vertex) in enumerate(zip(triangle.loops, triangle.vertices)):
                unreliable = triangle.area <= AOD_DEGENERATE_AREA or normals[loop].length < AOD_UNRELIABLE_NORMAL_LENGTH
                if unreliable == unreliable_pass: corners[i][k] = emit_loop(loop, vertex, unreliable)

    # The mesh's vertex order (stable: a vertex's corners keep the order they were made in).
    order = sorted(range(len(out_vertices)), key=lambda index: out_vertices[index]["source_vertex"])
    new_index = [0] * len(order)
    for position, index in enumerate(order): new_index[index] = position
    out_vertices = [out_vertices[index] for index in order]

    for triangle, (a, b, c) in zip(mesh.loop_triangles, corners):
        a, b, c = new_index[a], new_index[b], new_index[c]
        triangles.append((a, b, c) if mirrored else (a, c, b)) # Reverse winding: Blender -> Game
        triangle_material.append(triangle.material_index)

    return out_vertices, triangles, triangle_material

# ------------------------------------------------------------------------------------------
# EXPORT - MATERIALS AND THE TEXTURE LIST
# ------------------------------------------------------------------------------------------

def aod_material_texture_names(mat: bpy.types.Material | None, report: ExportReport) -> dict:
    """(Diffuse, Specular, Normal) .MAP entries from the material panel: for every ticked texture map, <Texture>_D / _S / _N, or the map's
    own entry when the panel names one (Material > XRM Material > Angel of Darkness). The image nodes play no part: which files the
    game loads is the panel's, and providing them under those names is the modder's.

    The remaster's characters follow <base>_<letter> in 643 of their 676 materials; the other 33 borrow a specular or normal map from
    another texture, which the importer writes into that map's own field."""
    roles = dict.fromkeys(AOD_TEXTURE_ROLES)
    if mat is None: return roles

    settings = material_settings(mat)
    base = strip_role_suffix(normalize_aod_texture_name(settings["texture"]) or "")
    for role, letter in AOD_MAP_LETTERS:
        if letter not in settings["maps"]: continue
        own = settings["aod_names"][letter]
        name = own or (f"{base}_{letter}" if base else "")
        if len(name) > AOD_MAP_NAME_LEN:
            report.warn(f"Material '{mat.name}': the .MAP entry {name.upper()} is longer than {AOD_MAP_NAME_LEN} characters and is cut to {name.upper()[:AOD_MAP_NAME_LEN]}. "
                        f"Shorten the texture name (at most {AOD_MAP_NAME_LEN - 2} characters before the _{letter}).")
        roles[role] = normalize_aod_texture_name(name)
    if "E" in settings["maps"]: report.warn(f"Material '{mat.name}': Emissive is ticked, but CHR materials have no emissive slot; It's ignored.")
    return roles

def aod_reference_slot(mat: bpy.types.Material | None, reference_base: str) -> int | None:
    """The reference material slot a scene material re-emits, so a round trip reproduces each one verbatim; None = a new material.

    It's xrm.source_index, but only when xrm.source_model is the model we're exporting against, and that gate matters: a character
    imported from a DIFFERENT .CHR has its own slot numbers, and mapping its material 3 onto the reference's material 3 hands an unrelated
    body part's textures to it (every index "valid", every texture wrong). Materials from older versions of the add-on (not set up) fall
    back to their `<model>_mat_<g>` name."""
    if mat is None: return None
    xrm = mat.xrm
    if xrm.initialized and xrm.source_model:
        return xrm.source_index if xrm.source_index >= 0 and xrm.source_model.upper() == reference_base.upper() else None
    return parse_aod_reference_material_index(mat.name, reference_base)

def parse_aod_reference_material_index(mat_name: str, reference_base: str | None = None) -> int | None:
    """`<model>_mat_<g>` -> g when <model> is `reference_base` (see aod_reference_slot)."""
    if not mat_name or "_mat_" not in mat_name: return None

    head, tail = mat_name.rsplit("_mat_", 1)
    tail = tail.split(".")[0]

    if reference_base is not None and head.split(".")[0].upper() != reference_base.upper(): return None

    try: return int(tail)
    except ValueError: return None

def build_aod_material_table(objects, reference: AoDExportReference, report: ExportReport, rebuild_materials: bool = True):
    """Build the global material list, the .MAP texture name list, and a per-object slot -> global-material-index remap.

    Two fidelity rules drive the whole thing:
      1. MATERIAL INDICES STAY PINNED TO THE REFERENCE. The table is seeded with the
         reference's materials in order, so slot <g> keeps its meaning (a skin block written
         verbatim from the reference still points at the right ones), and an untouched round trip
         reproduces the original table.
      2. THE .MAP KEEPS ITS LENGTH WHERE IT CAN. Textures new to the scene are written into
         slots orphaned by retextured materials BEFORE the list is allowed to grow. What actually
         breaks a level is the number of UNIQUE HD names resident in a zone (767, see the HD
         TEXTURE TILES block in aod_common.py), so recycling a slot whose old name nothing else
         uses costs nothing, while every brand new name costs one tile in every zone the model
         appears in. export_aod_model checks that budget per zone once the list is final.

    With `rebuild_materials` off: The reference's material section and .MAP are reproduced untouched and scene materials only resolve through their `_mat_<g>` names so the material table, the .MAP and the embedded stub block can't drift apart."""
    ref_materials = reference.materials
    ref_map       = list(reference.map_names)

    # Resolve every material used in the scene ONCE, to texture names plus (maybe) a reference slot. Indices come later when we know which .MAP slots are still needed.
    per_material_roles, used_materials = {}, []

    for obj in objects:
        for slot in obj.material_slots:
            key = slot.material.name if slot.material else None
            if key in per_material_roles: continue

            per_material_roles[key] = aod_material_texture_names(slot.material, report)
            used_materials.append(slot.material)

    # Without a reference every material is new: keep the imported slot order (the first import's material g stays g), new ones last.
    if not ref_materials: used_materials.sort(key=lambda mat: (mat.xrm.source_index if mat is not None and mat.xrm.initialized and mat.xrm.source_index >= 0 else 1 << 30))

    resolved = [(mat.name if mat else None, aod_reference_slot(mat, reference.base_name), per_material_roles[mat.name if mat else None]) for mat in used_materials]
    # Render flags set on the material itself (xrm.aod_flags >= 0) beat the reference's.
    own_flags = {mat.name: mat.xrm.aod_flags for mat in used_materials if mat is not None and mat.xrm.initialized and mat.xrm.aod_flags >= 0}

    # -- REFERENCE-ONLY MODE ----------------------------------------------------------------
    if not rebuild_materials:
        materials = [{"flags": m["flags"], "indices": list(m["texture_indices"])} for m in ref_materials]
        material_global_index = {}
        unmapped = []

        for key, reference_slot, _roles in resolved:
            if reference_slot is not None and 0 <= reference_slot < len(materials): material_global_index[key] = reference_slot
            else:
                material_global_index[key] = 0
                if key: unmapped.append(key)

        if unmapped:
            more = f" (+{len(unmapped) - 6} more)" if len(unmapped) > 6 else ""
            report.warn(f"'Rebuild Materials' is off, so the reference's materials and .MAP are kept. {len(unmapped)} scene material(s) match none of its "
                        f"slots and use material 0: {', '.join(unmapped[:6])}{more}. Turn 'Rebuild Materials' on to author new materials.")

        slot_remap = {obj.name: {index: material_global_index.get(slot.material.name if slot.material else None, 0) for index, slot in enumerate(obj.material_slots)} for obj in objects}

        print("\nCollecting materials...")
        print(f"  Material Count: {len(materials)} (the reference's)")
        print(f"  Texture Count: {len(ref_map)} (the reference's)")
        return materials, ref_map, slot_remap

    # -- 1) WHICH REFERENCE .MAP SLOTS ARE STILL IN USE? -----------------------------------
    reference_index = {name: i for i, name in enumerate(ref_map)}
    still_used, wanted_new = set(), []

    for _key, _slot, roles in resolved:
        for role in ("diffuse", "specular", "normal"):
            name = roles[role]
            if not name: continue

            if name in reference_index: still_used.add(reference_index[name])
            elif name not in wanted_new: wanted_new.append(name)

    # Reference materials the scene never claims keep their own textures so their slots are still live even though no Blender material points at them.
    claimed_slots = {slot for _key, slot, _roles in resolved if slot is not None and 0 <= slot < len(ref_materials)}

    for index, material in enumerate(ref_materials):
        if index in claimed_slots: continue

        for texture_index in material["texture_indices"]:
            if texture_index != AOD_NO_TEXTURE and 0 <= texture_index < len(ref_map): still_used.add(texture_index)

    # -- 2) THE .MAP: recycle orphaned slots before growing ---------------------------------
    map_names  = list(ref_map)
    free_slots = [i for i in range(len(map_names)) if i not in still_used]
    map_index  = {name: i for i, name in enumerate(map_names)}
    recycled = grown = 0

    for name in wanted_new:
        if free_slots:
            slot = free_slots.pop(0)
            map_index.pop(map_names[slot], None)
            map_names[slot] = name
            map_index[name] = slot
            recycled += 1
        else:
            map_index[name] = len(map_names)
            map_names.append(name)
            grown += 1

    # -- 3) THE MATERIAL TABLE, seeded from the reference -----------------------------------
    materials = [{"flags": m["flags"], "indices": list(m["texture_indices"])} for m in ref_materials]
    material_global_index = {}
    retextured = 0

    for key, reference_slot, roles in resolved:
        indices = [map_index.get(roles[role], AOD_NO_TEXTURE) if roles[role] else AOD_NO_TEXTURE for role in ("diffuse", "specular", "normal")]

        if reference_slot is not None and 0 <= reference_slot < len(materials):
            reference_indices = materials[reference_slot]["indices"]
            unchanged = all(value == AOD_NO_TEXTURE or (position < len(reference_indices) and reference_indices[position] == value) for position, value in enumerate(indices))

            material_global_index[key] = reference_slot
            if key in own_flags: materials[reference_slot]["flags"] = own_flags[key]

            if not unchanged: # Retextured: keep the render flags, swap in the new textures.
                materials[reference_slot]["indices"] = indices + [AOD_NO_TEXTURE]
                retextured += 1
            continue

        flags = own_flags.get(key, reference.material_flags_by_diffuse.get(roles["diffuse"], AOD_DEFAULT_MAT_FLAGS))
        material_global_index[key] = len(materials)
        materials.append({"flags": flags, "indices": indices + [AOD_NO_TEXTURE]})

    slot_remap = {obj.name: {index: material_global_index.get(slot.material.name if slot.material else None, 0) for index, slot in enumerate(obj.material_slots)} for obj in objects}

    print("\nCollecting materials...")
    if ref_materials:
        print(f"  Material Count: {len(materials)} ({retextured} retextured, {len(materials) - len(ref_materials)} added)")
        print(f"  Texture Count: {len(map_names)} ({recycled} slot(s) recycled, {grown} added)")
    else:
        print(f"  Material Count: {len(materials)}")
        print(f"  Texture Count: {len(map_names)}")
    if not map_names: report.warn("None of the materials name a texture; The .MAP is empty.")

    return materials, map_names, slot_remap

# ------------------------------------------------------------------------------------------
# EXPORT - TRIANGLE STRIPS
# ------------------------------------------------------------------------------------------

def build_aod_triangle_strips(triangles: list[tuple]) -> list[list[int]]:
    """Greedy bidirectional triangle-strip builder.

    Input is triangles already in GAME winding. Output is strips of >= 3 indices such that
    decoding one with the runtime's rule (even i -> (s[i], s[i+1], s[i+2]), odd i ->
    (s[i+1], s[i], s[i+2])) reproduces exactly the input triangles, winding included.

    WHY STRIPS AT ALL: a block's runs address a shared index buffer through a 16-bit indicesStart so a block tops out at 65535 indices.
    As lists, The skin's ~35k triangles would need ~106k indices and simply cannot be addressed.
    The original ships the skin as 104 strip runs for exactly this reason. (Morph blocks are the exception -- see pack_aod_block.)

    ALGORITHM: Seed from an unused triangle, Extend FORWARD off the trailing edge while the neighbour's winding matches the strip parity then
    PIVOT around the trailing vertex when the edge dead-ends.
    The pivot is what lets one run tunnel across the UV-seam islands the skin is fragmented into instead of restarting a run per island
    It costs one degenerate triangle which the decoder skips anyway."""

    triangle_count = len(triangles)
    edge_map       = defaultdict(list) # Unordered edge -> triangles touching it
    vertex_map     = defaultdict(list) # Vertex -> triangles touching it, for pivots

    for index, (a, b, c) in enumerate(triangles):
        edge_map[(a, b) if a < b else (b, a)].append(index)
        edge_map[(b, c) if b < c else (c, b)].append(index)
        edge_map[(a, c) if a < c else (c, a)].append(index)
        vertex_map[a].append(index); vertex_map[b].append(index); vertex_map[c].append(index)

    used = bytearray(triangle_count)

    def third_vertex(triangle, x, y):
        """The vertex of `triangle` that isn't x or y."""
        a, b, c = triangle
        if x in (a, b, c) and y in (a, b, c):
            for v in (a, b, c):
                if v != x and v != y: return v
        return None

    def unused_neighbour(x, y):
        for index in edge_map[(x, y) if x < y else (y, x)]:
            if not used[index]: return index
        return None

    def same_winding(produced, triangle):
        """Cyclic equality: The same three vertices in the same rotational order."""
        a, b, c = triangle
        return produced in ((a, b, c), (b, c, a), (c, a, b))

    def grow_forward(strip):
        while True:
            x, y = strip[-2], strip[-1] # Trailing edge
            neighbour = unused_neighbour(x, y)
            if neighbour is None: break

            z = third_vertex(triangles[neighbour], x, y)
            if z is None: break

            position = len(strip) - 2 # Where the new triangle would sit in the strip
            produced = (x, y, z) if position % 2 == 0 else (y, x, z)
            if not same_winding(produced, triangles[neighbour]): break # Would flip; stop here

            used[neighbour] = 1
            strip.append(z)

    def pivot(strip):
        """Bridge to an unused triangle sharing the trailing VERTEX. Returns True if it grew."""
        y = strip[-1]

        for candidate in vertex_map[y]:
            if used[candidate]: continue

            others = [v for v in triangles[candidate] if v != y]
            if len(others) != 2: continue

            for first, second in ((others[0], others[1]), (others[1], others[0])):
                position = len(strip)
                produced = (y, first, second) if position % 2 == 0 else (first, y, second)

                if same_winding(produced, triangles[candidate]):
                    strip.extend((y, first, second)) # Degenerate bridge + the pivot triangle
                    used[candidate] = 1
                    return True

        return False

    strips = []
    for seed in range(triangle_count):
        if used[seed]: continue

        used[seed] = 1
        strip = list(triangles[seed])
        strip_triangles = 1

        while strip_triangles < AOD_MAX_RUN_TRIS:
            before = len(strip)
            grow_forward(strip)
            strip_triangles += len(strip) - before

            if strip_triangles >= AOD_MAX_RUN_TRIS: break
            if not pivot(strip): break # Edge dead-end and nothing to pivot to

            strip_triangles += 1

        strips.append(strip)

    return strips

# ------------------------------------------------------------------------------------------
# EXPORT - BLOCK PACKING
# ------------------------------------------------------------------------------------------

def compute_vertex_normals(mesh: bpy.types.Mesh, positions, report: ExportReport) -> list[Vector]:
    """Per-vertex unit normals for an arbitrary set of positions (one per mesh vertex).

    Blender shape keys store positions only so producing the real per-morph NORMAL deltas the .TMT carries means rebuilding the topology with the shape's positions and letting bmesh recompute angle-weighted normals.
    Built and freed per shape; for a head (~6k verts across a handful of shapes) that is a few milliseconds each."""
    try:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.verts.ensure_lookup_table()

            for i in range(min(len(positions), len(bm.verts))): bm.verts[i].co = positions[i]

            bm.normal_update()
            return [bm.verts[i].normal.copy() for i in range(len(mesh.vertices))]
        finally: bm.free()

    except Exception as error: # Never fail an export over a normal recompute
        report.warn(f"'{mesh.name}': could not recalculate its morphs' normals ({error}); The mesh's own are written.")
        return [Vector(v.normal) for v in mesh.vertices]

def pack_aod_block(out_vertices, triangles, triangle_material, slot_remap, anchors, skinned, report, obj_name, rigged_anchor_bone: int = 0, use_lists: bool = False):
    """Turn collected corners and triangles into (packed vertices, index buffer, runs).

    Triangles group by GLOBAL material index, one or more runs per group:
      - use_lists=True  -> one TRIANGLE LIST run per material (3 indices per triangle).
      - use_lists=False -> TRIANGLE STRIP runs from build_aod_triangle_strips.

    Morph-target blocks MUST use lists: The original ships its morph-linked head as the one and only list block in LARA_HD and the runtime's morph path expects that primitive.
    The skin MUST use strips (See build_aod_triangle_strips). Everything else uses strips. (Which is what the shipped assets do)

    POSITIONS are quantized against a bone anchor: A skinned vertex against both of its bones (the importer blends them back)
    A rigged vertex against the BLOCK's single index bone and not its own dominant bone because that is the anchor the importer re-applies to every vertex in the block.
    Anchoring per-vertex here would desync anything weighted elsewhere."""
    groups = {}
    for triangle, slot in zip(triangles, triangle_material): groups.setdefault(slot_remap.get(slot, 0), []).append(triangle)

    index_buffer, runs = [], []

    for material_index in sorted(groups):
        group_triangles = groups[material_index]

        if use_lists:
            # A run's index count is read as a SIGNED short (AOD_RUN_MAX_INDICES), so big material groups split into several list runs.
            per_run = AOD_RUN_MAX_INDICES // 3

            for first in range(0, len(group_triangles), per_run):
                chunk = group_triangles[first:first + per_run]
                start = len(index_buffer)
                for (a, b, c) in chunk: index_buffer.extend((a, b, c))

                runs.append({"primitive_count": len(chunk), "face_count": len(chunk) * 3, "indices_start": start, "material_index": material_index, "bump": -1, "face_type": AoDFaceType.TRIANGLE_LIST})
        else:
            for strip in build_aod_triangle_strips(group_triangles):
                start = len(index_buffer)
                index_buffer.extend(strip)

                runs.append({"primitive_count": len(strip) - 2, "face_count": len(strip), "indices_start": start, "material_index": material_index, "bump": -1, "face_type": AoDFaceType.TRIANGLE_STRIP})

    # The run fields are 16-bit. Catch an overflow here with a message that says what to do rather than letting the writer raise from deep inside.
    max_start = max((run["indices_start"] for run in runs), default=0)
    max_faces = max((run["face_count"] for run in runs), default=0)

    if max_start > AOD_INDEX_CEILING or max_faces > AOD_RUN_MAX_INDICES:
        kind = "list" if use_lists else "strip"
        report.warn(f"'{obj_name}': {len(index_buffer)} {kind} indices overflow a 16-bit run field (indicesStart {max_start} of {AOD_INDEX_CEILING}, "
                    f"faceCount {max_faces} of {AOD_RUN_MAX_INDICES}; a bigger faceCount hangs the loader). Reduce this mesh's triangle count.")

    if len(out_vertices) > AOD_INDEX_CEILING + 1: report.warn(f"'{obj_name}': {len(out_vertices)} vertices after splitting UV/normal seams; indices are 16-bit, so a block can address {AOD_INDEX_CEILING + 1} at most.")

    packed, overflowed = [], 0
    rigged_anchor = anchors[rigged_anchor_bone] if rigged_anchor_bone < len(anchors) else (0.0, 0.0, 0.0)

    for vertex in out_vertices:
        normal   = tuple(pack_snorm_byte(c) for c in vertex["normal"])
        tangent  = tuple(pack_snorm_byte(c) for c in vertex["tangent"])
        binormal = tuple(pack_snorm_byte(c) for c in vertex["binormal"])
        uv       = pack_aod_uv(vertex["uv"][0], vertex["uv"][1])
        position = vertex["position"]

        if skinned:
            bone_1, bone_2 = vertex["bones"][0], vertex["bones"][1]
            anchor_1 = anchors[bone_1] if bone_1 < len(anchors) else (0.0, 0.0, 0.0)
            anchor_2 = anchors[bone_2] if bone_2 < len(anchors) else (0.0, 0.0, 0.0)

            position_1, overflow_1 = zip(*(pack_aod_position(position[k], anchor_1[k]) for k in range(3)))
            position_2, overflow_2 = zip(*(pack_aod_position(position[k], anchor_2[k]) for k in range(3)))
            overflowed += sum(overflow_1) + sum(overflow_2)

            packed.append({"position_1": position_1, "position_2": position_2, "normal": normal, "tangent": tangent, "binormal": binormal, "weight": pack_aod_weight(vertex["weight"]), "bones": (bone_1 & 0xFF, bone_2 & 0xFF), "uv": uv})
        else:
            quantised, overflow = zip(*(pack_aod_position(position[k], rigged_anchor[k]) for k in range(3)))
            overflowed += sum(overflow)

            packed.append({"position": quantised, "normal": normal, "tangent": tangent, "binormal": binormal, "uv": uv})

    if overflowed: report.warn(f"'{obj_name}': {overflowed} position component(s) exceeded the encodable range and were clamped (the mesh sits very far from its bone).")

    return packed, index_buffer, runs

def order_aod_blocks(rigged_blocks, reference: AoDExportReference, report: ExportReport):
    """ Put the rigged submeshes back into the REFERENCE's block order: Blender hands objects back in name order, which is not file order,
    and the engine walks this array by position for outfit and attachment work.

    Submeshes the scene doesn't have are left out (reported); blocks the reference doesn't know about keep their relative order and go last. """
    order = reference.rigged_order
    if not order:
        # No reference: the imported order (aod_block_order), new blocks after it in name order.
        positions = {aod_object_hash(obj, "Mesh_"): obj.get("aod_block_order", 1 << 30) for obj in bpy.context.scene.objects if obj.type == 'MESH'}
        return sorted(rigged_blocks, key=lambda block: positions.get(block["mesh_id"], 1 << 30))

    by_hash = {block["mesh_id"]: block for block in rigged_blocks}
    ordered = [by_hash.pop(mesh_id) for mesh_id in order if mesh_id in by_hash]
    missing = [mesh_id for mesh_id in order if all(block["mesh_id"] != mesh_id for block in rigged_blocks)]

    extras = [block for block in rigged_blocks if block["mesh_id"] in by_hash]
    ordered.extend(extras)

    if missing:
        names = ", ".join(aod_block_object_name("Mesh_", mesh_id) for mesh_id in missing[:6])
        more  = f" (+{len(missing) - 6} more)" if len(missing) > 6 else ""
        report.warn(f"{len(missing)} submesh(es) of the reference aren't in the scene and were left out: {names}{more}.")

    if extras:
        names = ", ".join(aod_block_object_name("Mesh_", block["mesh_id"]) for block in extras[:6])
        more  = f" (+{len(extras) - 6} more)" if len(extras) > 6 else ""
        print(f"\nNOTE: {len(extras)} submesh(es) aren't in the reference and go last: {names}{more}")

    return ordered

def collect_aod_geometry(context, reference: AoDExportReference, options: dict, report: ExportReport):
    """Walk the scene into the skin block, The rigged blocks, The material table, The .MAP names and the morph jobs. `Skin_*` objects feed the single weighted skin block.
    Everything else becomes a rigged block.
    Returns None when there is nothing to export."""
    objects = collect_exportable_meshes(context)
    if not objects: return None

    name_to_index = reference.bone_name_to_index
    anchors       = reference.abs_translations

    collected = 0
    def log_mesh(obj, vertices, triangles, runs):
        nonlocal collected
        collected += 1
        print(f"\nCollecting Mesh {collected} of {len(objects)}...")
        print(f"  Mesh Name: {obj.name}")
        print(f"  Vertex Count: {len(vertices)}")
        print(f"  Face Count: {len(triangles)}")
        print(f"  Run Count: {len(runs)}")

    materials, map_names, slot_remap = build_aod_material_table(objects, reference, report, rebuild_materials=options.get("rebuild_materials", True))

    skin_objects   = [obj for obj in objects if obj.name.split(".")[0].upper().startswith("SKIN_")]
    rigged_objects = [obj for obj in objects if obj not in skin_objects]

    # ---------------------------------
    # MESH1 - merge every Skin_ object
    # ---------------------------------

    skin_block = None
    if skin_objects:
        merged_vertices, merged_indices, merged_runs = [], [], []
        skin_id = aod_object_hash(skin_objects[0], "Skin_")

        for obj in skin_objects:
            out_vertices, triangles, triangle_material = collect_aod_object_corners(obj, name_to_index, True, report)

            packed, index_buffer, runs = pack_aod_block(out_vertices, triangles, triangle_material, slot_remap[obj.name], anchors, True, report, obj.name)
            log_mesh(obj, packed, triangles, runs)

            vertex_base = len(merged_vertices)
            index_base  = len(merged_indices)
            merged_vertices.extend(packed)
            merged_indices.extend(index + vertex_base for index in index_buffer)

            for run in runs:
                run = dict(run)
                run["indices_start"] += index_base
                merged_runs.append(run)

        # pack_aod_block can only see one object's buffer, so re-check the MERGED offsets.
        merged_max_start = max((run["indices_start"] for run in merged_runs), default=0)
        if merged_max_start > AOD_INDEX_CEILING:
            report.warn(f"The merged skin block holds {len(merged_indices)} indices and a run starts at {merged_max_start}, past the 16-bit limit "
                        f"of {AOD_INDEX_CEILING}. The skin is one block and can't be split: reduce the skinned triangle count.")

        skin_block = {"skin_unknown": reference.model.skin_unknown if reference.model else 0, "skin_id": skin_id, "vertices": merged_vertices, "indices": merged_indices, "runs": merged_runs}

    # ---------------------------------
    # MESH2 - one block per other mesh
    # ---------------------------------

    rigged_blocks, morph_jobs = [], []

    # A rigged block may follow an attachment node (an eye, a prop) instead of a skeleton bone: those bones count on after the skeleton's,
    # and an index past the anchors packs in model space.
    bone_count = len(anchors)
    rigged_name_to_index = dict(name_to_index)
    for k, name in enumerate(reference.node_bone_names): rigged_name_to_index.setdefault(name, bone_count + k) # armatures imported before the node Empties

    for obj in rigged_objects:
        out_vertices, triangles, triangle_material = collect_aod_object_corners(obj, rigged_name_to_index, False, report)

        # A mesh parented to a node Empty follows that node.
        node = aod_node_of(obj)
        node_index = reference.node_index_of(node) if node is not None else None
        if node is not None and node_index is None: report.warn(f"'{obj.name}' is parented to '{node.name}', which isn't an attachment node of the exported skeleton; it follows its vertex groups instead.")

        # Pick the block's single index bone BEFORE packing, so every vertex quantises against the anchor the importer will re-apply and so a .TMT can subtract that same anchor.
        bone_histogram = {}
        for vertex in out_vertices:
            bone = vertex["bones"][0]
            bone_histogram[bone] = bone_histogram.get(bone, 0) + 1

        index_bone = max(bone_histogram, key=bone_histogram.get) if bone_histogram else 0
        if node_index is not None:
            index_bone, bone_histogram = bone_count + node_index, {}
            # A node block's positions are model space and turn about the node's pivot: a mesh far from it has lost its placement.
            if out_vertices:
                centre = sum((Vector(vertex["position"]) for vertex in out_vertices), Vector()) / len(out_vertices)
                pivot = aod_node_rest_matrix(node).translation
                if (centre - pivot).length > AOD_NODE_FAR:
                    report.warn(f"'{obj.name}' sits {(centre - pivot).length:.0f} units from its node '{node.name}' (centre {tuple(round(c, 1) for c in centre)}, "
                                f"pivot {tuple(round(c, 1) for c in pivot)}). It's written where it appears relative to the Empty: check its parenting / transforms.")

        if len(bone_histogram) > 1:
            report.warn(f"'{obj.name}': rigged submeshes follow ONE bone; vertices weighted to other bones will move with bone {index_bone}. Use a 'Skin_' object for multi-bone deformation.")

        # The original ships every rigged block as strips EXCEPT the morph-target head, which
        # is a triangle list (51 of LARA_HD's 52 rigged blocks are strips, and the one list
        # block is exactly the .TMT-linked head). So morph blocks use lists, everything else
        # uses strips, regardless of size.
        shape_keys = obj.data.shape_keys
        has_morphs = bool(shape_keys and len(shape_keys.key_blocks) > 1)

        packed, index_buffer, runs = pack_aod_block(out_vertices, triangles, triangle_material, slot_remap[obj.name], anchors, False, report, obj.name, rigged_anchor_bone=index_bone, use_lists=has_morphs)
        log_mesh(obj, packed, triangles, runs)

        mesh_hash = aod_object_hash(obj, "Mesh_")
        meta      = reference.rigged_meta.get(mesh_hash, {})

        # Shipped blocks are either flags 1 / anim bone -1 (a skeleton bone) or flags 5 / both indices = the attachment node.
        flags, block_bone, anim_bone = meta.get("flags", 1), index_bone, meta.get("anim_bone", -1)
        if index_bone >= bone_count: flags, block_bone, anim_bone = flags | AOD_BLOCK_ATTACHED, index_bone - bone_count, index_bone - bone_count
        elif flags & AOD_BLOCK_ATTACHED: flags, anim_bone = flags & ~AOD_BLOCK_ATTACHED, -1

        rigged_blocks.append({"unknown": meta.get("unknown", 0), "flags": flags, "mesh_id": mesh_hash, "index_bone": block_bone, "anim_bone": anim_bone, "vertices": packed, "indices": index_buffer, "runs": runs})

        # Hand the SAME corner-split vertices to the morph job, so the .TMT is built over an
        # identical vertex set, order and count: the equality the runtime demands.
        if options.get("export_morphs", True) and has_morphs: morph_jobs.append((obj, out_vertices, index_bone, mesh_hash))

    rigged_blocks = order_aod_blocks(rigged_blocks, reference, report)

    return {"skin_block": skin_block, "rigged_blocks": rigged_blocks, "materials": materials, "map_names": map_names, "morph_jobs": morph_jobs}

# ------------------------------------------------------------------------------------------
# EXPORT - MORPH TARGETS (.TMT)
# ------------------------------------------------------------------------------------------

def read_aod_reference_tmt_hash(reference_chr_path: str, obj_name: str) -> int | None:
    """Recover a companion .TMT's own header hash from the reference model.

    A .TMT carries TWO hashes: `linkedSubmeshHash`, which points at the CHR submesh the morphs drive (Always known: it's the Mesh_<hash> name) and the file's own `TMTHash` which isn't derivable from anything in the Blender scene.
    Hashing the object name would produce a hash of a hash string which is not what the original stores so the reference's value is reused instead.
    The shipped convention names the morph file after the MODEL (LARA_HD.CHR -> LARA_HD.TMT) with the object-named form tried as a fallback."""
    directory = os.path.dirname(reference_chr_path)
    base      = os.path.splitext(os.path.basename(reference_chr_path))[0]

    for candidate in (os.path.join(directory, f"{base}.TMT"), os.path.join(directory, f"{obj_name.split('.')[0]}.TMT")):
        if not os.path.exists(candidate): continue

        tmt_hash = read_aod_tmt_hash(candidate)
        if tmt_hash is not None: return tmt_hash

    return None

def collect_aod_morph_payload(obj, out_vertices, index_bone, mesh_hash, reference: AoDExportReference, report: ExportReport, reference_path: str | None = None):
    """Build the .TMT contents from an object's shape keys, over the SAME corner-split vertex set the CHR block used (in the same order) so the vertex counts match exactly.

    Semantics worked out from LARA_HD.TMT:
      base (shape 0)   ABSOLUTE bone-local position (co - anchor, the same space the CHR encodes), ABSOLUTE unit normal, ABSOLUTE UV.
      morph (shape k)  position DELTA, normal DELTA (base + delta stays unit length), and the UV copied verbatim from the base; Every participating entry in the original had uv == base_uv, so it is neither a delta nor zero.

    Position deltas are rotation-only: A difference cancels the anchor out.
    Normal deltas need real per-shape normals which Blender doesn't store for shape keys hence the recompute."""
    mesh = obj.data
    keys = mesh.shape_keys.key_blocks

    if "Basis" not in keys or len(keys) < 2: return None

    morph_keys = [key for key in keys if key.name != "Basis"]
    if not morph_keys: return None

    to_reference  = aod_armature_space_matrix(obj)
    linear        = to_reference.to_3x3()
    normal_matrix = linear.inverted_safe().transposed()
    anchors       = reference.abs_translations
    anchor        = Vector(anchors[index_bone]) if index_bone < len(anchors) else Vector((0.0, 0.0, 0.0))
    vertex_count  = len(mesh.vertices)

    basis_co = [keys["Basis"].data[i].co.copy() for i in range(vertex_count)]

    def to_reference_unit(normals): return [((normal_matrix @ n).normalized() if n.length > 0 else Vector((0.0, 0.0, 1.0))) for n in normals]

    base_normals_by_vertex = to_reference_unit(compute_vertex_normals(mesh, basis_co, report))

    shape_normals, shape_deltas = [], []
    for key in morph_keys:
        key_co = [key.data[i].co.copy() for i in range(vertex_count)]
        shape_normals.append(to_reference_unit(compute_vertex_normals(mesh, key_co, report)))
        shape_deltas.append([key_co[i] - basis_co[i] for i in range(vertex_count)])

    base_positions, base_normals, base_uvs = [], [], []
    morph_positions = [[] for _ in morph_keys]
    morph_normals   = [[] for _ in morph_keys]
    morph_uvs       = [[] for _ in morph_keys]

    for vertex in out_vertices:
        source_index = vertex["source_vertex"]
        position     = Vector(vertex["position"])
        base_normal  = base_normals_by_vertex[source_index]

        base_positions.append(tuple(position - anchor)) # Bone-local absolute == CHR space
        base_normals.append((base_normal.x, base_normal.y, base_normal.z))
        base_uvs.append(vertex["uv"])

        for morph_index in range(len(morph_keys)):
            delta = linear @ shape_deltas[morph_index][source_index]
            morph_positions[morph_index].append((delta.x, delta.y, delta.z))

            normal_delta = shape_normals[morph_index][source_index] - base_normal
            morph_normals[morph_index].append((normal_delta.x, normal_delta.y, normal_delta.z))
            morph_uvs[morph_index].append(vertex["uv"]) # Base UV, copied (not a delta, not zero)

    tmt_hash = None
    try: tmt_hash = int(str(obj.get("aod_tmt_hash", "")), 16) # stored by the .TMT import
    except ValueError: pass
    if tmt_hash is None and reference_path: tmt_hash = read_aod_reference_tmt_hash(reference_path, obj.name)
    if tmt_hash is None: tmt_hash = get_hash_value(obj.name.split(".")[0])

    return {"tmt_hash": tmt_hash, "linked_submesh_hash": mesh_hash, "base_positions": base_positions, "base_normals": base_normals, "base_uvs": base_uvs, "morph_positions": morph_positions, "morph_normals": morph_normals, "morph_uvs": morph_uvs}

def export_aod_morph(self, context, file_path: str, reference_path: str) -> set[str]:
    """Write only a .TMT from the active mesh's shape keys (Basis = base shape, every other key = one morph), for a CHR left as it is.

    The morphs address the CHR block's vertices by index and the CHR importer keeps them one Blender vertex each, so vertex i of the mesh is
    vertex i of the block: the topology must be the imported one (same count and order; editing shapes is fine, adding or deleting vertices
    isn't). The block's bone and the bone anchors come from the reference .CHR; the file's own TMT hash from the reference's .TMT."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MORPH TARGETS: {file_path}...\n")
    leave_edit_mode()
    obj = context.active_object
    if obj is None or obj.type != 'MESH' or not obj.data.shape_keys or len(obj.data.shape_keys.key_blocks) < 2:
        return report.error("Make the morphing mesh active (it needs a Basis and at least one more shape key).")
    if "Basis" not in obj.data.shape_keys.key_blocks: return report.error(f"'{obj.name}' has no shape key named Basis (the base shape).")
    try: model = CHR(reference_path, decode_geometry=False, verbose=False)
    except (OSError, ReadError, IndexError, ValueError) as error: return report.error(f"Could not read the reference .CHR: {error}")

    mesh_hash = aod_object_hash(obj, "Mesh_")
    block = next((b for b in model.mesh2 if b["mesh_id"] == mesh_hash), None)
    if block is None: return report.error(f"{os.path.basename(reference_path)} has no rigged block {aod_block_object_name('Mesh_', mesh_hash)} (from '{obj.name}').")
    mesh = obj.data
    if len(mesh.vertices) != block["vertex_count"]:
        return report.error(f"'{obj.name}' has {len(mesh.vertices)} vertices, its block in {os.path.basename(reference_path)} {block['vertex_count']}: a "
                            "morph-only export needs the imported topology (export the .CHR with its morphs instead).")

    to_reference = aod_armature_space_matrix(obj)
    uv_data = mesh.uv_layers.active.data if mesh.uv_layers.active else None
    vertex_uv = [(0.0, 0.0)] * len(mesh.vertices)
    if uv_data is not None:
        for loop in mesh.loops: vertex_uv[loop.vertex_index] = tuple(uv_data[loop.index].uv)
    basis = mesh.shape_keys.key_blocks["Basis"].data
    out_vertices = [{"source_vertex": i, "position": tuple(to_reference @ basis[i].co), "uv": vertex_uv[i]} for i in range(len(mesh.vertices))]

    anchors = types.SimpleNamespace(abs_translations=list(model.abs_translations))
    anchor_bone = len(model.abs_translations) if block["flags"] & AOD_BLOCK_ATTACHED else block["parent_bone"] # attached: model space
    payload = collect_aod_morph_payload(obj, out_vertices, anchor_bone, mesh_hash, anchors, report, reference_path=reference_path)
    if payload is None: return report.error(f"'{obj.name}' has no morph shape keys besides Basis.")
    print(f"Mesh Name: {obj.name}")
    print(f"Morph Target Count: {len(payload['morph_positions'])}")
    print(f"Vertex Count: {len(out_vertices)}")
    try: write_aod_tmt_file(file_path, **payload)
    except OSError as error: return report.error(f"Could not write {file_path}: {error}")
    print("\nMORPH EXPORT COMPLETE!")
    return report.finish("morph targets", file_path, start_time)

# ------------------------------------------------------------------------------------------
# EXPORT - WRITERS
# ------------------------------------------------------------------------------------------

def write_aod_weighted_vertex(writer: Writer, vertex: dict):
    """One weighted (skin block) vertex record (38 bytes)."""
    writer.vec3ss(vertex["position_1"]); writer.vec3ss(vertex["position_2"])

    normal, tangent, binormal = vertex["normal"], vertex["tangent"], vertex["binormal"]
    writer.vec3sb(normal);  writer.vec3sb(normal)   # Primary + secondary normal
    writer.vec3sb(tangent); writer.vec3sb(binormal) # Primary frame
    writer.vec3sb(tangent); writer.vec3sb(binormal) # Secondary frame

    # Both frames are written identically because the bind difference between the two bones is translation-only in every shipped model we've measured.
    writer.short(vertex["weight"])
    writer.ubyte(vertex["bones"][0]); writer.ubyte(vertex["bones"][1])
    writer.vec2ss(vertex["uv"])

def write_aod_rigged_vertex(writer: Writer, vertex: dict):
    """One rigged (single-bone block) vertex record (19 bytes)."""
    writer.vec3ss(vertex["position"])
    writer.vec3sb(vertex["normal"]); writer.vec3sb(vertex["tangent"]); writer.vec3sb(vertex["binormal"])
    writer.vec2ss(vertex["uv"])

def write_aod_runs(writer: Writer, runs: list[dict]):
    """The run table. primitiveCount / faceCount / indicesStart are UNSIGNED 16-bit
    CHR.bt calls them `short` but the original skin's indicesStart reaches 58,582 and writing them signed overflowed at 32,767."""
    writer.uint32(len(runs))

    for run in runs:
        writer.ushort(run["primitive_count"]); writer.ushort(run["face_count"]); writer.ushort(run["indices_start"])
        writer.ushort(run["material_index"]);  writer.short(run["bump"]);        writer.ushort(run["face_type"])

def write_aod_index_buffer(writer: Writer, indices: list[int]):
    """The block's shared index buffer: a u32 count followed by ushort indices."""
    writer.uint32(len(indices))
    for index in indices: writer.ushort(index)

def build_aod_embedded_stub_block(names, diffuse_pixel=b"\xff\x7f\x7f\xff", normal_pixel=b"\xff\x80\x80\xff") -> bytes:
    """Regenerate the trailing stub block for a remaster export: A u32 count plus one 32-byte 1x1 texture per .MAP entry.

    The remaster ignores these pixels, but the block must exist and its count MUST equal the .MAP entry count; A mismatch is a load-time crash. Verified byte-identical to LARA_HD's
    84 stubs: `use` is 4 for normal maps (_N) and 2 otherwise, and the stored pixel is a flat tangent normal for the former, a neutral diffuse for the latter. """
    writer = Writer(None)
    writer.uint32(len(names))

    for name in names:
        is_normal = name.upper().endswith("_N")
        writer.uint32(21) # D3DFMT_A8R8G8B8
        writer.write("6I", 4 if is_normal else 2, 1, 1, 1, 1, 4)
        writer.write_bytes(normal_pixel if is_normal else diffuse_pixel)

    return bytes(writer.file)

def build_aod_map_bytes(names: list[str]) -> bytes:
    """Serialise a texture name list: a slot holds 15 characters plus a terminator (aod_material_texture_names warns of longer names)."""
    writer = Writer(None)
    writer.uint32(len(names))

    for name in names:
        encoded = name.encode("ascii", "replace")[:AOD_MAP_NAME_LEN]
        writer.write_bytes(encoded + b"\0" * (AOD_MAP_ENTRY_SIZE - len(encoded)))

    return bytes(writer.file)

def write_aod_map_file(path: str, names: list[str]) -> None:
    """Write a .MAP, Creating the folder if the user exported somewhere new."""
    folder = os.path.dirname(path)
    if folder and not os.path.isdir(folder): os.makedirs(folder, exist_ok=True)

    with open(path, "wb") as map_file: map_file.write(build_aod_map_bytes(names))

def build_aod_tmt_bytes(tmt_hash, linked_submesh_hash, base_positions, base_normals, base_uvs, morph_positions, morph_normals=None, morph_uvs=None) -> bytes:
    """
    Assemble a .TMT from a base shape plus N morph shapes.

    base_*          : per-vertex ABSOLUTE data (bone-local positions, unit normals, UVs).
    morph_positions : one base-subtracted delta list per morph target.
    morph_normals   : matching normal deltas; defaults to zero, which flattens the shading
                      response of the morph rather than breaking it.
    morph_uvs       : matching UVs. The shipped files repeat the BASE UV here, so callers
                      should pass that; the zero default exists only for completeness.
    """
    vertex_count = len(base_positions)
    morph_count  = len(morph_positions)

    if morph_normals is None: morph_normals = [[(0.0, 0.0, 0.0)] * vertex_count for _ in range(morph_count)]
    if morph_uvs is None:     morph_uvs     = [[(0.0, 0.0)] * vertex_count for _ in range(morph_count)]

    writer = Writer(None)
    writer.write_bytes(AOD_TMT_MAGIC)
    writer.write("BHB", AOD_TMT_HEADER_SIZE, vertex_count & 0xFFFF, 0)
    writer.write("6I", tmt_hash & 0xFFFFFFFF, linked_submesh_hash & 0xFFFFFFFF, morph_count, vertex_count, AOD_TMT_UNKNOWN, 0)

    for v in range(vertex_count):
        position, normal, uv = base_positions[v], base_normals[v], base_uvs[v]
        writer.write(TMT_RECORD, position[0], position[1], position[2], normal[0], normal[1], normal[2], uv[0], uv[1])

        for m in range(morph_count):
            position, normal, uv = morph_positions[m][v], morph_normals[m][v], morph_uvs[m][v]
            writer.write(TMT_RECORD, position[0], position[1], position[2], normal[0], normal[1], normal[2], uv[0], uv[1])

    return bytes(writer.file)

def write_aod_tmt_file(path: str, *args, **kwargs) -> None:
    """Write a .TMT built from `build_aod_tmt_bytes`' arguments."""
    with open(path, "wb") as morph_file: morph_file.write(build_aod_tmt_bytes(*args, **kwargs))

# ------------------------------------------------------------------------------------------
# EXPORT - OPTIONAL PASSES AND VALIDATION
# ------------------------------------------------------------------------------------------

def aod_bind_worlds(locals_: list, parents: list[int]) -> list:
    """Accumulated bind matrices (row vectors: world = local x parent world), parents resolved in any order."""
    worlds = [None] * len(locals_)
    def world(i: int, depth: int = 0):
        if worlds[i] is None:
            parent = parents[i] if i else -1
            worlds[i] = locals_[i] @ world(parent, depth + 1) if 0 <= parent < len(locals_) and parent != i and depth < len(locals_) else locals_[i]
        return worlds[i]
    return [world(i) for i in range(len(locals_))]

def apply_aod_custom_proportions(reference: AoDExportReference, arm: bpy.types.Object | None):
    """Rewrite the bind-pose TRANSLATION of every bone the armature's rest pose moved (bind rotations stay), then rebuild the absoluteBind
    of every bone whose bind changed. Bones that weren't moved keep their bytes, so an untouched rig writes the reference skeleton as is.

    absoluteBind is the inverse of the accumulated bind (absoluteBind x world = I, row vectors) in 73 of the 88 shipped CHRs; the other 15
    carry a fixed per-bone offset D = absoluteBind x world (authored at a slightly different pose), so the new one is D x inverse(new world),
    which is exactly the inverse for the consistent files. preTransform / postTransform are zero in every file (filled at run time).
    Mutates the reference's prefix bytes and recomputes the anchors so geometry packed afterwards lands in the NEW skeleton's space."""

    print("\nCollecting skeleton data...")
    print(f"  Bone Count: {len(reference.bone_names)} (the reference's)")
    if arm is None:
        print("  NOTE: No armature in the scene; The reference's skeleton is written as is.")
        return

    prefix = bytearray(reference.prefix_bytes)
    patcher = Writer(prefix)
    base   = reference.model.skeleton_offset
    bones  = arm.data.bones
    reader = Reader(reference.prefix_bytes)
    moved = []

    for index, name in enumerate(reference.bone_names):
        bone = bones.get(name)
        if bone is None: continue

        parent_index = reference.bone_parents[index]
        parent_bone  = bones.get(reference.bone_names[parent_index]) if index != 0 and parent_index < len(reference.bone_names) else None
        parent_head  = parent_bone.head_local if parent_bone else Vector((0.0, 0.0, 0.0))

        local = bone.head_local - parent_head
        old = reader.seek(base + index * AOD_BONE_STRIDE + AOD_BONE_BIND_TRANSLATION_OFFSET).vec3f()
        if max(abs(local[k] - old[k]) for k in range(3)) < AOD_BONE_MOVED_TOLERANCE: continue
        patcher.seek(base + index * AOD_BONE_STRIDE + AOD_BONE_BIND_TRANSLATION_OFFSET)
        patcher.vec3f((local.x, local.y, local.z))
        moved.append(name)

    if not moved: return
    listed = ", ".join(moved[:8]) + (" ..." if len(moved) > 8 else "")
    print(f"  NOTE: {len(moved)} bone(s) moved in the rest pose; Writing their new bind: {listed}")

    # absoluteBind follows the new binds, keeping each bone's original offset from the exact inverse.
    skeleton = reference.model.skeleton
    parents = [int(p) for p in reference.bone_parents]
    old_locals = [np.array(bone["bind_pose"], dtype=np.float64) for bone in skeleton]
    reader = Reader(bytes(prefix))
    new_locals = []
    for i, old in enumerate(old_locals):
        local = old.copy()
        local[3, :3] = reader.seek(base + i * AOD_BONE_STRIDE + AOD_BONE_BIND_TRANSLATION_OFFSET).vec3f()
        new_locals.append(local)
    old_worlds, new_worlds = aod_bind_worlds(old_locals, parents), aod_bind_worlds(new_locals, parents)
    for i, bone in enumerate(skeleton):
        if np.array_equal(old_worlds[i], new_worlds[i]): continue
        offset = np.array(bone["absolute_bind"], dtype=np.float64) @ old_worlds[i]
        absolute = offset @ np.linalg.inv(new_worlds[i])
        patcher.seek(base + i * AOD_BONE_STRIDE + AOD_BONE_ABSOLUTE_BIND_OFFSET)
        for row in absolute: patcher.vec4f(tuple(float(v) for v in row))

    reference.prefix_bytes = bytes(prefix)

    # The anchors moved with the bones, so recompute them from the patched skeleton.
    reader = Reader(reference.prefix_bytes)
    local_translations = [reader.seek(base + i * AOD_BONE_STRIDE + AOD_BONE_BIND_TRANSLATION_OFFSET).vec3f() for i in range(reference.model.bone_count)]
    reference.abs_translations = compute_aod_abs_translations(local_translations, reference.bone_parents)

def validate_aod_texture_files(map_names, reference: AoDExportReference, report: ExportReport):
    """Warn about .MAP entries the game won't be able to load.

    A remaster .CHR does not carry its textures: the engine reads the name list and loads Game/TEX/<name>.DDS for each entry into a 512x512 BC7 texture array.
    A missing or wrongly formatted file doesn't crash (the game rejects it and the slot shows DEF_*), it just renders wrong, which is why these are only warnings.
    Names already in the reference .MAP are known-good by definition so only new ones are checked.

    Warns only: The user may be about to install the textures."""
    new_names = [name for name in map_names if name not in set(reference.map_names)]
    if not new_names: return

    tex_dir = aod_texture_dir(reference.path)

    if not os.path.isdir(tex_dir):
        report.warn(f"{len(new_names)} new texture name(s) were added to the .MAP ({', '.join(new_names[:6])}). The game loads these as Game/TEX/<name>.DDS; make sure those files exist or the level will fail to load.")
        return

    try: present = {os.path.splitext(f)[0].upper() for f in os.listdir(tex_dir)}
    except OSError: return

    missing = [name for name in new_names if name.upper() not in present]

    if missing:
        listed = ", ".join(missing[:8])
        more   = f" (+{len(missing) - 8} more)" if len(missing) > 8 else ""
        report.warn(f"{len(missing)} texture(s) in the .MAP are missing from {tex_dir}: {listed}{more}. "
                    "The game falls back to the DEF_* textures for them (no crash, but flat). Add .DDS files with these names.")

    # -- FORMAT -- the game only takes 512x512 BC7 (DX10) with 6 mips; See check_aod_hd_dds.
    bad_format = []
    for name in new_names:
        if name.upper() not in present: continue
        problems = check_aod_hd_dds(os.path.join(tex_dir, f"{name}.DDS"))
        if problems: bad_format.append(f"{name} ({'; '.join(problems)})")

    if bad_format:
        more = f" (+{len(bad_format) - 6} more)" if len(bad_format) > 6 else ""
        report.warn(f"{len(bad_format)} new .DDS file(s) won't load as HD textures: {' | '.join(bad_format[:6])}{more}. "
                    f"HD textures must be {AOD_HD_TILE_SIZE}x{AOD_HD_TILE_SIZE}, BC7_UNORM in a DX10 header, {AOD_HD_TILE_MIPS} mips.")

def check_aod_tile_budget(map_names: list[str], model_base: str, reference: AoDExportReference, report: ExportReport):
    """Estimate the HD tile use of every zone this model is loaded in, with the new .MAP in place, and warn about the zones that would pass 767.

    This is the real cause of "custom textures crash the level on load" (see the HD TEXTURE TILES block in aod_common.py): Each zone holds
    one 768-layer texture array shared by the preloaded Lara/Kurtis/weapon textures, the zone and every character in the level.
    The estimate counts every character the level's GMX lists, so it's an upper bound."""
    game_root = aod_game_root(reference.path)
    if not os.path.isdir(os.path.join(game_root, "AREA")): return

    only_levels = aod_levels_using_model(game_root, model_base)
    if only_levels is not None and not only_levels: only_levels = None # A model no level lists (custom name, cutscene-only): check everything.

    before = {row["zone"]: row for row in estimate_aod_tile_usage(game_root, only_levels=only_levels)}
    after  = estimate_aod_tile_usage(game_root, overrides={model_base: map_names}, only_levels=only_levels)
    if not after: return

    # Vanilla is known to load, and the estimate is an upper bound (vanilla PARIS1_Z0 already counts a few over 767), so what matters is
    # how many tiles THIS export adds to a zone that's over, or close to, the limit.
    grown   = [(row, row["used"] - before.get(row["zone"], row)["used"]) for row in after]
    added   = max(delta for _row, delta in grown)
    scope   = "every zone (it's preloaded at boot)" if only_levels is None and model_base.upper() in AOD_HD_PRELOADED_MAPS else f"{len({row['level'] for row in after})} level(s)"
    over    = [(row, delta) for row, delta in grown if delta > 0 and row["headroom"] < 0]
    tight   = [(row, delta) for row, delta in grown if delta > 0 and 0 <= row["headroom"] < 16]

    print("\nEstimating the HD texture budget...")
    print(f"  Added Textures: {added} (across {scope})")
    print(f"  Tightest Zone: {after[0]['zone']} ({after[0]['used']} of {AOD_HD_TILE_USABLE} at most)")

    if over:
        listed = ", ".join(f"{row['zone']} +{delta} -> {row['used']}/{AOD_HD_TILE_USABLE}" for row, delta in over[:6])
        more = f" (+{len(over) - 6} more)" if len(over) > 6 else ""
        report.warn(f"Likely to crash on load: this model adds HD textures to {len(over)} zone(s) already at the {AOD_HD_TILE_USABLE}-texture limit: {listed}{more}. "
                    "A zone keeps Lara, Kurtis, the weapons, the zone and every character of the level in one texture array. "
                    "Reuse texture names that are already loaded (Lara's, the weapons', the level's) or overwrite existing .DDS files instead of adding names.")
    elif tight:
        row, delta = tight[0]
        report.warn(f"Tight HD texture budget: {row['zone']} is at about {row['used']}/{AOD_HD_TILE_USABLE} after this export (+{delta}, upper-bound estimate). A few more unique texture names in that level will crash it on load.")

def validate_aod_material_table(materials: list[dict], texture_count: int, report: ExportReport):
    """The engine checks none of these, so a bad index is a heap overwrite or a garbage texture pointer at draw time (see CHR.bt ENGINE RULES)."""
    for index, material in enumerate(materials):
        indices = material["indices"]

        if len(indices) > AOD_MATERIAL_MAX_TEXTURES: report.warn(f"Material {index} lists {len(indices)} textures; the engine has room for {AOD_MATERIAL_MAX_TEXTURES} and overwrites the next material with the rest.")

        bad = [value for value in indices if value != AOD_NO_TEXTURE and not 0 <= value < texture_count]
        if bad: report.warn(f"Material {index} points at texture slot(s) {bad} but the model only has {texture_count}; the game would bind a garbage texture pointer and crash when it draws this material.")

# ------------------------------------------------------------------------------------------
# EXPORT - ENTRY POINT
# ------------------------------------------------------------------------------------------

def export_aod_model(self, context, file_path: str, reference_path: str | None, options: dict) -> set[str]:
    """Export the scene to an Angel of Darkness (Remastered) .CHR, plus the companion .MAP and one .TMT per morphed submesh.

    The skeleton (header, attachment chains, bones) comes from the armature's AoD data when it has some (build_aod_skeleton_out), else
    from the reference .CHR, with bones moved in the rest pose rewritten (apply_aod_custom_proportions). The reference is optional when
    the armature carries the data; it then only seeds the materials, the block order and a stand-in skin block. `Skin_*` objects go into
    the single weighted skin block, meshes on an attachment node Empty follow that node, every other mesh becomes a single-bone block.

    options: rebuild_materials (also writes the .MAP; always on without a reference), export_morphs (both bool)."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...")
    leave_edit_mode()

    arm = aod_export_armature(context)
    own_skeleton = arm is not None and arm.data.xrm_aod.enabled

    if reference_path and not os.path.exists(reference_path): return report.error(f"The reference .CHR doesn't exist: {reference_path}")
    if not reference_path and not own_skeleton:
        return report.error("Nothing to take the skeleton from: pick a reference .CHR, or export an armature imported by this version of the add-on (Armature > Angel of Darkness data).")

    # The output NAME matters as much as the folder: the engine resolves a model's texture list as Game/AREA/<name>.MAP and its morphs as <name>.TMT.
    out_base = os.path.splitext(os.path.basename(file_path))[0]
    ref_base = os.path.splitext(os.path.basename(reference_path))[0] if reference_path else out_base

    if out_base.upper() != ref_base.upper():
        report.warn(f"The output is named '{out_base}.CHR' but the reference model is '{ref_base}.CHR'. The game finds a model's .MAP "
                    f"(Game/AREA/{out_base}.MAP) and .TMT by the model name, so this only replaces a character the game loads as '{out_base}'.")

    try: reference = AoDExportReference(reference_path or None, out_base, report)
    except (OSError, ReadError, IndexError, ValueError) as error: return report.error(f"Could not read the reference .CHR: {error}")
    if not reference.path: reference.path = file_path # the texture and tile checks look for the game folders around the output instead

    if own_skeleton: reference.use_skeleton(build_aod_skeleton_out(arm, report))
    else: apply_aod_custom_proportions(reference, arm)
    if reference.model is None: options = dict(options, rebuild_materials=True) # no reference materials to keep

    collected = collect_aod_geometry(context, reference, options, report)
    if collected is None: return report.error("No visible mesh objects found in the scene to export.")

    skin       = collected["skin_block"]
    map_names  = collected["map_names"]
    rebuilding = options.get("rebuild_materials", True)

    # The embedded block is regenerated from map_names (one stub per entry), so that's the texture count the materials must stay under.
    validate_aod_material_table(collected["materials"], len(map_names), report)

    for block in [skin] + collected["rigged_blocks"]:
        if not block: continue
        bad_runs = [run["material_index"] for run in block["runs"] if not 0 <= run["material_index"] < len(collected["materials"])]
        if bad_runs: report.warn(f"A mesh block uses material index(es) {sorted(set(bad_runs))} but only {len(collected['materials'])} material(s) are written.")

    # Built in memory first: the file may be the reference itself, which a failure halfway through writing would destroy.
    try:
        writer = Writer(None)

        # 1) HEADER + ATTACHMENT CHAINS + SKELETON (from the armature, or the reference's bytes). textureDataOffset is backpatched at the end.
        writer.write_bytes(reference.prefix_bytes)
        mesh_offset = writer.tell()

        # 2) MESH1 - the skin block.
        #    A scene with no Skin_ object (a head-only or accessory-only edit) keeps the reference's block verbatim: the engine still
        #    expects the character's whole skinned body there. Without a reference the block is empty (no vertices, no runs).
        if skin is None and reference.model is not None:
            writer.write_bytes(reference.model.skin_raw)
            print(f"\nNOTE: The scene has no 'Skin_' object; The reference's skin block is kept ({reference.model.skin_vertex_count} vertices).")
        elif skin is None:
            writer.uint32(0); writer.uint32(0); writer.uint32(0); writer.uint32(0)
            write_aod_index_buffer(writer, []); write_aod_runs(writer, [])
            report.warn("The scene has no 'Skin_' object, so the skin block is empty: only the single-bone blocks are drawn.")
        else:
            writer.uint32(0); writer.uint32(skin["skin_unknown"]) # the size word is backpatched below
            writer.uint32(skin["skin_id"] & 0xFFFFFFFF); writer.uint32(len(skin["vertices"]))

            for vertex in skin["vertices"]: write_aod_weighted_vertex(writer, vertex)

            write_aod_index_buffer(writer, skin["indices"])
            write_aod_runs(writer, skin["runs"])

        # 3) MESH2 - the rigged blocks, in reference order.
        writer.uint32(len(collected["rigged_blocks"]))

        for block in collected["rigged_blocks"]:
            writer.uint32(block["unknown"]); writer.uint32(block["flags"])
            writer.uint32(block["mesh_id"] & 0xFFFFFFFF); writer.uint32(block["index_bone"] & 0xFFFFFFFF)
            writer.int32(block["anim_bone"]); writer.uint32(len(block["vertices"]))

            for vertex in block["vertices"]: write_aod_rigged_vertex(writer, vertex)

            write_aod_index_buffer(writer, block["indices"])
            write_aod_runs(writer, block["runs"])

        # 4) The word opening the mesh data holds its size (the rest of both blocks), then pad to the 16-byte boundary the texture section starts on.
        writer.write_at(mesh_offset, "I", writer.tell() - mesh_offset - 4)
        writer.align(AOD_TEXTURE_ALIGN)

        # 5) MATERIAL SECTION.
        texture_offset = writer.tell()
        writer.uint32(len(collected["materials"]))

        for material in collected["materials"]:
            writer.int32(material["flags"]); writer.int32(len(material["indices"]))
            for texture_index in material["indices"]: writer.int32(-1 if texture_index == AOD_NO_TEXTURE else texture_index)

        # 6) EMBEDDED STUB BLOCK - regenerated so its count matches the .MAP exactly.
        writer.write_bytes(build_aod_embedded_stub_block(map_names))

        # 7) Backpatch the header's textureDataOffset. Everything before the material
        #    section kept its size, so nothing else moves.
        writer.seek(4)
        writer.uint32(texture_offset)
        writer.save(file_path)

    except Exception as error:
        traceback.print_exc()
        return report.error(str(error))

    companions = []

    # -- COMPANION .MAP -- written whenever the materials are rebuilt: the .CHR's material indices point into this list.
    if rebuilding:
        validate_aod_texture_files(map_names, reference, report)

        try: check_aod_tile_budget(map_names, out_base, reference, report)
        except (OSError, ReadError) as error: report.warn(f"Could not estimate the HD texture budget: {error}")

        map_paths = resolve_aod_output_map_paths(file_path)

        for map_path in map_paths:
            try: write_aod_map_file(map_path, map_names)
            except OSError as error: report.warn(f"Could not write {map_path}, which the .CHR's materials point into: {error}")
            else: companions.append(os.path.relpath(map_path, os.path.dirname(file_path)))

        if not any(os.path.basename(os.path.dirname(path)).upper() == "AREA" for path in map_paths):
            report.warn("The .MAP was written next to the .CHR, but the game reads the texture list from Game/AREA/<name>.MAP. "
                        "Copy it there, otherwise the game keeps the old list and a material using a new texture hangs the loading screen.")

    # -- SD SKELETON -- the remaster draws an _HD character on the skeleton of its SD file (<NAME>.CHR): moved bones don't show until that
    # file carries the same skeleton.
    moved = reference.skeleton.get("moved", []) if own_skeleton else []
    if moved and "_HD" in os.path.splitext(os.path.basename(file_path))[0].upper():
        report.warn(f"{len(moved)} bone(s) moved in the rest pose ({', '.join(moved[:4])}{' ...' if len(moved) > 4 else ''}). The game draws an _HD character on the "
                    "skeleton of its SD .CHR (the same name without _HD), so the new proportions don't show in game until that file has the same skeleton.")

    # -- COMPANION .TMT(s) -- the shipped convention names the morph file after the MODEL and the header's linkedSubmeshHash is what ties it to the right submesh.
    if options.get("export_morphs", True):
        out_dir = os.path.dirname(file_path)

        for job_index, (obj, out_vertices, index_bone, mesh_hash) in enumerate(collected["morph_jobs"]):
            payload = collect_aod_morph_payload(obj, out_vertices, index_bone, mesh_hash, reference, report, reference_path=reference_path)
            if payload is None: continue

            block = next((b for b in collected["rigged_blocks"] if b["mesh_id"] == mesh_hash), None)
            if block and len(payload["base_positions"]) != len(block["vertices"]):
                # Both come from the same corner set; a mismatch would ship a .TMT that drives the wrong vertices.
                report.warn(f"'{obj.name}': the morph has {len(payload['base_positions'])} vertices but its CHR submesh has {len(block['vertices'])}; no .TMT written.")
                continue

            if job_index == 0: tmt_name = f"{out_base}.TMT"
            else:
                tmt_name = f"{out_base}_{mesh_hash:08X}.TMT"
                report.warn(f"More than one submesh carries morph targets; '{obj.name}' was written as {tmt_name}. The game loads <model>.TMT, so only the first is picked up automatically.")

            tmt_path = os.path.join(out_dir, tmt_name)
            try: write_aod_tmt_file(tmt_path, **payload)
            except OSError as error: report.warn(f"Could not write {tmt_path}: {error}")
            else: companions.append(os.path.basename(tmt_path))

    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("model", file_path, start_time, f"Also wrote {', '.join(companions)}." if companions else "")

# ==========================================================================================
# STATIC MESHES AND ROOMS (.MSH): EXPORT
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# EXPORT - .MSH (REMASTER STATIC MESHES / ROOMS)
# ------------------------------------------------------------------------------------------
# The whole file is authored from the scene (no reference needed): a version 4 geometry block, see aod_msh.py / MSH.bt.
#   - one TRIANGLE LIST run per run material (xrm.msh_material), its vertices kept contiguous so the run's vertex range and bounding box
#     (taken over that range, like the shipped files) stay tight;
#   - runtime fields (header pointers, material flags, run clipped / id) are written as 0, as in every shipped file;
#   - faces keep Blender's winding, which is the file's own (the importer doesn't flip them), so a round trip keeps whatever a mesh
#     shipped with: the shipped files aren't consistent (about 60% are wound against their stored normals).
# The file name is the GMX ShapeHash (static meshes) or room BindHash: the exporter defaults to the active object's (or its mesh's) `aod_shape_hash`.

def msh_unit_bytes(vectors: np.ndarray) -> np.ndarray:
    """Unit vectors -> the file's (b - 128) / 127 bytes."""
    return np.clip(np.round(vectors * 127.0 + 128.0), 0, 255).astype(np.uint8)

def msh_run_material(material: bpy.types.Material | None, weapons: list[str], report: ExportReport) -> int:
    """The run material a Blender material exports as: the panel's MSH Material once the material is set up; otherwise the WEAPONS.MAP
    set whose diffuse is the panel's <Texture>_D, else 0 (with a warning)."""
    if material is not None and material.xrm.initialized: return material.xrm.msh_material
    diffuse = f"{material_settings(material)['texture']}_D".upper() if material is not None else ""
    for k in range(min(MSH_SYNTHETIC_MATERIALS, len(weapons) // 3)):
        if weapons[3 * k].upper() == diffuse: return k
    report.warn(f"Material '{material.name if material else '(none)'}' isn't set up and {diffuse or 'its texture'} isn't a WEAPONS.MAP diffuse; exported as MSH material 0. "
                "Set its MSH Material in Material > XRM Material > Angel of Darkness.")
    return 0

def corner_colors(mesh: bpy.types.Mesh, loop_vertex: np.ndarray) -> np.ndarray:
    """Per-corner RGB (0-1) from the "Col" attribute (else the active color attribute), white without one."""
    attributes = getattr(mesh, "color_attributes", None)
    attribute = (attributes.get("Col") or attributes.active_color) if attributes else None
    if attribute is None: return np.ones((len(loop_vertex), 3), dtype=np.float32)
    values = np.empty(len(attribute.data) * 4, dtype=np.float32)
    attribute.data.foreach_get("color", values)
    values = values.reshape(-1, 4)[:, :3]
    return values[loop_vertex] if attribute.domain == 'POINT' else values

def point_vectors(mesh: bpy.types.Mesh, name: str) -> np.ndarray | None:
    """A per-vertex FLOAT_VECTOR attribute as (n, 3), or None."""
    attribute = mesh.attributes.get(name)
    if attribute is None or attribute.domain != 'POINT' or attribute.data_type != 'FLOAT_VECTOR': return None
    values = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    attribute.data.foreach_get("vector", values)
    return values.reshape(-1, 3).astype(np.float64)

def collect_msh_geometry(objects: list[bpy.types.Object], weapons: list[str], report: ExportReport) -> dict:
    """Vertices (MSH_VERTEX_DTYPE), triangles (file winding = Blender's, as a mirrored object shows it) grouped by run material, and the runs."""
    parts, triangles, triangle_material, offset = [], [], [], 0
    for obj in objects:
        mesh = obj.data
        if not len(mesh.polygons): continue
        mesh.calc_loop_triangles()

        slot_material = np.array([msh_run_material(slot.material, weapons, report) for slot in obj.material_slots] or [msh_run_material(None, weapons, report)], dtype=np.int64)
        poly_material = np.empty(len(mesh.polygons), dtype=np.int64); mesh.polygons.foreach_get("material_index", poly_material)
        poly_material = slot_material[np.clip(poly_material, 0, len(slot_material) - 1)]

        tri_loops = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64); mesh.loop_triangles.foreach_get("loops", tri_loops)
        tri_poly = np.empty(len(mesh.loop_triangles), dtype=np.int64); mesh.loop_triangles.foreach_get("polygon_index", tri_poly)
        loop_count = len(mesh.loops)
        loop_vertex = np.empty(loop_count, dtype=np.int64); mesh.loops.foreach_get("vertex_index", loop_vertex)
        loop_totals = np.empty(len(mesh.polygons), dtype=np.int64); mesh.polygons.foreach_get("loop_total", loop_totals)
        loop_material = poly_material[np.repeat(np.arange(len(mesh.polygons)), loop_totals)]

        object_matrix = export_matrix(obj) # world, or relative to an XRM_SPACE_ROOT (the importers' Blender Scale root)
        matrix = np.array(object_matrix, dtype=np.float64)
        normal_matrix = np.array(object_matrix.inverted_safe().transposed().to_3x3(), dtype=np.float64)
        normals = loop_normals(mesh).astype(np.float64) @ normal_matrix.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

        uv_1, uv_2 = np.zeros((loop_count, 2), dtype=np.float32), np.zeros((loop_count, 2), dtype=np.float32)
        layer_1 = mesh.uv_layers.get("UV_01") or mesh.uv_layers.active
        tangents = np.tile((1.0, 0.0, 0.0), (loop_count, 1))
        if layer_1 is not None:
            layer_1.data.foreach_get("uv", uv_1.ravel())
            try:
                mesh.calc_tangents(uvmap=layer_1.name)
                values = np.empty(loop_count * 3, dtype=np.float32); mesh.loops.foreach_get("tangent", values)
                tangents = values.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T
            except RuntimeError as error: report.warn(f"'{obj.name}': Blender can't calculate its tangents ({str(error).strip()}); Flat tangents are written.")
        layer_2 = mesh.uv_layers.get("UV_02")
        if layer_2 is not None and layer_2 != layer_1: layer_2.data.foreach_get("uv", uv_2.ravel())
        uv_1[:, 1], uv_2[:, 1] = 1.0 - uv_1[:, 1], 1.0 - uv_2[:, 1] # Blender's bottom-left origin -> the file's top-left

        # UV tangents: an orthonormal frame with t x b . n > 0, which every shipped vertex satisfies.
        tangents -= normals * (tangents * normals).sum(1, keepdims=True)
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
        bitangents = np.cross(normals, tangents)
        # ...except where the importer kept the file's own frame (msh_tangent / msh_bitangent): written back as it was.
        stored = [point_vectors(mesh, name) for name in ("msh_tangent", "msh_bitangent")]
        if stored[0] is not None and stored[1] is not None:
            stored_t, stored_b = (values[loop_vertex] @ matrix[:3, :3].T for values in stored)
            valid = (np.linalg.norm(stored_t, axis=1) > 0.5) & (np.linalg.norm(stored_b, axis=1) > 0.5)
            tangents[valid], bitangents[valid] = stored_t[valid], stored_b[valid]

        parts.append((world_positions(obj)[loop_vertex], uv_1, uv_2, normals, tangents, bitangents, corner_colors(mesh, loop_vertex), loop_material))
        tri_loops = tri_loops.reshape(-1, 3)
        if np.linalg.det(matrix[:3, :3]) < 0.0: tri_loops = tri_loops[:, ::-1] # a mirrored object turns its triangles over
        triangles.append(tri_loops + offset)
        triangle_material.append(poly_material[tri_poly])
        offset += loop_count

    if not parts: return {"vertices": np.zeros(0, MSH_VERTEX_DTYPE), "faces": np.zeros((0, 3), np.int64), "runs": []}
    positions, uv_1, uv_2, normals, tangents, bitangents, colors, loop_material = (np.concatenate(column) for column in zip(*parts))
    triangles, triangle_material = np.concatenate(triangles), np.concatenate(triangle_material)

    # Triangles grouped by run material; corners merged into vertices in first-use order, never across materials, so each run's vertices
    # form one contiguous block.
    order = np.argsort(triangle_material, kind="stable")
    triangles, triangle_material = triangles[order], triangle_material[order]
    corners = triangles.ravel()
    color_bytes = np.clip(np.round(colors * 255.0), 0, 255)
    keys = np.column_stack([loop_material, np.round(positions, 5), np.round(normals, 4), np.round(uv_1, 6), np.round(uv_2, 6), color_bytes])[corners]
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    rank = np.empty(len(first), dtype=np.int64); rank[np.argsort(first)] = np.arange(len(first))
    faces = rank[inverse.ravel()].reshape(-1, 3)
    source = corners[np.sort(first)]

    vertices = np.zeros(len(source), MSH_VERTEX_DTYPE)
    vertices["position"], vertices["uv_1"], vertices["uv_2"] = positions[source], uv_1[source], uv_2[source]
    vertices["normal"], vertices["tangent"], vertices["bitangent"] = msh_unit_bytes(normals[source]), msh_unit_bytes(tangents[source]), msh_unit_bytes(bitangents[source])
    vertices["color"] = color_bytes[source].astype(np.uint8)

    runs = []
    for material in dict.fromkeys(triangle_material.tolist()):
        rows = np.nonzero(triangle_material == material)[0]
        run_faces = faces[rows]
        low, high = int(run_faces.min()), int(run_faces.max())
        block = vertices["position"][low:high + 1]
        runs.append({"imaterial": material, "index_start": int(rows[0]) * 3, "index_count": len(rows) * 3, "vertex_min": low, "vertex_max": high,
                     "bbox_min": (*block.min(0).tolist(), 0.0), "bbox_max": (*block.max(0).tolist(), 0.0)})
    return {"vertices": vertices, "faces": faces, "runs": runs}

def write_msh(file_path: str, geometry: dict) -> None:
    """Write a version 4 geometry block."""
    vertices, faces, runs = geometry["vertices"], geometry["faces"], geometry["runs"]
    indices = faces.astype("<u2").tobytes()
    size = MSH_HEADER_SIZE + vertices.nbytes + len(indices) + record_size(MSH_RUN) * len(runs)
    writer = Writer(None)
    writer.write("13I", size, MSH_VERSION, 0, len(vertices), 0, faces.size, 0, len(runs), 0, 0, 0, 0, 0)
    writer.write_bytes(vertices.tobytes())
    writer.write_bytes(indices)
    for run in runs:
        writer.write(MSH_RUN, 1, run["index_count"], run["index_start"], run["imaterial"], 0, run["vertex_min"], run["vertex_max"],
                     MSH_PRIMITIVE_TRIANGLE_LIST, 0, 0, *run["bbox_min"], *run["bbox_max"])
    writer.save(file_path)

def export_aod_msh(self, context, file_path: str, selected_only: bool = True) -> set[str]:
    """Export the selected (or every visible) mesh, merged, to an Angel of Darkness Remastered .MSH."""
    start_time, report = time.time(), ExportReport(self)
    print(f"\nEXPORTING MODEL: {file_path}...\n")
    leave_edit_mode()
    objects = [obj for obj in (context.selected_objects if selected_only else collect_exportable_meshes(context)) if obj.type == 'MESH']
    if not objects: return report.error("No mesh to export (select the mesh, or turn off Selected Only).")
    print(f"Mesh Count: {len(objects)}")

    # WEAPONS.MAP names the 104 synthetic texture sets: only needed to place materials nobody set up.
    weapons = read_aod_map_names(os.path.join(aod_game_root(file_path), "AREA", "WEAPONS.MAP")) or []
    geometry = collect_msh_geometry(objects, weapons, report)
    vertex_count, run_count = len(geometry["vertices"]), len(geometry["runs"])
    if not vertex_count: return report.error("Every mesh was empty; there is nothing to export.")
    if vertex_count > AOD_INDEX_CEILING: return report.error(f"{vertex_count} vertices: an .MSH indexes them with 16 bits (at most {AOD_INDEX_CEILING}). Decimate or split the mesh.")
    print(f"Vertex Count: {vertex_count}")
    print(f"Face Count: {len(geometry['faces'])}")
    print(f"Run Count: {run_count}")
    for run in geometry["runs"]: print(f"  Material {run['imaterial']}: {run['index_count'] // 3} faces")
    for run in geometry["runs"]:
        if run["imaterial"] >= MSH_SYNTHETIC_MATERIALS:
            report.warn(f"MSH material {run['imaterial']} is past the {MSH_SYNTHETIC_MATERIALS} synthetic materials; the game reads past its material pool.")
        elif run["imaterial"] < 0:
            report.warn(f"MSH material {run['imaterial']} is an original zone material: it only resolves for the hard-coded ROOM meshes.")

    try: write_msh(file_path, geometry)
    except OSError as error: return report.error(f"Could not write {file_path}: {error}")

    print("\nMODEL EXPORT COMPLETE!")
    return report.finish("static mesh", file_path, start_time)

# ==========================================================================================
# LEVELS (.GMX)
# ==========================================================================================
# Builds a DATA\MAPS\<LEVEL>.GMX (aod_gmx.py) into Blender the way the remaster draws it.
# There is no HD/original switch in AoDR: the remaster replaces assets in place, so this
# imports one set:
#   Rooms        every room's geometry (zone module platform data; ~20 hard-coded rooms
#                come from DATA\MESHES\<BindHash>.MSH instead)
#   Objects      static object nodes, each an instance of its zone's mesh group
#   Background   the zone "fake" nodes (distant scenery, also mesh groups)
#   Lights, Characters, Triggers, Waypoints, Emitters, Audio, Water, Cameras, Scenery
#                as Blender lights / typed empties carrying the node fields
# Mesh groups live in the excluded <LEVEL>_Groups library; static meshes use their HD
# DATA\MESHES\<ShapeHash>.MSH when the remaster ships one (the game does the same).
# Textures: zone texture i = TEX\<AREA\<LEVEL>_Z<zone>.MAP[i]>.DDS (embedded original
# pixels only as a fallback), HD meshes' synthetic material k = WEAPONS.MAP[3k..3k+2].
# Geometry stays in raw AoD units (Z-up, like the CHR importer); the root empty scales it
# (Lara is ~700 units tall: 400 units per metre).

# ------------------------------------------------------------------------------------------
# MATERIALS
# ------------------------------------------------------------------------------------------
# The remaster's AoD room shader (the fragment shader with the lightmap):
#   cDiffuse = tex0(uv0); cDiffuse.rgb *= cDiffuse.a          (premultiplied)
#   cLighting = vertex color (+ normal-map camera term)  * lightmap(uv1)   when the material has one
#   color = cDiffuse.rgb * cLighting (+ spec from the normal map's alpha), then fog
# Blend = the room pass (aod_zone.aod_material_blend): Copy (culled) / CopyDouble (two-sided) / AlphaCut / AlphaBlend (premultiplied:
# ONE, ONE_MINUS_SRC_ALPHA) / Add (ONE, ONE) / Sub (reverse subtract).

def aod_level_material(name: str, diffuse, lightmap, normal, blend: int, game_shading: bool) -> bpy.types.Material:
    """model_handler.build_material with the room shader: game shading = diffuse x vertex color "Col" x lightmap (UV_02) x AOD_LIGHT_SCALE,
    emitted; otherwise a Principled BSDF with the bump map. Copy is the only back-face culled pass."""
    images = {"diffuse": diffuse}
    if game_shading: images["lightmap"] = lightmap
    else: images["normal"] = normal
    material = build_material(name, images=images, blend=AOD_BLEND.get(blend, "OPAQUE"), baked=game_shading, backface_culling=blend == BLEND_COPY,
                              lighting=vertex_color_light("Col", AOD_LIGHT_SCALE) if game_shading else None,
                              uv_maps={"diffuse": "UV_01", "normal": "UV_01", "lightmap": "UV_02"})
    material["aod_blend"] = BLEND_NAMES[blend]
    return material

class AoDLevelMaterials:
    """Zone materials (z, i) and the HD meshes' synthetic WEAPONS.MAP materials k, built once each."""

    def __init__(self, level: AoDLevel, game_dir: str, game_shading: bool):
        self.level, self.game_shading = level, game_shading
        self.tex_dir = os.path.join(game_dir, "TEX")
        area = os.path.join(game_dir, "AREA")
        self.weapons = read_aod_map_names(os.path.join(area, "WEAPONS.MAP")) or []
        self.zone_maps = {z: read_aod_map_names(os.path.join(area, f"{level.name}_Z{z}.MAP")) or [] for z in level.zones}
        self.images, self.cache = {}, {}
        self.missing = set()

    def dds_image(self, name: str):
        """TEX\\<name>.DDS, or None (remembered in `missing`)."""
        if not name: return None
        image = load_image(os.path.join(self.tex_dir, f"{name}.DDS"))
        if image is None: self.missing.add(name)
        return image

    def zone_image(self, zone: int, index: int):
        """Texture `index` of a zone: its HD replacement (zone MAP entry), else the GMX's own pixels (the game would show DEF_D)."""
        if index < 0: return None
        names = self.zone_maps.get(zone, [])
        image = self.dds_image(names[index]) if index < len(names) else None
        if image is None:
            key = ("embedded", zone, index)
            if key not in self.images:
                texture = self.level.zones[zone].textures[index] if index < len(self.level.zones[zone].textures) else None
                self.images[key] = aod_image_from_embedded(f"{self.level.name}_Z{zone}_tex_{index}", {
                    "width": texture["width"], "height": texture["height"], "format": texture["format"],
                    "data": self.level.zones[zone].texture_bytes(index)}) if texture else None
            image = self.images[key]
        return image

    def zone_material(self, zone: int, index: int) -> bpy.types.Material | None:
        key = ("zone", zone, index)
        if key not in self.cache:
            materials = self.level.zones[zone].materials
            if not 0 <= index < len(materials):
                self.cache[key] = None
                return None
            m = materials[index]
            diffuse, lightmap, bump, bump2 = m["textures"]
            mat = aod_level_material(f"{self.level.name}_Z{zone}_M{index}", self.zone_image(zone, diffuse), self.zone_image(zone, lightmap),
                                     self.zone_image(zone, bump2 if bump2 >= 0 else bump), m["blend"], self.game_shading)
            mat["aod_zone"], mat["aod_material"], mat["aod_flags"] = zone, index, m["flags"]
            self.cache[key] = mat
        return self.cache[key]

    def weapon_material(self, k: int) -> bpy.types.Material | None:
        key = ("weapon", k)
        if key not in self.cache:
            if not 0 <= k < MSH_SYNTHETIC_MATERIALS:
                self.cache[key] = None
                return None
            slots = [self.weapons[3 * k + s] if 3 * k + s < len(self.weapons) else "" for s in range(3)]
            flags = msh_synthetic_flags(k)
            mat = aod_level_material(f"AOD_WPN_{k}", self.dds_image(slots[0]), None, self.dds_image(slots[2]), aod_material_blend(flags), self.game_shading)
            mat["aod_weapon_material"], mat["aod_flags"] = k, flags
            self.cache[key] = mat
        return self.cache[key]

    def hd_run_material(self, zone: int, imaterial: int, is_room: bool):
        """Rooms map k >= 0 to synthetic k and k < 0 to zone material -k; meshes add the zone's material count to every k."""
        if is_room: return self.weapon_material(imaterial) if imaterial >= 0 else self.zone_material(zone, -imaterial)
        return self.weapon_material(imaterial) if imaterial >= 0 else self.zone_material(zone, len(self.level.zones[zone].materials) + imaterial)

# ------------------------------------------------------------------------------------------
# GEOMETRY
# ------------------------------------------------------------------------------------------

def build_aod_mesh(name: str, geo: dict, run_material, color_override=None) -> bpy.types.Mesh | None:
    """A geometry block as a Blender mesh: triangles reversed (AoD winds them clockwise against their normals), custom normals,
    UV_01 / UV_02 (V flipped), vertex color "Col", one material slot per distinct run material."""
    if not geo or not geo["faces"]: return None
    faces = np.asarray(geo["faces"], dtype=np.int64)[:, ::-1]
    face_run = np.asarray(geo["face_run"], dtype=np.int64)

    run_material = {run: run_material(geo["runs"][run]["imaterial"]) for run in dict.fromkeys(face_run.tolist())}
    slots = [m for m in dict.fromkeys(run_material.values()) if m is not None]
    face_materials = [slots.index(run_material[run]) if run_material[run] is not None else 0 for run in face_run.tolist()]

    uvs = {}
    for layer_name, key in (("UV_01", "uv_map_1"), ("UV_02", "uv_map_2")):
        uv = np.asarray(geo[key], dtype=np.float32).reshape(-1, 2).copy()
        uv[:, 1] = 1.0 - uv[:, 1]
        uvs[layer_name] = uv
    colors = np.asarray(geo["colors"], dtype=np.float32) if color_override is None else np.tile(np.asarray(color_override, dtype=np.float32), (len(geo["vertices"]), 1))
    # Strips repeat triangles; Blender would merge them anyway, so exact duplicates are dropped.
    mesh, _ = build_mesh(name, geo["vertices"], faces, normals=geo["normals"], uvs=uvs, colors={"Col": colors}, materials=slots,
                         face_materials=face_materials, duplicate_faces="drop")
    return mesh

def hd_static_color(geo: dict):
    """The remaster recolors an HD static mesh with 1.5x the SD mesh's average vertex color (clamped)."""
    colors = geo["colors"] if geo else []
    if not colors: return (1.0, 1.0, 1.0)
    average = np.mean(np.asarray(colors, dtype=np.float32), axis=0)
    return tuple(min(1.0, float(c) * 1.5) for c in average)

def rotation_zyx(degrees) -> Matrix:
    """Column form of a mesh group entry's Rz * Ry * Rx row-vector product (Z applied first)."""
    rx, ry, rz = (math.radians(a) for a in degrees[:3])
    return Matrix.Rotation(rx, 4, 'X') @ Matrix.Rotation(ry, 4, 'Y') @ Matrix.Rotation(rz, 4, 'Z')

class AoDMeshLibrary:
    """Blender meshes for zone static meshes and collections for mesh groups, built on first use."""

    def __init__(self, level: AoDLevel, game_dir: str, materials: AoDLevelMaterials, library: bpy.types.Collection, use_hd: bool):
        self.level, self.materials, self.library, self.use_hd = level, materials, library, use_hd
        self.mesh_dir = os.path.join(game_dir, "DATA", "MESHES")
        self.meshes, self.groups = {}, {}
        self.hd_count = 0

    def mesh(self, zone: int, index: int) -> bpy.types.Mesh | None:
        key = (zone, index)
        if key not in self.meshes:
            z = self.level.zones[zone]
            if not 0 <= index < len(z.meshes):
                self.meshes[key] = None
                return None
            geo = z.mesh_geometry(index)
            header = z.meshes[index]
            hd_path = os.path.join(self.mesh_dir, aod_hd_mesh_file_name(header["shape_hash"], self.level.name, index))
            mesh = None
            if self.use_hd and geo and geo["vertex_count"] and os.path.exists(hd_path):
                hd = MSH(hd_path, verbose=False).mesh_data[0]
                mesh = build_aod_mesh(f"{self.level.name}_Z{zone}_mesh_{index}_HD", hd, lambda k: self.materials.hd_run_material(zone, k, False), hd_static_color(geo))
                if mesh is not None:
                    mesh["aod_hd_file"] = os.path.basename(hd_path)
                    self.hd_count += 1
            if mesh is None:
                mesh = build_aod_mesh(f"{self.level.name}_Z{zone}_mesh_{index}", geo, lambda k: self.materials.zone_material(zone, k))
            if mesh is not None:
                mesh["aod_shape_hash"], mesh["aod_mesh_flags"] = str(header["shape_hash"]), header["mesh_flags"] # %u, the DATA\MESHES file name
            self.meshes[key] = mesh
        return self.meshes[key]

    def group(self, zone: int, index: int) -> bpy.types.Collection | None:
        """A mesh group as a collection of its meshes, placed by the group's command stream (see aod_zone.py)."""
        key = (zone, index)
        if key not in self.groups:
            z = self.level.zones.get(zone)
            group = z.groups[index] if z and 0 <= index < len(z.groups) else None
            if group is None:
                self.groups[key] = None
                return None
            collection = bpy.data.collections.new(f"{self.level.name}_Z{zone}_G{index}")
            self.library.children.link(collection)
            stack, current = [], Matrix.Identity(4)
            for command in group["commands"]:
                if command[0] == "push": stack.append(current.copy())
                elif command[0] == "pop": current = stack.pop() if stack else Matrix.Identity(4)
                elif command[0] == "transform": current = current @ rotation_zyx(command[2]) @ Matrix.Translation(command[1])
                else:
                    mesh = self.mesh(zone, command[1])
                    if mesh is None: continue
                    obj = bpy.data.objects.new(mesh.name, mesh)
                    obj.matrix_world = current @ rotation_zyx(command[2])
                    obj["aod_mesh"] = command[1]
                    collection.objects.link(obj)
            collection["aod_zone"], collection["aod_group"] = zone, index
            self.groups[key] = collection
        return self.groups[key]

# ------------------------------------------------------------------------------------------
# NODES
# ------------------------------------------------------------------------------------------

class AoDLevelCharacters:
    """CHARLOC / ACTOR node -> character collection: nKeyCharacter -> DATA\\ACTOR.DB resource -> DATA\\CHAR\\<resource>_HD.CHR (HD) or
    <resource>.CHR, else <resource>.CHR inside the level's GMX (level-only creatures, original data only), each built once into
    the collection `make_library()` returns on first use (excluded; nodes instance it)."""
    def __init__(self, make_library, level_name: str, game_dir: str, use_hd: bool, archive=None):
        self.make_library, self.level_name, self.use_hd, self.archive = make_library, level_name, use_hd, archive
        self.char_dir = os.path.join(game_dir, "DATA", "CHAR")
        try: self.actors = read_actor_db(os.path.join(game_dir, "DATA", "ACTOR.DB"))
        except (OSError, ReadError) as error:
            print(f"WARNING: Could not read DATA\\ACTOR.DB, the character nodes stay empties: {error}")
            self.actors = {}
        self.library, self.built, self.missing, self.placed = None, {}, set(), 0

    def chr_path(self, resource: str) -> str | None:
        for candidate in ([f"{resource}_HD.CHR"] if self.use_hd else []) + [f"{resource}.CHR"]:
            path = os.path.join(self.char_dir, candidate)
            if os.path.exists(path): return path
        entry = f"{resource.upper()}.CHR"
        if self.archive is not None and self.archive.has(entry): # extracted once per import (the CHR reader takes a path)
            path = os.path.join(tempfile.gettempdir(), "xrm_aod_chr", self.level_name, entry)
            if path not in self.built: # over the last import's, which may come from another copy of the level
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as chr_file: chr_file.write(bytes(self.archive.read(entry)))
            return path
        return None

    def collection_for(self, key: int) -> bpy.types.Collection | None:
        actor = self.actors.get(key)
        path = self.chr_path(actor["resource"]) if actor and actor["resource"] else None
        if path is None:
            self.missing.add(key)
            return None
        if path not in self.built:
            if self.library is None: self.library = self.make_library()
            stem = os.path.splitext(os.path.basename(path))[0].upper()
            collection = bpy.data.collections.new(f"{self.level_name}_CHR_{stem}")
            self.library.children.link(collection)
            collection["aod_chr"] = stem
            try: armature = build_aod_character(path, collection, verbose=False)
            except Exception as error: # one broken character shouldn't stop the level
                print(f"  WARNING: Could not build the character {stem}: {error}")
                armature = None
            self.built[path] = collection if armature is not None else None
        if self.built[path] is not None: self.placed += 1
        return self.built[path]

def node_empty(name: str, display: str, size: float = 64.0) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type, obj.empty_display_size = display, size
    return obj

def tag_node(obj, node: dict, list_index: int):
    obj["aod_node_type"] = AOD_NODE_TYPE_NAMES[list_index] if 0 <= list_index < len(AOD_NODE_TYPE_NAMES) else str(list_index)
    obj["aod_hash"] = f"{node['hash']:08X}"
    obj["aod_node_flags"] = node["node_flags"]
    for key, value in node.items():
        if key in ("offset", "position", "rotation", "scale", "hash", "node_flags", "node_type"): continue
        if isinstance(value, int) and not -0x80000000 <= value <= 0x7FFFFFFF: obj[f"aod_{key}"] = f"{value & 0xFFFFFFFF:08X}" # ID properties are 32-bit
        elif isinstance(value, (int, float, str)): obj[f"aod_{key}"] = value
        elif isinstance(value, tuple) and all(isinstance(v, (int, float)) for v in value): obj[f"aod_{key}"] = list(value)

def place_node(obj, node: dict, root, collection, use_scale: bool = False):
    obj.parent = root
    obj.location = node["position"]
    obj.rotation_mode = 'XYZ'
    obj.rotation_euler = [math.radians(a) for a in node["rotation"][:3]]
    if use_scale: obj.scale = node["scale"]
    collection.objects.link(obj)

def build_node(node: dict, list_index: int, name: str, scale: float) -> bpy.types.Object:
    """A light or typed empty for a non-geometry node."""
    if list_index == NODE_LIGHT:
        r, g, b = (max(0.0, c) for c in node["color"][:3])
        peak = max(r, g, b, 1e-6)
        inner, outer = node["radius"]
        light = bpy.data.lights.new(name, 'POINT')
        light.color = (r / peak, g / peak, b / peak)
        light.energy = 40.0 * (peak / 128.0) * (max(outer, 1.0) * scale) ** 2
        light.shadow_soft_size = max(inner, 1.0) * scale * 0.25
        light.use_shadow = False # the game's lighting is baked; 200+ shadowed lights also overflow EEVEE's shadow pool
        if hasattr(light, "use_custom_distance"):
            light.use_custom_distance = True
            light.cutoff_distance = max(outer, 1.0) * scale
        return bpy.data.objects.new(name, light)
    display = {NODE_CHARLOC: 'SINGLE_ARROW', NODE_ACTOR: 'SINGLE_ARROW', NODE_TRIGGER: 'CUBE', NODE_WATER: 'CUBE', NODE_EMITTER: 'SPHERE',
               NODE_WAYPOINT: 'PLAIN_AXES', NODE_CAMERA: 'CONE', NODE_SCENERY: 'CUBE'}.get(list_index, 'SPHERE')
    return node_empty(name, display, 1.0 if display == 'CUBE' else 96.0)

# ------------------------------------------------------------------------------------------
# IMPORT
# ------------------------------------------------------------------------------------------

def import_aod_level(file_path: str, scale: float = AOD_LEVEL_DEFAULT_SCALE, import_objects: bool = True, import_background: bool = True,
                     import_lights: bool = True, import_nodes: bool = True, import_scenery: bool = False, use_hd: bool = True,
                     game_shading: bool = True, import_characters: bool = True) -> set[str]:
    """Import an Angel of Darkness Remastered level (.GMX). See the module header for what goes where. `import_characters` fills the
    character / actor nodes with their CHR from the game's DATA\\CHAR (node nKeyCharacter -> DATA\\ACTOR.DB resource), each character
    imported once into the excluded `<LEVEL>_Characters_Models` and instanced at its nodes (`<LEVEL>_Characters_Entities`)."""
    print(f"\nIMPORTING LEVEL: {file_path}...\n")
    print("Parsing level data...\n")
    try: level = AoDLevel(file_path)
    except (OSError, ValueError, ReadError) as error: return fail_import(f"{os.path.basename(file_path)}: {error}")

    name = level.name
    game_dir = os.path.dirname(os.path.dirname(os.path.dirname(file_path))) # <game>\DATA\MAPS\<LEVEL>.GMX
    print(f"Level Name: {name}")
    print(f"Room Count: {len(level.rooms)}")
    print(f"Zone Count: {len(level.zones)}")
    print("\nLEVEL PARSING COMPLETE!")

    top = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(top)
    library = bpy.data.collections.new(f"{name}_Groups"); top.children.link(library)
    root = bpy.data.objects.new(f"{name}_ROOT", None)
    root.empty_display_type = 'ARROWS'
    root.scale = (scale, scale, scale)
    top.objects.link(root)

    def sub(label: str, hidden: bool = False, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
        collection = bpy.data.collections.new(f"{name}_{label}"); (parent or top).children.link(collection)
        collection["aod_hidden_by_default"] = hidden
        return collection

    character_group = []
    def characters_sub(label: str) -> bpy.types.Collection:
        """`<LEVEL>_Characters` holds the character nodes (Entities) and the CHRs they instance (Models)."""
        if not character_group: character_group.append(sub("Characters"))
        return sub(f"Characters_{label}", parent=character_group[0])

    materials = AoDLevelMaterials(level, game_dir, game_shading)
    meshes = AoDMeshLibrary(level, game_dir, materials, library, use_hd)
    mesh_dir = os.path.join(game_dir, "DATA", "MESHES")

    def zone_of(room: dict) -> int | None:
        zone = level.room_zone(room)
        if zone is not None: return zone.index
        return next((z for z in room["zones"] if z in level.zones), next(iter(level.zones), None))

    # -- ROOMS --
    print("\nBuilding rooms...")
    rooms, flip_rooms = sub("Rooms"), sub("FlipRooms", hidden=True)
    hd_rooms = 0
    for room in level.rooms:
        zone = level.room_zone(room)
        if zone is None: continue
        geo = zone.room_geometry(room["bind_hash"])
        mesh = None
        hd_name = aod_hd_room_file_name(room["bind_hash"], name) if use_hd else None
        if hd_name and os.path.exists(os.path.join(mesh_dir, hd_name)):
            hd = MSH(os.path.join(mesh_dir, hd_name), verbose=False).mesh_data[0]
            mesh = build_aod_mesh(f"{name}_room_{room['index']}_HD", hd, lambda k, z=zone.index: materials.hd_run_material(z, k, True))
            if mesh is not None:
                mesh["aod_hd_file"] = hd_name
                hd_rooms += 1
        if mesh is None: mesh = build_aod_mesh(f"{name}_room_{room['index']}", geo, lambda k, z=zone.index: materials.zone_material(z, k))
        if mesh is None: continue
        obj = bpy.data.objects.new(mesh.name, mesh)
        obj.parent, obj.location = root, room["origin"]
        obj["aod_room"], obj["aod_bind_hash"], obj["aod_hash"] = room["index"], f"{room['bind_hash']:08X}", f"{room['hash']:08X}"
        obj["aod_zones"], obj["aod_indoor"], obj["aod_room_flags"] = room["zones"], room["indoor"], room["room_flags"]
        (flip_rooms if room["is_flip_room"] else rooms).objects.link(obj)
    print(f"  Room Count: {len(rooms.objects)}")
    print(f"  Flip Room Count: {len(flip_rooms.objects)}")
    print(f"  HD Room Count: {hd_rooms}")

    # -- OBJECTS: static object nodes -> their zone's mesh group --
    if import_objects:
        print("\nBuilding static objects...")
        objects = sub("Objects")
        for room in level.rooms:
            zone = zone_of(room)
            for i, node in enumerate(room["nodes"].get(NODE_OBJECT, [])):
                # Group indices are global; a zone only fills in the groups it uses. Rooms listed in no zone are never resident.
                has_group = lambda z: node["mesh_group"] < len(level.zones[z].groups) and level.zones[z].groups[node["mesh_group"]] is not None
                owner = zone if zone is not None and has_group(zone) else next((z for z in level.zones if has_group(z)), None)
                group = meshes.group(owner, node["mesh_group"]) if owner is not None else None
                obj = node_empty(f"{name}_obj_{room['index']}_{i}", 'PLAIN_AXES', 32.0)
                if group is not None: obj.instance_type, obj.instance_collection = 'COLLECTION', group
                tag_node(obj, node, NODE_OBJECT); obj["aod_room"] = room["index"]
                if group is None: obj["aod_not_drawn"] = True # its room is in no zone: the game never draws it
                place_node(obj, node, root, objects)
        print(f"  Object Count: {len(objects.objects)}")

    # -- BACKGROUND: zone fakes --
    if import_background:
        print("\nBuilding the background...")
        background = sub("Background")
        for zone_index, zone in level.zones.items():
            for i, fake in enumerate(zone.fakes):
                group = meshes.group(zone_index, fake["mesh_group"])
                obj = node_empty(f"{name}_Z{zone_index}_fake_{i}", 'PLAIN_AXES', 32.0)
                if group is not None: obj.instance_type, obj.instance_collection = 'COLLECTION', group
                obj["aod_zone"], obj["aod_hash"], obj["aod_mesh_group"] = zone_index, f"{fake['hash']:08X}", fake["mesh_group"]
                obj["aod_camera_relative"] = bool(fake["node_flags"] & 8) # drawn around the camera (skies)
                place_node(obj, fake, root, background, use_scale=True)
        print(f"  Object Count: {len(background.objects)}")

    # -- LIGHTS + OTHER NODES --
    labels = {NODE_LIGHT: "Lights", NODE_CHARLOC: "Characters", NODE_ACTOR: "Actors", NODE_TRIGGER: "Triggers", NODE_WAYPOINT: "Waypoints",
              NODE_WATER: "Water", NODE_EMITTER: "Emitters", NODE_CAMERA: "Cameras", NODE_SCENERY: "Scenery", 11: "Audio"}
    wanted = set()
    if import_lights: wanted.add(NODE_LIGHT)
    if import_nodes: wanted |= {NODE_CHARLOC, NODE_ACTOR, NODE_TRIGGER, NODE_WAYPOINT, NODE_WATER, NODE_EMITTER, NODE_CAMERA, 11}
    if import_scenery: wanted.add(NODE_SCENERY)
    collections = {}
    if wanted: print("\nBuilding nodes...")
    characters = AoDLevelCharacters(lambda: characters_sub("Models"), name, game_dir, use_hd, level.archive) if import_characters and import_nodes else None
    for room in level.rooms:
        for list_index, nodes in room["nodes"].items():
            if list_index not in wanted: continue
            if list_index not in collections:
                if list_index == NODE_CHARLOC: collections[list_index] = characters_sub("Entities")
                else: collections[list_index] = sub(labels.get(list_index, f"List{list_index}"), hidden=list_index in (NODE_SCENERY, NODE_WAYPOINT))
            for i, node in enumerate(nodes):
                obj = build_node(node, list_index, f"{name}_{labels.get(list_index, 'node').lower()}_{room['index']}_{i}", scale)
                tag_node(obj, node, list_index); obj["aod_room"] = room["index"]
                if characters is not None and list_index in (NODE_CHARLOC, NODE_ACTOR):
                    character = characters.collection_for(node["key_character"])
                    if character is not None:
                        obj.instance_type, obj.instance_collection = 'COLLECTION', character
                        obj["aod_character"] = character["aod_chr"]
                box = None
                if list_index in (NODE_TRIGGER, NODE_SCENERY, NODE_EMITTER) and "min" in node: box = (node["min"], node["max"])
                elif list_index == NODE_WATER: box = (node["box"][0:3], node["box"][3:6])
                if box is not None and obj.type == 'EMPTY':
                    (x0, y0, z0), (x1, y1, z1) = box
                    if list_index in (NODE_SCENERY, NODE_EMITTER): # world-space bounds
                        node = dict(node, position=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), rotation=(0.0, 0.0, 0.0))
                    obj.empty_display_type = 'CUBE'
                    obj.scale = (max(abs(x1 - x0) / 2, 1.0), max(abs(y1 - y0) / 2, 1.0), max(abs(z1 - z0) / 2, 1.0))
                place_node(obj, node, root, collections[list_index])
    for list_index, collection in collections.items(): print(f"  {labels.get(list_index, f'List {list_index}')}: {len(collection.objects)}")

    # Library + default-hidden sets
    view_layer = bpy.context.view_layer
    def layer_of(collection, layer=None):
        layer = layer or view_layer.layer_collection
        if layer.collection == collection: return layer
        for child in layer.children:
            found = layer_of(collection, child)
            if found: return found
        return None
    if (lc := layer_of(library)): lc.exclude = True
    if characters is not None and characters.library is not None:
        if (lc := layer_of(characters.library)): lc.exclude = True
        print(f"  Character Model Count: {len(characters.built)} (on {characters.placed} nodes)")
    if characters is not None and characters.missing: print(f"  NOTE: {len(characters.missing)} character(s) have no .CHR: {', '.join(str(key) for key in sorted(characters.missing))}")
    for collection in top.children:
        if collection.get("aod_hidden_by_default") and (lc := layer_of(collection)): lc.hide_viewport = True
    view_layer.update()

    print(f"\nMesh Group Count: {sum(1 for group in meshes.groups.values() if group is not None)}")
    print(f"Mesh Count: {sum(1 for mesh in meshes.meshes.values() if mesh is not None)} ({meshes.hd_count} HD)")
    if materials.missing: print(f"WARNING: {len(materials.missing)} texture(s) weren't found in TEX, using the level's own: {', '.join(sorted(materials.missing)[:10])}{' ...' if len(materials.missing) > 10 else ''}")
    print("\nLEVEL BUILDING COMPLETE!")
    collapse_outliner_after_import()
    return {'FINISHED'}
