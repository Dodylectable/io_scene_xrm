# ==========================================================================================
#   SKELETON HANDLER
#       Armatures and skinning for every format except Angel of Darkness (aod_handler.py):
#           build_armature              bones from heads/tails or rest matrices (the one place armatures get made)
#           add_vertex_weights          vertex groups from per-vertex influence lists
#           attach_armature             parent + Armature modifier
#       plus each game's skeleton layout. Bones without a name in the game data are `bone_<id>`, <id> being the
#       number the game itself uses for that bone (TR mesh-tree index / head-rig joint, LoK segment number), so a
#       remastered model and its original share bone names and one armature can drive both.
# ==========================================================================================

import bpy, numpy as np
from mathutils import Matrix, Vector

from ..data_format_parsers.tr_trl import rig_rest_matrices
from ..data_format_parsers.tr_level import moveable_skeleton, moveable_first_frame

TR_HEAD_BONE_LENGTH = 2.0
"""Display length of face joints (TR units; a head is ~110 units tall)."""

TR_RIG_TO_MESH = Matrix(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)))
"""The rig's matrices are Z-up, the TRM vertices TR's Y-down: rig (x, y, z) = mesh (x, -z, y) (every eye vertex lands 10.9-13.3 units
from its eye joint only under this mapping). Rests are placed with it; keys are bone-relative and don't need it."""

LOK_BONE_LENGTH = 8.0
"""Tail offset for segments without a child to point at (game units; Raziel is ~600 tall)."""

# ==========================================================================================
# SHARED
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# ARMATURES
# ------------------------------------------------------------------------------------------

def child_tail(heads: list, parents: list, index: int, fallback, min_length: float = 0.01, average: bool = False) -> Vector:
    """A bone's tail: its first child's head (or the average of all its children), or head + fallback when that would be too short."""
    head = Vector(heads[index])
    children = [Vector(heads[j]) for j, parent in enumerate(parents) if parent == index and j != index]
    if children:
        tail = sum(children, Vector()) / len(children) if average else children[0]
        if (tail - head).length >= min_length: return tail
    return head + Vector(fallback)

def build_armature(name: str, collection: bpy.types.Collection, bones: list[dict], show_in_front: bool = True) -> bpy.types.Object:
    """An armature from [{name, head, tail, parent (index or -1)}] or [{name, matrix, length, parent}] (rest matrix in armature space).

    Parents may come before or after their children in the list. The object is linked to `collection` (which must be in the view layer:
    edit mode needs it)."""
    data = bpy.data.armatures.new(name)
    obj = bpy.data.objects.new(name, data)
    obj.show_in_front = show_in_front
    collection.objects.link(obj)

    view_layer = bpy.context.view_layer
    previous = view_layer.objects.active
    view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')

    edit_bones = []
    for spec in bones:
        bone = data.edit_bones.new(spec["name"])
        if spec.get("matrix") is not None:
            bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, spec.get("length", 1.0), 0.0)
            bone.matrix = spec["matrix"]
        else:
            bone.head = Vector(spec["head"])
            bone.tail = Vector(spec["tail"]) if spec.get("tail") is not None else bone.head + Vector((0.0, 1.0, 0.0))
            if (bone.tail - bone.head).length < 1e-4: bone.tail = bone.head + Vector((0.0, 1.0, 0.0))
        edit_bones.append(bone)

    for spec, bone in zip(bones, edit_bones):
        parent = spec.get("parent", -1)
        if parent is not None and 0 <= parent < len(edit_bones) and edit_bones[parent] is not bone: bone.parent = edit_bones[parent]

    bpy.ops.object.mode_set(mode='OBJECT')
    if previous is not None and previous.name in view_layer.objects: view_layer.objects.active = previous
    return obj

# ------------------------------------------------------------------------------------------
# SKINNING
# ------------------------------------------------------------------------------------------

def add_vertex_weights(obj: bpy.types.Object, bone_indices, bone_weights, source=None, bone_name=lambda bone: f"bone_{bone}", scale: float = 1.0 / 255.0) -> None:
    """Vertex groups from per-vertex influence lists (bone_indices[v][k] with bone_weights[v][k]; zero weights skipped).

    Vertices are added to each group in buckets of equal weight, so a 20k-vertex skin costs a few hundred group.add calls rather than
    one per influence. A bone listed twice on the same vertex sums its weights (ADD)."""
    if source is None: source = range(len(bone_indices))
    buckets: dict[tuple, list] = {}
    for vertex, original in enumerate(source):
        for bone, weight in zip(bone_indices[original], bone_weights[original]):
            if weight: buckets.setdefault((bone, weight), []).append(vertex)
    groups = {}
    for (bone, weight), vertices in sorted(buckets.items(), key=lambda item: item[0][0]):
        group = groups.get(bone)
        if group is None:
            name = bone_name(bone)
            group = groups[bone] = obj.vertex_groups.get(name) or obj.vertex_groups.new(name=name)
        group.add(vertices, weight * scale, 'ADD')

def attach_armature(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    """Parent a mesh to an armature and give it the matching Armature modifier."""
    modifier = mesh_obj.modifiers.new(name="Armature", type='ARMATURE')
    modifier.object = arm_obj
    mesh_obj.parent = arm_obj

# ==========================================================================================
# TOMB RAIDER I-V
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# MOVEABLES (LEVELS): rig from the mesh tree, posed with the first animation frame
# ------------------------------------------------------------------------------------------

def euler_yxz(rx: float, ry: float, rz: float) -> Matrix:
    """Rotate about Y, then X, then Z (standard right-handed rotations in raw TR space)."""
    return Matrix.Rotation(ry, 4, 'Y') @ Matrix.Rotation(rx, 4, 'X') @ Matrix.Rotation(rz, 4, 'Z')

def build_rig(level: dict, moveable: tuple, collection: bpy.types.Collection, name: str, pose_first_frame: bool = True,
              show_in_front: bool = True):
    """Armature with one bone per mesh (`bone_<i>`, the names TRM vertex groups use), rest = the mesh tree's bind layout
    (offsets only, no rotations), posed with the moveable's first frame unless `pose_first_frame` is off. Returns (armature, heads).
    Level entities pass show_in_front=False: hundreds of rigs drawn through the walls would bury the level."""
    nodes = moveable_skeleton(level, moveable)
    heads = []
    for node in nodes:
        parent = heads[node["parent"]] if node["parent"] >= 0 else Vector((0, 0, 0))
        heads.append(parent + Vector(node["offset"]))

    bones = []
    for i, node in enumerate(nodes):
        child = next((j for j, n in enumerate(nodes) if n["parent"] == i), None)
        tail = heads[child] if child is not None and (heads[child] - heads[i]).length > 1 else heads[i] + Vector((0, -64, 0))
        bones.append({"name": f"bone_{i}", "head": heads[i], "tail": tail, "parent": node["parent"]})
    arm_obj = build_armature(name, collection, bones, show_in_front=show_in_front)
    arm_obj["tr_object_id"] = int(moveable[0])
    if pose_first_frame:
        for bone_name, matrix in (tr_frame_basis(arm_obj, nodes, heads, moveable_first_frame(level, moveable)) or {}).items():
            arm_obj.pose.bones[bone_name].matrix_basis = matrix
    return arm_obj, heads

def tr_frame_basis(arm_obj: bpy.types.Object, nodes: list[dict], heads: list, frame: dict | None) -> dict[str, Matrix] | None:
    """One decoded animation frame (tr_level.read_frame) -> {bone name: pose-bone matrix_basis} for a build_rig armature; None when the frame
    doesn't fit the rig.

    Pose: M_i = M_parent * T(offset_i) * R_i (root: T(frame offset) * R_0). A bone carries its mesh from T(head_i) to M_i,
    so its armature-space pose is P_i = M_i * T(head_i)^-1 * B_i (B = rest matrix_local); basis = (B_p^-1 B_i)^-1 (P_p^-1 P_i)."""
    if frame is None or len(frame["rotations"]) != len(nodes): return None
    bones = arm_obj.data.bones
    world, pose, basis = [], [], {}
    for i, node in enumerate(nodes):
        R = euler_yxz(*frame["rotations"][i])
        M = (world[node["parent"]] @ Matrix.Translation(node["offset"]) @ R) if node["parent"] >= 0 else Matrix.Translation(frame["offset"]) @ R
        world.append(M)
        pose.append(M @ Matrix.Translation(heads[i]).inverted() @ bones[f"bone_{i}"].matrix_local)
    for i, node in enumerate(nodes):
        B = bones[f"bone_{i}"].matrix_local
        p = node["parent"]
        rest_local = (bones[f"bone_{p}"].matrix_local.inverted() @ B) if p >= 0 else B
        pose_local = (pose[p].inverted() @ pose[i]) if p >= 0 else pose[i]
        basis[f"bone_{i}"] = rest_local.inverted() @ pose_local
    return basis

# ------------------------------------------------------------------------------------------
# HEAD RIGS (TRM)
# ------------------------------------------------------------------------------------------

# Layout and evaluation in data_format_parsers/tr_trl.py: skin bones 0..num_bones-1 are
# what the `bone_<i>` vertex groups reference and rest at inverse(pose[i]); every joint has a parent (`links`); `anim_bones` animate
# with LOCAL 3x4 matrices per frame; other joints (the owner's classic body meshes) hold their rest. The TRM's idle animation becomes
# an Action (I-III cutscene heads: the cutscene's face animation); IV-V lip-sync tracks (.TRL) add further Actions.


def tr_rig_joint_name(joint: int, bones=None) -> str:
    """`bone_<joint>` for every joint (skin bones 0..num_bones-1 are what the TRM's vertex groups reference; the rest are the owner's
    classic body joints and face joints). Armatures imported before 2026-11-09 call non-skin joints `joint_<n>`; pass `bones` to find those."""
    name = f"bone_{joint}"
    if bones is not None and name not in bones and f"joint_{joint}" in bones: return f"joint_{joint}"
    return name

def tr_rig_to_props(arm_obj: bpy.types.Object, rig: dict) -> None:
    """Keep the rig tables on the armature so a .TRL can be applied later without the TRM."""
    arm_obj["tr_rig_num_bones"] = int(rig["num_bones"])
    arm_obj["tr_rig_links"] = [int(v) for v in rig["links"]]
    arm_obj["tr_rig_mapping"] = [int(v) for v in rig["mapping"]]
    arm_obj["tr_rig_anim_bones"] = [int(v) for v in rig["anim_bones"]]

def tr_rig_from_props(arm_obj: bpy.types.Object) -> dict | None:
    if "tr_rig_anim_bones" not in arm_obj: return None
    links = list(arm_obj["tr_rig_links"])
    return {"num_bones": int(arm_obj["tr_rig_num_bones"]), "links": links, "mapping": list(arm_obj["tr_rig_mapping"]),
            "anim_bones": list(arm_obj["tr_rig_anim_bones"]), "total_bones": len(links)}

def matrix_from_3x4(rows) -> Matrix:
    return Matrix((tuple(rows[0]), tuple(rows[1]), tuple(rows[2]), (0.0, 0.0, 0.0, 1.0)))

def tr_rig_body_joints(rig: dict, body_bones: int) -> dict[int, int]:
    """{head rig joint: the owner's body bone it stands for}: joints whose mapping is below the owner's mesh count take that mesh's
    matrix in the game (Lara: hips, torso, upper arms, head), so the neck and shoulders of a head follow her body."""
    return {joint: int(slot) for joint, slot in enumerate(rig["mapping"][:rig["total_bones"]]) if 0 <= slot < body_bones}

def build_tr_head_rig(rig: dict, collection: bpy.types.Collection, mesh_obj: bpy.types.Object | None, base_name: str,
                      follow: bpy.types.Object | None = None) -> bpy.types.Object:
    """The head's armature (skin bones + face joints parented by `links`) at rest. Its idle animation is keyed by the caller
    (animation_handler.key_tr_rig_animation), keeping this module free of animation code.

    follow: the owner's body armature (`bone_<mesh>` bones, same space). The joints that stand for its body bones are unparented and follow
    those bones through Armature constraints, the way the game hands them the body's matrices; the face joints ride on them. The head's own
    bone names stay as they are, so its export and lip-sync tracks work unchanged."""
    rest = rig_rest_matrices(rig)
    print("\nGenerating face rig bones...")
    print(f"  Joint Count: {len(rest)} of {rig['total_bones']}")
    joints = sorted(rest)
    index_of = {joint: i for i, joint in enumerate(joints)}
    body = {joint: slot for joint, slot in tr_rig_body_joints(rig, len(follow.data.bones)).items() if joint in rest and f"bone_{slot}" in follow.data.bones} if follow else {}
    bones = [{"name": tr_rig_joint_name(joint), "matrix": TR_RIG_TO_MESH @ Matrix(rest[joint]), "length": TR_HEAD_BONE_LENGTH,
              "parent": -1 if joint in body else index_of.get(rig["links"][joint], -1)} for joint in joints]
    arm_obj = build_armature(f"{base_name}_Rig", collection, bones)
    tr_rig_to_props(arm_obj, rig)
    if mesh_obj is not None: attach_armature(mesh_obj, arm_obj)
    if follow is not None:
        arm_obj.parent = follow
        for joint, slot in body.items():
            constraint = arm_obj.pose.bones[tr_rig_joint_name(joint)].constraints.new('ARMATURE')
            constraint.name = f"Follow bone_{slot}"
            target = constraint.targets.new()
            target.target, target.subtarget, target.weight = follow, f"bone_{slot}", 1.0
        arm_obj["tr_follows"] = follow.name
        for joint in sorted(body): print(f"  Joint {joint} follows bone 'bone_{body[joint]}' of '{follow.name}'")
    print("\nBONE GENERATION SUCCESSFUL!")
    return arm_obj

def attach_to_bone(obj: bpy.types.Object, arm_obj: bpy.types.Object, bone_name: str, local: Matrix) -> None:
    """Parent `obj` to an armature bone so it sits at `local` (armature space) while the bone is at rest and then moves with the bone.
    (A bone child hangs from the bone's tail, which matrix_parent_inverse undoes.)"""
    bone = arm_obj.data.bones[bone_name]
    obj.parent, obj.parent_type, obj.parent_bone = arm_obj, 'BONE', bone_name
    obj.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))).inverted()
    obj.matrix_basis = local

# ==========================================================================================
# LEGACY OF KAIN: SOUL REAVER I-II / DEFIANCE
# ==========================================================================================

# Every LoK model is a tree of SEGMENTS (_Segment: pivot relative to the parent, parent index, the vertex range it owns). Original models
# (.pcm / .drm) skin each vertex rigidly to one segment; the remasters' SRMs keep the same segments: the skeleton block's
# bind_offsets[segment] is exactly minus the original segment's bind position (0.00 difference on SR1 / SR2 / Defiance Raziel, Kain and
# vlgra, every LOD), and a vertex bone index k means the k-th segment whose joints_mask bit is set. So both name their bones after the
# SEGMENT, `bone_<segment>`: an original model's armature drives the remastered mesh (and back) by bone name, with matching rests.
# SRMs store no parents; when the original model is at hand its tree is used, otherwise the joints stay unparented.
# Face bones (SRM only, the remaster's facial rig) are `face_<i>`, resting at the inverse of their pose matrix.


def lok_bone_name(segment: int) -> str:
    return f"bone_{segment}"

def lok_bone_segment(name: str) -> int | None:
    """The segment a LoK bone / vertex group stands for: `bone_<n>`, or the pre-2026-11-09 `seg_<n>`."""
    stem, _, number = name.split(".")[0].partition("_")
    return int(number) if stem in ("bone", "seg") and number.isdigit() else None

def lok_segment_parents(segments: list) -> list[int]:
    return [segment["parent"] if 0 <= segment["parent"] < i else -1 for i, segment in enumerate(segments)]

def build_lok_segment_armature(name: str, segments: list, collection: bpy.types.Collection) -> bpy.types.Object:
    """An original model's armature: one bone per segment at its bind position (the pivot chain), tail at its children's average,
    parented like the game's segment tree."""
    heads = [segment["position"] for segment in segments]
    parents = lok_segment_parents(segments)
    bones = [{"name": lok_bone_name(i), "head": heads[i], "tail": child_tail(heads, parents, i, (0.0, 0.0, LOK_BONE_LENGTH), min_length=1.0, average=True),
              "parent": parents[i]} for i in range(len(segments))]
    arm_obj = build_armature(name, collection, bones)
    for bone in arm_obj.data.bones: bone["segment"] = lok_bone_segment(bone.name)
    return arm_obj

def bind_lok_segments(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object, vertex_segment: list, source: list) -> None:
    """Rigid skinning: every vertex fully on its segment's bone."""
    add_vertex_weights(mesh_obj, [[s] for s in vertex_segment], [[1.0 if s >= 0 else 0.0] for s in vertex_segment], source,
                       bone_name=lok_bone_name, scale=1.0)
    attach_armature(mesh_obj, arm_obj)

def srm_bone_name(chunk: dict, index: int) -> str:
    """Vertex bone index -> bone name for one SRM LOD (k-th masked segment, then the face bones)."""
    joints = chunk["joints"]
    if index < len(joints): return lok_bone_name(joints[index])
    if index - len(joints) < chunk["num_face_bones"]: return f"face_{index - len(joints)}"
    return f"unmapped_{index}" # past the palette: never in shipped files

def matching_original_segments(chunks: list[dict], models: list[dict], tolerance: float = 0.05) -> list | None:
    """The segments of the original model (from `models`, each with "segments") whose bind positions equal the SRM's joints, or None."""
    offsets = chunks[0]["bind_offsets"]
    joints = sorted({segment for chunk in chunks for segment in chunk["joints"]})
    for model in models:
        segments = model.get("segments") or []
        if joints and joints[-1] < len(segments) and all(
                max(abs(segments[n]["position"][a] + offsets[n][a]) for a in range(3)) <= tolerance for n in joints):
            return segments
    return None

def build_srm_armature(chunks: list[dict], name: str, collection: bpy.types.Collection, original_segments: list | None = None) -> bpy.types.Object:
    """One armature for every LOD: the union of their masked segments plus LOD 0's face bones. `original_segments` (the original
    model's segment list, see matching_original_segments) supplies the parents; a joint whose parent segment isn't masked hangs off
    its nearest masked ancestor."""
    joints = sorted({segment for chunk in chunks for segment in chunk["joints"]})
    offsets = chunks[0]["bind_offsets"]
    heads = {n: -Vector(offsets[n]) for n in joints}
    index_of = {n: i for i, n in enumerate(joints)}

    def masked_parent(n: int) -> int:
        if original_segments is None: return -1
        parents = lok_segment_parents(original_segments)
        p = parents[n]
        while p >= 0 and p not in index_of: p = parents[p]
        return p

    parent_of = {n: masked_parent(n) for n in joints}
    bones = []
    for n in joints:
        children = [heads[c] for c in joints if parent_of[c] == n]
        tail = sum(children, Vector()) / len(children) if children else None
        if tail is None or (tail - heads[n]).length < 1.0: tail = heads[n] + Vector((0.0, 0.0, LOK_BONE_LENGTH))
        bones.append({"name": lok_bone_name(n), "head": heads[n], "tail": tail, "parent": index_of.get(parent_of[n], -1)})

    first = chunks[0]
    face_parent = index_of.get(first["face_parent"], -1) if first["face_parent"] is not None else -1
    for i, pose in enumerate(first["face_poses"]):
        rows = np.asarray(pose, dtype=np.float64).reshape(3, 4)
        rest = Matrix((*rows.tolist(), (0.0, 0.0, 0.0, 1.0))).inverted_safe()
        bones.append({"name": f"face_{i}", "matrix": rest, "length": 2.0, "parent": face_parent})

    arm_obj = build_armature(f"{name}_Armature", collection, bones)
    for bone in arm_obj.data.bones:
        segment = lok_bone_segment(bone.name)
        if segment is not None: bone["segment"] = segment
    print("\nGenerating armature bones...")
    print(f"  Joint Count: {len(joints)}")
    print(f"  Face Bone Count: {len(first['face_poses'])}")
    if not original_segments: print("  NOTE: The original model wasn't found, so the bones have no parents.")
    print("\nBONE GENERATION SUCCESSFUL!")
    return arm_obj
