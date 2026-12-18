# ==========================================================================================
#   ANIMATION HANDLER
#       Baked bone transforms -> Actions:
#           write_action                {bone: [(location, quaternion, scale) per frame]} -> an Action, keys written in bulk
#           write_object_rotation_keys  an object's quaternion keys in its own slot of an existing Action (AoD attachment Empties)
#           key_lok_animations          Legacy of Kain segment animations (lok_anim) -> one Action each on a bone_<segment> armature
#       plus each game's animation data. Angel of Darkness morphs live in aod_handler.py.
# ==========================================================================================

import bpy, math, os, numpy as np
from mathutils import Matrix

from ..data_format_parsers.tr_trl import read_trl
from ..data_format_parsers.tr_level import moveable_skeleton, moveable_animation_range, read_animation, animation_travel
from ..data_format_parsers.lok_anim import animation_key_values, ANIM_TIME_PER_FRAME
from ..utilities import fail_import
from .skeleton_handler import tr_rig_joint_name, tr_rig_from_props, matrix_from_3x4, tr_frame_basis, lok_bone_segment
from bpy_extras import anim_utils
from ..data_format_parsers.tr_trm import TRM

# ==========================================================================================
# SHARED
# ==========================================================================================

def action_fcurves(arm_obj: bpy.types.Object, action: bpy.types.Action):
    """The F-curve collection keys land in: the slot's channelbag on Blender 4.4+ (slotted Actions), Action.fcurves before that."""
    try:
        slot = arm_obj.animation_data.action_slot
        if slot is not None:
            channelbag = anim_utils.action_get_channelbag_for_slot(action, slot)
            if channelbag is not None: return channelbag.fcurves
    except (ImportError, AttributeError): pass
    return action.fcurves

def write_action(arm_obj: bpy.types.Object, name: str, start: int, tracks: dict, step: float = 1.0) -> bpy.types.Action:
    """Bake {bone name: [(location, quaternion, scale) per sample]} (pose-bone basis values) into a new Action on `arm_obj`: sample k is keyed
    at frame `start` + k * `step`.

    One keyframe_insert per channel creates the F-curves where the running Blender expects them (Action.fcurves, or a slot's channelbag on
    4.4+); every key is then written in bulk with foreach_set, linear, which is thousands of times faster than inserting keys one by one."""
    action = bpy.data.actions.new(name)
    action.use_fake_user = True
    if arm_obj.animation_data is None: arm_obj.animation_data_create()
    arm_obj.animation_data.action = action

    for bone_name in tracks:
        pose_bone = arm_obj.pose.bones[bone_name]
        pose_bone.rotation_mode = 'QUATERNION'
        for path in ("location", "rotation_quaternion", "scale"): pose_bone.keyframe_insert(data_path=path, frame=start, group=bone_name)

    fcurves = {(fc.data_path, fc.array_index): fc for fc in action_fcurves(arm_obj, action)}
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    frame_count = 0

    for bone_name, samples in tracks.items():
        frames = (start + np.arange(len(samples), dtype=np.float64) * step).astype(np.float32)
        frame_count = max(frame_count, len(samples))
        for path, part, size in (("location", 0, 3), ("rotation_quaternion", 1, 4), ("scale", 2, 3)):
            values = np.asarray([tuple(sample[part]) for sample in samples], dtype=np.float32).reshape(-1, size)
            for index in range(size):
                fc = fcurves.get((f'pose.bones["{bone_name}"].{path}', index))
                if fc is None: continue
                fc.keyframe_points.clear()
                fc.keyframe_points.add(len(samples))
                fc.keyframe_points.foreach_set("co", np.stack([frames, values[:, index]], axis=1).ravel())
                fc.keyframe_points.foreach_set("interpolation", [linear] * len(samples))
                fc.update()

    print(f"  Inserting Action '{action.name}' ({frame_count} keys, {len(tracks)} bones)...")
    return action

def write_object_rotation_keys(obj: bpy.types.Object, action: bpy.types.Action, rotations: list, start: int = 0, step: float = 1.0) -> None:
    """Key an object's rotation_quaternion (sample k at `start` + k * `step`) into an existing Action, in a slot of its own named after the
    object (Blender 4.4+), so one Action can animate an armature and the Empties riding on it. The object is left on that Action."""
    slots = getattr(action, "slots", None)
    data = obj.animation_data or obj.animation_data_create()
    if slots is not None:
        name = obj.name.split(".")[0]
        slot = next((s for s in slots if s.target_id_type == 'OBJECT' and s.name_display == name), None) or slots.new(id_type='OBJECT', name=name)
        data.action, data.action_slot = action, slot
    else: data.action = action
    obj.rotation_mode = 'QUATERNION'
    obj.keyframe_insert(data_path="rotation_quaternion", frame=start)

    fcurves = {(fc.data_path, fc.array_index): fc for fc in action_fcurves(obj, action)}
    linear = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items["LINEAR"].value
    frames = (start + np.arange(len(rotations), dtype=np.float64) * step).astype(np.float32)
    values = np.asarray([tuple(rotation) for rotation in rotations], dtype=np.float32).reshape(-1, 4)
    for index in range(4):
        fc = fcurves.get(("rotation_quaternion", index))
        if fc is None: continue
        fc.keyframe_points.clear()
        fc.keyframe_points.add(len(rotations))
        fc.keyframe_points.foreach_set("co", np.stack([frames, values[:, index]], axis=1).ravel())
        fc.keyframe_points.foreach_set("interpolation", [linear] * len(rotations))
        fc.update()

# ==========================================================================================
# TOMB RAIDER I-V
# ==========================================================================================

# ------------------------------------------------------------------------------------------
# MOVEABLE ANIMATIONS (levels): one Action per animation, on a skeleton_handler.build_rig armature
# ------------------------------------------------------------------------------------------

# Lara's states whose movement the games turn away from her facing (degrees; +90 = the way her right-hand sidestep goes): backsteps and
# hops back, sidesteps, side / back jumps, falling back, shimmies, sliding back, surface swimming back / sideways, ladder side steps,
# crawling back. Every other state moves her straight ahead. Same numbering in I-V.
TR_LARA_STATE_HEADINGS = {5: 180, 16: 180, 21: 90, 22: -90, 23: 180, 25: 180, 26: 90, 27: -90, 29: 180, 30: -90, 31: 90, 32: 180,
                          47: 180, 48: -90, 49: 90, 58: -90, 60: 90, 86: 180}
TR_LARA_OBJECT_ID = 0

def key_tr_moveable_animations(arm_obj: bpy.types.Object, level: dict, moveable: tuple, heads: list, name: str, root_motion: bool = False,
                               only: set[int] | None = None) -> list[bpy.types.Action]:
    """Every animation of a moveable as an Action `<name>_ANIM_<k>` (k counted from the moveable's first animation), keyframe j at frame
    j * frame_rate (the game interpolates linearly between them at 30 fps). Each Action keeps the record's state / next animation /
    next frame as custom properties and its frame range is the animation's; the first one is left assigned.

    root_motion: the root also travels by the animation's speeds (the game moves the object, not the root), along the object's facing, or
    turned as the game turns Lara in her side / back states. Jump arcs aren't in the data (the game's gravity makes them).
    only: the animation numbers (k) to key; None = all."""
    nodes = moveable_skeleton(level, moveable)
    actions = []
    for index in moveable_animation_range(level, moveable):
        if only is not None and index - moveable[5] not in only: continue
        animation = read_animation(level, index, len(nodes))
        heading = math.radians(TR_LARA_STATE_HEADINGS.get(animation["state"], 0)) if moveable[0] == TR_LARA_OBJECT_ID else 0.0
        tracks: dict[str, list] = {}
        for k, frame in enumerate(animation["keyframes"]):
            if root_motion and frame is not None:
                x, z = animation_travel(animation, k * animation["frame_rate"], heading)
                frame = dict(frame, offset=(frame["offset"][0] + x, frame["offset"][1], frame["offset"][2] + z))
            basis = tr_frame_basis(arm_obj, nodes, heads, frame)
            if basis is None: break
            for bone_name, matrix in basis.items():
                loc, quat, scale = matrix.decompose()
                series = tracks.setdefault(bone_name, [])
                if series: quat.make_compatible(series[-1][1])
                series.append((loc, quat, scale))
        if not tracks: continue
        k = index - moveable[5]
        action = write_action(arm_obj, f"{name}_ANIM_{k}", 0, tracks, step=animation["frame_rate"])
        action["tr_animation"] = k
        action["tr_state"] = animation["state"]
        action["tr_next_animation"] = animation["next_animation"] - moveable[5]
        following = level["animations"][animation["next_animation"]] if animation["next_animation"] < len(level["animations"]) else None
        action["tr_next_frame"] = animation["next_frame"] - (following[-8] if following is not None else 0) # frame numbers are global
        action.use_frame_range = True
        action.frame_start, action.frame_end = 0, max(1, animation["frame_end"] - animation["frame_start"])
        actions.append(action)
    if actions:
        arm_obj.animation_data.action = actions[0]
        print(f"Animation Count: {len(actions)}")
    return actions

# ------------------------------------------------------------------------------------------
# HEAD RIG ANIMATION (TRM idle, IV-V lip sync .TRL)
# ------------------------------------------------------------------------------------------

def key_tr_rig_animation(arm_obj: bpy.types.Object, rig: dict, anim: list, start: int, action_name: str) -> bpy.types.Action:
    """`anim` (frames x anim joints of local 3x4 matrices) -> pose-bone basis samples -> write_action. Per frame: abs = parent_abs x local
    for animated joints (others at rest); basis = (rest_parent^-1 rest)^-1 (abs_parent^-1 abs)."""
    bones = arm_obj.data.bones
    track = {joint: k for k, joint in enumerate(rig["anim_bones"])}
    rest = {joint: bones[tr_rig_joint_name(joint, bones)].matrix_local.copy() for joint in range(rig["total_bones"]) if tr_rig_joint_name(joint, bones) in bones}
    keyed = [joint for joint in rig["anim_bones"] if joint in rest]
    parents = {joint: (rig["links"][joint] if rig["links"][joint] in rest else None) for joint in rest}
    rest_local_inverse = {joint: (rest[parents[joint]].inverted() @ rest[joint] if parents[joint] is not None else rest[joint]).inverted() for joint in keyed}

    samples = {tr_rig_joint_name(joint, bones): [] for joint in keyed}
    for frame_rows in anim:
        posed = {}
        def resolve(joint: int, depth: int = 0) -> Matrix:
            if joint in posed: return posed[joint]
            if joint not in track or depth > rig["total_bones"]:
                posed[joint] = rest.get(joint, Matrix.Identity(4))
                return posed[joint]
            parent = rig["links"][joint]
            posed[joint] = (resolve(parent, depth + 1) if parent >= 0 else Matrix.Identity(4)) @ matrix_from_3x4(frame_rows[track[joint]])
            return posed[joint]
        for joint in keyed:
            parent = parents[joint]
            pose_local = (resolve(parent).inverted() @ resolve(joint)) if parent is not None else resolve(joint)
            loc, quat, scale = (rest_local_inverse[joint] @ pose_local).decompose()
            series = samples[tr_rig_joint_name(joint, bones)]
            if series: quat.make_compatible(series[-1][1])
            series.append((loc, quat, scale))
    return write_action(arm_obj, action_name, start, samples)

def tr_lipsync_head_path(trl_path: str) -> str | None:
    """The head TRM a lip-sync track belongs to: ITEM\\<HEAD>_<track>.TRL -> ITEM\\<HEAD>.TRM (Lara's: LARA_HEAD_<track> -> LARA_HEAD)."""
    folder, stem = os.path.split(os.path.splitext(trl_path)[0])
    head, _, track = stem.rpartition("_")
    if not head or not track.isdigit(): return None
    for entry in os.listdir(folder) if os.path.isdir(folder) else []:
        if os.path.splitext(entry)[1].upper() == ".TRM" and os.path.splitext(entry)[0].upper() == head.upper(): return os.path.join(folder, entry)
    return None

def import_tr_lipsync(file_path: str, arm_obj: bpy.types.Object) -> set[str]:
    """Apply a IV-V lip-sync track (.TRL) to a head rig as a new Action. The joint tables come from the armature (head rigs imported since
    2026-11-09 keep them) or else from the head's TRM next to the track; keys reach the bones the armature has (`bone_<joint>`), the rest
    are skipped."""
    print(f"\nIMPORTING LIP SYNC: {file_path}...\n")
    if arm_obj is None or arm_obj.type != 'ARMATURE': return fail_import("Select an armature.")
    rig = tr_rig_from_props(arm_obj)
    if rig is None:
        head_path = tr_lipsync_head_path(file_path)
        if head_path is not None:
            rig = TRM(head_path, verbose=False).mesh_data[0].get("head_rig")
            if rig is not None: print(f"Joint Tables: {os.path.basename(head_path)}")
    if rig is None: return fail_import(f"No joint tables: the armature has none and there's no rigged head TRM for {os.path.basename(file_path)} next to it.")
    bones = arm_obj.data.bones
    present = [joint for joint in rig["anim_bones"] if tr_rig_joint_name(joint, bones) in bones]
    if not present: return fail_import("None of the track's joints (bone_<joint>) are on the armature.")
    if len(present) < len(rig["anim_bones"]): print(f"WARNING: {len(rig['anim_bones']) - len(present)} of {len(rig['anim_bones'])} animated joints aren't on the armature and stay unkeyed.")
    track = read_trl(file_path, len(rig["anim_bones"]))
    print(f"Start Frame: {track['start']}")
    print(f"Frame Count: {track['frames']}")
    print(f"Joint Count: {len(rig['anim_bones'])}")
    print("\nBuilding animation...")
    key_tr_rig_animation(arm_obj, rig, track["anim"], track["start"], os.path.splitext(os.path.basename(file_path))[0])
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = track["start"], track["start"] + track["frames"] - 1
    print("\nANIMATION BUILDING COMPLETE!")
    return {'FINISHED'}

# ==========================================================================================
# LEGACY OF KAIN (SOUL REAVER, SOUL REAVER 2, DEFIANCE)
# ==========================================================================================
# A segment's local matrix is T(translation) * R * S with R = Rz * Ry * Rx (column vectors; the Euler angles are applied X first), and
# its world matrix chains through the parents. The model's bind pose has no rotations (segments sit at their pivot chain), so a
# segment deforms by world * T(-bind position). Blender bones have their own rest orientations, so each key becomes, per bone, the
# deformation times its rest matrix in armature space, then the basis relative to its Blender parent (the SRM armatures skip
# unmasked segments, so the Blender parent can be a grandparent).

def euler_xyz_matrices(angles: np.ndarray) -> np.ndarray:
    """(..., 3) Euler angles in radians -> (..., 3, 3) Rz @ Ry @ Rx."""
    cx, cy, cz = np.cos(angles[..., 0]), np.cos(angles[..., 1]), np.cos(angles[..., 2])
    sx, sy, sz = np.sin(angles[..., 0]), np.sin(angles[..., 1]), np.sin(angles[..., 2])
    m = np.empty(angles.shape[:-1] + (3, 3))
    m[..., 0, 0] = cz * cy; m[..., 0, 1] = cz * sy * sx - sz * cx; m[..., 0, 2] = cz * sy * cx + sz * sx
    m[..., 1, 0] = sz * cy; m[..., 1, 1] = sz * sy * sx + cz * cx; m[..., 1, 2] = sz * sy * cx - cz * sx
    m[..., 2, 0] = -sy;     m[..., 2, 1] = cy * sx;                m[..., 2, 2] = cy * cx
    return m

def matrices_to_quaternions(m: np.ndarray) -> np.ndarray:
    """(N, 3, 3) rotation matrices -> (N, 4) unit quaternions (w, x, y, z), made sign-continuous along N."""
    t = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]
    q = np.empty((len(m), 4))
    c0 = t > 0
    c1 = ~c0 & (m[:, 0, 0] >= m[:, 1, 1]) & (m[:, 0, 0] >= m[:, 2, 2])
    c2 = ~c0 & ~c1 & (m[:, 1, 1] >= m[:, 2, 2])
    c3 = ~(c0 | c1 | c2)
    s = np.sqrt(np.maximum(t[c0] + 1.0, 1e-12)) * 2
    q[c0] = np.stack([0.25 * s, (m[c0, 2, 1] - m[c0, 1, 2]) / s, (m[c0, 0, 2] - m[c0, 2, 0]) / s, (m[c0, 1, 0] - m[c0, 0, 1]) / s], axis=1)
    s = np.sqrt(np.maximum(1.0 + m[c1, 0, 0] - m[c1, 1, 1] - m[c1, 2, 2], 1e-12)) * 2
    q[c1] = np.stack([(m[c1, 2, 1] - m[c1, 1, 2]) / s, 0.25 * s, (m[c1, 0, 1] + m[c1, 1, 0]) / s, (m[c1, 0, 2] + m[c1, 2, 0]) / s], axis=1)
    s = np.sqrt(np.maximum(1.0 + m[c2, 1, 1] - m[c2, 0, 0] - m[c2, 2, 2], 1e-12)) * 2
    q[c2] = np.stack([(m[c2, 0, 2] - m[c2, 2, 0]) / s, (m[c2, 0, 1] + m[c2, 1, 0]) / s, 0.25 * s, (m[c2, 1, 2] + m[c2, 2, 1]) / s], axis=1)
    s = np.sqrt(np.maximum(1.0 + m[c3, 2, 2] - m[c3, 0, 0] - m[c3, 1, 1], 1e-12)) * 2
    q[c3] = np.stack([(m[c3, 1, 0] - m[c3, 0, 1]) / s, (m[c3, 0, 2] + m[c3, 2, 0]) / s, (m[c3, 1, 2] + m[c3, 2, 1]) / s, 0.25 * s], axis=1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for k in range(1, len(q)):
        if np.dot(q[k], q[k - 1]) < 0: q[k] = -q[k]
    return q

def lok_armature_bones(arm_obj: bpy.types.Object, segment_count: int) -> dict:
    """{segment: bone} for the armature's bone_<segment> bones that the model has."""
    out = {}
    for bone in arm_obj.data.bones:
        segment = lok_bone_segment(bone.name)
        if segment is not None and 0 <= segment < segment_count: out[segment] = bone
    return out

def lok_segment_world(values: np.ndarray, parents: list) -> np.ndarray:
    """(keys, segments, 9) channel values -> (keys, segments, 4, 4) world matrices in model space."""
    keys, count = values.shape[:2]
    local = np.zeros((keys, count, 4, 4))
    local[..., :3, :3] = euler_xyz_matrices(values[..., 0:3] * (2.0 * np.pi)) * values[..., 3:6][..., None, :]
    local[..., :3, 3] = values[..., 6:9]
    local[..., 3, 3] = 1.0
    world = np.empty_like(local)
    for i in range(count):
        parent = parents[i]
        world[:, i] = world[:, parent] @ local[:, i] if 0 <= parent < i else local[:, i]
    return world

def key_lok_animation(arm_obj: bpy.types.Object, segments: list, animation: dict, name: str, root_motion: bool = False) -> bpy.types.Action | None:
    """One decoded animation (lok_anim) -> an Action on a bone_<segment> armature built from `segments` (an original model's, or the SRM's matching original).
    Keys sit at their game times (30 fps). Without `root_motion` the root segment stays at its pivot (the game moves the object instead)."""
    count = len(segments)
    bones = lok_armature_bones(arm_obj, count)
    if not bones or animation["key_count"] < 1: return None
    pivots = [segment["pivot"] for segment in segments]
    parents = [segment["parent"] if 0 <= segment["parent"] < i else -1 for i, segment in enumerate(segments)]
    values = animation_key_values(animation, pivots)
    root = values[:, 0, 6:9].copy()
    values[:, 0, 6:9] = np.asarray(pivots[0], dtype=np.float64) + ((root - root[0]) if root_motion else 0.0)
    world = lok_segment_world(values, parents)
    bind = np.zeros((count, 4, 4)); bind[:] = np.eye(4)
    bind[:, :3, 3] = -np.asarray([segment["position"] for segment in segments], dtype=np.float64)
    deform = world @ bind

    rest = {s: np.array(bone.matrix_local) for s, bone in bones.items()}
    blender_parent = {s: (lok_bone_segment(bone.parent.name) if bone.parent is not None else None) for s, bone in bones.items()}
    pose = {s: deform[:, s] @ rest[s] for s in bones}
    tracks = {}
    for s, bone in bones.items():
        p = blender_parent[s]
        if p in pose:
            local_pose = np.linalg.inv(pose[p]) @ pose[s]
            rest_local = np.linalg.inv(rest[p]) @ rest[s]
        else: local_pose, rest_local = pose[s], rest[s]
        basis = np.linalg.inv(rest_local) @ local_pose
        scale = np.linalg.norm(basis[:, :3, :3], axis=1)
        quats = matrices_to_quaternions(basis[:, :3, :3] / np.where(scale > 1e-9, scale, 1.0)[:, None, :])
        tracks[bone.name] = list(zip(basis[:, :3, 3], quats, scale))
    step = animation["time_per_key"] / ANIM_TIME_PER_FRAME
    action = write_action(arm_obj, name, 0, tracks, step)
    action["lok_animation"] = str(animation["label"])
    if animation.get("id") is not None: action["lok_animation_id"] = int(animation["id"])
    action.use_frame_range = True
    action.frame_start, action.frame_end = 0, max(1.0, (animation["key_count"] - 1) * step)
    return action

def key_lok_animations(arm_obj: bpy.types.Object, segments: list, animations: list, name: str, root_motion: bool = False, name_filter: str = "") -> list:
    """Every usable animation of an object (lok_anim.read_object_animations) as `<name>_<label>` Actions; the first stays assigned.
    Placeholders, failures and records made for a skeleton with a different segment count are skipped (and counted)."""
    actions, skipped = [], 0
    for animation in animations:
        if "channels" not in animation or animation["segment_count"] != len(segments):
            skipped += "placeholder" not in animation
            continue
        label = f"{name}_{animation['label']}"
        if name_filter and name_filter.lower() not in label.lower(): continue
        action = key_lok_animation(arm_obj, segments, animation, label, root_motion)
        if action is not None: actions.append(action)
    if actions: arm_obj.animation_data.action = actions[0]
    if skipped: print(f"NOTE: {skipped} animation(s) skipped (made for another skeleton, or unreadable).")
    return actions
