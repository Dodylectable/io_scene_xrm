# ==========================================================================================
#   CAL PARSER
#       Tomb Raider: Angel of Darkness (Remastered) animation sets (`*.CAL`). Template:
#       CAL.bt. Levels carry `<CHARACTER>.CAL` in their GMX, cutscenes
#       `<CHARACTER>_<CUTSCENE>.CAL`.
#
#       Every offset is relative to the start of the file.
#
#       A track drives one bone: the first (track count - parent track count) tracks follow
#       the character's skeleton order, skipping bones flagged "no track" (simulated hair /
#       jiggle bones); the rest are parent tracks that turn the CHR's attachment nodes
#       (eyes, props; only the rotation is used). A tracked bone poses as parent * T(bind +
#       offset) * R(q) * S, the translation being an offset added to its bind translation; a
#       missing channel keeps its default (no offset, no turn, scale 1). Untracked bones
#       keep their bind matrix.
#
#       A channel is a run of blocks, each covering the frames after the previous block's
#       last frame up to its own. Mirrored animations reuse another animation's tracks with
#       left and right bones swapped, negating translation x and quaternion x / w.
#
#       The root track is the character's own motion (the bones animate in place): per frame
#       a velocity and a turn about Z. The game adds frame k's turn to the character's
#       heading, then moves it by frame k's velocity turned by that heading, so the position
#       at frame k is the sum over the frames before it. Characters face -Y (right is -X, Z
#       up); a positive turn is to the left. Mirrored animations negate translation x and
#       the turn.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader

CAL_VERSION = 17

CAL_MIRRORED = 0x2
"""Animation flag: the tracks are another animation's, mirrored left / right."""

CAL_BONE_NO_TRACK = 0x8
"""CHR bone flag: the bone has no track (the game simulates it)."""

CAL_CHANNEL_COUNT    = 10
CAL_CHANNEL_SCALES   = (0.25, 0.25, 0.25, 1.0 / 16383.0, 1.0 / 16383.0, 1.0 / 16383.0, 1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0, 1.0 / 16383.0)
CAL_CHANNEL_DEFAULTS = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)

CAL_BLOCK_BEZIER, CAL_BLOCK_CONSTANT, CAL_BLOCK_RAW, CAL_BLOCK_LAST = 0x1, 0x2, 0x4, 0x8

CAL_ROOT_TRANSLATION_SCALE = 1.0 / 32.0
CAL_ROOT_TURN_SCALE        = 1.0 / 512.0
CAL_ROOT_TURN_BIT          = 5

CAL_ANIMATION = "64s16I"
"""name, data, blend ranges, links, keys, parent tracks, parent indices, fx nodes, flags, id, alternate id, frame count, track count,
link range count, blend range count, key count, parent track count (fx node count follows)."""

# ------------------------------------------------------------------------------------------
# CHANNELS
# ------------------------------------------------------------------------------------------

def read_channel(reader: Reader, offset: int, frame_count: int) -> list[float | None]:
    """Every frame of one channel (raw i16 units; None where no block holds a value)."""
    values = []
    block, begin = offset, 0
    end, flags, size = reader.seek(block).read("HBB")
    for frame in range(frame_count):
        while not flags & CAL_BLOCK_LAST and frame > end:
            begin, block = end, block + size
            end, flags, size = reader.seek(block).read("HBB")
        if flags & CAL_BLOCK_CONSTANT: values.append(float(reader.seek(block + 4).short()))
        elif flags & CAL_BLOCK_RAW: values.append(float(reader.seek(block + 4 + 2 * (frame - begin)).short()))
        elif flags & CAL_BLOCK_BEZIER:
            points = (reader.seek(block - 2).short(), *reader.seek(block + 4).vec3ss()) if size == 10 else reader.seek(block + 4).vec4ss()
            t = (frame - begin) / (end - begin) if end != begin else 1.0
            a, b, c = (points[k] + (points[k + 1] - points[k]) * t for k in range(3))
            d, e = a + (b - a) * t, b + (c - b) * t
            values.append(d + (e - d) * t)
        else: values.append(None)
    return values

def read_track(reader: Reader, offset: int, frame_count: int) -> list[tuple]:
    """One track, frame by frame: (tx, ty, tz, qx, qy, qz, sx, sy, sz, qw) scaled to game units, defaults where a channel is absent."""
    flags, channel_table = reader.seek(offset).vec2ui()
    channels, k = [], 0
    for bit in range(CAL_CHANNEL_COUNT):
        if flags & (1 << bit):
            channels.append((bit, read_channel(reader, reader.seek(channel_table + 4 * k).uint32(), frame_count)))
            k += 1
    frames = []
    for frame in range(frame_count):
        values = list(CAL_CHANNEL_DEFAULTS)
        for bit, series in channels:
            if series[frame] is not None: values[bit] = series[frame] * CAL_CHANNEL_SCALES[bit]
        frames.append(tuple(values))
    return frames

def read_root_track(reader: Reader, offset: int, frame_count: int) -> list[tuple[float, float, float, float]]:
    """The root track, frame by frame: (vx, vy, vz, turn in degrees), the character's motion during that frame (0 where absent)."""
    flags, channel_table = reader.seek(offset).vec2ui()
    frames = [[0.0, 0.0, 0.0, 0.0] for _ in range(frame_count)]
    k = 0
    for bit in range(CAL_CHANNEL_COUNT):
        if not flags & (1 << bit): continue
        series = read_channel(reader, reader.seek(channel_table + 4 * k).uint32(), frame_count)
        k += 1
        if bit < 3: slot, scale = bit, CAL_ROOT_TRANSLATION_SCALE
        elif bit == CAL_ROOT_TURN_BIT: slot, scale = 3, CAL_ROOT_TURN_SCALE
        else: continue
        for frame, value in enumerate(series):
            if value is not None: frames[frame][slot] = value * scale
    return [tuple(frame) for frame in frames]

# ------------------------------------------------------------------------------------------
# FILE
# ------------------------------------------------------------------------------------------

def read_cal(data: bytes) -> dict:
    """The animation list: {"version", "animations": [{name, flags, id, alternate_id, frame_count, track_count, parent_track_count,
    skeleton_track_count, parent_tracks [(node ID, track index)], mirrored, tracks_offset, root_offset}]}. Decode tracks with
    read_cal_tracks, the root track with read_cal_root_motion."""
    reader = Reader(data)
    count, version, table = reader.vec3ui()
    if version != CAL_VERSION: raise ValueError(f"CAL version {version}, expected {CAL_VERSION}")
    animations = []
    for offset in [v[0] for v in reader.seek(table).read_array("I", count)]:
        fields = reader.seek(offset).read(CAL_ANIMATION)
        name = fields[0].split(b"\0")[0].decode("latin-1")
        data_offset, flags, anim_id, alternate_id, frame_count, track_count = fields[1], fields[8], fields[9], fields[10], fields[11], fields[12]
        parent_track_count = fields[16]
        parent_ids = [v[0] for v in reader.seek(fields[5]).read_array("I", parent_track_count)] if parent_track_count else []
        parent_indices = [v[0] for v in reader.seek(fields[6]).read_array("I", parent_track_count)] if parent_track_count else []
        animations.append({"name": name, "flags": flags, "id": anim_id, "alternate_id": alternate_id, "frame_count": frame_count,
                           "track_count": track_count, "parent_track_count": parent_track_count,
                           "parent_tracks": list(zip(parent_ids, parent_indices)),
                           "skeleton_track_count": track_count - parent_track_count, "mirrored": bool(flags & CAL_MIRRORED),
                           "tracks_offset": reader.seek(data_offset).uint32(), "root_offset": data_offset + 4})
    return {"version": version, "animations": animations, "data": data}

def read_cal_tracks(cal: dict, animation: dict, track_count: int | None = None) -> list[list[tuple]]:
    """The first `track_count` tracks of an animation (all by default), each frame by frame (read_track)."""
    reader = Reader(cal["data"])
    count = animation["track_count"] if track_count is None else min(track_count, animation["track_count"])
    return [read_track(reader, animation["tracks_offset"] + 8 * t, animation["frame_count"]) for t in range(count)]

def read_cal_parent_tracks(cal: dict, animation: dict, node_ids: set[int]) -> dict[int, list[tuple]]:
    """{node ID: track frames} for the animation's parent tracks that drive one of `node_ids`."""
    reader = Reader(cal["data"])
    return {node_id: read_track(reader, animation["tracks_offset"] + 8 * index, animation["frame_count"])
            for node_id, index in animation["parent_tracks"] if node_id in node_ids and index < animation["track_count"]}

def read_cal_root_motion(cal: dict, animation: dict) -> list[tuple[float, float, float, float]]:
    """The animation's root track (read_root_track), mirrored for _MIRROR animations."""
    frames = read_root_track(Reader(cal["data"]), animation["root_offset"], animation["frame_count"])
    if animation["mirrored"]: frames = [(-x, y, z, -turn) for x, y, z, turn in frames]
    return frames

def mirror_name(name: str) -> str:
    """A bone's opposite-side name: _L <-> _R suffixes (THIGH_L, INDEX1_R, ...)."""
    if name.endswith("_L"): return name[:-2] + "_R"
    if name.endswith("_R"): return name[:-2] + "_L"
    return name

def mirror_tracks(tracks: list[list[tuple]], tracked_names: list[str]) -> list[list[tuple]]:
    """A mirrored animation's tracks: each bone takes its opposite side's track, with translation x and quaternion x / w negated."""
    index_of = {name: i for i, name in enumerate(tracked_names)}
    out = []
    for i, name in enumerate(tracked_names):
        source = tracks[index_of.get(mirror_name(name), i)] if i < len(tracks) else []
        out.append([(-v[0], v[1], v[2], -v[3], v[4], v[5], v[6], v[7], v[8], -v[9]) for v in source])
    return out
