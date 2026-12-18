# ==========================================================================================
#   TRM RIG / TRL PARSER
#       Tomb Raider I-V Remastered rigged heads (`*_HEAD.TRM`) and IV-V lip-sync tracks
#       (`ITEM\<HEAD>_<track>.TRL`). Templates: TRM.bt / TRL.bt.
#
#       THE RIG is read right after the texture list of EVERY .TRM (it's empty unless the
#       model is a rigged head). Skin bones come first in the JOINT space; each joint maps
#       to a palette slot, and slots below the owner's classic mesh count are the body's
#       mesh matrices (Lara: 0 hips .. 14 head). The animation's matrices are LOCAL
#       (relative to the joint's parent).
#
#       Evaluation:
#         anim joints  abs[j] = abs[links[j]] * lerp(anim[a][k], anim[b][k], frac), a and b
#                      being the frames either side of the time
#         others       abs[j] = the classic body mesh matrix
#         skin bones   skin[i] = abs[i] * pose[i]
#
#       A .TRL is the same animation block alone, for the head's own animated joints. The
#       game loads `<HEAD>_<audio track>.TRL` when a cutscene track starts (Lara's file name
#       is always LARA_HEAD, whatever outfit's head is worn); without one the idle animation
#       plays.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader

MATRIX_SIZE = 48
IDENTITY    = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))

def read_trm_rig(reader) -> dict | None:
    """Read the rig block at the reader's position (an io.Reader). Returns None (and consumes the u32) when num_bones is 0."""
    num_bones = reader.uint32()
    if num_bones == 0: return None

    pose = [reader.matrix3x4() for _ in range(num_bones)]

    total_bones = reader.uint32()
    mapping     = list(reader.read(f"{total_bones}i"))
    links       = list(reader.read(f"{total_bones}i"))

    num_anim_bones = reader.uint32()
    anim_bones     = list(reader.read(f"{num_anim_bones}i"))

    frames, start = reader.vec2us()
    anim = read_anim_frames(reader, frames, num_anim_bones)

    return {"num_bones": num_bones, "pose": pose, "total_bones": total_bones, "mapping": mapping, "links": links, "num_anim_bones": num_anim_bones, "anim_bones": anim_bones, "frames": frames, "start": start, "anim": anim}

def read_anim_frames(reader: Reader, frames: int, num_anim_bones: int) -> list[list[tuple]]:
    """frames x num_anim_bones local 3x4 matrices (frame-major) from the reader's position."""
    return [[reader.matrix3x4() for _ in range(num_anim_bones)] for _ in range(frames)]

def read_trl(path: str, num_anim_bones: int | None = None) -> dict:
    """A lip-sync track. `num_anim_bones` comes from the head it belongs to; without it the count is inferred from the file size."""
    with open(path, "rb") as trl_file: data = trl_file.read()

    reader = Reader(data)
    frames, start = reader.vec2us()
    payload = len(data) - 4

    if num_anim_bones is None:
        if frames == 0 or payload % (MATRIX_SIZE * frames): raise ValueError(f"{path}: {payload} bytes don't split into {frames} frames of whole matrices")
        num_anim_bones = payload // (MATRIX_SIZE * frames)
    elif payload < MATRIX_SIZE * frames * num_anim_bones: raise ValueError(f"{path}: {frames} frames x {num_anim_bones} joints needs {MATRIX_SIZE * frames * num_anim_bones} bytes, file has {payload}")

    return {"frames": frames, "start": start, "num_anim_bones": num_anim_bones, "anim": read_anim_frames(reader, frames, num_anim_bones)}

# ==========================================================================================
# EVALUATION (plain 4x4 row-major lists, no numpy/mathutils)
# ==========================================================================================

def to_4x4(rows: tuple) -> tuple: return (tuple(rows[0]), tuple(rows[1]), tuple(rows[2]), (0.0, 0.0, 0.0, 1.0))

def mat_mul(a: tuple, b: tuple) -> tuple: return tuple(tuple(sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)) for r in range(4))

def mat_inverse_affine(m: tuple) -> tuple:
    """Inverse of a rigid/affine 4x4 (general 3x3 inverse, so scaled bind matrices work too)."""
    a, b, c = m[0][:3], m[1][:3], m[2][:3]
    det = a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0])
    if abs(det) < 1e-12: return IDENTITY
    inv = (
        ((b[1] * c[2] - b[2] * c[1]) / det, (a[2] * c[1] - a[1] * c[2]) / det, (a[1] * b[2] - a[2] * b[1]) / det),
        ((b[2] * c[0] - b[0] * c[2]) / det, (a[0] * c[2] - a[2] * c[0]) / det, (a[2] * b[0] - a[0] * b[2]) / det),
        ((b[0] * c[1] - b[1] * c[0]) / det, (a[1] * c[0] - a[0] * c[1]) / det, (a[0] * b[1] - a[1] * b[0]) / det),
    )
    t = (m[0][3], m[1][3], m[2][3])
    it = tuple(-sum(inv[r][k] * t[k] for k in range(3)) for r in range(3))
    return (inv[0] + (it[0],), inv[1] + (it[1],), inv[2] + (it[2],), (0.0, 0.0, 0.0, 1.0))

def rig_rest_matrices(rig: dict) -> dict[int, tuple]:
    """Joint -> model-space rest matrix.
    Skin bones rest at their bind (inverse of `pose`), which is where the mesh was modelled. Animated joints that aren't skin bones rest where
    the FIRST idle frame puts them. Classic body joints that aren't skin bones (Lara's limbs, for a head) have no data in the file and are omitted."""
    rest   = {i: mat_inverse_affine(to_4x4(rig["pose"][i])) for i in range(rig["num_bones"])}
    track  = {joint: k for k, joint in enumerate(rig["anim_bones"])}
    frame0 = rig["anim"][0] if rig["anim"] else None

    def resolve(joint: int, depth: int = 0):
        if joint in rest: return rest[joint]
        if joint < 0 or depth > rig["total_bones"] or joint not in track or frame0 is None: return None
        parent = resolve(rig["links"][joint], depth + 1)
        if parent is None: return None
        rest[joint] = mat_mul(parent, to_4x4(frame0[track[joint]]))
        return rest[joint]

    for joint in rig["anim_bones"]: resolve(joint)
    return rest
