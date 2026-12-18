# ==========================================================================================
#   PCM PARSER
#       Legacy of Kain: Soul Reaver's original PC data as Soul Reaver 1 & 2 Remastered still
#       ships it in 1\BIGFILE.DAT (lok_bigfile.py reads it, loose or archived): objects
#       `\kain2\object\<name>\<name>.pcm`, areas `\kain2\area\<area>\bin\<unit>.pcm`;
#       texture pages come from the .BIG archives (lok_bigfile.SR1Textures). These are the
#       original 32-bit PC files (the remaster converts them to 64-bit structures when it
#       loads them). Template: PCM.bt.
#
#       Pointers inside the data are offsets from its start (0 = null). A vertex is LOCAL to
#       its segment and its normal is an index into the engine's fixed normal table
#       (LOK_NORMALS; the model's own normal list holds a single dummy entry). A vertex's
#       bind position = its local position + the chain of segment pivots (each relative to
#       its parent). A face carries either a color or, when flags & 2, a texture record.
#
#       WINDING: faces are stored counter-clockwise seen from the front in the games'
#       right-handed, Z-up space (the vertex normals agree with it on 77-94% of corners,
#       floors face +Z), i.e. already Blender's winding.
#       TEXTURES: page = clut & 0x1FFF; UVs are byte coordinates on the page; `tpage` only
#       carries leftover PSX bits.
#       UNITS: Raziel's hips are 317 above his root; Z is up.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader
from .lok_anim import read_object_animations

# ------------------------------------------------------------------------------------------
# VERTEX NORMALS
# ------------------------------------------------------------------------------------------

LOK_NORMALS = (
    (0, 0, 4096), (-1930, -3344, -1365), (3861, 0, -1365), (-1930, 3344, -1365), (-353, -613, 4034), (-697, -1207, 3851),
    (-1019, -1765, 3552), (-1311, -2270, 3146), (-1563, -2707, 2645), (-1768, -3063, 2065), (-1920, -3326, 1423), (-2014, -3489, 738),
    (-2047, -3547, 30), (-2019, -3498, -677), (707, 0, 4034), (1394, 0, 3851), (2039, 0, 3552), (2622, 0, 3146),
    (3126, 0, 2645), (3536, 0, 2065), (3840, 0, 1423), (4028, 0, 738), (4095, 0, 30), (4039, 0, -677),
    (-353, 613, 4034), (-697, 1207, 3851), (-1019, 1765, 3552), (-1311, 2270, 3146), (-1563, 2707, 2645), (-1768, 3063, 2065),
    (-1920, 3326, 1423), (-2014, 3489, 738), (-2047, 3547, 30), (-2019, 3498, -677), (-1311, -3498, -1678), (-653, -3547, -1941),
    (24, -3489, -2145), (701, -3326, -2285), (1358, -3063, -2355), (1973, -2707, -2355), (2529, -2270, -2285), (3009, -1765, -2145),
    (3398, -1207, -1941), (3685, -613, -1678), (3685, 613, -1678), (3398, 1207, -1941), (3009, 1765, -2145), (2529, 2270, -2285),
    (1973, 2707, -2355), (1358, 3063, -2355), (701, 3326, -2285), (24, 3489, -2145), (-653, 3547, -1941), (-1311, 3498, -1678),
    (-2373, 2885, -1678), (-2745, 2339, -1941), (-3033, 1723, -2145), (-3231, 1055, -2285), (-3331, 355, -2355), (-3331, -355, -2355),
    (-3231, -1055, -2285), (-3033, -1723, -2145), (-2745, -2339, -1941), (-2373, -2885, -1678), (364, -631, 4030), (33, -1270, 3893),
    (1083, -664, 3893), (-273, -1899, 3618), (787, -1364, 3780), (1781, -712, 3618), (-544, -2497, 3200), (520, -2080, 3489),
    (1541, -1490, 3489), (2435, -777, 3200), (-767, -3043, 2631), (293, -2785, 2989), (1331, -2306, 3111), (2265, -1646, 2989),
    (3019, -857, 2631), (-939, -3504, 1901), (110, -3426, 2240), (1151, -3100, 2416), (2108, -2547, 2416), (2912, -1808, 2240),
    (3504, -938, 1901), (-1067, -3821, 1017), (-52, -3906, 1230), (966, -3739, 1364), (1922, -3330, 1409), (2755, -2706, 1364),
    (3409, -1907, 1230), (3843, -985, 1017), (-1174, -3923, 42), (-238, -4088, 51), (711, -4033, 58), (1622, -3760, 61),
    (2445, -3285, 61), (3137, -2632, 58), (3660, -1838, 51), (3985, -944, 42), (-1265, -3792, -889), (-457, -3928, -1064),
    (368, -3900, -1194), (1179, -3709, -1275), (1941, -3363, -1302), (2622, -2876, -1275), (3193, -2269, -1194), (3631, -1567, -1064),
    (3917, -800, -889), (364, 631, 4030), (1083, 664, 3893), (33, 1270, 3893), (1781, 712, 3618), (787, 1364, 3780),
    (-273, 1899, 3618), (2435, 777, 3200), (1541, 1490, 3489), (520, 2080, 3489), (-544, 2497, 3200), (3019, 857, 2631),
    (2265, 1646, 2989), (1331, 2306, 3111), (293, 2785, 2989), (-767, 3043, 2631), (3504, 938, 1901), (2912, 1808, 2240),
    (2108, 2547, 2416), (1151, 3100, 2416), (110, 3426, 2240), (-939, 3504, 1901), (3843, 985, 1017), (3409, 1907, 1230),
    (2755, 2706, 1364), (1922, 3330, 1409), (966, 3739, 1364), (-52, 3906, 1230), (-1067, 3821, 1017), (3985, 944, 42),
    (3660, 1838, 51), (3137, 2632, 58), (2445, 3285, 61), (1622, 3760, 61), (711, 4033, 58), (-238, 4088, 51),
    (-1174, 3923, 42), (3917, 800, -889), (3631, 1567, -1064), (3193, 2269, -1194), (2622, 2876, -1275), (1941, 3363, -1302),
    (1179, 3709, -1275), (368, 3900, -1194), (-457, 3928, -1064), (-1265, 3792, -889), (-729, 0, 4030), (-1117, 606, 3893),
    (-1117, -606, 3893), (-1507, 1186, 3618), (-1575, 0, 3780), (-1507, -1186, 3618), (-1890, 1719, 3200), (-2061, 589, 3489),
    (-2061, -589, 3489), (-1890, -1719, 3200), (-2252, 2186, 2631), (-2558, 1138, 2989), (-2663, 0, 3111), (-2558, -1138, 2989),
    (-2252, -2186, 2631), (-2565, 2565, 1901), (-3022, 1618, 2240), (-3260, 552, 2416), (-3260, -552, 2416), (-3022, -1618, 2240),
    (-2565, -2565, 1901), (-2775, 2835, 1017), (-3356, 1998, 1230), (-3721, 1032, 1364), (-3845, 0, 1409), (-3721, -1032, 1364),
    (-3356, -1998, 1230), (-2775, -2835, 1017), (-2810, 2979, 42), (-3421, 2250, 51), (-3848, 1400, 58), (-4067, 475, 61),
    (-4067, -475, 61), (-3848, -1400, 58), (-3421, -2250, 51), (-2810, -2979, 42), (-2652, 2992, -889), (-3173, 2360, -1064),
    (-3562, 1630, -1194), (-3802, 832, -1275), (-3883, 0, -1302), (-3802, -832, -1275), (-3562, -1630, -1194), (-3173, -2360, -1064),
    (-2652, -2992, -889), (-1778, -3080, -2031), (-2174, -2553, -2351), (-1124, -3159, -2351), (-2482, -1926, -2627), (-1519, -2632, -2745),
    (-427, -3112, -2627), (-2683, -1207, -2849), (-1812, -1959, -3107), (-790, -2548, -3107), (295, -2927, -2849), (-2758, -404, -3000),
    (-1968, -1132, -3408), (-1022, -1771, -3548), (3, -2270, -3408), (1028, -2591, -3000), (-2690, 470, -3052), (-1953, -147, -3596),
    (-1074, -755, -3879), (-117, -1308, -3879), (848, -1766, -3596), (1753, -2094, -3052), (-2472, 1388, -2955), (-1751, 963, -3575),
    (-917, 476, -3963), (-23, -40, -4095), (871, -555, -3963), (1710, -1034, -3575), (2438, -1447, -2955), (-2131, 2266, -2664),
    (-1403, 2070, -3243), (-599, 1763, -3647), (237, 1361, -3855), (1060, 886, -3855), (1827, 363, -3647), (2495, -179, -3243),
    (3028, -712, -2664), (-1729, 2987, -2203), (-1013, 2965, -2637), (-255, 2819, -2960), (513, 2555, -3159), (1261, 2184, -3227),
    (1956, 1722, -3159), (2569, 1188, -2960), (3075, 604, -2637), (3452, -4, -2203), (2365, 2365, 2365), (2365, 2365, -2365),
    (2365, -2365, 2365), (2365, -2365, -2365), (-2365, 2365, 2365), (-2365, 2365, -2365), (-2365, -2365, 2365), (-2365, -2365, -2365),
)
"""The engine's fixed normal table (Soul Reaver: 244 entries; Soul Reaver 2 adds 8 diagonals, also used by Defiance), 4096 = 1.0. Original models store an index into it per vertex."""

SR1_ANGLE_TO_RADIANS = 6.283185307179586 / 4096.0
"""Rotation shorts: 4096 per turn (PSX fixed point)."""

def lok_normal(index: int) -> tuple[float, float, float]:
    x, y, z = LOK_NORMALS[index] if 0 <= index < len(LOK_NORMALS) else (0, 0, 4096)
    return (x / 4096.0, y / 4096.0, z / 4096.0)

# ------------------------------------------------------------------------------------------
# FILE
# ------------------------------------------------------------------------------------------

def sr1_strip_relocations(data: bytes) -> bytes:
    """The data block of a relocatable SR1 file (.pcm): skip the relocation table, padded to a multiple of 512 dwords."""
    count = Reader(data).uint32()
    return data[4 * ((count + 512) // 512 * 512):]


def read_sr1_model(reader: Reader, offset: int) -> dict:
    """One model: posed vertices, faces with their texture page/UVs or color, the segment tree."""
    nv, vl, _, _, nf, fl, ns, sl, _ani, max_rad, _pad, _rad_sq, _spline, tex_start, tex_end = reader.seek(offset).read("8I I hh 4I")

    segments = []
    reader.seek(sl)
    for _ in range(ns): # 24 bytes
        flags = reader.int32()
        _first_tri, _last_tri = reader.vec2ss()
        first_vertex, last_vertex = reader.vec2ss()
        pivot = reader.vec3ss()
        parent = reader.short()
        _h_info = reader.int32()
        segments.append({"flags": flags, "first_vertex": first_vertex, "last_vertex": last_vertex, "pivot": pivot, "parent": parent})
    absolute = []
    for s, segment in enumerate(segments): # parents come first in every shipped file
        parent = segment["parent"]
        base = absolute[parent] if 0 <= parent < s else (0, 0, 0)
        absolute.append(tuple(base[a] + segment["pivot"][a] for a in range(3)))
    for s, segment in enumerate(segments): segment["position"] = absolute[s]

    local, normals = [], []
    reader.seek(vl)
    for _ in range(nv): # 8 bytes: x y z, normal table index
        local.append(reader.vec3ss())
        normals.append(lok_normal(reader.short()))
    vertex_segment = [-1] * nv
    for s, segment in enumerate(segments):
        for i in range(max(0, segment["first_vertex"]), min(nv, segment["last_vertex"] + 1)): vertex_segment[i] = s
    vertices = [tuple(local[i][a] + (absolute[vertex_segment[i]][a] if vertex_segment[i] >= 0 else 0) for a in range(3)) for i in range(nv)]

    faces = []
    for i in range(nf): # 12 bytes; a textured face's record is read from elsewhere, so every face seeks to its own offset
        indices = reader.seek(fl + 12 * i).vec3us()
        normal  = reader.ubyte()
        flags   = reader.ubyte()
        color   = reader.uint32()
        face = {"indices": indices, "flags": flags, "normal": normal}
        if flags & 2 and tex_start <= color < tex_end:
            u0, w0, clut, u1, w1, tpage, u2, w2, _, sort_push, tex_color = reader.seek(color).read("2BH2BH2B2bI")
            face.update(page=clut & 0x1FFF, uvs=((u0, w0), (u1, w1), (u2, w2)), tpage=tpage, color=tex_color)
        else:
            face["color"] = color
        faces.append(face)

    return {"vertices": vertices, "normals": normals, "local_vertices": local, "vertex_segment": vertex_segment, "faces": faces, "segments": segments, "max_radius": max_rad}

class SR1Object:
    """An object .pcm."""

    def __init__(self, data: bytes, name: str = ""):
        self.data = sr1_strip_relocations(data)
        reader = Reader(self.data)
        self.oflags, self.id = reader.read("ih")
        num_models, self.num_anims, model_list, self.anim_list = reader.seek(8).read("hhII")
        self.name = reader.c_string_at(reader.seek(0x24).uint32()).rstrip("_") or name
        model_offsets = reader.seek(model_list).read(f"{num_models}I") if model_list else ()
        self.models = [read_sr1_model(reader, offset) for offset in model_offsets]
        self.parsed_animations: list[dict] | None = None

    @property
    def animations(self) -> list[dict]:
        """Every animation record of the object, decoded against model 0 (lok_anim.read_object_animations), parsed on first use."""
        if self.parsed_animations is None: self.parsed_animations = read_object_animations(self)
        return self.parsed_animations


class SR1Area:
    """An area unit .pcm (level -> terrain).

    Terrain: vertices 12 bytes (x y z, rgb15, r g b, code), faces 12 bytes (v0 v1 v2, attr, sortPush, normal, textoff = byte offset
    of its texture record in StartTextureList, 0xFFFF = none). Texture record 12 bytes: u0 v0 clut u1 v1 tpage u2 v2 attr (page = clut & 0x1FFF).
    Intros (76 bytes): name[16], intronum, UniqueID, rotation (4 shorts), position (3 shorts), ... -> object placements.
    BSP trees (36 bytes) partition the faces; their offsets are kept for reference."""

    def __init__(self, data: bytes, name: str = ""):
        self.data = sr1_strip_relocations(data)
        reader = Reader(self.data)
        terrain = reader.uint32()
        self.world_name = reader.c_string_at(reader.seek(0x98).uint32()) or name
        self.back_color = reader.seek(0x3C).vec3ub()
        self.fog_far, self.fog_near = reader.seek(0x44).vec2us()
        self.water_z = reader.seek(0x38).int32()
        self.version = reader.seek(0xF0).uint32()

        (_ucf, _spad, _lpad, num_intros, intro_list, nv, nf, _nn, vl, fl, _nl, _ani, _pad, _units, tex_start, tex_end,
         _mdl, _mcl, num_bsp, bsp_list, _mni, _signals, _taa) = reader.seek(terrain).read("hhi i I 3i 4I i 5I i 4I")

        self.vertices, self.colors = [], []
        reader.seek(vl)
        for _ in range(nv): # 12 bytes
            self.vertices.append(reader.vec3ss())
            _rgb15 = reader.ushort()
            red, green, blue, _code = reader.vec4ub()
            self.colors.append((red, green, blue))

        self.faces = []
        for i in range(nf): # 12 bytes; seeks per face because the texture record lives elsewhere
            indices  = reader.seek(fl + 12 * i).vec3us()
            attr     = reader.ubyte()
            _sort    = reader.byte()
            _normal  = reader.ushort()
            textoff  = reader.ushort()
            face = {"indices": indices, "attr": attr}
            if textoff != 0xFFFF and tex_start + textoff + 12 <= tex_end + 12:
                u0, w0, clut, u1, w1, tpage, u2, w2, tex_attr = reader.seek(tex_start + textoff).read("2BH2BH2BH")
                face.update(page=clut & 0x1FFF, uvs=((u0, w0), (u1, w1), (u2, w2)), tpage=tpage, tex_attr=tex_attr)
            self.faces.append(face)

        self.intros = []
        for i in range(num_intros if intro_list else 0):
            reader.seek(intro_list + 76 * i)
            name_raw = reader.read_fixed_string(16)
            intro_num, unique_id = reader.vec2si()
            rotation = reader.vec3ss()
            position = reader.seek(intro_list + 76 * i + 32).vec3ss()
            flags = reader.seek(intro_list + 76 * i + 44).int32()
            self.intros.append({"name": name_raw, "intro_num": intro_num, "unique_id": unique_id, "rotation": rotation, "position": position, "flags": flags})

        self.bsp_trees = []
        if bsp_list: reader.seek(bsp_list)
        for _ in range(num_bsp if bsp_list else 0): # 36 bytes
            _root, _start_leaves, _end_leaves = reader.vec3ui()
            global_offset = reader.vec3ss()
            flags = reader.short()
            local_offset = reader.vec3ss()
            tree_id = reader.short()
            reader.skip(8)
            self.bsp_trees.append({"global_offset": global_offset, "local_offset": local_offset, "flags": flags, "id": tree_id})
