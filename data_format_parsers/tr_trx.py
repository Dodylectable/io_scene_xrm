# ==========================================================================================
#   TR4 / TRC PARSER
#       Tomb Raider IV-V Remastered levels (TRX4 / TRX5: `*.TR4`, `*.TRC`), the remaster's
#       own level variant. Template: TRX.bt.
#
#       Unlike the originals there's no zlib: the game reads every section in order. The
#       output mirrors tr_level.py's dict so the same Blender builder can consume it.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader
from .tr_level import read_portals, read_sectors

TR4, TR5  = 4, 5
PAGE_SIZE = 256 * 256 * 4

def detect_trx(data: bytes) -> int:
    if data[:4] == b"TRX4": return TR4
    if data[:4] == b"TRX5": return TR5
    raise ValueError(f"not a TRX4/TRX5 level (magic {data[:4]!r})")

# ==========================================================================================
# SECTIONS SHARED BY TR4 AND TR5
# ==========================================================================================

def read_textures(reader: Reader, game: int) -> dict:
    """Textures: u16 room/object/bump page counts, u32 size, then size + (2 or 3) * 256 KiB of 32-bit pages (BGRA)."""
    room_pages, object_pages, bump_pages = reader.read("HHH")
    size = reader.uint32()
    blob = reader.read_raw(size + (2 if game == TR4 else 3) * PAGE_SIZE)
    pages = [blob[i * PAGE_SIZE:(i + 1) * PAGE_SIZE] for i in range(len(blob) // PAGE_SIZE)]
    return {"room_pages": room_pages, "object_pages": object_pages, "bump_pages": bump_pages, "pages": pages, "page_count": size // PAGE_SIZE}

def read_objects(reader: Reader) -> dict:
    """Objects: mesh data, mesh pointers, 40-byte animations, the animation tables, moveables, statics."""
    out = {}
    out["mesh_data"] = reader.read_raw(2 * reader.uint32())
    out["mesh_pointers"] = [p[0] for p in reader.read_array("I", reader.uint32())]
    out["animations"]      = reader.read_array("IBBhiiiiHHHHHHHH", reader.uint32())   # 40: + lateral speed / accel
    out["state_changes"]   = reader.read_array("HHH", reader.uint32())
    out["anim_dispatches"] = reader.read_array("hhhh", reader.uint32())
    out["anim_commands"]   = reader.read_array("h", reader.uint32())
    out["mesh_trees"]      = [v[0] for v in reader.read_array("i", reader.uint32())]
    out["frames"]          = [v[0] for v in reader.read_array("H", reader.uint32())]
    out["moveables"]       = reader.read_array("IHHIIH", reader.uint32())
    out["static_meshes"]   = reader.read_array("IH6h6hH", reader.uint32())
    return out

def read_tail(reader: Reader, level: dict, game: int):
    """Sprites -> AI objects."""
    reader.read_raw(3)                                               # "SPR"
    level["sprite_textures"]  = reader.read_array("HHhhhhhh", reader.uint32()) # 16 bytes (TR4 sprite texture)
    level["sprite_sequences"] = reader.read_array("ihh", reader.uint32())
    level["cameras"]    = reader.read_array("iiihH", reader.uint32())
    level["spotcams"]   = reader.read_array("40s", reader.uint32())
    level["sound_sources"] = reader.read_array("iiiHH", reader.uint32())
    boxes = reader.uint32()
    level["boxes"]    = reader.read_array("BBBBhH", boxes)
    level["overlaps"] = reader.read_array("H", reader.uint32())
    reader.read_raw(20 * boxes)                                      # zones: 2 flip states x 5 u16 per box
    level["animated_textures"] = reader.read_array("H", reader.uint32())
    level["animated_uv_ranges"] = reader.ubyte()
    reader.read_raw(3)                                               # "TEX"
    level["object_textures"] = reader.read_array("HHH16B4I", reader.uint32()) # 38: attribute, tile, flags, 4 corners, original u/v/w/h
    if game == TR4:
        level["entities"]   = reader.read_array("hhiiihhhH", reader.uint32())  # 24: type, room, x, y, z, angle, shade, OCB, flags
        level["ai_objects"] = reader.read_array("hhiiihhi", reader.uint32())   # 24
    else: # TR5 reads the AI objects first
        level["ai_objects"] = reader.read_array("hhiiihhi", reader.uint32())
        level["entities"]   = reader.read_array("hhiiihhhH", reader.uint32())

# ==========================================================================================
# TR4 ROOMS
# ==========================================================================================

def read_room_tr4(reader: Reader) -> dict:
    x, z, y_bottom, y_top = reader.vec4si()
    data_words = reader.uint32()
    data_end = reader.tell() + 2 * data_words
    vertices = []
    for _ in range(reader.ushort()):                                                        # x y z, lighting, attributes, color
        position = reader.vec3ss()
        lighting = reader.short()
        attributes, color = reader.vec2us()
        vertices.append((*position, lighting, attributes, color))
    quads     = [(*reader.vec4us(), reader.ushort()) for _ in range(reader.ushort())]       # 4 indices, texture
    triangles = [(*reader.vec3us(), reader.ushort()) for _ in range(reader.ushort())]       # 3 indices, texture
    sprites   = [reader.vec2ss() for _ in range(reader.ushort())]
    reader.seek(data_end)
    portals = read_portals(reader)
    z_sectors, x_sectors = reader.ushort(), reader.ushort()
    sectors = read_sectors(reader, z_sectors * x_sectors)
    ambient = reader.uint32()
    lights = []
    for _ in range(reader.ushort()):                                                        # 46: x y z, rgb, type, ?, intensity, in, out, length, cutoff, direction xyz
        position = reader.vec3si()
        color    = reader.vec4ub()
        unknown  = reader.ushort()
        values   = [reader.int32() for _ in range(7)]
        lights.append((*position, *color, unknown, *values))
    statics = [(*reader.vec3si(), *reader.vec4us()) for _ in range(reader.ushort())]       # x y z, rotation, shade, (skipped), static id
    alternate_room, flags = reader.read("hH")
    water_scheme, reverb, alternate_group = reader.read("BBB")
    return {"x": x, "z": z, "y_bottom": y_bottom, "y_top": y_top, "vertices": vertices, "quads": quads, "triangles": triangles,
            "sprites": sprites, "portals": portals, "z_sectors": z_sectors, "x_sectors": x_sectors, "sectors": sectors,
            "ambient": ambient, "lights": lights, "statics": statics, "alternate_room": alternate_room, "flags": flags,
            "water_scheme": water_scheme, "reverb": reverb, "alternate_group": alternate_group}

# ==========================================================================================
# TR5 ROOMS (lights, fog bulbs, roomlets)
# ==========================================================================================

def read_room_tr5(reader: Reader) -> dict:
    """A TR5 room: classic sectors/portals, PC lights, fog bulbs, statics, then 'roomlets' (sub-meshes) with float vertices."""
    x, z, y_bottom, y_top = reader.vec4si()                  # x, z, minfloor, maxceiling
    portals = read_portals(reader)
    z_sectors, x_sectors = reader.ushort(), reader.ushort()                 # room_info.x_size / y_size
    sectors = read_sectors(reader, z_sectors * x_sectors)
    ambient = reader.uint32()
    lights = []
    for _ in range(reader.ushort()):                                        # 88: x y z, rgb, shadow, inner/outer, angles, cutoff, n, i, in, type (+3 pad)
        values = [reader.float32() for _ in range(21)]
        lights.append((*values, *reader.vec4ub()))
    fog_bulbs = [tuple(reader.float32() for _ in range(9)) for _ in range(reader.uint32())] # 36
    statics = [(*reader.vec3si(), *reader.vec4us()) for _ in range(reader.ushort())]       # x y z, rotation, shade, (skipped), static id
    alternate_room, flags = reader.read("hH")
    mesh_effect, reverb, flip_number = reader.read("BBB")

    roomlets = []
    for _ in range(reader.uint32()):
        n_vtx, n_wvtx, n_svtx, n_quad, n_tri, n_wquad, n_wtri = reader.read("7h")
        bbox = reader.read("6f")
        vertices = []
        for _ in range(n_vtx):                                         # position xyz, normal xyz, color (ARGB)
            position = reader.vec3f()
            normal   = reader.vec3f()
            color    = reader.uint32()
            vertices.append((*position, *normal, color))
        quads = [(*reader.vec4us(), *reader.vec2us()) for _ in range(n_quad)] # 4 indices, texture, flags
        tris  = [(*reader.vec3us(), *reader.vec2us()) for _ in range(n_tri)]  # 3 indices, texture, flags
        roomlets.append({"vertices": vertices, "quads": quads, "triangles": tris, "bbox": bbox, "counts": (n_vtx, n_wvtx, n_svtx, n_quad, n_tri, n_wquad, n_wtri)})
    total_vertices = reader.uint32()

    return {"x": x, "z": z, "y_bottom": y_bottom, "y_top": y_top, "portals": portals, "z_sectors": z_sectors, "x_sectors": x_sectors,
            "sectors": sectors, "ambient": ambient, "lights": lights, "fog_bulbs": fog_bulbs, "statics": statics,
            "alternate_room": alternate_room, "flags": flags, "mesh_effect": mesh_effect, "reverb": reverb, "flip_number": flip_number,
            "roomlets": roomlets, "total_vertices": total_vertices}

# ==========================================================================================
# THE LEVEL
# ==========================================================================================

def read_trx_level(path: str) -> dict:
    with open(path, "rb") as level_file: data = level_file.read()
    game = detect_trx(data)
    reader = Reader(data).seek(4)
    level = {"game": game, "path": path}
    level.update(read_textures(reader, game))

    if game == TR4: level["rooms"] = [read_room_tr4(reader) for _ in range(reader.ushort())]
    else:
        level["lara_draw_type"], level["weather"] = reader.ubyte(), reader.ubyte()
        level["rooms"] = [read_room_tr5(reader) for _ in range(reader.ushort())]

    level["floor_data"] = reader.read_array("H", reader.uint32())
    level.update(read_objects(reader))
    read_tail(reader, level, game)
    level["end"], level["size"] = reader.tell(), len(data)
    return level

def read_mesh_tr4(data: bytes, offset: int) -> dict:
    """TR4/5 mesh: centre, radius, vertices, normals or lights, textured quads/triangles with an extra u16 'effects' each, no colored faces."""
    reader = Reader(data).seek(offset)
    centre = reader.vec3ss(); radius = reader.int32()
    vertices = [reader.vec3ss() for _ in range(reader.short())]
    count = reader.short()
    normals = [reader.vec3ss() for _ in range(count)] if count > 0 else []
    lights  = [(reader.short(),) for _ in range(-count)] if count < 0 else []
    quads     = [(*reader.vec4us(), *reader.vec2us()) for _ in range(reader.short())]  # v0..v3, texture, effects (bit 0 = additive, bit 1 = shiny)
    triangles = [(*reader.vec3us(), *reader.vec2us()) for _ in range(reader.short())]  # v0..v2, texture, effects
    return {"centre": centre, "radius": radius, "vertices": vertices, "normals": normals, "lights": lights, "textured_quads": quads, "textured_triangles": triangles, "colored_quads": [], "colored_triangles": [], "end": reader.tell()}

def trx_level_mesh(level: dict, index: int) -> dict: return read_mesh_tr4(level["mesh_data"], level["mesh_pointers"][index])
