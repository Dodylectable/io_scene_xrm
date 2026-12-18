# ==========================================================================================
#   TRG PARSER
#       Tomb Raider I-III Remastered HD level layer (`<LEVEL>.TRG` next to the original
#       .PHD/.TR2). Template: TRG.bt. What the vertex fields mean comes from the remaster's
#       room shaders.
#
#       HD rooms are one shared vertex/index buffer. Each room has mesh chunks (the same
#       struct as TRM shader chunks) whose ranges select its triangles for the opaque /
#       alpha / additive passes; the game draws them with the room's matrix (vertices are
#       room-relative like the classic rooms). A vertex's texture layer L > 0 is
#       TEX\<tiles[L-1]>.DDS (tile i is loaded into layer i + 1).
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader

TRG_MAGIC = b"TRG\x03"
TRG_VERTEX_SIZE = 20
TRG_PASSES = ("opaque", "alpha", "additive")

def read_trg(path: str) -> dict:
    with open(path, "rb") as trg_file: data = trg_file.read()
    if data[:4] != TRG_MAGIC: raise ValueError(f"{path}: not a TRG (magic {data[:4]!r})")

    reader = Reader(data).seek(4)
    sectors = reader.uint32()
    sector_colors = reader.read_raw(24 * sectors)
    sun = reader.read_raw(24)
    fx_count, fog_count, emitter_count = reader.read("hbb")
    fog_boxes = [reader.read_raw(40) for _ in range(max(fog_count, 0))]
    emitters  = [reader.read_raw(28) for _ in range(max(emitter_count, 0))]

    rooms = []
    for _ in range(reader.uint32()):
        chunks = []
        for _ in range(reader.int32()):
            mat_id, shatter, _reserved = reader.read("BBH")
            params = reader.vec4f()
            ranges = reader.read("6I")
            chunks.append({"mat_id": mat_id, "shatter": shatter, "params": params, "ranges": {name: (ranges[2 * i], ranges[2 * i + 1]) for i, name in enumerate(TRG_PASSES)}})
        flags = reader.ushort(); reader.skip(2)
        placements = []
        for _ in range(reader.int32()): # 28 bytes: position, size, value
            position = reader.vec3f()
            size     = reader.vec3f()
            value    = reader.uint32()
            placements.append((*position, *size, value))
        rooms.append({"chunks": chunks, "flags": flags, "placements": placements})

    tile_count = reader.uint32()
    tiles = list(reader.read(f"{tile_count}H")); reader.skip(2 * (tile_count & 1))

    index_count, vertex_count = reader.vec2ui()
    indices_offset = reader.tell(); reader.skip(4 * index_count)
    vertices_offset = reader.tell(); reader.skip(TRG_VERTEX_SIZE * vertex_count)
    p = reader.tell()

    return {"path": path, "data": data, "sector_colors": sector_colors, "sun": sun, "fx_count": fx_count, "fog_boxes": fog_boxes,
            "emitters": emitters, "rooms": rooms, "tiles": tiles, "index_count": index_count, "vertex_count": vertex_count,
            "indices_offset": indices_offset, "vertices_offset": vertices_offset, "end": p, "size": len(data)}

def trg_indices(trg: dict, start: int, count: int) -> tuple: return Reader(trg["data"]).seek(trg["indices_offset"] + 4 * start).read(f"{count}I")

def trg_vertex(trg: dict, index: int) -> dict:
    reader = Reader(trg["data"]).seek(trg["vertices_offset"] + TRG_VERTEX_SIZE * index)
    position = reader.vec3ss()
    w        = reader.short()
    normal   = reader.vec3ub()
    layer    = reader.ubyte()
    light    = reader.vec3ub()
    u        = reader.ubyte()
    color    = reader.vec3ub()
    v        = reader.ubyte()
    return {"position": position, "w": w, "normal": normal, "layer": layer, "light": light, "color": color, "uv": (u / 255.0, v / 255.0)}
