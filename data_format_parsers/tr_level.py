# ==========================================================================================
#   PHD / TR2 PARSER
#       Tomb Raider I-III levels (`*.PHD` for TR1, `*.TR2` for TR2 and TR3) as the remasters
#       ship them (they're the original files; the HD layer lives in .TRG/.TEX/.MAP).
#       Template: PHD.bt.
#
#       Layout per the community TRosetta Stone, checked against the remasters' own loading
#       code and by walking every shipped level to its exact last byte (Tomb
#       Raider/tests/test_trlevel.py).
#
#       Everything stays in raw TR units and axes (x right, y DOWN, z forward, 1024 units
#       per floor square).
#
#       This module imports nothing from Blender.
# ==========================================================================================

import math
from ..io import Reader, signed16

TR1_SWAPPED_WORDS = True
"""TR1 packs each 3-axis rotation with the two words swapped relative to TR2+ (low word first)."""
TR1, TR2, TR3 = 1, 2, 3

def detect_version(data: bytes) -> int:
    version = Reader(data).uint32()
    if version == 0x20: return TR1
    if version == 0x2D: return TR2
    if version in (0xFF080038, 0xFF180038): return TR3
    raise ValueError(f"not a TR1-3 level (version 0x{version:08X})")

# ==========================================================================================
# ROOMS
# ==========================================================================================

def read_portals(reader: Reader) -> list[tuple]:
    """u16 count, then per portal: adjoining room, normal, 4 corner vertices (32 bytes). Shared with the TR4/5 rooms."""
    portals = []
    for _ in range(reader.ushort()):
        adjoining = reader.ushort()
        normal    = reader.vec3ss()
        corners   = [reader.vec3ss() for _ in range(4)]
        portals.append((adjoining, *normal, *corners[0], *corners[1], *corners[2], *corners[3]))
    return portals

def read_sectors(reader: Reader, count: int) -> list[tuple]:
    """Per sector (8 bytes): floor data index, box, room below, floor, room above, ceiling. Shared with the TR4/5 rooms."""
    sectors = []
    for _ in range(count):
        floor_data, box = reader.vec2us()
        room_below, floor = reader.ubyte(), reader.byte()
        room_above, ceiling = reader.ubyte(), reader.byte()
        sectors.append((floor_data, box, room_below, floor, room_above, ceiling))
    return sectors

def read_room(reader: Reader, game: int) -> dict:
    x, z, y_bottom, y_top = reader.vec4si()
    data_words = reader.uint32()
    data_end = reader.tell() + 2 * data_words

    vertices = []
    for _ in range(reader.ushort()):
        position = reader.vec3ss()
        light    = reader.short()
        if game == TR1: vertices.append((*position, light))                                          # x y z light
        else:           vertices.append((*position, light, reader.ushort(), reader.short()))         # + attributes, light2 / color

    quads = []
    for _ in range(reader.ushort()): quads.append((*reader.vec4us(), reader.ushort()))      # v0..v3, texture (bit 15 = double-sided in TR3)
    triangles = []
    for _ in range(reader.ushort()): triangles.append((*reader.vec3us(), reader.ushort()))  # v0..v2, texture
    sprites = []
    for _ in range(reader.ushort()): sprites.append(reader.vec2ss())                       # vertex, texture
    reader.seek(data_end)                          # the data block is sized in words; trust that over our walk

    portals = read_portals(reader)
    z_sectors, x_sectors = reader.ushort(), reader.ushort()
    sectors = read_sectors(reader, z_sectors * x_sectors)

    lights, statics = [], []
    if game == TR1:
        ambient = (reader.short(),)
        for _ in range(reader.ushort()): lights.append((*reader.vec3si(), reader.ushort(), reader.uint32()))                    # x y z, intensity, fade
        for _ in range(reader.ushort()): statics.append((*reader.vec3si(), *reader.vec3us()))                                  # x y z, rotation, intensity, mesh id
    elif game == TR2:
        ambient = reader.vec3ss()                             # ambient, ambient2, light mode
        for _ in range(reader.ushort()): lights.append((*reader.vec3si(), *reader.vec2us(), *reader.vec2ui()))                  # x y z, intensity1/2, fade1/2
        for _ in range(reader.ushort()): statics.append((*reader.vec3si(), *reader.vec4us()))                                  # x y z, rotation, intensity1/2, mesh id
    else:
        ambient = reader.vec2ss()
        for _ in range(reader.ushort()): lights.append((*reader.vec3si(), *reader.vec4ub(), *reader.vec2ui()))                  # x y z, color, intensity, fade
        for _ in range(reader.ushort()): statics.append((*reader.vec3si(), *reader.vec4us()))                                  # x y z, rotation, color, unused, mesh id

    alternate_room, flags = reader.vec2ss()
    if game == TR3: reader.read_raw(3)                                # water scheme, reverb, filler

    return {"x": x, "z": z, "y_bottom": y_bottom, "y_top": y_top, "vertices": vertices, "quads": quads, "triangles": triangles,
            "sprites": sprites, "portals": portals, "z_sectors": z_sectors, "x_sectors": x_sectors, "sectors": sectors,
            "ambient": ambient, "lights": lights, "statics": statics, "alternate_room": alternate_room, "flags": flags}

# ==========================================================================================
# MESHES (the mesh data block, addressed by byte offsets in MeshPointers)
# ==========================================================================================

def read_mesh(data: bytes, offset: int) -> dict:
    """One tr_mesh: centre, radius, vertices, normals or lights, textured/colored quads and triangles."""
    reader = Reader(data).seek(offset)
    centre = reader.vec3ss(); radius = reader.int32()
    vertices = [reader.vec3ss() for _ in range(reader.short())]
    count = reader.short() # > 0: normals, < 0: one light value per vertex
    normals = [reader.vec3ss() for _ in range(count)] if count > 0 else []
    lights  = [(reader.short(),) for _ in range(-count)] if count < 0 else []
    textured_quads     = [(*reader.vec4us(), reader.ushort()) for _ in range(reader.short())]
    textured_triangles = [(*reader.vec3us(), reader.ushort()) for _ in range(reader.short())]
    colored_quads      = [(*reader.vec4us(), reader.ushort()) for _ in range(reader.short())]
    colored_triangles  = [(*reader.vec3us(), reader.ushort()) for _ in range(reader.short())]
    return {"centre": centre, "radius": radius, "vertices": vertices, "normals": normals, "lights": lights,
            "textured_quads": textured_quads, "textured_triangles": textured_triangles,
            "colored_quads": colored_quads, "colored_triangles": colored_triangles}

# ==========================================================================================
# THE LEVEL
# ==========================================================================================

def read_level(path: str) -> dict:
    with open(path, "rb") as level_file: data = level_file.read()
    game = detect_version(data)
    reader = Reader(data).seek(4)
    level = {"game": game, "path": path}

    if game != TR1:
        level["palette"]   = reader.read_raw(768) # 6-bit RGB
        level["palette16"] = reader.read_raw(1024)

    tiles = reader.uint32()
    level["textiles8"]  = [reader.read_raw(65536) for _ in range(tiles)]
    level["textiles16"] = [reader.read_raw(131072) for _ in range(tiles)] if game != TR1 else []
    reader.uint32() # unused

    level["rooms"] = [read_room(reader, game) for _ in range(reader.ushort())]
    level["floor_data"] = reader.read_array("H", reader.uint32())

    mesh_words = reader.uint32()
    level["mesh_data"] = reader.read_raw(2 * mesh_words)
    level["mesh_pointers"] = [p[0] for p in reader.read_array("I", reader.uint32())]

    level["animations"]      = reader.read_array("IBBhiiHHHHHHHH", reader.uint32()) # 32 bytes: frame offset, rate, size, state, speed, accel, start, end, next anim/frame, state changes, commands
    level["state_changes"]   = reader.read_array("HHH", reader.uint32())
    level["anim_dispatches"] = reader.read_array("hhhh", reader.uint32())
    level["anim_commands"]   = reader.read_array("h", reader.uint32())
    level["mesh_trees"]      = [v[0] for v in reader.read_array("i", reader.uint32())]  # counted in int32s: (flags, dx, dy, dz) per node
    level["frames"]          = [v[0] for v in reader.read_array("H", reader.uint32())]
    level["moveables"]       = reader.read_array("IHHIIH", reader.uint32())             # id, mesh count, first mesh, mesh tree, frame offset, animation
    level["static_meshes"]   = reader.read_array("IH6h6hH", reader.uint32())            # id, mesh, visibility box, collision box, flags

    if game != TR3: level["object_textures"] = reader.read_array("HH16B", reader.uint32())
    level["sprite_textures"]  = reader.read_array("HBBHHhhhh", reader.uint32())
    level["sprite_sequences"] = reader.read_array("ihh", reader.uint32())
    if game == TR1: level["cameras"] = reader.read_array("iiihH", reader.uint32())
    else:           level["cameras"] = reader.read_array("iiihH", reader.uint32())
    level["sound_sources"] = reader.read_array("iiiHH", reader.uint32())

    boxes = reader.uint32()
    level["boxes"] = reader.read_array("IIIIhh", boxes) if game == TR1 else reader.read_array("BBBBhH", boxes)
    level["overlaps"] = reader.read_array("H", reader.uint32())
    reader.read_raw(boxes * (12 if game == TR1 else 20))           # zones

    level["animated_textures"] = reader.read_array("H", reader.uint32())
    if game == TR3: level["object_textures"] = reader.read_array("HH16B", reader.uint32())

    level["entities"] = reader.read_array("hhiiihhH", reader.uint32()) if game == TR1 else reader.read_array("hhiiihhhH", reader.uint32())
    level["light_map"] = reader.read_raw(8192)
    if game == TR1: level["palette"] = reader.read_raw(768)

    level["cinematic_frames"] = reader.read_array("hhhhhhhh", reader.ushort())
    reader.read_raw(reader.ushort())                                       # demo data
    reader.read_raw(2 * (256 if game == TR1 else 370))             # sound map
    level["sound_details"] = reader.read_array("hhhh", reader.uint32())
    if game == TR1: reader.read_raw(reader.uint32())                       # embedded samples
    level["sample_indices"] = reader.read_array("I", reader.uint32())

    level["end"], level["size"] = reader.tell(), len(data)
    return level

# ==========================================================================================
# HELPERS FOR BUILDERS
# ==========================================================================================

def level_mesh(level: dict, index: int) -> dict:
    return read_mesh(level["mesh_data"], level["mesh_pointers"][index])

def moveable_skeleton(level: dict, moveable: tuple) -> list[dict]:
    """The bind skeleton of a moveable: one node per mesh with its parent and offset (the mesh-tree push/pop stack walk).
    Node 0 is the root (parent -1, offset 0); offsets are relative to the parent mesh's origin, in TR units."""
    _id, mesh_count, first_mesh, tree_index, _frame, _anim = moveable
    nodes, stack, parent = [{"mesh": first_mesh, "parent": -1, "offset": (0, 0, 0)}], [], 0
    for i in range(1, mesh_count):
        flags, dx, dy, dz = level["mesh_trees"][tree_index + 4 * (i - 1): tree_index + 4 * i]
        if flags & 1: parent = stack.pop() if stack else 0   # pop
        if flags & 2: stack.append(parent)                   # push
        nodes.append({"mesh": first_mesh + i, "parent": parent, "offset": (dx, dy, dz)})
        parent = i
    return nodes

def object_texture_uvs(texture: tuple) -> tuple[int, list[tuple[float, float]]]:
    """(tile, [(u, v) x4]) of an object texture, normalised to the 256x256 tile."""
    tile_and_flag = texture[1] # texture[0] = attribute (blend mode)
    corners = texture[3:19] if len(texture) > 18 else texture[2:] # TR4/5 records (trx.py) carry a u16 flags field before the corners
    uvs = []
    for c in range(4):
        x_frac, x_pixel, y_frac, y_pixel = corners[4 * c: 4 * c + 4]
        uvs.append(((x_pixel + x_frac / 256.0) / 256.0, (y_pixel + y_frac / 256.0) / 256.0))
    return tile_and_flag & 0x7FFF, uvs

# ==========================================================================================
# ANIMATION FRAMES
# ==========================================================================================
# A frame (in the u16 Frames array, addressed in BYTES): bounding box (6 x i16), root offset (3 x i16), then one rotation
# per mesh. TR1 stores a u16 value count and always two words per mesh (3-axis). TR2+: the first word's top two bits
# pick the axes (0 = all three, packed over two words; 1/2/3 = X/Y/Z only, one word). Three-axis angles are 10 bits
# (1024 = 360 deg); single-axis angles are 10 bits in TR2/3 and 12 bits in TR4/5 (scaled by 16 to 65536 per turn).
# The game applies them as RotY, RotX, RotZ.


def read_frame(level: dict, frame_offset_bytes: int, mesh_count: int) -> dict | None:
    """Decode one animation frame: {'bbox', 'offset', 'rotations': [(rx, ry, rz) radians per mesh]}."""
    frames = level["frames"]
    i = frame_offset_bytes // 2
    if i + 9 > len(frames): return None

    bbox   = tuple(signed16(v) for v in frames[i:i + 6])
    offset = tuple(signed16(v) for v in frames[i + 6:i + 9])
    i += 9
    game = level["game"]
    if game == 1: i += 1 # value count

    full = 2.0 * 3.141592653589793
    single_scale = full / (4096.0 if game >= 4 else 1024.0)
    rotations = []
    for _ in range(mesh_count):
        if i >= len(frames): return None
        first = frames[i]
        if game == 1:
            second = frames[i + 1]
            packed = (second << 16) | first if TR1_SWAPPED_WORDS else (first << 16) | second
            i += 2
            mode = 0
        else:
            mode = first >> 14
            if mode == 0:
                packed = (first << 16) | frames[i + 1]
                i += 2
            else:
                i += 1
        if mode == 0:
            rotations.append((((packed >> 20) & 0x3FF) * full / 1024.0, ((packed >> 10) & 0x3FF) * full / 1024.0, (packed & 0x3FF) * full / 1024.0))
        else:
            angle = (first & (0xFFF if game >= 4 else 0x3FF)) * single_scale
            rotations.append((angle, 0.0, 0.0) if mode == 1 else (0.0, angle, 0.0) if mode == 2 else (0.0, 0.0, angle))
    return {"bbox": bbox, "offset": offset, "rotations": rotations}

def moveable_animation_range(level: dict, moveable: tuple) -> range:
    """The indices into level["animations"] that belong to a moveable: from its own first animation up to the next higher first
    animation of any moveable (the games number them in moveable order; 0xFFFF = none)."""
    first = moveable[5]
    if first == 0xFFFF or first >= len(level["animations"]): return range(0)
    later = [m[5] for m in level["moveables"] if m[5] != 0xFFFF and m[5] > first]
    return range(first, min(later) if later else len(level["animations"]))

def read_animation(level: dict, index: int, mesh_count: int) -> dict:
    """One animation with its keyframes decoded (read_frame). Record (I-III 32 bytes, IV-V 40 with lateral speed / accel): frame offset
    (bytes into Frames), frame rate (ticks per keyframe), frame size (u16 words per keyframe), state, speed, accel, [lateral speed,
    lateral accel,] frame start, frame end, next animation, next frame, state change count / index, command count / index."""
    record = level["animations"][index]
    frame_offset, frame_rate, frame_size, state = record[0], max(1, record[1]), record[2], record[3]
    frame_start, frame_end, next_animation, next_frame = record[-8], record[-7], record[-6], record[-5]
    keyframes = []
    for k in range(max(0, frame_end - frame_start) // frame_rate + 1):
        frame = read_frame(level, frame_offset + 2 * frame_size * k, mesh_count)
        if frame is None: break
        keyframes.append(frame)
    lateral = len(record) == 16 # IV-V records carry a lateral speed / accel pair
    return {"index": index, "state": state, "frame_rate": frame_rate, "frame_size": frame_size, "frame_start": frame_start,
            "frame_end": frame_end, "next_animation": next_animation, "next_frame": next_frame, "keyframes": keyframes,
            "speed": record[4], "accel": record[5], "lateral_speed": record[6] if lateral else 0, "lateral_accel": record[7] if lateral else 0}

def animation_travel(animation: dict, game_frame: int, heading: float = 0.0) -> tuple[float, float]:
    """How far an animation carries its object after `game_frame` game ticks: (x, z) in the object's own frame (+z = facing).
    Speeds are 16.16 fixed point; each tick the speed is velocity + accel * tick (the tick counted after the frame advances), truncated, then
    moved along `heading` (radians from the facing; Lara's backsteps / sidesteps are turned by her state). IV-V add a lateral speed at
    heading + 90 deg."""
    forward = sum((animation["speed"] + animation["accel"] * tick) >> 16 for tick in range(1, game_frame + 1))
    lateral = sum((animation["lateral_speed"] + animation["lateral_accel"] * tick) >> 16 for tick in range(1, game_frame + 1))
    return (forward * math.sin(heading) + lateral * math.cos(heading), forward * math.cos(heading) - lateral * math.sin(heading))

def moveable_first_frame(level: dict, moveable: tuple) -> dict | None:
    """The first frame of a moveable's own animation (its Frames byte offset), i.e. how it stands when placed."""
    _id, mesh_count, _first_mesh, _tree, frame_offset, _anim = moveable
    return read_frame(level, frame_offset, mesh_count)
