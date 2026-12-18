# ==========================================================================================
#   RMX PARSER
#       The rooms of a Tomb Raider: Angel of Darkness Remastered level (`<LEVEL>.RMX`,
#       inside the level's .GMX; see aod_gmx.py) and every node placed in them. Template:
#       RMX.bt.
#
#       Every offset stored INSIDE a room is relative to that room's record. A room's
#       geometry is relative to its origin and named by its bind hash (in the zone modules
#       and DATA\MESHES); a node list is a chain (each node points at the next). A room
#       whose zone list is empty is never made resident.
#
#       NODE LISTS (list index = node type): Object, Light, CharLoc, Trigger, Portal,
#       Waypoint, Actor, Water, Emitter, Camera, Scenery, then three unused lists (list 11
#       holds audio nodes). Node positions are world space; rotations are degrees, applied
#       X, then Y, then Z (Blender Euler 'XYZ').
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader

PORTAL_SIZE = 112
NODE_LISTS  = 14

AOD_NODE_TYPE_NAMES = ("Object", "Light", "CharLoc", "Trigger", "Portal", "Waypoint", "Actor", "Water", "Emitter", "Camera", "Scenery", "Null11", "Null12", "Null13")
"""Display names of the 14 node lists, by list index."""

(NODE_OBJECT, NODE_LIGHT, NODE_CHARLOC, NODE_TRIGGER, NODE_PORTAL, NODE_WAYPOINT, NODE_ACTOR, NODE_WATER, NODE_EMITTER, NODE_CAMERA, NODE_SCENERY) = range(11)

# ------------------------------------------------------------------------------------------
# NODES
# ------------------------------------------------------------------------------------------

def read_base_node(reader: Reader, offset: int, lite: bool) -> dict:
    """The fields every node shares (the lite base is the first 112 bytes of the full one)."""
    node = {
        "offset":     offset,
        "position":   reader.seek(offset + 0x20).vec3f(),
        "rotation":   reader.seek(offset + 0x30).vec3f(),
        "scale":      reader.seek(offset + 0x50).vec3f(),
        "hash":       reader.seek(offset + 0x64).uint32(),
        "node_type":  reader.seek(offset + 0x68).int32(),
        "node_flags": reader.seek(offset + 0x6C).int32(),
    }
    if lite: node["type"] = reader.seek(offset + 0x60).int32()
    else:    node["room"], node["src_room"] = reader.seek(offset + 0x78).vec2ss()
    return node

def read_actor_db(path: str) -> dict[int, dict]:
    """{nKey: {life, class_id, clone_of, resource, flags}} from an ACTOR.DB (the NG+ variant has the same layout).
    DATA\\ACTOR.DB: u32 count, then count x 36 bytes {i32 nKey, i32 iLifeMax, i32 iClassID (1 = the player), i32 iCloneOf (nKey whose
    .CAL the actor plays), char resource[16] (DATA\\CHAR\\<resource>.CHR, <resource>_HD.CHR in the remaster), i32 iFlags}. A CHARLOC /
    ACTOR node's nKeyCharacter is an nKey here."""
    with open(path, "rb") as db_file: reader = Reader(db_file.read())
    actors = {}
    for _ in range(reader.uint32()):
        key, life, class_id, clone_of = reader.int32(), reader.int32(), reader.int32(), reader.int32()
        resource = bytes(reader.read_bytes(16)).split(b"\0")[0].decode("latin-1")
        actors[key] = {"life": life, "class_id": class_id, "clone_of": clone_of, "resource": resource, "flags": reader.int32()}
    return actors

def read_node(reader: Reader, offset: int, list_index: int) -> dict:
    """One node of room list `list_index`, with its type's own fields."""
    lite = list_index in (NODE_LIGHT, NODE_SCENERY)
    node = read_base_node(reader, offset, lite)
    o = offset

    if list_index == NODE_OBJECT:
        node["obj_flags"] = reader.seek(o + 0x168).int32()
        node["mesh_group"], node["template_key"] = reader.seek(o + 0x170).vec2us()
        node["strength"], node["initial_strength"] = reader.seek(o + 0x176).vec2us()
        node["animated"] = reader.seek(o + 0x184).uint32() != 0 # animated-object data present
    elif list_index == NODE_LIGHT:
        node["color"] = reader.seek(o + 0x70).vec4f()
        node["radius"] = reader.seek(o + 0x80).vec2f()
    elif list_index in (NODE_CHARLOC, NODE_ACTOR):
        node["key_character"] = reader.seek(o + 0x170).int32()
        node["char_flags"]    = reader.seek(o + 0x184).uint32()
    elif list_index == NODE_TRIGGER:
        node["min"] = reader.seek(o + 0x160).vec3f()
        node["max"] = reader.seek(o + 0x170).vec3f()
        node["trigger_flags"], node["trigger_shape"], node["num_targets"] = reader.seek(o + 0x17C).vec3si()
        node["bind_node_hash"], node["actuator_hash"], node["bind_shape_hash"] = reader.seek(o + 0x188).vec3ui()
    elif list_index == NODE_WAYPOINT:
        node["num_neighbours"] = reader.seek(o + 0x160).int32()
    elif list_index == NODE_WATER:
        node["box"] = reader.seek(o + 0x164).read("6f")
        node["water_rgb"], node["env_rgb"] = reader.seek(o + 0x17C).vec2ui()
        node["water_type"] = reader.seek(o + 0x184).short()
    elif list_index == NODE_EMITTER:
        node["min"] = reader.seek(o + 0x160).vec3f()
        node["max"] = reader.seek(o + 0x170).vec3f()
        node["template_hash"] = reader.seek(o + 0x180).uint32()
        node["fx_scale"], node["fx_rate"] = reader.seek(o + 0x184).vec2f()
        node["fx_number"] = reader.seek(o + 0x18C).short()
    elif list_index == NODE_SCENERY: # collision / effect bounds in world space, not drawn
        node["min"] = reader.seek(o + 0x70).vec3f()
        node["max"] = reader.seek(o + 0x80).vec3f()
        node["mesh"] = reader.seek(o + 0x7E).ushort()
    return node

# ------------------------------------------------------------------------------------------
# ROOMS
# ------------------------------------------------------------------------------------------

def read_rmx(data: bytes) -> dict:
    """Header + every room with its node lists and portals."""
    reader = Reader(data)
    _, start_zone, default_reverb, _, room_count = reader.seek(0).read("f4I")
    room_offsets = reader.seek(20).read(f"{room_count}I")

    rooms = []
    for index, ro in enumerate(room_offsets):
        room = read_base_node(reader, ro, lite=True)
        room.update({
            "index":       index,
            "room_offset": ro,
            "origin":      reader.seek(ro + 0x70).vec3f(), # the room's geometry is relative to it
            "min":         reader.seek(ro + 0x80).vec3f(),
            "max":         reader.seek(ro + 0x90).vec3f(),
            "bind_hash":   reader.seek(ro + 0xA8).uint32(),
            "indoor":      reader.seek(ro + 0x138).int32(),
            "reverb":      reader.seek(ro + 0x13C).ushort(),
            "flip_rooms":  reader.seek(ro + 0x148).vec4si(),
            "is_flip_room": reader.seek(ro + 0x158).int32(),
            "flip_count":  reader.seek(ro + 0x15C).int32(),
            "flip_index":  reader.seek(ro + 0x160).int32(),
            "room_flags":  reader.seek(ro + 0x16C).int32(),
        })

        zones_offset, zone_count = reader.seek(ro + 0x130).read("Ii")
        room["zones"] = list(reader.seek(ro + zones_offset).read(f"{zone_count}i")) if zone_count > 0 and zones_offset else []

        portals_offset, portal_count = reader.seek(ro + 0x128).read("Ii")
        room["portals"] = []
        for p in range(max(0, portal_count) if portals_offset else 0):
            po = ro + portals_offset + PORTAL_SIZE * p
            flags, target_count = reader.seek(po).read("Ii")
            room["portals"].append({
                "flags": flags, "targets": list(reader.seek(po + 8).read("9i"))[:max(0, min(9, target_count))],
                "corners": [reader.seek(po + 0x30 + 16 * c).vec3f() for c in range(4)],
            })

        room["nodes"] = {}
        for list_index in range(NODE_LISTS):
            first = reader.seek(ro + 0xB8 + 8 * list_index).uint32()
            nodes, node, guard = [], first, 0
            while node and guard < 100000:
                nodes.append(read_node(reader, ro + node, list_index))
                node = reader.seek(ro + node + 4).uint32()
                guard += 1
            if nodes: room["nodes"][list_index] = nodes
        rooms.append(room)

    return {"start_zone": start_zone, "default_reverb": default_reverb, "rooms": rooms}
