# ==========================================================================================
#   ZONE PARSER
#       One zone of a Tomb Raider: Angel of Darkness Remastered level (`<LEVEL>.Z%02d`,
#       inside the level's .GMX; see aod_gmx.py): its materials and textures, meshes, mesh
#       groups, room and mesh geometry and "fake" (background) nodes. Template: ZONE.bt.
#
#       Every offset is relative to the module.
#
#         materials    The remaster replaces texture i with TEX\<entry i of
#                      AREA\<LEVEL>_Z<zone>.MAP>.DDS.
#         mesh groups  Group indices are global across the level's zones. A group draws its
#                      meshes through a matrix stack: draw a mesh (with a rotation), push,
#                      pop, or the -4 op (translate and rotate), see the TRANSFORMS in
#                      aod_gmx.py.
#         geometry     Room vertices are relative to the room's origin. The blocks are the
#                      same as a remaster .MSH (aod_msh.py), and a block whose version isn't
#                      4 is a stub. Run material indices point straight into this zone's
#                      material pool.
#         fakes        Zone-wide nodes (background scenery): node flags & 8 = world
#                      position, else camera-relative (skies).
#
#       BLEND: a material's room pass = (flags & 3) | ((flags >> 14) & 4): 0 Copy (back
#       faces culled), 5 CopyDouble (two-sided), 3 AlphaCut, 1 AlphaBlend (premultiplied),
#       2 Add, 4 Sub (reverse subtract).
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader
from .aod_msh import read_msh_geometry

MESH_HEADER_SIZE = 80
MESH_GROUP_HEADER_SIZE = 32
MATERIAL_SIZE = 24
TEXTURE_HEADER_SIZE = 40

GROUP_PUSH, GROUP_POP, GROUP_TRANSFORM, GROUP_END = -2, -3, -4, -1

TEXTURE_FORMATS = {0x31545844: "DXT1", 0x33545844: "DXT3", 21: "A8R8G8B8"}
"""Texture header format -> pixel format."""

BLEND_COPY, BLEND_ALPHA, BLEND_ADD, BLEND_CUT, BLEND_SUB, BLEND_COPY_DOUBLE = range(6)
BLEND_NAMES = ("Copy", "AlphaBlend", "Add", "AlphaCut", "Sub", "CopyDouble")

def aod_material_blend(flags: int) -> int:
    """The room pass a material is drawn in (index into BLEND_NAMES)."""
    return (flags & 3) | ((flags >> 14) & 4)

# ------------------------------------------------------------------------------------------
# MESH GROUPS / FAKES
# ------------------------------------------------------------------------------------------

def read_mesh_group(reader: Reader, offset: int) -> dict:
    """A mesh group header and its command stream (see the header comment)."""
    group = {
        "min": reader.seek(offset).vec3f(), "flags": reader.seek(offset + 12).int32(),
        "max": reader.seek(offset + 16).vec3f(), "total_meshes": reader.seek(offset + 28).short(),
        "collision_meshes": reader.seek(offset + 30).short(), "commands": [],
    }
    cursor = offset + MESH_GROUP_HEADER_SIZE
    while True:
        word = reader.seek(cursor).int32(); cursor += 4
        if word == GROUP_END: break
        if word >= 0:
            group["commands"].append(("mesh", word, reader.seek(cursor).vec3f())); cursor += 12
        elif word == GROUP_TRANSFORM:
            values = reader.seek(cursor).read("6f"); cursor += 24
            group["commands"].append(("transform", values[0:3], values[3:6]))
        elif word == GROUP_PUSH: group["commands"].append(("push",))
        elif word == GROUP_POP:  group["commands"].append(("pop",))
        else: raise ValueError(f"mesh group @ {offset:#x}: unknown command {word}")
    return group

def read_fake_node(reader: Reader, offset: int) -> dict:
    """A fake node: the node base with 64-bit padding, so room / mesh group sit at 0x7C / 0x7E."""
    return {
        "offset": offset, "position": reader.seek(offset + 0x20).vec3f(), "rotation": reader.seek(offset + 0x30).vec3f(),
        "scale": reader.seek(offset + 0x50).vec3f(), "hash": reader.seek(offset + 0x64).uint32(),
        "node_type": reader.seek(offset + 0x68).int32(), "node_flags": reader.seek(offset + 0x6C).int32(),
        "room": reader.seek(offset + 0x7C).short(), "mesh_group": reader.seek(offset + 0x7E).ushort(),
        "user_pad": reader.seek(offset + 0x18).int32(),
    }

# ------------------------------------------------------------------------------------------
# ZONE
# ------------------------------------------------------------------------------------------

class AoDZone:
    """One zone module. Geometry is decoded lazily (a zone holds up to ~1M vertices)."""

    def __init__(self, data: bytes, index: int):
        self.index = index
        self.data = data
        self.reader = reader = Reader(data)
        room_data, texture_data, mesh_data, platform_data, fakes_offset = reader.seek(0).read("5I")

        # -- MATERIAL POOL --
        material_count, _, texture_count, _ = reader.seek(texture_data).vec4ui()
        self.materials = []
        for i in range(material_count):
            flags, count, *textures = reader.seek(texture_data + 16 + MATERIAL_SIZE * i).read("2I4i")
            self.materials.append({"flags": flags, "texture_count": count, "textures": textures, "blend": aod_material_blend(flags)})

        self.textures = []
        header = texture_data + 16 + MATERIAL_SIZE * material_count
        pixels = header + TEXTURE_HEADER_SIZE * texture_count
        for i in range(texture_count):
            fmt, use, frames, fps, mips, width, height, size = reader.seek(header + TEXTURE_HEADER_SIZE * i).read("8I")
            self.textures.append({"format": TEXTURE_FORMATS.get(fmt, f"unknown {fmt:#x}"), "frames": frames, "fps": fps, "mips": mips,
                                  "width": width, "height": height, "data_offset": pixels, "data_size": size})
            pixels += size

        # -- MESHES + GROUPS --
        mesh_count, group_count = reader.seek(mesh_data).vec2ui()
        group_offsets = reader.seek(mesh_data + 8).read(f"{group_count}i")
        headers = mesh_data + 8 + 4 * group_count
        self.meshes = []
        for i in range(mesh_count):
            o = headers + MESH_HEADER_SIZE * i
            self.meshes.append({
                "min": reader.seek(o).vec3f(), "max": reader.seek(o + 16).vec3f(),
                "shape_hash": reader.seek(o + 0x20).uint32(), "lod_count": reader.seek(o + 0x24).int32(),
                "mesh_flags": reader.seek(o + 0x2C).int32(), "instance_binding": reader.seek(o + 0x30).uint32(),
                "alias_hash": reader.seek(o + 0x38).uint32(), "collide_mesh": reader.seek(o + 0x3C).int32(),
                "broken_count": reader.seek(o + 0x40).int32(),
            })
        self.groups = [read_mesh_group(reader, g) if g >= 0 else None for g in group_offsets]

        # -- PLATFORM DATA: block offsets only; decode with room_geometry() / mesh_geometry() --
        self.room_blobs: dict[int, int] = {}
        cursor = platform_data
        room_count = reader.seek(cursor).uint32(); cursor += 4
        for _ in range(room_count):
            bind_hash = reader.seek(cursor).uint32(); cursor += 4
            self.room_blobs[bind_hash] = cursor
            cursor += self.blob_size(cursor)
        count = reader.seek(cursor).uint32(); cursor += 4
        self.mesh_blobs: list[int] = []
        for _ in range(count):
            self.mesh_blobs.append(cursor)
            cursor += self.blob_size(cursor)
        self.platform_end = cursor

        # -- FAKES --
        self.fakes = []
        node, guard = reader.seek(fakes_offset).uint32() if fakes_offset else 0, 0
        while node and guard < 100000:
            self.fakes.append(read_fake_node(reader, node))
            node = reader.seek(node + 4).uint32()
            guard += 1

    def blob_size(self, offset: int) -> int:
        nbytes, version = self.reader.seek(offset).vec2ui()
        return nbytes if version == 4 else 8

    def room_geometry(self, bind_hash: int) -> dict | None:
        offset = self.room_blobs.get(bind_hash)
        return read_msh_geometry(self.data, offset) if offset is not None else None

    def mesh_geometry(self, index: int) -> dict | None:
        return read_msh_geometry(self.data, self.mesh_blobs[index]) if 0 <= index < len(self.mesh_blobs) else None

    def texture_bytes(self, index: int) -> bytes:
        t = self.textures[index]
        return self.data[t["data_offset"]:t["data_offset"] + t["data_size"]]
