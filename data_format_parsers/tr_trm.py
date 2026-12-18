# ==========================================================================================
#   TRM PARSER
#       Tomb Raider I-V Remastered models (`*.TRM`). Template: TRM.bt.
#
#       Textures are DDS ids (TEX\<id>.DDS). Indices are stored reversed. The skin rig after
#       the texture list is read by tr_trl.py (empty except on rigged heads). Vertices come
#       in two layouts: the original one with U / V bytes, and the HD one with float UVs
#       added in the Challenge Mode update.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader, unpack_unit_vector
from .tr_trl import read_trm_rig

TRM_MAGIC   = b"TRM"
TRM_VERSION = 2

TR_FALLBACK_TEXTURE_ID = 8000
"""Written when a material's texture isn't a numeric id."""

MODES = ("OPAQUE", "ALPHA", "ADDITIVE")

TRM_VERTEX_SIZE    = 24
"""Position, normal, material (1-based), bone indices[3], U byte, bone weights[3], V byte."""
TRM_VERTEX_HD_SIZE = 30
"""Position, normal, material, bone indices[3], bone weights[3], uv floats."""

class TRM:
    """A TRM model. `mesh_data` = [one dict]: shaders [{type, params, ranges {mode: (offset, length)}}], textures (id strings), head_rig
    (trl.read_trm_rig or None), rig_blob (raw rig bytes, reused by head exports), vertices, normals, uv_map (Blender convention),
    material_index, bone_indices, bone_weights, faces (Blender winding), is_hd (30-byte vertices)."""

    def __init__(self, file_path: str, verbose: bool = True):
        """`verbose` False keeps the console quiet (a level reads hundreds of these)."""
        self.model_file = file_path
        self.verbose = verbose
        with open(file_path, "rb") as f: data = f.read()
        self.mesh_data: list[dict] = [self.parse(data)]

    def log(self, message: str) -> None:
        if self.verbose: print(message)

    def parse(self, data: bytes) -> dict:
        self.log("Parsing model data...\n")
        if data[:3] != TRM_MAGIC: raise ValueError(f"{self.model_file}: not a TRM (magic {data[:4]!r})")
        reader = Reader(data).seek(4)
        shader_count = reader.uint32()
        shaders = []
        for _ in range(shader_count):
            shader_type, *rest = reader.read("I4f6I")
            params, pairs = tuple(rest[:4]), rest[4:]
            shaders.append({"type": shader_type, "params": params, "ranges": {mode: (pairs[2 * k], pairs[2 * k + 1]) for k, mode in enumerate(MODES)}})
        self.log(f"Shader Count: {shader_count}")

        texture_count = reader.uint32()
        textures = [str(t) for t in reader.read(f"{texture_count}H")]
        reader.align(4)
        self.log(f"Texture Count: {texture_count}")
        self.log(f"Textures: {', '.join(textures)}")

        # EVERY TRM has the rig's uint here; it's 0 on everything except rigged heads (THORS_HEAD / HAMMERHEAD have 0: Not a name thing).
        rig_start = reader.tell()
        head_rig = read_trm_rig(reader)
        rig_blob = data[rig_start:reader.tell()] if head_rig else None

        if head_rig:
            self.log("\nREADING FACE RIG...")
            self.log(f"Skin Bone Count: {head_rig['num_bones']}")
            self.log(f"Joint Count: {head_rig['total_bones']}")
            self.log(f"Animated Joint Count: {head_rig['num_anim_bones']}")
            self.log(f"Frame Count: {head_rig['frames']}")

        index_count, vertex_count = reader.vec2ui()
        indices = reader.read(f"{index_count}H")
        reader.align(4)
        faces = [(indices[i + 2], indices[i + 1], indices[i]) for i in range(0, index_count - 2, 3)]

        # The HD layout is chosen by size (The old file-name test missed HD models without "HD" in the name).
        remaining = reader.remaining()
        is_hd = remaining != vertex_count * TRM_VERTEX_SIZE and remaining >= vertex_count * TRM_VERTEX_HD_SIZE
        vertex_size = TRM_VERTEX_HD_SIZE if is_hd else TRM_VERTEX_SIZE

        self.log("\nInterpreting Mesh 1 of 1...")
        self.log(f"    Vertex Layout: {'HD' if is_hd else 'Standard'} ({vertex_size} bytes)")
        self.log(f"    Vertex Count: {vertex_count}")
        self.log(f"    Face Count: {len(faces)}")

        positions, normals, material_index, bone_indices, bone_weights, uvs = [], [], [], [], [], []
        for _ in range(vertex_count):
            positions.append(reader.vec3f())
            normals.append(unpack_unit_vector(*reader.vec3ub()))
            material_index.append(reader.ubyte())
            bone_indices.append(reader.vec3ub())
            if is_hd:
                bone_weights.append(reader.vec3ub())
                u, v = reader.vec2f()
                uvs.append((u, 1.0 - v))
            else:
                u = reader.ubyte()
                bone_weights.append(reader.vec3ub())
                v = reader.ubyte()
                uvs.append((u / 255.0, 1.0 - v / 255.0))

        leftover = reader.remaining()
        if leftover: self.log(f"\nWARNING: {leftover} unconsumed byte(s) remain at the end of the file, You may have parsing errors!")
        else: self.log("\nRead the file entirely; No leftover bytes.")
        self.log("\nMODEL PARSING COMPLETE!")
        return {"shaders": shaders, "textures": textures, "head_rig": head_rig, "rig_blob": rig_blob, "is_hd": is_hd, "vertices": positions, "normals": normals, "uv_map": uvs, "material_index": material_index, "bone_indices": bone_indices, "bone_weights": bone_weights, "faces": faces}
