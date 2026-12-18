# ==========================================================================================
#   SRM PARSER
#       Legacy of Kain: Soul Reaver I-II and Defiance Remastered models (`*.SRM`). Template:
#       SRM.bt.
#
#       Read the way the games read them (Defiance Remastered 1.0.7 and Soul Reaver 1 & 2
#       Remastered): Soul Reaver files hold one mesh chunk, Defiance's one per LOD. The
#       parser and the record packers are shared by the importer, the exporter and the
#       tests.
#
#       This module imports nothing from Blender.
# ==========================================================================================


from ..io import Reader, unpack_unit_vector

SRX, SR3    = "Soul Reaver I-II", "Defiance" # == utilities.GAME_SRX / GAME_SR3 (not imported: this module stays free of bpy)
SRM_MAGIC   = b"SRM"
SRM_VERSION = {SRX: 1, SR3: 8}
SHADER_SIZE = {SRX: 44, SR3: 116}
TEXTURE_NAME_LENGTH = 31
JOINT_COUNT = 128
"""bind_offsets and joints_mask always hold 128 entries: one per classic model segment."""

MODES = ("OPAQUE", "ALPHA", "ADDITIVE")

# ------------------------------------------------------------------------------------------
# SHADERS
# ------------------------------------------------------------------------------------------
# SR I-II: type 0 = always drawn, type 2 = drawn unless bit round(params[0]) of the instance's hidden-group mask is set
# params[1..3] are 0 in every shipped model.
#
# Defiance's 88-byte buffer:
#   +0x00 u32   texture index      binds the texture (the vertex MaterialIndex agrees)
#   +0x04 u32   flag               0 makes the draw add render flag 0x40000 (meaning unknown)
#   +0x08 f32   u scroll           texture scroll speed: game time x speed / 122880
#   +0x0C f32   v scroll
#   +0x10 f32   param              handed to the renderer per draw; 2.0 normally, 1.0-4.0 when env-mapped
#   +0x14 16    runtime            env map texture handle, filled at load
#   +0x24 c[16] env map            reflection texture from tex_hd ("envmap_test1"); non-empty switches the draw to the env-mapped variant
#   +0x34 32    reserved
#   +0x54 u32   draw group         type 2: skipped while bit (group) of the hidden mask is set (Kain's wounds 8-10, Raziel 1-3)

SR3_BUFFER = "2I3f16x16s32xI"
SR3_DEFAULT_TYPE = 2
"""Every shader of the shipped Defiance models is type 2 (group 0 = never hidden in practice)."""

SRX_VERTEX = "3f3BB3BB3BB3BB4x"
"""Position, tangent xyz, tangent flag, normal, material (1-based), bone indices[3], U byte, bone weights[3], V byte, 4 bytes filled in at runtime."""

SR3_VERTEX = "3f4B3BB4B4B2f"
"""Position, tangent xyz + flag, normal, material (0-based), bone indices[4], bone weights[4], uv floats."""

def decode_shader(reader: Reader, offset: int, game: str) -> dict:
    """One shader record -> {type, draw_group, texture_index (Defiance), flag, uv_scroll, param, env_map, params (SR I-II), ranges {mode: (offset, length)}}."""
    shader_type = reader.seek(offset).uint32()
    shader = {"type": shader_type, "texture_index": None, "flag": 1, "uv_scroll": (0.0, 0.0), "param": 2.0, "env_map": "", "params": (0.0, 0.0, 0.0, 0.0)}
    if game == SR3:
        texture_index, flag, u, v, param, env_map, group = reader.read(SR3_BUFFER)
        shader.update(texture_index=texture_index, flag=flag, uv_scroll=(u, v), param=param, draw_group=group, env_map=env_map.split(b"\0")[0].decode("ascii", "replace"))
    else:
        shader["params"] = reader.vec4f()
        shader["draw_group"] = max(0, int(shader["params"][0] + 0.5))
    pairs = reader.seek(offset + SHADER_SIZE[game] - 24).read("6I")
    shader["ranges"] = {mode: (pairs[2 * k], pairs[2 * k + 1]) for k, mode in enumerate(MODES)}
    return shader

# ------------------------------------------------------------------------------------------
# PARSER
# ------------------------------------------------------------------------------------------

class SRM:
    """An SRM model. `mesh_data` = one dict per chunk (Defiance: per LOD; `import_lods` False keeps LOD 0 only):

        shaders          decode_shader() dicts
        textures         names; texture_flags: their map bit masks
        num_face_bones, face_poses (3x4 rows), face_parent, bind_offsets [128 vec3], joints_mask [128]
        joints           segment numbers whose mask is set, in order: vertex bone index k means segment joints[k]
        skeleton_blob    the raw bytes from num_face_bones through joints_mask (exports reuse a reference's)
        vertices, normals, tangents, tangent_flags, uv_map (Blender convention, V flipped), material_index (as stored),
        bone_indices, bone_weights (0-255), faces (Blender winding)"""

    def __init__(self, file_path: str, game_of_model: str, lod_import: bool = True, data: bytes | None = None, verbose: bool = True):
        """`data` parses bytes already read (an SRM inside Defiance's bigfilehd.dat); `file_path` is then only its name.
        `verbose` False keeps the console quiet (an area reads hundreds of these)."""
        self.model_file = file_path
        self.model_from_game = game_of_model
        self.import_lods = lod_import
        self.verbose = verbose
        self.bounds = None
        self.mesh_data: list[dict] = []
        if data is None:
            with open(file_path, "rb") as f: data = f.read()
        self.parse(data)

    def log(self, message: str) -> None:
        if self.verbose: print(message)

    def parse(self, data: bytes) -> None:
        game = self.model_from_game
        self.log("Parsing model data...\n")
        if data[:3] != SRM_MAGIC: raise ValueError(f"{self.model_file}: not an SRM (magic {data[:4]!r})")
        reader = Reader(data).seek(4)
        lod_count = 1
        if game == SR3:
            lod_count = reader.uint32()
            self.bounds = reader.vec4f()
            self.log(f"Bounding Sphere: {self.bounds}")
        self.log(f"Mesh Count: {lod_count}")

        for lod in range(lod_count):
            self.log(f"\nInterpreting Mesh {lod + 1} of {lod_count}...")
            chunk = self.parse_chunk(reader, game)
            chunk["lod_level"] = lod
            self.log_chunk(chunk)
            if self.import_lods or lod == 0: self.mesh_data.append(chunk)

        leftover = reader.remaining()
        if leftover: self.log(f"\nWARNING: {leftover} unconsumed byte(s) remain at the end of the file, You may have parsing errors!")
        else: self.log("\nRead the file entirely; No leftover bytes.")
        self.log("\nMODEL PARSING COMPLETE!")

    def log_chunk(self, chunk: dict) -> None:
        self.log(f"    Shader Count: {len(chunk['shaders'])}")
        self.log(f"    Texture Count: {len(chunk['textures'])}")
        for texture in chunk["textures"]: self.log(f"      {texture}")
        self.log(f"    Joint Count: {len(chunk['joints'])}")
        if chunk["num_face_bones"]: self.log(f"    Face Bone Count: {chunk['num_face_bones']}")
        self.log(f"    Vertex Count: {len(chunk['vertices'])}")
        self.log(f"    Face Count: {len(chunk['faces'])}")

    @staticmethod
    def parse_chunk(reader: Reader, game: str) -> dict:
        """One mesh chunk (Defiance: one LOD) starting at the reader's position; the reader ends up just past it."""
        shader_count = reader.uint32()
        start = reader.tell()
        shaders = [decode_shader(reader, start + i * SHADER_SIZE[game], game) for i in range(shader_count)]
        reader.seek(start + shader_count * SHADER_SIZE[game])

        texture_count = reader.uint32()
        textures, texture_flags = [], []
        for _ in range(texture_count):
            entry = bytes(reader.read_bytes(32))
            textures.append("".join(c for c in entry[:TEXTURE_NAME_LENGTH].split(b"\0")[0].decode("ascii", "replace") if c.isprintable()).strip())
            texture_flags.append(entry[31])

        skeleton_start = reader.tell()
        face_bones     = reader.uint32()
        face_poses     = [reader.read("12f") for _ in range(face_bones)]
        face_parent    = reader.int32() if face_bones else None
        bind_offsets   = [reader.vec3f() for _ in range(JOINT_COUNT)]
        joints_mask    = list(reader.read_bytes(JOINT_COUNT))
        skeleton_blob  = bytes(reader.data[skeleton_start:reader.tell()])

        vertex_count, index_count = reader.vec2ui()
        positions, tangents, tangent_flags, normals, material_index, bone_indices, bone_weights, uvs = [], [], [], [], [], [], [], []
        for _ in range(vertex_count):
            positions.append(reader.vec3f())
            tangents.append(unpack_unit_vector(*reader.vec3ub()))
            tangent_flags.append(reader.ubyte())
            normals.append(unpack_unit_vector(*reader.vec3ub()))
            material_index.append(reader.ubyte())
            if game == SR3:
                bone_indices.append(reader.vec4ub())
                bone_weights.append(reader.vec4ub())
                u, v = reader.vec2f()
                uvs.append((u, 1.0 - v))
            else:
                bone_indices.append(reader.vec3ub())
                u = reader.ubyte()
                bone_weights.append(reader.vec3ub())
                v = reader.ubyte()
                uvs.append((u / 255.0, 1.0 - v / 255.0))
                reader.skip(4) # filled in at runtime

        indices = reader.read(f"{index_count}H")
        if game == SR3: faces = [indices[i:i + 3] for i in range(0, index_count - 2, 3)]
        else: faces = [(indices[i + 2], indices[i + 1], indices[i]) for i in range(0, index_count - 2, 3)] # stored reversed

        return {
            "shaders": shaders, "textures": textures, "texture_flags": texture_flags,
            "num_face_bones": face_bones, "face_poses": face_poses, "face_parent": face_parent,
            "bind_offsets": bind_offsets, "joints_mask": joints_mask, "joints": [n for n, used in enumerate(joints_mask) if used],
            "skeleton_blob": skeleton_blob,
            "vertices": positions, "normals": normals, "tangents": tangents, "tangent_flags": tangent_flags, "uv_map": uvs,
            "material_index": material_index, "bone_indices": bone_indices, "bone_weights": bone_weights, "faces": faces,
        }
