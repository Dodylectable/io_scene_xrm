# ==========================================================================================
#   CHR PARSER
#       Tomb Raider: Angel of Darkness (Remastered) skeletal models (`*.CHR`). Template:
#       CHR.bt.
#
#       One parser serves both jobs the plugin has: building a scene from a model, and
#       reading a model as an EXPORT REFERENCE (where the interesting parts are the bytes
#       kept verbatim rather than the decoded geometry). Pass `decode_geometry=False` for
#       the second case - the header, skeleton, block spans and materials are still parsed,
#       but the per-vertex decode is skipped.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader, decode_aod_texture_format
from ..aod_common import AOD_BONE_NAME_LEN, AOD_RIGGED_VERTEX_SIZE, AOD_WEIGHTED_VERTEX_SIZE, compute_aod_abs_translations, compute_aod_bone_parents, unpack_aod_position, unpack_aod_uv, unpack_snorm_byte

class CHR:
    """CHR model. `*.CHR` files from Angel of Darkness and its remaster."""

    def __init__(self, file_path: str, decode_geometry: bool = True, verbose: bool = True):
        """Parse `file_path`. Set `decode_geometry` False to skip vertex/index decoding, `verbose` False to keep the console quiet (a
        level reads one per character)."""
        super().__init__()

        self.model_file: str = file_path
        """Path to the model file."""

        self.decode_geometry: bool = decode_geometry
        """Was the per-vertex data decoded, or only walked over?"""

        self.verbose: bool = verbose
        """Does parsing print to the console?"""

        # -- DECODED DATA --
        self.skeleton: list[dict] = []
        """One dict per bone, in file order."""

        self.mesh1: list[dict] = []
        """The weighted skin block (a list of one, so callers can iterate uniformly)."""

        self.mesh2: list[dict] = []
        """The rigged (single-bone) submesh blocks, in file order."""

        self.attachments: list[dict] = []
        """Attachment nodes (eyes, props) of every chain, in file order: a rigged block with flag AOD_BLOCK_ATTACHED follows node
        `anim_bone` of this list instead of a skeleton bone."""

        self.materials: list[dict] = []
        """Material table: render flags plus the texture indices into the .MAP."""

        self.embedded_textures: list[dict] = []
        """Original-game texture payloads. The remaster ships 1x1 stubs here instead."""

        # -- DERIVED SKELETON DATA --
        self.bone_names:       list[str] = []
        self.bone_flags:       list[int] = []
        self.bone_parents:     list[int] = []
        self.abs_translations: list[tuple] = []
        """Absolute bind translations; The space geometry is anchored in."""

        self.bone_name_to_index: dict[str, int] = {}

        # -- VERBATIM BYTES (what an export reuses) --
        self.prefix_bytes: bytes = b""
        """Header + pre-skeleton gap + the whole skeleton, exactly as stored."""

        self.skin_raw: bytes = b""
        """The whole MESH1 block, for re-emitting a skin the scene doesn't rebuild."""

        self.rigged_order: list[int] = []
        """meshIDs in file order. The engine walks the array positionally."""

        self.chain_parents: list[int] = []
        """The parent bone ID of every attachment chain, empty chains included (some characters ship unused ones)."""

        self.parse_model_file()

    # ======================================================================================

    def log(self, message: str) -> None:
        if self.verbose: print(message)

    def parse_model_file(self):
        """Walk the file top to bottom, in the order CHR.bt lays it out."""
        self.log("Parsing model data...\n")

        with open(self.model_file, "rb") as model_file: reader = Reader(model_file.read())
        data = reader.data

        # -------
        # HEADER
        # -------

        self.magic             = reader.uint32() # Always 0
        self.texture_offset    = reader.uint32()
        self.skeleton_offset   = reader.uint32()
        self.attachment_offset = reader.uint32()
        self.mesh_offset       = reader.uint32()
        self.bone_count        = reader.uint32()
        self.attachment_chains = reader.uint32()
        self.skeleton_flags    = reader.uint32() # 1 in every shipped file; the 16 bytes after it are exporter junk

        self.log(f"Texture Array Offset: {self.texture_offset}")
        self.log(f"Skeleton Offset: {self.skeleton_offset}")
        self.log(f"Mesh Data Offset: {self.mesh_offset}")
        self.log(f"Bone Count: {self.bone_count}")
        self.log(f"Attachment Chain Count: {self.attachment_chains}")

        # Everything up to the mesh data is preserved verbatim on export: the header, the attachment
        # chains and the skeleton.
        self.prefix_bytes = bytes(data[:self.mesh_offset])

        self.parse_skeleton(reader)
        self.parse_attachments(reader)
        self.parse_skin_block(reader)
        self.parse_rigged_blocks(reader)
        self.parse_materials(reader)
        self.parse_embedded_textures(reader)

        leftover = reader.length - reader.offset
        if leftover: self.log(f"\nWARNING: {leftover} unconsumed byte(s) remain at the end of the file, You may have parsing errors!")
        else: self.log("\nRead the file entirely; No leftover bytes.")
        self.log("\nMODEL PARSING COMPLETE!")

    # ======================================================================================

    def parse_skeleton(self, reader: Reader):
        """Bones are a flat array; the hierarchy is replayed from the flag word afterwards."""
        reader.seek(self.skeleton_offset)

        for _ in range(self.bone_count):
            bone = {
                "flags":          reader.uint32(),
                "name":           reader.read_string(AOD_BONE_NAME_LEN).split('\0')[0],
                "id":             reader.uint32(),
                "index":          reader.uint32(),
                "matrix_index":   reader.uint32(),
                "bind_pose":      [reader.vec4f() for _ in range(4)],
                "absolute_bind":  [reader.vec4f() for _ in range(4)],
                "pre_transform":  [reader.vec4f() for _ in range(4)],
                "post_transform": [reader.vec4f() for _ in range(4)],
                "sphere":         {"origin": reader.vec4f(), "radius": reader.float32()},
                "physics_flags":  (reader.skip(12), reader.uint32())[1],
                "parent":         reader.uint32(),
                "padding":        reader.skip(72), # Essential to hit the next bone start
            }
            self.skeleton.append(bone)

        self.bone_names   = [bone["name"] for bone in self.skeleton]
        self.bone_flags   = [bone["flags"] for bone in self.skeleton]
        self.bone_parents = compute_aod_bone_parents(self.bone_flags)

        # bindPose row 3 is the bone's translation relative to its parent.
        local_translations    = [bone["bind_pose"][3][:3] for bone in self.skeleton]
        self.abs_translations = compute_aod_abs_translations(local_translations, self.bone_parents)

        self.bone_name_to_index = {name: i for i, name in enumerate(self.bone_names)}

    def parse_attachments(self, reader: Reader):
        """The attachment chains: {u32 node count, u32 parent bone ID} then the nodes, each a name (null-terminated, padded to 4),
        u32 ID (the name's hash), u32 flags (1 = push, 2 = pop back to the parent bone first: siblings are 1, 2), padding to 16 and
        11 vectors: pivot, scale pivot, bind offset, offset, a 4x4 pre-rotation, the default rotation (quaternion), translation and
        scale. The game poses a node after the skeleton as pivot-relative rotation and scale on top of the parent bone's matrix;
        the rotation comes from the animation's parent track with the node's ID when it has one."""
        reader.seek(self.attachment_offset)
        bone_ids = {bone["id"]: i for i, bone in enumerate(self.skeleton)}

        for chain in range(self.attachment_chains):
            node_count, parent_id = reader.uint32(), reader.uint32()
            self.chain_parents.append(parent_id)
            for _ in range(node_count):
                name = reader.read_null_terminated_string("latin-1")
                reader.seek((reader.tell() + 3) & ~3)
                node_id, flags = reader.uint32(), reader.uint32()
                reader.seek((reader.tell() + 15) & ~15)
                data_offset = reader.tell()
                pivot, scale_pivot, bind_offset, offset = (reader.vec4f() for _ in range(4))
                matrix = [reader.vec4f() for _ in range(4)]
                rotation, translation, scale = reader.vec4f(), reader.vec4f(), reader.vec4f()
                self.attachments.append({"name": name, "id": node_id, "flags": flags, "chain": chain, "parent_id": parent_id, "parent": bone_ids.get(parent_id, -1),
                                         "pivot": pivot[:3], "scale_pivot": scale_pivot[:3], "bind_offset": bind_offset[:3], "offset": offset[:3],
                                         "matrix": matrix, "rotation": rotation, "translation": translation[:3], "scale": scale[:3], "data_offset": data_offset})

    # ======================================================================================

    def parse_runs(self, reader: Reader) -> list[dict]:
        """Submesh runs: a slice of the block's shared index buffer plus what to draw it with.

        primitiveCount / faceCount / indicesStart are UNSIGNED 16-bit despite CHR.bt calling them `short`; The original skin's indicesStart reaches 58,582."""
        runs = []

        for _ in range(reader.uint32()):
            runs.append({
                "primitive_count": reader.ushort(),
                "face_count":      reader.ushort(),
                "indices_start":   reader.ushort(),
                "material_index":  reader.ushort(),
                "bump_index":      reader.short(),
                "face_type":       reader.ushort(),
            })

        return runs

    def parse_skin_block(self, reader: Reader):
        """MESH1: the dual-weighted skin. One per model holding the character's body.

        Every vertex carries TWO positions and TWO frames, one per influencing bone plus the blend weight for the first.
        The importer blends them; The exporter re-splits them."""
        reader.seek(self.mesh_offset)
        block_start = reader.tell()

        self.mesh1_unknown = reader.uint32() # the byte size of the mesh data after this word (both blocks), in every shipped file
        self.skin_unknown  = reader.uint32()
        self.skin_id       = reader.uint32()

        vertex_count = reader.uint32()
        self.skin_vertex_count = vertex_count

        positions_1, positions_2           = [], []
        normals_1, normals_2               = [], []
        tangents_1, binormals_1            = [], []
        tangents_2, binormals_2            = [], []
        bone_weights, bone_indices, uv_map = [], [], []

        if self.decode_geometry:
            for _ in range(vertex_count):
                positions_1.append(tuple(unpack_aod_position(v) for v in reader.vec3ss()))
                positions_2.append(tuple(unpack_aod_position(v) for v in reader.vec3ss()))
                normals_1.append(tuple(unpack_snorm_byte(n) for n in reader.vec3sb()))
                normals_2.append(tuple(unpack_snorm_byte(n) for n in reader.vec3sb()))
                tangents_1.append(tuple(unpack_snorm_byte(t) for t in reader.vec3sb()))
                binormals_1.append(tuple(unpack_snorm_byte(b) for b in reader.vec3sb()))
                tangents_2.append(tuple(unpack_snorm_byte(t) for t in reader.vec3sb()))
                binormals_2.append(tuple(unpack_snorm_byte(b) for b in reader.vec3sb()))
                bone_weights.append(reader.short() / 32768.0)
                bone_indices.append(list(reader.read_bytes(2)))
                uv_map.append(unpack_aod_uv(*reader.vec2ss()))
        else: reader.skip(vertex_count * AOD_WEIGHTED_VERTEX_SIZE)

        index_count = reader.uint32()
        if self.decode_geometry: indices = [reader.ushort() for _ in range(index_count)]
        else:
            indices = []
            reader.skip(index_count * 2)

        runs = self.parse_runs(reader)
        self.log("\nInterpreting Skin Block...")
        self.log(f"    Skin Hash: {self.skin_id:08X}")
        self.log(f"    Vertex Count: {vertex_count}")
        self.log(f"    Index Count: {index_count}")
        self.log(f"    Run Count: {len(runs)}")
        self.skin_raw = bytes(reader.data[block_start:reader.tell()])

        self.mesh1 = [{
            "skin_id":             self.skin_id,
            "vertex_count":        vertex_count,
            "primary_vertices":    positions_1,
            "secondary_vertices":  positions_2,
            "primary_normals":     normals_1,
            "secondary_normals":   normals_2,
            "primary_tangents":    tangents_1,
            "primary_binormals":   binormals_1,
            "secondary_tangents":  tangents_2,
            "secondary_binormals": binormals_2,
            "bone_weights":        bone_weights,
            "bone_indices":        bone_indices,
            "uv_map":              uv_map,
            "face_count":          index_count,
            "faces":               indices,
            "submeshes":           runs,
        }]

    def parse_rigged_blocks(self, reader: Reader):
        """MESH2: The rigged submeshes. Each one follows a SINGLE bone (head, hands, props) and its positions are quantised against that bone's anchor,
        or, with AOD_BLOCK_ATTACHED, follows an attachment node with model-space positions."""
        block_count = reader.uint32()
        for i in range(block_count):
            unknown      = reader.uint32()
            flags        = reader.uint32()
            mesh_id      = reader.uint32()
            index_bone   = reader.uint32()
            anim_bone    = reader.int32()
            vertex_count = reader.uint32()

            vertices, normals, tangents, binormals, uv_map = [], [], [], [], []

            if self.decode_geometry:
                for _ in range(vertex_count):
                    vertices.append(tuple(unpack_aod_position(v) for v in reader.vec3ss()))
                    normals.append(tuple(unpack_snorm_byte(n) for n in reader.vec3sb()))
                    tangents.append(tuple(unpack_snorm_byte(t) for t in reader.vec3sb()))
                    binormals.append(tuple(unpack_snorm_byte(b) for b in reader.vec3sb()))
                    uv_map.append(unpack_aod_uv(*reader.vec2ss()))
            else: reader.skip(vertex_count * AOD_RIGGED_VERTEX_SIZE)

            index_count = reader.uint32()
            if self.decode_geometry: indices = [reader.ushort() for _ in range(index_count)]
            else:
                indices = []
                reader.skip(index_count * 2)

            runs = self.parse_runs(reader)
            self.log(f"\nInterpreting Mesh {i + 1} of {block_count}...")
            self.log(f"    Mesh Hash: {mesh_id:08X}")
            self.log(f"    Vertex Count: {vertex_count}")
            self.log(f"    Index Count: {index_count}")
            self.log(f"    Run Count: {len(runs)}")

            self.mesh2.append({
                "unknown":      unknown,
                "flags":        flags,
                "mesh_id":      mesh_id,
                "parent_bone":  index_bone,
                "anim_bone":    anim_bone,
                "vertex_count": vertex_count,
                "vertices":     vertices,
                "normals":      normals,
                "tangents":     tangents,
                "binormals":    binormals,
                "uv_map":       uv_map,
                "faces":        indices,
                "submesh_runs": runs,
            })

            self.rigged_order.append(mesh_id)

    # ======================================================================================

    def parse_materials(self, reader: Reader):
        """Material table. `texture_indices` are slots in the companion .MAP: diffuse, specular, normal, spare; With 0xFFFFFFFF meaning "This slot is unused"."""
        reader.seek(self.texture_offset)

        self.log("\nREADING MATERIALS...")
        material_count = reader.uint32()
        if material_count: self.log(f"Material Count: {material_count}")
        else: self.log("No materials were found in the model")

        for _ in range(material_count):
            flags         = reader.int32()
            texture_count = reader.int32()

            self.materials.append({
                "flags":           flags,
                "texture_count":   texture_count,
                "texture_indices": [reader.uint32() for _ in range(texture_count)],
            })

    def parse_embedded_textures(self, reader: Reader):
        """The trailing texture block.

        The ORIGINAL game embeds real pixel data here.
        The REMASTER writes one 1x1 stub per .MAP entry and loads the real .DDS from Game/TEX instead but the block still has to be present and it's count still has to match the .MAP exactly.

        The four format bytes are a FourCC ('DXT1') when compressed and otherwise a D3DFORMAT enum value - 21 (D3DFMT_A8R8G8B8) on the stubs (whose bytes are B, G, R, A) in memory.
        Some stripped files end right after the materials so the count read is guarded rather than assumed."""
        if reader.offset + 4 > reader.length: return

        texture_count = reader.uint32()

        for _ in range(texture_count):
            raw_format = bytes(reader.read_bytes(4))
            texture = {
                "format":       decode_aod_texture_format(raw_format),
                "use":          reader.uint32(),
                "frame_count":  reader.uint32(),
                "mipmap_count": reader.uint32(),
                "width":        reader.uint32(),
                "height":       reader.uint32(),
            }
            texture["size"] = reader.uint32()
            # bytes() over the memoryview gives an owned copy that outlives the Reader.
            texture["data"] = bytes(reader.read_bytes(texture["size"]))
            self.embedded_textures.append(texture)

        self.log(f"Embedded Texture Count: {texture_count}")

    # ======================================================================================

    @property
    def has_embedded_pixels(self) -> bool:
        """True when the embedded block holds REAL textures rather than the remaster's stubs.
        This is what distinguishes an original-game CHR from a remaster one by content which beats guessing from the filename."""
        return any(t["width"] > 1 or t["height"] > 1 for t in self.embedded_textures)
