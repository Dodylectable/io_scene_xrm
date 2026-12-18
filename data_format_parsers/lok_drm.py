# ==========================================================================================
#   DRM / VRM PARSER
#       Legacy of Kain: Soul Reaver 2 (PCEnglish\<name>.drm in 2\BIGFILE.DAT) and Defiance
#       (<name>.x64.drm in bigfile.x64.dat) "Data RAM" bundles, plus their .vrm texture
#       files. Templates: DRM.bt / VRM.bt.
#
#       A pointer field holds a PACKED pointer in its low dword: block index << 22 | offset
#       (0 = null). Block 0 is the root (an object or a level). A model's texture page id's
#       low 16 bits name the .vrm image.
#
#       SOUL REAVER 2 MODELS: a vertex is LOCAL to its segment (scaled by the model's scale)
#       and its normal is an index into lok_pcm.LOK_NORMALS; a segment's pivot is relative
#       to its parent. The game draws the textureStripInfo chain, one TRIANGLE LIST per
#       texture; faceList holds the same triangles.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader, DRMReader, bfloat16_from_bits
from .lok_pcm import lok_normal
from .lok_anim import read_object_animations

SR2_DRM_VERSION, DEFIANCE_DRM_VERSION = 8, 11
VRM_BGRA8, VRM_DXT1, VRM_DXT5 = 3, 5, 9

# The UV field of an environment-mapped model vertex (both bfloat16 halves -362496). Those vertices make up their own strip (Raziel's
# collar, 887 of 5932 vertices; Kain's 3854 of 8905) and Defiance also lists them (model +0x98: u32 count, u16 vertex indices).
ENV_MAPPED_UV = 0xC8B1C8B1

MODEL_LAYOUTS = {
    # Soul Reaver 2 model (4-byte pointers): segment records 32 bytes, strip header 16 bytes (next at +12).
    SR2_DRM_VERSION:      {"segments": 0x0C, "scale": 0x10, "num_vertices": 0x20, "vertices": 0x24, "strips": 0x58, "segment_size": 32, "strip_header": 16, "strip_next": 12},
    # Defiance (the same struct with 8-byte pointers; DRM.bt): segment records 40 bytes (8-byte hInfo), strip header 24 bytes (next at +16).
    DEFIANCE_DRM_VERSION: {"segments": 0x10, "scale": 0x18, "num_vertices": 0x28, "vertices": 0x30, "strips": 0x90, "segment_size": 40, "strip_header": 24, "strip_next": 16},
}

class DRMFile(DRMReader):
    """A Soul Reaver 2 / Defiance DRM: io.DRMReader with the version checked and the pointer size picked from it."""

    def __init__(self, data: bytes):
        super().__init__(data)
        if self.version not in (SR2_DRM_VERSION, DEFIANCE_DRM_VERSION): raise ValueError(f"DRM version {self.version} (expected 8 or 11)")
        self.pointer_size = 4 if self.version == SR2_DRM_VERSION else 8

    def packed(self, block: int, offset: int) -> int:
        """The raw packed pointer stored at `offset` inside `block`."""
        return self.seek(self.blocks[block][0] + offset).uint32()

def read_vrm(data: bytes) -> list[dict]:
    """Every image of a .vrm: {id, format, width, height, mips, data (top mip level only)}."""
    reader = Reader(data)
    count = reader.uint32()
    reader.seek(32)
    images = []
    for _ in range(count):
        if reader.remaining() < 16: break
        image_id, fmt, width, height = reader.vec4us()
        size, extra = reader.vec2ui()
        if fmt == VRM_BGRA8: top = width * height * 4
        else: top = max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * (8 if fmt == VRM_DXT1 else 16)
        start = reader.tell()
        images.append({"id": image_id, "format": fmt, "width": width, "height": height, "mips": extra + 1, "data": data[start:start + min(top, size)]})
        reader.skip(size)
    return images


def read_sr2_model(drm: DRMFile, offset: int) -> dict:
    """A Soul Reaver 2 or Defiance model (layout picked from the DRM version; see MODEL_LAYOUTS)."""
    layout = MODEL_LAYOUTS[drm.version]
    version, num_segments, num_virtual = drm.seek(offset).vec3si()
    segment_list = drm.pointer_at(offset + layout["segments"])
    scale = drm.seek(offset + layout["scale"]).vec3f()
    num_vertices = drm.seek(offset + layout["num_vertices"]).int32()
    vertex_list = drm.pointer_at(offset + layout["vertices"])
    strip = drm.pointer_at(offset + layout["strips"])
    stride = layout["segment_size"]

    segments = []
    for s in range(num_segments):
        px, py, pz, _w, flags, first, last, parent = drm.seek(segment_list + stride * s).read("4fihhi")
        segments.append({"pivot": (px, py, pz), "flags": flags, "first_vertex": first, "last_vertex": last, "parent": parent})
    virtual = []
    for s in range(num_virtual):
        px, py, pz, _w, flags, first, last, index, weight_index, weight = drm.seek(segment_list + stride * (num_segments + s)).read("4fihhhhf")
        virtual.append({"pivot": (px, py, pz), "flags": flags, "first_vertex": first, "last_vertex": last, "index": index, "weight_index": weight_index, "weight": weight})
    absolute = []
    for s, segment in enumerate(segments):
        parent = segment["parent"]
        base = absolute[parent] if 0 <= parent < s else (0.0, 0.0, 0.0)
        absolute.append(tuple(base[a] + segment["pivot"][a] for a in range(3)))
    for s, segment in enumerate(segments): segment["position"] = absolute[s]

    vertices, uvs, normals, vertex_segment, env_mapped = [], [], [], [], set()
    if vertex_list is not None: drm.seek(vertex_list)
    for i in range(num_vertices if vertex_list is not None else 0):
        x, y, z = drm.vec3ss()
        drm.short()             # pad
        normal  = drm.short()
        segment = drm.short()
        uv      = drm.uint32()  # two bfloat16s
        if 0 <= segment < num_segments: owner = segment
        elif num_segments <= segment < num_segments + num_virtual: owner = virtual[segment - num_segments]["index"]
        else: owner = -1
        base = absolute[owner] if 0 <= owner < num_segments else (0.0, 0.0, 0.0)
        vertices.append((x * scale[0] + base[0], y * scale[1] + base[1], z * scale[2] + base[2]))
        normals.append(lok_normal(normal & 0xFF)) # normal table index (SR2 0..250; Defiance keeps it in the low byte)
        if uv == ENV_MAPPED_UV:
            # Environment-mapped vertex: the game computes its UV from the normal every frame, so the file holds a placeholder
            # (bfloat16 -362496). A sphere map of the bind-pose normal stands in for it.
            nx, _ny, nz = normals[-1]
            uvs.append((0.5 + 0.5 * nx, 0.5 + 0.5 * nz))
            env_mapped.add(i)
        else: uvs.append((bfloat16_from_bits(uv), bfloat16_from_bits(uv >> 16)))
        vertex_segment.append(owner)

    faces = []
    guard = 0
    while strip and guard < 10000:
        count, _group, tpage = drm.seek(strip).read("hhi")
        if count <= 0: break # the chain ends with a zero-count record whose "next" is junk
        next_packed = drm.seek(strip + layout["strip_next"]).uint32()
        indices = drm.seek(strip + layout["strip_header"]).read(f"{count}H")
        for i in range(0, len(indices) - 2, 3):
            corners = indices[i:i + 3]
            faces.append({"indices": corners, "texture": tpage & 0x1FFF, "tpage": tpage, "env_mapped": all(c in env_mapped for c in corners)})
        strip = drm.resolve(next_packed)
        guard += 1

    return {"version": version, "scale": scale, "vertices": vertices, "normals": normals, "uvs": uvs, "vertex_segment": vertex_segment, "faces": faces,
            "segments": segments, "virtual_segments": virtual, "env_mapped": env_mapped}

class SR2Object:
    """A Soul Reaver 2 object DRM (the object record in block 0)."""

    def __init__(self, data: bytes, name: str = ""):
        self.drm = drm = DRMFile(data)
        root = drm.blocks[0][0]
        self.oflags, self.id = drm.seek(root).read("ih")
        num_models, self.num_anims = drm.seek(root + 8).vec2ss()
        self.name = drm.c_string_at(drm.pointer_at(root + 0x28)).rstrip("_") or name
        model_list = drm.pointer_at(root + 0x0C)
        self.anim_list = drm.pointer_at(root + 0x10)
        """File offset of the animation list (num_anims packed pointers to animation blocks, see lok_anim), or None."""
        self.models = [read_sr2_model(drm, drm.pointer_at(model_list + 4 * m)) for m in range(num_models)] if model_list else []
        self.parsed_animations: list[dict] | None = None

    @property
    def animations(self) -> list[dict]:
        """Every animation record of the object, decoded against model 0 (lok_anim.read_object_animations), parsed on first use."""
        if self.parsed_animations is None: self.parsed_animations = read_object_animations(self)
        return self.parsed_animations

class DefianceObject:
    """A Defiance object .x64.drm (DRM.bt's DRM_OBJECT in block 0: numModels @0x20, numAnims @0x22, modelList @0x28, animList @0x30,
    textureList @0x80)."""

    def __init__(self, data: bytes, name: str = ""):
        self.drm = drm = DRMFile(data)
        if drm.version != DEFIANCE_DRM_VERSION: raise ValueError(f"DRM version {drm.version}: not a Defiance .x64.drm")
        root = drm.blocks[0][0]
        self.oflags, self.oflags2, self.object_id = drm.seek(root).vec3si()
        num_models, self.num_anims = drm.seek(root + 0x20).vec2ss()
        self.name = name
        model_list = drm.pointer_at(root + 0x28)
        self.anim_list = drm.pointer_at(root + 0x30)
        """File offset of the object's animation id list ({u16 id, u16 0xFFFF} entries; the animations are type-2 blocks, see lok_anim)."""
        self.models = []
        for m in range(num_models if model_list else 0):
            at = drm.pointer_at(model_list + 8 * m)
            if at is not None and drm.seek(at).uint32() == 0x04C2042F: self.models.append(read_sr2_model(drm, at))
        self.parsed_animations: list[dict] | None = None

    @property
    def animations(self) -> list[dict]:
        """Every animation record of the object, decoded against model 0 (lok_anim.read_object_animations), parsed on first use."""
        if self.parsed_animations is None: self.parsed_animations = read_object_animations(self)
        return self.parsed_animations

# ------------------------------------------------------------------------------------------
# SOUL REAVER 2 AREA UNIT
# ------------------------------------------------------------------------------------------
# Level (block 0): terrain @0, numIntros @0x44, introList @0x48, worldName @0x50.
# Terrain: numVertices @0x0C, numFaces @0x10, vertexList @0x18, faceList @0x1C (collision: 20-byte faces, 3 x int32 indices),
#   numBSPTrees @0x40, BSPTreeArray @0x44 (BSP tree, 96 bytes: globalOffset, localOffset, ..., octreeSphere @0x44,
#   startVertex @0x50, numVertex @0x54).
# Terrain vertex 16 bytes: x y z bend (int16), r g b a, uv (2 x bfloat16).
# Drawing: octree spheres (88 bytes): 3 bounding spheres,
#   strip @0x30, numSpheres @0x34, spheres[8] @0x38. A sphere's strip block is a run of groups until an int -1:
#   {int id, int n, u16 table[n] (padded to 4)} then a chain of strips {count, flags, tpageid, sortPush,
#   next} + u16 indices[count], ending with count 0 (the next group follows that 0). A strip index i is a triangle-list corner
#   whose vertex is tree.startVertex + table[i] (95% of the big tree's triangles then match the collision faces exactly).
# Intro (96 bytes): name[16], rotation (vec4f, radians), position (vec4f), spectralPosition, intronum, UniqueID, ...

def read_terrain_vertices(drm: DRMFile, vertex_list: int | None, count: int) -> tuple[list, list, list]:
    """Terrain vertices (16 bytes: x y z bend, r g b a, uv as 2 x bfloat16) -> positions, colors, uvs."""
    vertices, colors, uvs = [], [], []
    if vertex_list is None: return vertices, colors, uvs
    drm.seek(vertex_list)
    for _ in range(count):
        vertices.append(drm.vec3ss())
        drm.short() # bend
        red, green, blue, _alpha = drm.vec4ub()
        colors.append((red, green, blue))
        uv = drm.uint32()
        uvs.append((bfloat16_from_bits(uv), bfloat16_from_bits(uv >> 16)))
    return vertices, colors, uvs

class SR2Area:
    def __init__(self, data: bytes, name: str = ""):
        self.drm = drm = DRMFile(data)
        root = drm.blocks[0][0]
        terrain = drm.pointer_at(root)
        self.world_name = drm.c_string_at(drm.pointer_at(root + 0x50)) or name
        self.vertices, self.colors, self.uvs = read_terrain_vertices(drm, drm.pointer_at(terrain + 0x18), drm.seek(terrain + 0x0C).int32())

        self.faces, self.trees = [], []
        num_trees = drm.seek(terrain + 0x40).int32()
        tree_list = drm.pointer_at(terrain + 0x44)
        for t in range(num_trees if tree_list else 0):
            o = tree_list + 96 * t
            flags, tree_id = drm.seek(o + 0x2C).vec2si()
            start, count = drm.seek(o + 0x50).vec2si()
            first_face = len(self.faces)
            self.walk_sphere(drm.pointer_at(o + 0x44), start, t, 0)
            self.trees.append({"global_offset": drm.seek(o).vec3f(), "local_offset": drm.seek(o + 16).vec3f(),
                               "flags": flags, "id": tree_id, "start_vertex": start, "num_vertices": count, "faces": (first_face, len(self.faces))})

        self.intros = []
        num_intros = drm.seek(root + 0x44).int32()
        intro_list = drm.pointer_at(root + 0x48)
        for i in range(num_intros if intro_list else 0):
            o = intro_list + 96 * i
            self.intros.append({"name": drm.seek(o).read_fixed_string(16), "rotation": drm.seek(o + 16).vec3f(),
                                "position": drm.seek(o + 32).vec3f(), "intro_num": drm.seek(o + 0x40).int32(),
                                "unique_id": drm.seek(o + 0x44).int32(), "flags": drm.seek(o + 0x50).int32()})

    def walk_sphere(self, sphere, start: int, tree: int, depth: int):
        if sphere is None or depth > 64: return
        drm = self.drm
        block = drm.pointer_at(sphere + 0x30)
        guard = 0
        while block is not None and guard < 100000:
            guard += 1
            group, n = drm.seek(block).vec2si()
            if group == -1: break
            if n == 0:
                block += 8
                continue
            table = drm.read(f"{n}H")
            strip = block + 8 + 4 * ((n + 1) // 2)
            while True:
                count, flags, tpage, _sort, nxt = drm.seek(strip).read("iiiiI")
                if count == 0: break
                indices = drm.read(f"{count}H")
                for i in range(0, count - 2, 3):
                    tri = indices[i:i + 3]
                    if max(tri) < n:
                        self.faces.append({"indices": tuple(start + table[k] for k in tri), "texture": tpage & 0x1FFF, "tpage": tpage, "flags": flags, "tree": tree})
                following = drm.resolve(nxt)
                if following is None: break
                strip = following
            block = strip + 4
        spheres = drm.seek(sphere + 0x34).int32()
        for k in range(min(spheres, 8)): self.walk_sphere(drm.pointer_at(sphere + 0x38 + 4 * k), start, tree, depth + 1)

# ------------------------------------------------------------------------------------------
# DEFIANCE AREA UNIT (.x64.drm, 8-byte pointers)
# ------------------------------------------------------------------------------------------
# Level (block 0): terrain @0x00, numIntros @0x74, introList @0x78, objectNameList @0x80 (u16 object ids, 0-terminated), worldName @0x88.
# Terrain: numIntros @0x04, introList @0x08, numVertices @0x10, numFaces @0x14, numNormals @0x18, vertexList @0x20, faceList @0x28
#   (collision, 20 bytes: 3 x int32 ...), normalList @0x30, numStreamUnitPortals @0x38, ..., numBSPTrees @0x70, BSPTreeArray @0x78.
# BSP tree 192 bytes: globalOffset, localOffset, bspRoot @0x20, startLeaves @0x28, numLeaves @0x30, flags @0x34, ID @0x38,
#   octreeSphere @0x50, scroll @0x58, animated @0x60, 4x4 matrix @0x68, startVertex @0xA8, numVertex @0xAC.
# Octree sphere: 3 bounding spheres, strip @0x30, numSpheres @0x38, spheres[8] @0x40 (8 bytes each).
# Strip block: groups {int id, int 0, int n, u16 table[n] padded to 8} each followed by strips {count, flags, tpageid, sortPush,
#   8 bytes, next @+24} + u16 indices @+32, ending with count 0; vertex = startVertex + table[i] (98.8% of cemetery1a's strip
#   triangles equal its collision faces). Vertices: 16 bytes like Soul Reaver 2.
# Intro 112 bytes: rotation vec4f (radians), position vec4f, ..., u16 @0x42 = object id (\SR3\PCEnglish\objectlist.txt),
#   UniqueID @0x44, data @0x60.
# Names: \SR3\PCEnglish\objectlist.txt ("count" then "id,name" lines) and \SR3\PCEnglish\objlist.dat (u32 count + 20-byte unit names).

def read_defiance_object_names(text: bytes) -> dict[int, str]:
    names = {}
    for line in text.decode("latin-1").splitlines()[1:]:
        if "," in line:
            number, name = line.split(",", 1)
            if number.strip().isdigit(): names[int(number)] = name.strip()
    return names

class DefianceArea:
    def __init__(self, data: bytes, name: str = ""):
        self.drm = drm = DRMFile(data)
        if drm.version != DEFIANCE_DRM_VERSION: raise ValueError(f"DRM version {drm.version}: not a Defiance .x64.drm")
        root = drm.blocks[0][0]
        terrain = drm.pointer_at(root)
        if terrain is None: raise ValueError("no terrain (not a level DRM)")
        self.world_name = drm.c_string_at(drm.pointer_at(root + 0x88)) or name
        self.vertices, self.colors, self.uvs = read_terrain_vertices(drm, drm.pointer_at(terrain + 0x20), drm.seek(terrain + 0x10).int32())

        self.faces, self.trees = [], []
        self.skipped_faces = 0
        num_trees = drm.seek(terrain + 0x70).int32()
        tree_list = drm.pointer_at(terrain + 0x78)
        for t in range(num_trees if tree_list else 0):
            o = tree_list + 192 * t
            flags, tree_id = drm.seek(o + 0x34).vec2si()
            start, count = drm.seek(o + 0xA8).vec2si()
            first_face = len(self.faces)
            self.vertex_range = (start, start + count)
            self.walk_sphere(drm.pointer_at(o + 0x50), start, t, 0)
            self.trees.append({"global_offset": drm.seek(o).vec3f(), "flags": flags, "id": tree_id, "start_vertex": start,
                               "num_vertices": count, "faces": (first_face, len(self.faces))})

        self.object_ids = []
        names = drm.pointer_at(root + 0x80)
        if names is not None:
            drm.seek(names)
            while (value := drm.ushort()) != 0: self.object_ids.append(value)

        self.intros = []
        num_intros = drm.seek(root + 0x74).int32()
        intro_list = drm.pointer_at(root + 0x78)
        for i in range(num_intros if intro_list else 0):
            o = intro_list + 112 * i
            self.intros.append({"rotation": drm.seek(o).vec3f(), "position": drm.seek(o + 0x10).vec3f(),
                                "object_id": drm.seek(o + 0x42).ushort(), "unique_id": drm.int32()})

    def walk_sphere(self, sphere, start: int, tree: int, depth: int):
        if sphere is None or depth > 64: return
        drm = self.drm
        block = drm.pointer_at(sphere + 0x30)
        guard = 0
        while block is not None and guard < 100000:
            guard += 1
            group, _, n = drm.seek(block).vec3si()
            if group == -1: break
            if n == 0:
                block += 12
                continue
            table = drm.read(f"{n}H")
            strip = (block + 12 + 2 * n + 7) & ~7
            while True:
                count, flags, tpage = drm.seek(strip).vec3si()
                if count == 0: break
                indices = drm.seek(strip + 32).read(f"{count}H")
                for i in range(0, count - 2, 3):
                    tri = indices[i:i + 3]
                    if max(tri) < n:
                        corners = tuple(start + table[k] for k in tri)
                        # Some groups in a few trees (14 of 226 units, mostly flags 0x40000) index past their tree's vertex range;
                        # what they reference isn't decoded yet, so they're skipped rather than drawn as stretched triangles.
                        if all(self.vertex_range[0] <= c < self.vertex_range[1] for c in corners):
                            self.faces.append({"indices": corners, "texture": tpage & 0x1FFF, "tpage": tpage, "flags": flags, "tree": tree})
                        else: self.skipped_faces += 1
                following = drm.pointer_at(strip + 24)
                if following is None: break
                strip = following
            block = strip + 4
        spheres = drm.seek(sphere + 0x38).int32()
        for k in range(min(max(spheres, 0), 8)): self.walk_sphere(drm.pointer_at(sphere + 0x40 + 8 * k), start, tree, depth + 1)
