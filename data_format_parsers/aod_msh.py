# ==========================================================================================
#   MSH PARSER
#       Tomb Raider: Angel of Darkness Remastered static meshes (`*.MSH`). Template: MSH.bt.
#
#       An .MSH is a bare geometry block, the same one the GMX uses for room and static mesh
#       geometry (aod_zone.py).
#
#       MATERIALS: A run's material index (imaterial) is relative to the zone's original GMX
#       materials. imaterial >= 0 selects synthetic material k, whose textures are
#       WEAPONS.MAP entries [3k, 3k+1, 3k+2] = [_D, _S, _N]; every static .MSH uses only
#       those. imaterial < 0 (only in the ~20 hard-coded room meshes) is original zone
#       material -imaterial, which needs the GMX's material pool to resolve.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader

MSH_VERSION = 4
"""The game rejects anything else."""

MSH_HEADER_SIZE = 52
MSH_RUN_SIZE    = 64

MSH_SYNTHETIC_MATERIALS = 104
"""The game appends exactly 104 synthetic materials (312 WEAPONS.MAP textures / 3). imaterial >= this reads past the pool."""

MSH_PRIMITIVE_TRIANGLE_LIST  = 4
MSH_PRIMITIVE_TRIANGLE_STRIP = 5

MSH_SYNTHETIC_FLAGS = {**{k: 0x10005 for k in (16, 23, 24, 32)}, 25: 0x5, 81: 0x7, **{k: 0x2D for k in (19, 22, 51, 52, 56, 61, 67, 75, 96)}, **{k: 0x0F for k in (76, 88, 89, 98)}, 77: 0x0E}
"""The flags the game gives synthetic material k (anything not listed: 0x1002D). Blend = aod_zone.aod_material_blend(flags)."""

def msh_synthetic_flags(imaterial: int) -> int: return MSH_SYNTHETIC_FLAGS.get(imaterial, 0x1002D)

def msh_weapon_texture_slots(imaterial: int) -> tuple[int, int, int] | None:
    """WEAPONS.MAP entry indices (diffuse, specular, normal) behind a run's imaterial, or None when it's an original zone material (negative) or out of range."""
    if not 0 <= imaterial < MSH_SYNTHETIC_MATERIALS: return None
    return (3 * imaterial, 3 * imaterial + 1, 3 * imaterial + 2)

def read_msh_geometry(data, offset: int = 0) -> dict:
    """Decode one geometry block (an .MSH file, a GMX room or a GMX static mesh) starting at `offset` in `data`.

    Returns the same dict MSH.mesh_data[0] holds, plus "nbytes" (the blob's size; GMX platform data advances by it).
    Version != 4 blocks are 8-byte stubs in the GMX (the game skips them): they come back with no geometry."""
    reader = Reader(data).seek(offset)
    file_size, version, material_flags, vertex_count, _, index_count, _, run_count = reader.read("8I")

    result = {
        "file_size": file_size, "nbytes": file_size if version == MSH_VERSION else 8, "version": version, "material_flags": material_flags,
        "vertex_count": 0, "index_count": 0, "vertices": [], "uv_map_1": [], "uv_map_2": [], "normals": [], "tangents": [], "bitangents": [],
        "colors": [], "indices": [], "faces": [], "face_run": [], "runs": [],
    }
    if version != MSH_VERSION: return result

    # ------------
    # VERTEX DATA
    # ------------
    # p xyz, uv0, uv1, n/u/v as unsigned bytes (b - 128) / 127, color rgb.

    reader.seek(offset + MSH_HEADER_SIZE)
    vertices, uv_1, uv_2 = [], [], []
    normals, tangents, bitangents, colors = [], [], [], []
    unit = lambda a, b, c: ((a - 128) / 127.0, (b - 128) / 127.0, (c - 128) / 127.0)

    for _ in range(vertex_count):
        vertices.append(reader.vec3f())
        uv_1.append(reader.vec2f())
        uv_2.append(reader.vec2f())
        normals.append(unit(*reader.vec3ub()))
        tangents.append(unit(*reader.vec3ub()))
        bitangents.append(unit(*reader.vec3ub()))
        red, green, blue = reader.vec3ub()
        colors.append((red / 255.0, green / 255.0, blue / 255.0))

    indices = list(reader.read(f"{index_count}H"))

    # -----
    # RUNS
    # -----
    # nprimitive, nindices, iindices, imaterial, itexture_bump, imin, imax, type (u8), clipped, id, bbmin, bbmax.

    runs = []
    for _ in range(run_count):
        start = reader.tell()
        primitive_count, run_index_count, index_start, imaterial, bump, vertex_min, vertex_max, primitive = reader.read("3Ii3IB")
        runs.append({
            "primitive_count": primitive_count, "index_count": run_index_count, "index_start": index_start, "imaterial": imaterial, "bump": bump,
            "vertex_min": vertex_min, "vertex_max": vertex_max, "type": primitive,
            "bbox_min": reader.seek(start + 32).vec4f(), "bbox_max": reader.vec4f(),
        })
        reader.seek(start + MSH_RUN_SIZE)

    # ---------------------------
    # FACES, PER RUN (+ material)
    # ---------------------------
    # The run's INDEX range is what owns a triangle; vertex ranges can overlap between runs.

    faces, face_run = [], []
    for run_index, run in enumerate(runs):
        run_indices = indices[run["index_start"]:run["index_start"] + run["index_count"]]

        if run["type"] == MSH_PRIMITIVE_TRIANGLE_STRIP:
            for i in range(len(run_indices) - 2):
                a, b, c = run_indices[i:i + 3]
                if a == b or b == c or a == c: continue
                faces.append((a, b, c) if i % 2 == 0 else (b, a, c))
                face_run.append(run_index)
        else:
            for i in range(0, len(run_indices) - 2, 3):
                faces.append(tuple(run_indices[i:i + 3]))
                face_run.append(run_index)

    result.update({
        "vertex_count": vertex_count, "index_count": index_count, "vertices": vertices, "uv_map_1": uv_1, "uv_map_2": uv_2,
        "normals": normals, "tangents": tangents, "bitangents": bitangents, "colors": colors, "indices": indices,
        "faces": faces, "face_run": face_run, "runs": runs,
    })
    return result

class MSH:
    """MSH static mesh. `*.MSH` files from Angel of Darkness Remastered."""

    def __init__(self, file_path: str, verbose: bool = True):
        """Parse `file_path`. `verbose` False keeps the console quiet (a level reads hundreds of these)."""
        super().__init__()

        self.model_file: str = file_path
        """Path to the model file."""

        self.verbose: bool = verbose
        """Does parsing print to the console?"""

        self.mesh_data: list[dict] = []
        """Master list of all mesh data (a list of one, to match the other parsers)."""

        self.parse_model_file()

    # ======================================================================================

    def log(self, message: str) -> None:
        if self.verbose: print(message)

    def parse_model_file(self):
        """Walk the file in the order MSH.bt lays it out."""
        self.log("Parsing model data...\n")

        with open(self.model_file, "rb") as model_file: data = model_file.read()

        chunk = read_msh_geometry(data)
        if chunk["version"] != MSH_VERSION: self.log(f"WARNING: Version {chunk['version']}; The game only loads version {MSH_VERSION}.")

        self.log(f"Version: {chunk['version']}")
        self.log("\nInterpreting Mesh 1 of 1...")
        self.log(f"    Vertex Count: {chunk['vertex_count']}")
        self.log(f"    Index Count: {chunk['index_count']}")
        self.log(f"    Run Count: {len(chunk['runs'])}")
        for i, run in enumerate(chunk["runs"]):
            self.log(f"      Run {i + 1}: (Material: {run['imaterial']} | Indices: {run['index_start']} - {run['index_start'] + run['index_count']} | Vertices: {run['vertex_min']} - {run['vertex_max']})")

        self.mesh_data = [chunk]
        self.log("\nMODEL PARSING COMPLETE!")
