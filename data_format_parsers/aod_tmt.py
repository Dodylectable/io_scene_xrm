# ==========================================================================================
#   TMT PARSER
#       Tomb Raider: Angel of Darkness morph targets (`*.TMT`). Template: TMT.bt.
#
#       The body is interleaved BY VERTEX, not by shape: vertex 0's base record, then vertex
#       0's record in every morph, then vertex 1, and so on. Shape 0 is absolute (position
#       in BONE-LOCAL space, unit normal, UV); shapes above it are deltas, except the UV,
#       which every shipped file repeats verbatim from the base rather than zeroing.
#
#       The linked submesh is addressed by hash, and its vertex count must match EXACTLY -
#       the runtime reads straight off the CHR block's vertex array with no bounds check.
#
#       This module imports nothing from Blender.
# ==========================================================================================

from ..io import Reader, record_size
from ..aod_common import AOD_TMT_MAGIC, AOD_TMT_HEADER_SIZE

TMT_RECORD = "8f"
"""One shape's record for one vertex: VEC3F position, VEC3F normal, VEC2F UV."""

class TMT:
    """TMT morph target set. `*.TMT` files from Angel of Darkness and its remaster."""

    def __init__(self, file_path: str):
        """Parse `file_path` into a base shape plus N delta shapes."""
        super().__init__()

        self.morph_file: str = file_path
        """Path to the morph file."""

        self.tmt_hash: int = 0
        """The file's own hash. Not derivable from the scene, so exports reuse it."""

        self.linked_submesh_hash: int = 0
        """Hash of the CHR rigged submesh these morphs drive (`Mesh_<hash>`)."""

        self.vertex_count: int = 0
        self.morph_target_count: int = 0

        self.base_mesh: dict = {"vertices": [], "normals": [], "uvs": []}
        """Absolute base shape."""

        self.morph_targets: list[dict] = []
        """One dict of delta lists per morph target."""

        self.parse_morph_file()

    # ======================================================================================

    def parse_morph_file(self):
        """Read the header, then de-interleave the body into one dict per shape."""
        print("Parsing morph data...\n")

        with open(self.morph_file, "rb") as morph_file: data = morph_file.read()

        magic = data[:4]
        if magic != AOD_TMT_MAGIC: raise ValueError(f"Not a TMT file: expected magic {AOD_TMT_MAGIC!r}, got {magic!r}")
        reader = Reader(data).seek(4)
        (header_size, unused_vertex_count, _padding, self.tmt_hash, self.linked_submesh_hash, self.morph_target_count, self.vertex_count, _unknown, _reserved) = reader.read("BHBIIIIII")

        print(f"Linked Submesh Hash: {self.linked_submesh_hash:08X}")
        print(f"Morph Target Count: {self.morph_target_count}")
        print(f"Vertex Count: {self.vertex_count}")

        # Shape 0 is the base mesh, so the stride is morphs + 1 records per vertex.
        shape_count = self.morph_target_count + 1
        expected    = AOD_TMT_HEADER_SIZE + self.vertex_count * shape_count * record_size(TMT_RECORD)

        if len(data) < expected: raise ValueError(f"TMT is truncated: header promises {expected} bytes, file holds {len(data)}.")

        shapes = [{"vertices": [], "normals": [], "uvs": []} for _ in range(shape_count)]
        reader.seek(AOD_TMT_HEADER_SIZE)

        for _ in range(self.vertex_count):
            for shape in shapes:
                shape["vertices"].append(reader.vec3f())
                shape["normals"].append(reader.vec3f())
                shape["uvs"].append(reader.vec2f())

        self.base_mesh     = shapes[0]
        self.morph_targets = shapes[1:]

        leftover = len(data) - expected
        if leftover: print(f"\nWARNING: {leftover} unconsumed byte(s) remain at the end of the file, You may have parsing errors!")
        else: print("\nRead the file entirely; No leftover bytes.")
        print("\nMORPH PARSING COMPLETE!")


def read_aod_tmt_hash(path: str) -> int | None:
    """Read just a .TMT's own header hash, or None if the file isn't a readable TMT.

    That hash is the one value an export can't derive: The linked submesh hash comes from the object name but this one is the original file's identity so a round trip reuses it."""
    try:
        with open(path, "rb") as morph_file: header = morph_file.read(16)
    except OSError: return None

    if len(header) < 16 or header[:4] != AOD_TMT_MAGIC: return None

    return Reader(header).seek(8).uint32()
