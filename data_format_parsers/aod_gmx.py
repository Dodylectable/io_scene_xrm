# ==========================================================================================
#   GMX PARSER
#       Tomb Raider: Angel of Darkness Remastered levels (`DATA\MAPS\<LEVEL>.GMX`, also
#       `CUTSCENE\`). Template: GMX.bt.
#
#       A .GMX is a WAD: its entries are named by aod_wad_hash(upper-cased file name), and
#       an entry's bytes start at its offset + 2048. A level holds:
#
#         <LEVEL>.RMX    rooms + every placed node                 -> aod_rmx.py
#         <LEVEL>.Z%02d  zone modules: materials, textures,        -> aod_zone.py meshes,
#                        mesh groups, geometry, fakes
#         <LEVEL>.CLN    collision, .SCX script, .EVX event templates (not read)
#         (plus the characters and animations the level uses)
#
#       HD (remaster): a static mesh is replaced by DATA\MESHES\<ShapeHash>.MSH when it
#       exists (a few per-level "K"/"A" variants are hard-coded in the game), and ~20
#       hard-coded rooms by DATA\MESHES\<BindHash>.MSH. HD material index k >= 0 =
#       WEAPONS.MAP synthetic material k, k < 0 = zone material -k.
#
#       TRANSFORMS (row vectors; the game's matrix stack pre-multiplies):
#         object / node  v * Rx * Ry * Rz * T(pos)   -> Euler XYZ in degrees
#         group mesh     v * Rz * Ry * Rx * parent   -> Euler ZYX
#         group -4 op    v * T * Rz * Ry * Rx * parent
#       Every rotation is the standard right-handed one, so in column form the group mesh
#       matrix is parent @ Rx @ Ry @ Rz (and @ T for the -4 op).
#
#       This module imports nothing from Blender.
# ==========================================================================================

import os
from ..io import Reader
from ..aod_common import aod_wad_hash
from .aod_rmx import read_rmx
from .aod_zone import AoDZone

GMX_DATA_BASE = 2048
"""Entry offsets are relative to this."""

AOD_LEVEL_NUMBERS = {"PARIS2B": 7, "PARIS2C": 8, "PARIS3": 14, "PRAGUE2": 21, "PRAGUE3A": 23, "PRAGUE4": 24, "PRAGUE4A": 25, "PRAGUE5": 26, "PRAGUE5A": 27}
"""The game's level number for the levels whose HD replacements are special-cased. 8/21/23/24/25 are confirmed by which GMX holds the
hard-coded room hashes, 26 by PRAGUE5 holding the "A" mesh; 7/14/27 follow from the game's level order (unverified: their hashes appear in no
shipped GMX)."""

AOD_HD_ROOMS = {
    8:  {0x19787623},
    14: {0xA07C7031},
    21: {0xCDCB5FDE},
    23: {0xBDD979E5},
    24: {0x4AC1C928, 0x4AC1C934, 0x4AC1CECD, 0xBA67CC11, 0xBA67CC14, 0xBA67CC15, 0x398EDC4D, *(965664709 + bit for bit in range(58) if (0x200000408000001 >> bit) & 1)},
    25: {0x4976F9DF, 0x4976F9D8, 0xB4B0195A},
}
"""Rooms whose geometry the remaster replaces with DATA\\MESHES\\<BindHash>.MSH, per level number (unsigned BindHash)."""

# ------------------------------------------------------------------------------------------
# GMX ARCHIVE
# ------------------------------------------------------------------------------------------

class GMXArchive:
    """The WAD directory of a .GMX. Entries are looked up by file name (hashed) or hash."""

    def __init__(self, file_path: str):
        self.path = file_path
        with open(file_path, "rb") as f: self.data = f.read()

        reader = Reader(self.data)
        self.version, count = reader.read("fH")
        self.entries: dict[int, tuple[int, int]] = {}
        for name_hash, offset, size in reader.seek(8).read_array("3I", count): self.entries[name_hash] = (offset + GMX_DATA_BASE, size)

    def has(self, name: str) -> bool: return aod_wad_hash(name) in self.entries

    def read(self, name: str) -> bytes | None:
        entry = self.entries.get(aod_wad_hash(name))
        if entry is None: return None
        offset, size = entry
        return self.data[offset:offset + size]

# ------------------------------------------------------------------------------------------
# HD REPLACEMENTS
# ------------------------------------------------------------------------------------------


def aod_hd_room_file_name(bind_hash: int, level_name: str) -> str | None:
    """DATA\\MESHES name replacing a room in this level, or None when the game keeps the GMX geometry."""
    number = AOD_LEVEL_NUMBERS.get(level_name.upper())
    return f"{bind_hash & 0xFFFFFFFF}.MSH" if bind_hash & 0xFFFFFFFF in AOD_HD_ROOMS.get(number, ()) else None

def aod_hd_mesh_file_name(shape_hash: int, level_name: str, mesh_index: int) -> str:
    """The DATA\\MESHES name for static mesh `mesh_index` (level-specific variants included)."""
    number = AOD_LEVEL_NUMBERS.get(level_name.upper())
    shape_hash &= 0xFFFFFFFF
    if shape_hash == 0xB5ACBBB0 and number in (24, 25): return "3047996336K.MSH"
    if shape_hash == 0x198A86CD and number == 25: return "428508877K.MSH"
    if shape_hash == 0xA287D0DD and number == 25: return "2726809821K.MSH"
    if shape_hash == 0x0388F67E and number == 26: return "59307646A.MSH"
    if shape_hash == 0xB5582E7F and number == 7 and mesh_index == 122: return "3042396287K.MSH"
    return f"{shape_hash}.MSH"

# ------------------------------------------------------------------------------------------
# LEVEL
# ------------------------------------------------------------------------------------------

class AoDLevel:
    """A whole .GMX level: rooms + nodes (.RMX) and every zone module."""

    def __init__(self, file_path: str):
        self.path = file_path
        self.name = os.path.splitext(os.path.basename(file_path))[0].upper()
        self.archive = GMXArchive(file_path)

        rmx = self.archive.read(f"{self.name}.RMX")
        if rmx is None: raise ValueError(f"{os.path.basename(file_path)} has no {self.name}.RMX (not a level GMX?)")
        self.rmx = read_rmx(rmx)
        self.rooms = self.rmx["rooms"]

        self.zones: dict[int, AoDZone] = {}
        for z in range(100):
            data = self.archive.read(f"{self.name}.Z{z:02d}")
            if data is not None: self.zones[z] = AoDZone(data, z)

    def room_zone(self, room: dict) -> AoDZone | None:
        """The zone module holding a room's geometry (its first listed zone that has it, else any)."""
        for z in room["zones"]:
            zone = self.zones.get(z)
            if zone and room["bind_hash"] in zone.room_blobs: return zone
        return next((zone for zone in self.zones.values() if room["bind_hash"] in zone.room_blobs), None)
