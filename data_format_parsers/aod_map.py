# ==========================================================================================
#   MAP PARSER
#       Tomb Raider: Angel of Darkness Remastered texture lists (`*.MAP`). Template: MAP.bt.
#
#       Each name resolves to Game/TEX/<name>.DDS at load time, and a model's material
#       indices are slots in THIS list - so its length and order are part of the model's
#       binary contract, not a convenience. The writer is aod_handler.build_aod_map_bytes.
#
#       Also here: the engine's HD texture rules (the .DDS format check and the per-zone
#       tile budget), because both are about what a .MAP entry costs once the game loads it.
#       See the HD TEXTURE TILES block in aod_common.py for where they come from.
#
#       This module imports nothing from Blender.
# ==========================================================================================

import os, re

from ..io import Reader
from ..aod_common import (AOD_MAP_ENTRY_SIZE, AOD_HD_TILE_USABLE, AOD_HD_TILE_SIZE, AOD_HD_TILE_MIPS, AOD_HD_TILE_DXGI_FORMAT, AOD_HD_PRELOADED_MAPS, AOD_HD_WEAPON_SKIPPED, AOD_HD_MIN_PRELOADED, AOD_HD_DEFAULT_TILES, aod_wad_hash)

AOD_DDS_DXGI_NAMES = {28: "R8G8B8A8_UNORM", 71: "BC1_UNORM", 74: "BC3_UNORM", 98: "BC7_UNORM"}
"""The DXGI formats the parser recognises. Only BC7_UNORM matches the array."""

AOD_HD_DDS_FILE_SIZE = 148 + sum((AOD_HD_TILE_SIZE >> mip) ** 2 for mip in range(AOD_HD_TILE_MIPS))
"""DDS + DX10 headers, then 6 BC7 mips at 1 byte per pixel: 349,588 bytes, the size of every shipped HD texture."""

AOD_ZONE_MAP_PATTERN = re.compile(r"^(?P<level>.+)_Z(?P<zone>\d+)\.MAP$", re.IGNORECASE)

def read_aod_map_names(path: str) -> list[str] | None:
    """Read a .MAP into its list of texture names, or None if the file is missing or unreadable.

    Truncated files return the names that are actually there rather than raising: A short MAP is something the user needs to be told about, Not something that should abort an import."""
    try:
        with open(path, "rb") as map_file: blob = map_file.read()
    except OSError: return None

    if len(blob) < 4: return None

    reader = Reader(blob)
    count  = reader.uint32()
    names  = []

    for _ in range(count):
        if reader.remaining() < AOD_MAP_ENTRY_SIZE:
            print(f"  WARNING: {os.path.basename(path)} claims {count} entries but holds {len(names)}.")
            break

        raw = reader.read_fixed_string(AOD_MAP_ENTRY_SIZE, "ascii")
        names.append("".join(c for c in raw if c.isprintable()))

    return names

# ==========================================================================================
# HD .DDS FORMAT CHECK
# ==========================================================================================
# The game reads the whole file, then accepts it only when it's a DX10 DDS of exactly the HD
# texture array's size with mipMapCount <= 6. Anything it rejects leaves the slot on the DEF_*
# fallback; anything it accepts is uploaded straight into the BC7 array.


def check_aod_hd_dds(path: str) -> list[str]:
    """Why this .DDS won't work as an HD tile, as a list of short reasons. An empty list means the game will load it correctly."""
    try:
        with open(path, "rb") as dds_file: header = dds_file.read(148)
        file_size = os.path.getsize(path)
    except OSError: return ["file not found"]

    if len(header) < 128 or header[:4] != b"DDS ": return ["not a DDS file"]

    reader        = Reader(header)
    height, width = reader.seek(12).vec2ui()
    mip_count     = reader.seek(28).uint32()
    pixel_flags   = reader.seek(80).uint32()
    four_cc       = header[84:88]
    problems      = []

    if (width, height) != (AOD_HD_TILE_SIZE, AOD_HD_TILE_SIZE): problems.append(f"{width}x{height} (must be {AOD_HD_TILE_SIZE}x{AOD_HD_TILE_SIZE}; other sizes are rejected)")

    if not pixel_flags & 0x4: problems.append("uncompressed (must be BC7_UNORM in a DX10 header)")
    elif four_cc != b"DX10":
        legacy = four_cc.decode("latin-1").strip("\0 ")
        problems.append(f"legacy '{legacy}' header (rejected; save as BC7_UNORM with a DX10 header)")
    elif len(header) >= 132:
        dxgi = reader.seek(128).uint32()
        if dxgi != AOD_HD_TILE_DXGI_FORMAT: problems.append(f"{AOD_DDS_DXGI_NAMES.get(dxgi, f'DXGI format {dxgi}')} (must be BC7_UNORM; other formats load as garbage)")

    if mip_count > AOD_HD_TILE_MIPS: problems.append(f"{mip_count} mips (more than {AOD_HD_TILE_MIPS} is rejected)")
    elif max(mip_count, 1) < AOD_HD_TILE_MIPS: problems.append(f"{max(mip_count, 1)} mip(s) (the game uploads {AOD_HD_TILE_MIPS}; the missing ones render garbage at a distance)")

    if not problems and file_size < AOD_HD_DDS_FILE_SIZE: problems.append(f"truncated ({file_size} bytes, expected {AOD_HD_DDS_FILE_SIZE})")

    return problems

# ==========================================================================================
# HD TILE BUDGET
# ==========================================================================================
# Per zone, the engine holds ONE set of unique HD texture names (see aod_common.py):
#   boot preload (WEAPONS minus the skipped ranges, every Lara outfit, Kurtis) padded to 257
#   + DEF_D / DEF_L / DEF_N / DEF_S
#   + AREA\<LEVEL>_Z<n>.MAP
#   + AREA\<CHARACTER>_HD.MAP of every character loaded in the level (re-added on each zone switch)
# Over AOD_HD_TILE_USABLE (767) is the load crash. Which characters a level loads is read from its
# GMX: every OG `<NAME>.CHR` entry has an `<NAME>_HD.CHR` loaded next to it. Not every one of them
# is on screen in every zone, so the estimate is an upper bound -- vanilla PARIS1_Z0 lands a few
# tiles OVER 767 by this count, i.e. it really sits right at the limit.


def aod_game_paths(game_root: str) -> dict:
    """The folders the budget reads, under the remaster's `6` folder."""
    return {"area": os.path.join(game_root, "AREA"), "char": os.path.join(game_root, "DATA", "CHAR"), "maps": os.path.join(game_root, "DATA", "MAPS"), "tex": os.path.join(game_root, "TEX")}

def read_aod_map_cached(area_dir: str, base: str, overrides: dict | None, cache: dict) -> list[str]:
    """A .MAP's names by model/zone base name, with `overrides` (base -> names) standing in for files about to be replaced."""
    key = base.upper()
    if overrides and key in overrides: return overrides[key]
    if key not in cache: cache[key] = read_aod_map_names(os.path.join(area_dir, f"{base}.MAP")) or []
    return cache[key]

def aod_preloaded_tile_names(area_dir: str, overrides: dict | None = None, cache: dict | None = None) -> list[str]:
    """The unique names `run` preloads at boot, in load order."""
    cache = cache if cache is not None else {}
    names, seen = [], set()

    for base in AOD_HD_PRELOADED_MAPS:
        for index, name in enumerate(read_aod_map_cached(area_dir, base, overrides, cache)):
            if base == "WEAPONS" and any(index in skipped for skipped in AOD_HD_WEAPON_SKIPPED): continue
            if name not in seen:
                seen.add(name)
                names.append(name)

    return names

def read_aod_gmx_hashes(path: str) -> set[int]:
    """The entry hashes of a .GMX (only its directory is read; see GMX.bt)."""
    try:
        with open(path, "rb") as gmx_file:
            header = gmx_file.read(8)
            if len(header) < 8: return set()
            count = Reader(header).seek(4).ushort()
            table = gmx_file.read(12 * count)
    except OSError: return set()

    return {name_hash for name_hash, _offset, _size in Reader(table).read_array("3I", len(table) // 12)}

def aod_level_characters(game_root: str) -> dict[str, list[str]]:
    """Level name -> base names of the characters its GMX loads (e.g. 'PARIS1' -> ['COP_A', 'DOG', ...]). Lara and Kurtis are left out: They're preloaded."""
    paths = aod_game_paths(game_root)

    try: char_files = os.listdir(paths["char"])
    except OSError: return {}

    bases   = {re.sub(r"_HD$", "", os.path.splitext(f)[0].upper()) for f in char_files if f.upper().endswith(".CHR")}
    by_hash = {aod_wad_hash(f"{base}.CHR"): base for base in bases}
    levels  = {}

    for folder in (paths["maps"], os.path.join(paths["maps"], "CUTSCENE")):
        try: gmx_files = [f for f in os.listdir(folder) if f.upper().endswith(".GMX")]
        except OSError: continue

        for gmx in gmx_files:
            found = sorted({by_hash[h] for h in read_aod_gmx_hashes(os.path.join(folder, gmx)) if h in by_hash})
            levels[os.path.splitext(gmx)[0].upper()] = [c for c in found if not c.startswith("LARA") and c != "KURTIS"]

    return levels

def estimate_aod_tile_usage(game_root: str, overrides: dict | None = None, only_levels: set | None = None) -> list[dict]:
    """Estimated HD tile use of every zone (or the zones of `only_levels`), worst first.

    `overrides` maps a .MAP base name (e.g. 'BOAZ_HD', 'LARA_HD', 'PARIS1_Z0') to the names an export is about to write, so the estimate describes the game after the export.
    Each row: zone, level, used, headroom (AOD_HD_TILE_USABLE - used; negative = crash), characters."""
    paths     = aod_game_paths(game_root)
    overrides = {key.upper(): value for key, value in (overrides or {}).items()}
    cache     = {}

    preloaded   = aod_preloaded_tile_names(paths["area"], overrides, cache)
    base_used   = max(AOD_HD_MIN_PRELOADED, len(preloaded)) + AOD_HD_DEFAULT_TILES
    level_chars = aod_level_characters(game_root)

    try: zone_files = sorted(f for f in os.listdir(paths["area"]) if AOD_ZONE_MAP_PATTERN.match(f))
    except OSError: return []

    rows = []
    for zone_file in zone_files:
        level = AOD_ZONE_MAP_PATTERN.match(zone_file).group("level").upper()
        if only_levels is not None and level not in only_levels: continue

        resident, used = set(preloaded), base_used
        characters     = level_chars.get(level, [])
        sources        = [os.path.splitext(zone_file)[0]] + [f"{c}_HD" for c in characters]

        for source in sources:
            for name in read_aod_map_cached(paths["area"], source, overrides, cache):
                if name not in resident:
                    resident.add(name)
                    used += 1

        rows.append({"zone": os.path.splitext(zone_file)[0].upper(), "level": level, "used": used, "headroom": AOD_HD_TILE_USABLE - used, "characters": characters})

    rows.sort(key=lambda row: row["headroom"])
    return rows

def aod_levels_using_model(game_root: str, model_base: str) -> set | None:
    """Levels whose zones a model's .MAP is loaded into. None = every zone (Lara, Kurtis and anything else in the boot preload)."""
    base = model_base.upper()
    if base in AOD_HD_PRELOADED_MAPS: return None

    character = re.sub(r"_HD$", "", base)
    return {level for level, characters in aod_level_characters(game_root).items() if character in characters}
