# ===========================================================================================================================================
#   TR: ANGEL OF DARKNESS - SHARED FORMAT LAYER
#       Constants, Name Hashing, Bone Hierarchy Decoding, The Quantizers and the file layout rules that CHR, MAP and TMT all use.
#       Everything in here is pure Python so it's not strictly using anything from the bpy module.
# ===========================================================================================================================================

import os
from .aod_names import AOD_NAMES

# =================
# FORMAT CONSTANTS
# =================

AOD_POSITION_SCALE = 2048.0
"""Positions are int16 fractions of this radius around their bone anchor: world = (short / 32768) * 2048 + anchor. Roughly +/-2048 units of reach per bone."""

AOD_BONE_STRIDE = 448
"""Bytes per skeleton bone entry (See CHR.bt: flags + name[64] + 3 ints + 4 matrices + collide sphere + physics + parent + 72 reserved)."""

AOD_BONE_NAME_LEN = 64
"""Maximum length for a bone's name in the skeleton."""

AOD_BONE_BIND_TRANSLATION_OFFSET = 80 + 48
"""Offset inside a bone entry of the bind-pose translation (row 3, xyz of bindPose)."""

AOD_WEIGHTED_VERTEX_SIZE = 38
"""A weighted (skin block) vertex: 2 x VEC3SS + 6 x VEC3SB + short + 2 bytes + VEC2SS."""

AOD_RIGGED_VERTEX_SIZE = 19
"""A rigged (single-bone block) vertex: VEC3SS + 3 x VEC3SB + VEC2SS."""

AOD_BLOCK_ATTACHED = 0x4
"""Rigged block flag: the block follows attachment node `anim_bone` (CHR.attachments; matrix slot bone count + node) instead of skeleton
bone `index_bone`, and its positions are model space (no bone anchor). Lara's eyes, Kurtis's bag and spheres, SD Lara's shotgun."""

AOD_TEXTURE_ALIGN = 16
"""The material/texture section starts on a 16-byte boundary in every shipped file."""

AOD_NO_TEXTURE = 0xFFFFFFFF
"""Sentinel in a material's indexTextures list (Written as -1)."""

AOD_DEFAULT_MAT_FLAGS = 0x2C
"""Most common textureFlags value in the shipped materials; Used only when a brand new material has no reference to inherit flags from."""

AOD_MAP_ENTRY_SIZE = 16
"""Maximum size for a single texture entry inside a MAP file."""

AOD_MAP_NAME_LEN    = 15
"""MAP entries are a fixed 16-byte field so a name gets 15 characters plus a terminator."""

AOD_TMT_MAGIC       = b"MPHB"
AOD_TMT_HEADER_SIZE = 32
AOD_TMT_UNKNOWN     = 0x18
"""The uint32 the engine always writes at offset 0x18 of the TMT header. It;s meaning is still unknown so it's written as-is.
(TMT.bt reads the same DWORD as 0x18000000 which is the same four bytes viewed in Big Endian; Don't "fix" one to match the other without re-checking a shipped file)."""

AOD_MAX_RUN_TRIS = 8800
"""Cap on real triangles per strip run. The original skin caps runs near this (It's largest primitiveCount is 8810) and it keeps faceCount + degenerates under the 16-bit ceiling."""

AOD_INDEX_CEILING = 0xFFFF
"""indicesStart is read as an unsigned 16-bit value by the game (The original skin block's indicesStart reaches 58,582). It's also the vertex index ceiling."""

AOD_RUN_MAX_INDICES = 0x7FFF
"""faceCount (a run's index count) is read by the game as a SIGNED short and then compared against an unsigned 16-bit loop counter: 32768+ sign-extends to 0xFFFF8000+ and the loop never ends so the loading screen hangs which means that 32767 is the real ceiling."""

AOD_MATERIAL_MAX_TEXTURES = 4
"""The game's material record is {flags, texture count, texture indices[4]} and it copies textureCount indices into it unchecked.
A fifth index overwrites the next material and the last material overruns its heap block. Shipped files always use [_D, _S, _N, -1]"""

# -- HD TEXTURE TILES ------------------------------------------------------------------------
# One OpenGL texture array holds every HD texture of the current zone, and a 768-entry name table holds their names. Layer 0 is TEX\WHITE.DDS.
# Each new tile loads TEX\<name>.DDS into layer (count + 1) with no bounds check then it's name goes in table[count]. Tile #768 writes past the table into the WAD reader's state, which crashes the next WAD read. That's the "custom textures crash on load" bug.

AOD_HD_TILE_LAYERS = 768
"""Depth of the HD texture array and size of the tile name table."""

AOD_HD_TILE_USABLE = AOD_HD_TILE_LAYERS - 1
"""Unique HD texture names a zone can hold (layer 0 is WHITE). Rooms also pack tiles into 9 bits + a 256 window flag, which tops out at 767 too."""

AOD_HD_TILE_SIZE = 512
"""Every HD .DDS must be exactly this wide and tall; The game rejects any other size (The slot falls back to DEF_D / DEF_N / DEF_S)."""

AOD_HD_TILE_MIPS = 6
"""Mips uploaded per HD texture (512 -> 16). The header's mipMapCount must be <= 6 and the file must contain all 6."""

AOD_HD_TILE_DXGI_FORMAT = 98
"""DXGI_FORMAT_BC7_UNORM. The parser also accepts BC1 (71), BC3 (74) and RGBA8 (28) but uploads them into the BC7 array as-is which renders garbage."""

AOD_HD_PRELOADED_MAPS = ("WEAPONS", "LARA_HD", "LARAC1_HD", "LARAC2_HD", "LARAD_HD", "LARAS_HD", "LARACL_HD", "LARAD_BETA_HD", "KURTIS_HD")
"""The AREA .MAPs the game preloads once at boot, in this order. Their tiles stay resident in every zone."""

AOD_HD_WEAPON_SKIPPED = (range(168, 207), range(234, 243))
"""WEAPONS.MAP entries the preload skips (and that zones only add on levels 24, 25 and 27)."""

AOD_HD_MIN_PRELOADED = 257
"""The preloaded tile count is max(257, preloaded count): Zone tiles never start below 258."""

AOD_HD_DEFAULT_TILES = 4
"""DEF_D, DEF_L, DEF_N, DEF_S: Re-added on every zone load."""

class AoDFaceType:
    """Primitive type values (A run's type)."""
    POINT_LIST     = 0x1
    LINE_LIST      = 0x2
    LINE_STRIP     = 0x3
    TRIANGLE_LIST  = 0x4
    TRIANGLE_STRIP = 0x5
    TRIANGLE_FAN   = 0x6

# ====================
# NAME HASHING METHOD
# ====================
# CREDIT: Nakamichi680's TRAODAE research (GPLv3) - GetHashValue.cpp.
# https://github.com/Nakamichi680/TRAODAE
# Matches the remaster which also hashes the upper-cased name to look up GMX entries.

def to_signed_32(value: int) -> int:
    """Coerce an int into signed 32-bit two's-complement range."""
    value &= 0xFFFFFFFF
    return value - 0x100000000 if (value & 0x80000000) else value

def get_hash_value(name: str) -> int:
    """The engine's name hash: Bone IDs, rigged-submesh mesh IDs, TMT hashes and GMX file entries.
        h = len; step = (len >> 6) + 1
        for i, remaining = 0, len; remaining > 0; i++, remaining -= step:
            h = (((int)h >> 2) + 32 * h + (unsigned char)name[i]) ^ h

    The step only matters for names of 64+ characters and even then the bytes are read consecutively (Only the loop count shrinks).
    The byte is unsigned in the PC remaster (Nakamichi680's code used a signed char which isdentical for plain ASCII names).
    Case is hashed as given: Bone names are stored upper-case; GMX lookups upper-case first (Use aod_wad_hash).
    Returned UNSIGNED so it drops straight into a uint32 field."""
    encoded   = name.encode("latin-1", "replace")
    remaining = len(encoded)
    value     = remaining
    stride    = (remaining >> 6) + 1
    index     = 0

    while remaining > 0:
        value = to_signed_32(value ^ to_signed_32((to_signed_32(value) >> 2) + to_signed_32(32 * value) + encoded[index]))
        remaining -= stride
        index += 1

    return value & 0xFFFFFFFF

def aod_wad_hash(file_name: str) -> int:
    """The hash a .GMX entry is stored under: The game upper-cases the name before hashing it (Example: 'cop_a.chr' -> hash('COP_A.CHR'))."""
    return get_hash_value(file_name.upper())

def aod_object_hash(obj, prefix: str) -> int:
    """A CHR block's hash for an object. While the object still has the name the importer gave it (`.001` duplicate suffixes ignored),
    its `aod_hash` property is reused as is; once it's renamed, the new name decides (parse_aod_hash_from_name), so renaming a custom mesh
    to `Mesh_LARA_FACE` makes it the LARA_FACE block."""
    value = obj.get("aod_hash") if hasattr(obj, "get") else None
    if value:
        try: stored = int(str(value), 16)
        except ValueError: stored = None
        if stored is not None and obj.name.split(".")[0] == aod_block_object_name(prefix, stored): return stored
    return parse_aod_hash_from_name(obj.name, prefix)

def aod_block_object_name(prefix: str, value: int) -> str:
    """`Mesh_<NAME>` / `Skin_<NAME>` when the hash's name is known (AOD_NAMES), else `Mesh_<HEX>` / `Skin_<HEX>`."""
    name = AOD_NAMES.get(value)
    return f"{prefix}{name}" if name else f"{prefix}{value:X}"

def parse_aod_hash_from_name(name: str, prefix: str) -> int:
    """Skin_DA3B7E7B / Mesh_1A2B3C4D / Mesh_LARA_FACE -> the hash the importer encoded in the name. A known name wins over hex (FACE,
    BEEF and ADD read as hex too), then hex, then the hash of the remainder (a renamed object)."""
    stem = name.split(".")[0]

    if stem.upper().startswith(prefix.upper()):
        remainder = stem[len(prefix):]
        named = get_hash_value(remainder)
        if AOD_NAMES.get(named) == remainder: return named
        try: return int(remainder, 16)
        except ValueError: return named

    return get_hash_value(stem)

# ===================
# SKELETON HIERARCHY
# ===================
# CREDIT: Nakamichi680's TRAODAE research first decoded these flags as a table of whole flag values; the replay below is the game's own
# (bits 0-1 only), which also covers flag combinations the table didn't list and fixes the hierarchy of 10 shipped characters.

def compute_aod_bone_parents(hierarchy_flags: list[int]) -> list[int]:
    """Parent index for every bone in bone order (the root's is 0). The bones are stored depth first and the game replays the hierarchy
    from bits 0-1 of each bone's flags: a bone's parent is the bone before it, unless it pops (2), which takes the parent saved by the
    last push instead; a push (1) saves the bone's parent for a later sibling."""
    saved, parents = [], []
    for i, flags in enumerate(hierarchy_flags):
        if i == 0:
            parents.append(0)
            continue
        parent = i - 1
        if flags & 2: parent = saved.pop() if saved else 0
        if flags & 1: saved.append(parent)
        parents.append(parent)
    return parents

def compute_aod_stack_flags(parents: list[int]) -> list[int]:
    """The inverse of compute_aod_bone_parents: push / pop bits for bones (or attachment nodes) in depth-first order. Pop when the parent
    isn't the entry before, push when the parent has another child further on."""
    flags = []
    for i, parent in enumerate(parents):
        bits = 2 if i and parent != i - 1 else 0
        if i and parent in parents[i + 1:]: bits |= 1
        flags.append(bits)
    return flags

def compute_aod_abs_translations(local_translations: list, parents: list[int]) -> list[tuple]:
    """Accumulate the per-bone bind translations down the hierarchy into absolute positions.

    This is the anchor space: The importer places geometry against these and the exporter quantizes against them so both sides must derive them the same way."""
    absolute: list[tuple] = []

    for i, local in enumerate(local_translations):
        parent = parents[i] if i < len(parents) else 0

        if i != 0 and 0 <= parent < len(absolute):
            base = absolute[parent]
            absolute.append((base[0] + local[0], base[1] + local[1], base[2] + local[2]))
        else: absolute.append(tuple(local))

    return absolute

# =========================================================================================================================================
# VERTEX QUANTIZERS
# Each of these is the exact inverse of what aod_chr.py reads back so a round trip is lossless to the precision the format actually stores.
# =========================================================================================================================================

def clamp(value, low, high):
    """Plain clamp; Spelled out because these encoders are where silent wraparound hurts."""
    return low if value < low else high if value > high else value

def pack_snorm_byte(component: float) -> int:
    """Unit vector component -> signed byte. Import does sbyte / 127 so multiply by 127.
    Never -128: -128/127 reads back past unit length and can flip a knife-edge normal."""
    return clamp(int(round(component * 127.0)), -127, 127)

def unpack_snorm_byte(raw: int) -> float:
    """Signed byte -> unit vector component."""
    return raw / 127.0

def wrap_int16(quantised: int) -> int:
    """Wrap an int into signed-16-bit range. Used for UVs so tiling coordinates (>1 or <0) wrap under GL_REPEAT semantics instead of clamping to a seam."""
    quantised &= 0xFFFF
    return quantised - 0x10000 if (quantised & 0x8000) else quantised

def pack_aod_position(world_component: float, anchor_component: float) -> tuple[int, bool]:
    """One position component -> (int16, overflowed). Inverse of the import formula:
        world = (short / 32768) * 2048 + anchor   =>   short = (world - anchor) / 2048 * 32768

    Overflow is effectively impossible for a character mesh (It needs to sit 2048 units away from its bone) but it's reported rather than silently wrapped."""
    local = (world_component - anchor_component) / AOD_POSITION_SCALE
    quantised = int(round(local * 32768.0))
    return clamp(quantised, -32768, 32767), (quantised > 32767 or quantised < -32768)

def unpack_aod_position(raw: int) -> float:
    """int16 -> bone-local offset in Blender units (the anchor is added by the caller)."""
    return (raw / 32768.0) * AOD_POSITION_SCALE

def pack_aod_uv(u: float, v: float) -> tuple[int, int]:
    """Blender UV -> (int16, int16). Import divides by 32768 and flips V, so flip V back."""
    return wrap_int16(int(round(u * 32768.0))), wrap_int16(int(round((1.0 - v) * 32768.0)))

def unpack_aod_uv(raw_u: int, raw_v: int) -> tuple[float, float]:
    """(int16, int16) -> Blender UV, V flipped (AoD's V axis runs top-down)."""
    return (raw_u / 32768.0, 1.0 - (raw_v / 32768.0))

def pack_aod_weight(weight: float) -> int:
    """Primary bone weight (0..1) -> signed short. Import does `short / 32768`. Clamped to 32767
    A true 1.0 would need 32768 and overflow but a fully-weighted vertex belongs in a rigged block anyway so landing on 0.99997 is a harmless safety net."""
    return clamp(int(round(weight * 32768.0)), 0, 32767)

# =====================
# FILE LAYOUT / PATHS
# =====================
# The remaster splits a character across three trees:
#     Game/DATA/CHAR/<name>.CHR: Geometry + Skeleton + Materials
#     Game/AREA/<name>.MAP     : The texture name list the engine actually reads
#     Game/TEX/<name>.DDS      : The textures themselves

# Getting the MAP location wrong is silently fatal; The engine keeps using the original AREA list and any material pointing past the end of it reads out of bounds during level load.
# The original game embedded its textures in the CHR and kept a sibling .MAP instead.

def aod_game_root(chr_path: str) -> str:
    """`Game/DATA/CHAR/<name>.CHR` -> `Game/`."""
    return os.path.dirname(os.path.dirname(os.path.dirname(chr_path)))

def aod_area_map_path(chr_path: str) -> str:
    """Where a remaster keeps this model's texture list."""
    base = os.path.splitext(os.path.basename(chr_path))[0]
    return os.path.join(aod_game_root(chr_path), "AREA", f"{base}.MAP")

def aod_texture_dir(chr_path: str) -> str:
    """Where a remaster keeps the .DDS files named by the .MAP."""
    return os.path.join(aod_game_root(chr_path), "TEX")

def aod_sibling_map_path(chr_path: str) -> str:
    """The original game's convention: a .MAP right next to the .CHR."""
    return os.path.splitext(chr_path)[0] + ".MAP"

def resolve_aod_map_path(chr_path: str) -> str:
    """The .MAP that belongs to a .CHR, preferring the remaster's AREA copy and falling back to the sibling.
    Returns the sibling path even when nothing exists so callers can report a concrete path in their error message. """
    area = aod_area_map_path(chr_path)
    if os.path.exists(area): return area
    return aod_sibling_map_path(chr_path)

def resolve_aod_output_map_paths(chr_path: str) -> list[str]:
    """Every .MAP an export should write: the AREA copy when the output lands inside a real game tree (That's the one the engine reads) plus a sibling copy so a user who exported to a scratch folder still has something to install by hand."""
    base     = os.path.splitext(os.path.basename(chr_path))[0]
    sibling  = aod_sibling_map_path(chr_path)
    area_dir = os.path.join(aod_game_root(chr_path), "AREA")
    paths    = []

    if os.path.isdir(area_dir): paths.append(os.path.join(area_dir, f"{base}.MAP"))
    if sibling not in paths: paths.append(sibling)

    return paths

def normalize_aod_texture_name(raw: str) -> str | None:
    """Blender image name or filepath -> the MAP's naming convention: uppercase, no directory, no file extension, no Blender `.001` dedup suffix, 15 characters max.

    The dedup suffix is the one that bites: Re-importing a model yields images like LARA_BODY_D.001 and without stripping it the exporter treats that as a new texture, Appends it to the seeded MAP and the MAP (Plus the embedded stub list which must hold exactly one entry per MAP name) grows past what the engine expects."""
    if not raw: return None

    name = os.path.basename(raw)

    # A '.001' can sit before OR instead of the extension, hence two passes.
    for _ in range(2):
        root, ext = os.path.splitext(name)
        if len(ext) == 4 and ext[1:].isdigit(): name = root
        else: break

    name = os.path.splitext(name)[0]
    return name.upper()[:AOD_MAP_NAME_LEN] or None

# ===========================================================================================================================================
