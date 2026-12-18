# ==========================================================================================
#   BIGFILE PARSER
#       Legacy of Kain: Soul Reaver I-II Remastered (`1\BIGFILE.DAT`, `2\BIGFILE.DAT`) and
#       Defiance Remastered (`bigfile.x64.dat` = the original data, `bigfilehd.dat` = the
#       remaster's assets) archives, and the game file sources. Template: BIGFILE.bt.
#
#       Names are hashes (name_hash() picks the game's function). Soul Reaver's texture
#       archives (TEXTURES.BIG, MOVIES.BIG, BONUS.BIG) hold 256x256 texture pages
#       (TextureArchives).
#
#       GameFiles is how every LoK importer reads: the file picked in the browser is either
#       a LOOSE file (an extracted tree that keeps the games' paths) or a BIGFILE plus a
#       name, and everything else the import needs (an area's objects, the .vrm beside a
#       .drm, objectlist.txt, TEXTURES.BIG, the remaster's HD textures) is looked up the
#       same way it was opened.
#
#       This module imports nothing from Blender.
# ==========================================================================================

import os
from ..io import Reader, ReadError, decode_a1r5g5b5

SR1, SR2, DEFIANCE = "SR1", "SR2", "Defiance"

SR1_HASH_EXTENSIONS = ("pcm", "crm", "tim", "smp", "snd", "smf", "snf")
"""Soul Reaver's hashed extensions: An extension's index goes in the hash's low 3 bits (unknown extensions -> 0, extension kept in the sum)."""

SR2_HASH_EXTENSIONS = ("drm", "vrm", "raw", "mus", "sam", "smf", "snf", "str")
"""Soul Reaver 2's hashed extensions (index -> the hash's low 3 bits)."""

BUILD_DIR = "PCEnglish\\"
"""The build folder ("PC" + language); SR2 and Defiance objects and units are <dir><name>.drm / .vrm."""

DEFIANCE_OBJECT_LIST = "\\SR3\\PCEnglish\\objectlist.txt"

SR1_PAGE_SIZE = 256
SR1_PAGE_BYTES = SR1_PAGE_SIZE * SR1_PAGE_SIZE * 2

SR1_ARCHIVES = ("TEXTURES.BIG", "MOVIES.BIG", "BONUS.BIG")
"""In the game's lookup order: a page id past an archive's count continues in the next one, minus 2."""

SR1_HD_PAGES = 6000

GAME_ARCHIVES = {SR1: ("BIGFILE.DAT",), SR2: ("BIGFILE.DAT",), DEFIANCE: ("bigfile.x64.dat",)}

# ------------------------------------------------------------------------------------------
# NAME HASHES
# ------------------------------------------------------------------------------------------

def crc32_mpeg2(text: str) -> int:
    """CRC-32 (poly 0x04C11DB7, MSB first, init and final xor 0xFFFFFFFF) of the lower-cased name: Defiance's bigfile hash."""
    crc = 0xFFFFFFFF
    for byte in text.lower().encode("latin-1"):
        crc ^= byte << 24
        for _ in range(8): crc = ((crc << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if crc & 0x80000000 else (crc << 1) & 0xFFFFFFFF
    return crc ^ 0xFFFFFFFF


def sr1_hash_name(path: str) -> int:
    """Soul Reaver's name hash: over the name from the end (minus a known 4-char extension), skipping backslashes, letters upper-cased,
    every char minus 26 (signed byte): sum, xor of char * position, count -> ext | 8 * (xor | (sum | count << 12) << 12)."""
    data = path.encode("latin-1")
    end = len(data) - 1
    extension = 0
    dot = data.find(b".")
    if dot >= 0:
        ext = data[dot + 1:].decode("latin-1").lower()
        if ext in SR1_HASH_EXTENSIONS:
            extension = SR1_HASH_EXTENSIONS.index(ext)
            end -= 4
    total = xor = count = 0
    for i in range(end, -1, -1):
        c = data[i]
        if c == 0x5C: continue
        if 0x61 <= c <= 0x7A: c &= 0xDF
        c = ((c - 26) + 128) % 256 - 128 # signed char
        total += c
        xor ^= count * c
        count += 1
    return (extension | 8 * (xor | ((total | (count << 12)) << 12))) & 0xFFFFFFFF

def sr1_sig_letters(path: str) -> int:
    """Soul Reaver's signature letters: the four characters before the first '.', upper-cased, packed little-endian (0xCAFFEEAD when < 4).
    Tells apart the two SR1 files whose names hash the same."""
    stem = path.split(".")[0]
    if len(stem) < 4: return 0xCAFFEEAD
    return Reader(stem[-4:].upper().encode("latin-1")).uint32()


def sr2_hash_name(path: str) -> int:
    """Soul Reaver 2's name hash: from the end of the name (minus a known extension), letters upper-cased, (char - 26) shifted by 3, 10, 17,
    24 in turn and XORed; OR the extension index. Backslashes count."""
    data = path.encode("latin-1")
    end = len(data) - 1
    extension = 0
    dot = data.find(b".")
    if dot >= 0:
        ext = data[dot + 1:].decode("latin-1").lower()
        if ext in SR2_HASH_EXTENSIONS:
            extension = SR2_HASH_EXTENSIONS.index(ext)
            end -= 4
    value, step = 0, 0
    for i in range(end, -1, -1):
        c = data[i]
        if 0x61 <= c <= 0x7A: c &= 0xDF
        c = (c if c < 128 else c - 256) - 26
        value ^= (c << (7 * step + 3)) & 0xFFFFFFFF
        step = step + 1 if step < 3 else 0
    return (value | extension) & 0xFFFFFFFF

# ------------------------------------------------------------------------------------------
# GAME PATHS
# ------------------------------------------------------------------------------------------


def sr1_object_path(name: str) -> str: return f"\\kain2\\object\\{name}\\{name}.pcm"
def sr1_area_path(unit: str) -> str: return f"\\kain2\\area\\{unit.rstrip('0123456789')}\\bin\\{unit}.pcm"
def drm_path(name: str, defiance: bool) -> str: return f"{BUILD_DIR}{name}.{'x64.' if defiance else ''}drm"
def vrm_path(name: str, defiance: bool) -> str: return f"{BUILD_DIR}{name}.{'x64.' if defiance else ''}vrm"

# ------------------------------------------------------------------------------------------
# BIGFILE
# ------------------------------------------------------------------------------------------

class Bigfile:
    """A BIGFILE directory. `game` is detected from the layout unless given. Entries: hash -> [(offset, size, sig)] (SR1 can hold two
    files under one hash, told apart by sig)."""

    def __init__(self, path: str, game: str | None = None):
        self.path = path
        self.file = open(path, "rb")
        size = os.path.getsize(path)
        count = Reader(self.file.read(4)).uint32()
        self.game = game or self.detect(count, size)
        self.entries: dict[int, list[tuple[int, int, int]]] = {}
        self.file.seek(4)
        if self.game == SR1:
            for name_hash, length, offset, sig in Reader(self.file.read(16 * count)).read_array("4I", count):
                self.entries.setdefault(name_hash, []).append((offset, length, sig))
        else:
            hashes = Reader(self.file.read(4 * count)).read(f"{count}I")
            table = Reader(self.file.read((12 if self.game == SR2 else 24) * count))
            for name_hash in hashes:
                if self.game == SR2: length, offset = table.read("IQ")
                else:
                    length, offset, compressed = table.read("3Q")
                    if compressed: raise ValueError(f"{os.path.basename(path)}: compressed entries aren't supported")
                self.entries.setdefault(name_hash, []).append((offset, length, 0))

    def detect(self, count: int, size: int) -> str:
        """Try each layout on the first 32 entries: every (offset, size) must land past the directory and inside the file (Defiance's
        u64 fields also have zero high dwords and a zero compressed size)."""
        n = min(count, 32)
        def fits(pairs, directory_end): return all(directory_end <= o and o + l <= size for o, l in pairs)
        self.file.seek(4 + 4 * count)
        table = Reader(self.file.read(24 * n))
        if table.length == 24 * n:
            rows = table.read_array("3Q", n)
            if all(c == 0 for _, _, c in rows) and fits([(o, l) for l, o, _ in rows], 4 + 28 * count): return DEFIANCE
        rows = table.seek(0).read_array("IQ", n)
        if fits([(o, l) for l, o in rows], 4 + 16 * count): return SR2
        self.file.seek(4)
        rows = Reader(self.file.read(16 * n)).read_array("4I", n)
        if fits([(o, l) for _, l, o, _ in rows], 4 + 16 * count): return SR1
        raise ValueError(f"{os.path.basename(self.path)}: unrecognised BIGFILE layout")

    def name_hash(self, name: str) -> int:
        if self.game == DEFIANCE: return crc32_mpeg2(name)
        if self.game == SR2: return sr2_hash_name(name)
        return sr1_hash_name(name)

    def read_hash(self, name_hash: int, sig: int | None = None) -> bytes | None:
        entries = self.entries.get(name_hash)
        if not entries: return None
        offset, length, _ = next((e for e in entries if sig is None or e[2] == sig), entries[0])
        self.file.seek(offset)
        return self.file.read(length)

    def read(self, name: str) -> bytes | None: return self.read_hash(self.name_hash(name), sr1_sig_letters(name) if self.game == SR1 else None)

    def __contains__(self, name: str) -> bool: return self.name_hash(name) in self.entries

    def close(self): self.file.close()

def is_bigfile(path: str) -> bool: return os.path.basename(path).lower() in ("bigfile.dat", "bigfile.x64.dat", "bigfilehd.dat")

# ------------------------------------------------------------------------------------------
# SOUL REAVER TEXTURE ARCHIVES (.BIG)
# ------------------------------------------------------------------------------------------


class BigTextures:
    """One .BIG texture archive (any of them: TEXTURES.BIG, MOVIES.BIG, BONUS.BIG, E3.BIG)."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f: self.version, self.count = Reader(f.read(4)).vec2us()

    def page_raw(self, page: int) -> bytes | None:
        if not 0 <= page < self.count: return None
        with open(self.path, "rb") as f:
            f.seek(4096 + page * SR1_PAGE_BYTES)
            raw = f.read(SR1_PAGE_BYTES)
        return raw if len(raw) == SR1_PAGE_BYTES else None

class SR1Textures:
    """Soul Reaver's texture pages across the game folder's .BIG archives, decoded to 256x256 RGBA bytes (top row first)."""

    def __init__(self, game_dir: str):
        self.archives = []
        for name in SR1_ARCHIVES:
            path = find_case_insensitive(game_dir, name) if game_dir else None
            if path: self.archives.append(BigTextures(path))
        self.cache = {}

    def locate(self, page: int) -> tuple[int, int] | None:
        """(archive index, page within it) for a page id."""
        for index, archive in enumerate(self.archives):
            if page < archive.count: return index, page
            page += 2 - archive.count
        return None

    def page_rgba(self, page: int) -> bytes | None:
        if page not in self.cache:
            where = self.locate(page)
            raw = self.archives[where[0]].page_raw(where[1]) if where else None
            self.cache[page] = decode_a1r5g5b5(raw) if raw else None
        return self.cache[page]

# ------------------------------------------------------------------------------------------
# REMASTER TEXTURE MAPS
# ------------------------------------------------------------------------------------------
# Soul Reaver:
#   AREA\TEX_HD.MAP = int[6000][16]: per TERRAIN page (TEXTURES.BIG ids, MOVIES.BIG + 2000, BONUS.BIG + 4000), one HD tile per 64x64
#   cell of the page, cell k = 4 * (u >> 6) + (v >> 6). Value t (-1 none): t < 32000 -> TEX\<t/16>_<t%16>.DDS, < 64000 -> TEX\M\...,
#   else TEX\B\... (t minus 32000 / 64000). A face (always inside one cell: 98% span 62x62 texels) draws the tile of the cell holding
#   (umin + 8, vmin + 8), its UV box stretched over the whole tile. Pages listed in AREA\TILED.TXT tile across cells instead.
# Soul Reaver 2: AREA\TEX_HD.MAP = u16 offsets[4096] (0 = none) into the file, each a
#   C-string: image id i (tpageid & 0x1FFF) is drawn with TEX\<name>.DDS, same UVs.
# Defiance: tex.map in bigfilehd.dat = u32 count, char name[48][count] ("<base>_<id>.tga", index = image
#   id): the image is drawn with tex_hd/<base>_<id>.dds from bigfilehd.dat, same UVs.


def read_sr1_tex_hd_map(data: bytes) -> list[int]: return list(Reader(data).read(f"{SR1_HD_PAGES * 16}i"))

def sr1_hd_tile_name(value: int) -> str:
    """A TEX_HD.MAP value -> its DDS path under TEX\\ (without the extension)."""
    prefix = "B\\" if value >= 64000 else "M\\" if value >= 32000 else ""
    value %= 32000
    return f"{prefix}{value // 16}_{value % 16}"

def read_sr1_tiled_pages(text: bytes) -> set[int]:
    """AREA\\TILED.TXT: page numbers ('@' marks seam fixing, '//' comments)."""
    pages = set()
    for line in text.decode("latin-1").splitlines():
        line = line.split("//")[0].strip().lstrip("@")
        if line.isdigit(): pages.add(int(line))
    return pages

def read_sr2_tex_hd_map(data: bytes) -> dict[int, str]:
    reader = Reader(data)
    offsets = reader.read("4096H")
    return {i: reader.seek(o).read_null_terminated_string("latin-1") for i, o in enumerate(offsets) if o and o < len(data)}

def read_defiance_tex_map(data: bytes) -> dict[int, str]:
    reader = Reader(data)
    names = {}
    for i in range(reader.uint32()):
        name = reader.read_fixed_string(48)
        if name: names[i] = name.rsplit(".", 1)[0]
    return names

# ------------------------------------------------------------------------------------------
# LOOSE FILES
# ------------------------------------------------------------------------------------------

def find_case_insensitive(folder: str, *parts: str) -> str | None:
    """`folder`/parts... matched case-insensitively (extracted trees keep the games' mixed case). A part may hold backslashes."""
    current = folder
    for part in (p for chunk in parts for p in chunk.replace("/", "\\").split("\\") if p):
        if not current or not os.path.isdir(current): return None
        match = next((entry for entry in os.listdir(current) if entry.lower() == part.lower()), None)
        if match is None: return None
        current = os.path.join(current, match)
    return current

def walk_up(path: str, test) -> str | None:
    """First folder at or above `path` for which test(folder) is true."""
    folder = os.path.dirname(os.path.abspath(path))
    while True:
        if test(folder): return folder
        parent = os.path.dirname(folder)
        if parent == folder: return None
        folder = parent

def read_file(path: str | None) -> bytes | None:
    if not path or not os.path.isfile(path): return None
    with open(path, "rb") as f: return f.read()

# ------------------------------------------------------------------------------------------
# GAME FILE SOURCE
# ------------------------------------------------------------------------------------------


class GameFiles:
    """Reads a LoK game's ORIGINAL files by their game path, from wherever the import started:

        archive mode   the picked file is a BIGFILE: every path is hashed and read from it
        loose mode     the picked file sits in an extracted tree: paths are resolved under the tree's root (the folder holding
                       kain2\\ for Soul Reaver, PCEnglish\\ for SR2 / Defiance), case-insensitively; a file not in the tree falls back
                       to the game's own BIGFILE when the tree lives under the install

    `game_dir` is the remaster's install folder (TEXTURES.BIG, TEX\\, AREA\\, bigfilehd.dat), found by walking up.

    Soul Reaver Remastered reads loose files before its BIGFILE:
    the install's `1\\AREA\\<area>\\BIN\\<unit>.PCM` and `1\\OBJECT\\<name>\\<name>.PCM` (= the game path minus `\\kain2\\`) patch
    units (city4) and add ones BIGFILE.DAT doesn't have (the lair* units, aluka13, ...). Order of a read: the picked extracted tree
    (loose mode), then those install files, then the archive."""

    def __init__(self, picked: str, game: str | None = None):
        self.picked = os.path.abspath(picked)
        self.archive = Bigfile(self.picked) if is_bigfile(self.picked) else None
        self.game = self.archive.game if self.archive else game
        self.root = None
        if self.archive is None:
            marker = "kain2" if self.game == SR1 else "pcenglish"
            top = walk_up(self.picked, lambda folder: os.path.basename(folder).lower() == marker)
            self.root = os.path.dirname(top) if top else os.path.dirname(self.picked)
        self.game_dir = walk_up(self.picked, self.is_game_dir) or os.path.dirname(self.picked)
        self.fallback = None
        if self.archive is None and self.game in GAME_ARCHIVES:
            path = find_case_insensitive(self.game_dir, GAME_ARCHIVES[self.game][0])
            if path:
                try: self.fallback = Bigfile(path, self.game)
                except (OSError, ValueError, ReadError): self.fallback = None
        self.hd_archive = None

    @staticmethod
    def is_game_dir(folder: str) -> bool:
        return any(find_case_insensitive(folder, name) for name in ("BIGFILE.DAT", "bigfile.x64.dat", "TEXTURES.BIG"))

    def loose(self, game_path: str) -> str | None:
        """A game path in the extracted tree, or (flat folders of .drm / .vrm files) its file name beside the picked file."""
        if not self.root: return None
        return find_case_insensitive(self.root, game_path) or find_case_insensitive(os.path.dirname(self.picked), game_path.replace("/", "\\").split("\\")[-1])

    def install_override(self, game_path: str) -> bytes | None:
        """Soul Reaver: the install's loose copy of a game file (read before BIGFILE.DAT, see the class comment)."""
        if self.game != SR1: return None
        relative = game_path.replace("/", "\\").lstrip("\\")
        if not relative.lower().startswith("kain2\\"): return None
        return read_file(find_case_insensitive(self.game_dir, relative[6:]))

    def read(self, game_path: str) -> bytes | None:
        """A game file's bytes, or None when the source doesn't have it."""
        data = read_file(self.loose(game_path)) if self.archive is None else None
        if data is None: data = self.install_override(game_path)
        archive = self.archive or self.fallback
        if data is None and archive is not None: data = archive.read(game_path)
        return data

    def read_picked(self, name: str, path_of) -> tuple[bytes | None, str]:
        """(bytes, name) of the file being imported: the picked loose file, or `path_of(name)` from the picked BIGFILE."""
        if self.archive is None: return read_file(self.picked), os.path.basename(self.picked).split(".")[0]
        name = name.strip().lower()
        return self.read(path_of(name)), name

    # -- remaster data --------------------------------------------------------------------

    def remaster_file(self, relative: str) -> str | None:
        """A loose file of the remaster's own (TEX\\..., AREA\\...) under the install folder."""
        return find_case_insensitive(self.game_dir, relative)

    def defiance_hd(self) -> Bigfile | None:
        if self.hd_archive is None and self.game == DEFIANCE:
            path = find_case_insensitive(self.game_dir, "bigfilehd.dat")
            if path:
                try: self.hd_archive = Bigfile(path, DEFIANCE)
                except (OSError, ValueError, ReadError): self.hd_archive = None
        return self.hd_archive

    def read_defiance_hd(self, name: str) -> bytes | None:
        """A bigfilehd.dat file, preferring a loose override under mods\\ (DefianceRMLoader's layout: archive paths, lower-cased)."""
        data = read_file(find_case_insensitive(self.game_dir, "mods", name))
        if data is None:
            archive = self.defiance_hd()
            data = archive.read(name) if archive else None
        return data

    def close(self):
        for archive in (self.archive, self.fallback, self.hd_archive):
            if archive is not None: archive.close()
