# ==========================================================================================
#   LEVEL HANDLER
#       Levels for every format except Angel of Darkness (aod_handler.py). A level is imported as up to two sets
#       you switch between with the eye icon in the Outliner:
#           <LEVEL>_HD        what the remaster draws
#           <LEVEL>_Original  the original game's data
#       each under its own root empty (game axes and units -> Blender), with the models it places kept in an
#       excluded <LEVEL>_Models library and instanced.
# ==========================================================================================

import bpy, math, os, numpy as np
from mathutils import Matrix

from ..data_format_parsers.tr_level import read_level, level_mesh, moveable_first_frame, object_texture_uvs, TR1, TR2, TR3
from ..data_format_parsers.tr_trg import read_trg
from ..data_format_parsers.tr_trx import read_trx_level, trx_level_mesh, TR4, TR5
from ..data_format_parsers.tr_trm import TRM
from ..data_format_parsers.lok_bigfile import (SR1, SR1_HD_PAGES, DEFIANCE_OBJECT_LIST, read_sr1_tex_hd_map, sr1_hd_tile_name, read_sr1_tiled_pages, read_sr2_tex_hd_map, read_defiance_tex_map, sr1_area_path, drm_path)
from ..data_format_parsers.lok_pcm import SR1Area, SR1_ANGLE_TO_RADIANS
from ..data_format_parsers.lok_drm import SR2Area, DefianceArea, read_defiance_object_names
from ..tr_names import TR_NAMES
from ..utilities import GAME_SR3, GAME_SRX, collapse_outliner_after_import, fail_import
from ..io import Reader, ReadError
from .model_handler import (build_mesh, build_material, vertex_color_light, load_image, build_trm_object, build_srm_object, LoKGame, build_lok_mesh, build_sr1_mesh, build_drm_mesh, build_lok_model_mesh, build_page_material, sr1_page_image, sr1_page_uv)
from .skeleton_handler import build_rig

TR_LEVEL_DEFAULT_SCALE = 1.0 / 1024.0
"""One floor square (1024 units) per Blender metre."""

TR_ANGLE_TO_RADIANS = math.tau / 65536.0

TRG_VERTEX_DTYPE = np.dtype([("pos", "<i2", 4), ("normal", "u1", 3), ("layer", "u1"), ("light", "u1", 3), ("u", "u1"), ("color", "u1", 3), ("v", "u1")])
"""The HD room vertex: aCoord i16x4, aNormal u8x4 (xyz - 127, w = texture layer), aLight u8x4 (rgb, w = U), aColor u8x4 (rgb, w = V)."""

FACE_MODE_BLEND = {"opaque": "OPAQUE", "alpha": "CLIP", "additive": "ADDITIVE"}

PICKUP_NAMES = ("EXAMINE", "CLOCKWORK_BEETLE", "MINE_DETECTOR", "QUEST_ITEM", "MAP", "SECRET_MAP", "CROSSBOW_BOLT", "GRENADE", "WATERSKIN", "BOTTLE", "CLOTH", "WET_CLOTH", "COSH")

TR_LEVEL_EXTENSIONS = (".PHD", ".TR2", ".TR4", ".TRC")

LARA_PART_PREFIXES = ("OUTFIT_", "HAND_", "HANDS_", "HOLSTER_")
"""Remaster ITEM models with no object of their own: outfits, hands, holsters and back weapons are drawn by swapping them onto Lara's
object for one draw each, so they skin to Lara's mesh tree (bones 0-14). Hair models skin to the hair chain instead."""

LARA_HAIR_NAMES = ("OUTFIT_HAIR",)

# Lara's heads: rigged head models whose skin bones stand for her body bones (neck / shoulders) plus a face rig.
LARA_HEADS = ("LARA_HEAD", "LARA_YOUNG_HEAD", "LARA_CREEPY_HEAD", "HEAD_IDLE", "HEAD_MIDAS")

# Which head and hair the remasters draw with each outfit (None = none drawn). I-III: one head and one hair for every outfit.
TR45_OUTFIT_PARTS = {
    "OUTFIT_YOUNG": ("LARA_YOUNG_HEAD", "HAIR_PIGTAIL"), "OUTFIT_YOUNG_BACKPACK": ("LARA_YOUNG_HEAD", "HAIR_PIGTAIL"),
    "OUTFIT_SUBSUIT": ("LARA_CREEPY_HEAD", None), "OUTFIT_XRAY": (None, None),
}
TR45_DEFAULT_PARTS = ("LARA_HEAD", "HAIR_BRAID") # classic, Russia, VCI and the I-III outfits in IV-V
TR13_PARTS = ("HEAD_IDLE", "OUTFIT_HAIR")

# Where each hair hangs from: offsets in the head bone's frame (TR units, Y down, +Z = her facing). The pigtails are drawn twice.
TR45_HAIR_OFFSETS = {"HAIR_PIGTAIL": ((-32.0, -55.0, -33.0), (30.0, -55.0, -33.0))}
TR45_DEFAULT_HAIR_OFFSETS = ((-2.0, 2.0, -27.0),)
TR13_HAIR_OFFSETS = ((0.0, 14.0, -28.0),)
TR13_TIED_HAIR_OFFSETS = ((0.0, 12.0, -32.0),)
TR13_TIED_HAIR_OUTFITS = ("OUTFIT_TR1_GYM", "OUTFIT_TR2_GYM", "OUTFIT_TR2_HOME")
LARA_HEAD_BONE = "bone_14"

LOK_LEVEL_DEFAULT_SCALE = 1.0 / 512.0

SR1_ANGLE = SR1_ANGLE_TO_RADIANS

# ==========================================================================================
# SHARED
# ==========================================================================================

def hide_layer_collections(layer: bpy.types.LayerCollection, collections: set) -> None:
    """Turn the Outliner eye off for every layer collection under `layer` whose collection is in `collections`."""
    for child in layer.children:
        if child.collection in collections: child.hide_viewport = True
        hide_layer_collections(child, collections)

# ==========================================================================================
# TOMB RAIDER I-V
# ==========================================================================================

# Any I-V level (.PHD / .TR2: tr_level.py; .TR4 / .TRC: tr_trx.py), as two sets:
#   <LEVEL>_HD        the remaster: HD rooms from <LEVEL>.TRG (statics are baked into them), entities with their HD models
#                     (ITEM\<name>.TRM: TR_NAMES + <LEVEL>.MAP)
#   <LEVEL>_Original  the original game: classic rooms, Static meshes, entities with the level's own meshes
# Moveables are armatures built from the level's mesh trees and posed with the first frame of their animation (the root offset puts
# characters on their feet, doors in their frames). Materials follow the games' render modes per face (opaque / alpha-tested / additive)
# and, with "game shading", their lighting formulas (HD rooms: the remaster's room shader). Geometry stays in raw TR units and axes (like
# the TRM importer); each set's root empty converts to Blender (Y-down -> Z-up, scale). Flip-map alternate rooms go to hidden
# `_Flipped` collections (see import_tr_level).


# ------------------------------------------------------------------------------------------
# MATERIALS
# ------------------------------------------------------------------------------------------

# Every level material goes through model_handler.build_material, so the render modes behave the same everywhere:
#   OPAQUE   the color, texture alpha IGNORED (TR4/5 pages and some HD tiles carry alpha 0 in plenty of opaque texels; reading it
#            made walls invisible or dithered). Faces that need a cut-out (GYM's trees) are switched to CLIP by hand.
#   CLIP     alpha-tested at 0.5 (the games' color key / alpha test)
#   ADDITIVE Emission over a Transparent BSDF
# The color is the game's lit color (texture x lighting); with game shading it's emitted as-is (the baked look), otherwise it feeds a
# Principled BSDF so Blender lights it.


def level_material(name: str, image, mode: str, lighting, game_shading: bool, color=None) -> bpy.types.Material:
    interpolation = ('Closest' if image.size[0] <= 256 else 'Linear') if image is not None else None
    return build_material(name, images={"diffuse": image} if image is not None else None, blend=FACE_MODE_BLEND[mode], baked=game_shading, lighting=lighting, color=color, interpolation=interpolation, viewport_color=color)

# ------------------------------------------------------------------------------------------
# CLASSIC TEXTURE PAGES, FACE MODES AND VERTEX LIGHT
# ------------------------------------------------------------------------------------------

def build_tile_images(level: dict, name: str) -> list[bpy.types.Image]:
    """One 256x256 image per texture page (TR1: 8-bit + palette, index 0 transparent; TR2/3: the 16-bit ARGB1555 copy; TR4/5: 32-bit BGRA)."""
    images = []
    if level["game"] in (TR4, TR5):
        pages = [np.frombuffer(page, np.uint8).reshape(-1, 4)[:, [2, 1, 0, 3]].astype(np.float32) / 255.0 for page in level["pages"]]
    elif level["game"] == TR1:
        palette = np.frombuffer(level["palette"], np.uint8).reshape(256, 3).astype(np.float32) * (4.0 / 255.0)
        palette = np.clip(np.concatenate([palette, np.ones((256, 1), np.float32)], axis=1), 0.0, 1.0)
        palette[0, 3] = 0.0
        pages = [palette[np.frombuffer(tile, np.uint8)] for tile in level["textiles8"]]
    else:
        pages = []
        for tile in level["textiles16"]:
            p = np.frombuffer(tile, np.uint16).astype(np.uint32)
            pages.append(np.stack([((p >> 10) & 31) / 31.0, ((p >> 5) & 31) / 31.0, (p & 31) / 31.0, (p >> 15).astype(np.float32)], axis=1).astype(np.float32))

    for index, rgba in enumerate(pages):
        image = bpy.data.images.new(f"{name}_tile_{index}", 256, 256, alpha=True)
        image.pixels.foreach_set(rgba.reshape(256, 256, 4)[::-1].ravel()) # Blender images start at the bottom row
        image.pack()
        images.append(image)
    return images

def face_mode(level: dict, texture: int, effects: int = 0) -> str:
    """Render mode of a textured face: the object texture's attribute (0 opaque, 1 alpha-test, 2 additive in TR3+), or a TR4/5 mesh face's effects bit 0 (additive)."""
    if effects & 1: return "additive"
    textures = level["object_textures"]
    attribute = textures[texture][0] if texture < len(textures) else 0
    if attribute == 1: return "alpha"
    if attribute == 2 and level["game"] >= TR3: return "additive"
    return "opaque"

def room_vertex_light(level: dict, vertex: tuple) -> tuple:
    """The game's per-vertex room light as an RGB factor (1 = texture as-is). Approximate for I-III's shade values:
    TR1/2 shade 0 (bright) .. 8191 (dark) with 4096 = neutral; TR3/4 15-bit color, 0x4210 = neutral; TR5 ARGB, 0x80 = neutral."""
    game = level["game"]
    if game in (TR1, TR2):
        k = max(0.0, 2.0 * (1.0 - vertex[3] / 8192.0))
        return (k, k, k)
    if game == TR5:
        c = vertex[6]
        return tuple(((c >> shift) & 0xFF) / 128.0 for shift in (16, 8, 0))
    c = vertex[5]
    return tuple(((c >> shift) & 31) / 16.0 for shift in (10, 5, 0))

class ClassicMaterials:
    """(page, mode) -> material, plus flat palette colors for TR1/2 colored mesh faces."""
    def __init__(self, level: dict, name: str, game_shading: bool):
        self.level, self.name, self.game_shading = level, name, game_shading
        self.images = build_tile_images(level, name)
        self.cache = {}

    def get(self, tile: int, mode: str) -> bpy.types.Material:
        key = (tile, mode)
        if key not in self.cache:
            image = self.images[tile] if tile < len(self.images) else None
            self.cache[key] = level_material(f"{self.name}_tile_{tile}_{mode}", image, mode, vertex_color_light("Light"), self.game_shading)
        return self.cache[key]

    def color(self, index: int) -> bpy.types.Material:
        key = ("color", index & 0xFF)
        if key not in self.cache:
            r, g, b = (min(1.0, self.level["palette"][3 * (index & 0xFF) + c] * 4 / 255.0) for c in range(3))
            self.cache[key] = level_material(f"{self.name}_color_{index & 0xFF}", None, "opaque", vertex_color_light("Light"), self.game_shading, (r, g, b, 1.0))
        return self.cache[key]

def build_classic_mesh(name: str, level: dict, positions: list, quads: list, triangles: list, materials: ClassicMaterials,
                       vertex_light: list | None = None, colored_quads: list = (), colored_triangles: list = ()) -> bpy.types.Mesh:
    """Positions + TR faces -> a mesh with per-corner UVs, a material per (page, mode) and the 'Light' color attribute.
    TR faces wind clockwise as seen from their front in TR's Y-down space; reversing them gives outward normals once the root flips Y up.
    Faces may carry a 6th / 5th 'effects' value (TR4/5 meshes)."""
    faces, uvs, face_mats = [], [], []
    textures = level["object_textures"]

    def add(face, corners, material): faces.append(tuple(reversed(face))); uvs.append(list(reversed(corners))); face_mats.append(material)

    for quad in quads:
        texture = quad[4] & 0x7FFF
        tile, corner_uvs = object_texture_uvs(textures[texture]) if texture < len(textures) else (0, [(0, 0)] * 4)
        add(quad[:4], corner_uvs[:4], materials.get(tile, face_mode(level, texture, quad[5] if len(quad) > 5 else 0)))
    for tri in triangles:
        texture = tri[3] & 0x7FFF
        tile, corner_uvs = object_texture_uvs(textures[texture]) if texture < len(textures) else (0, [(0, 0)] * 4)
        add(tri[:3], corner_uvs[:3], materials.get(tile, face_mode(level, texture, tri[4] if len(tri) > 4 else 0)))
    for quad in colored_quads: add(quad[:4], [(0, 0)] * 4, materials.color(quad[4]))
    for tri in colored_triangles: add(tri[:3], [(0, 0)] * 3, materials.color(tri[3]))

    slots = list(dict.fromkeys(face_mats))
    slot_of = {material: index for index, material in enumerate(slots)}
    light = vertex_light or [(1.0, 1.0, 1.0)] * len(positions)
    mesh, _ = build_mesh(name, positions, faces, corner_uvs={"UV_01": [(u, 1.0 - v) for corners in uvs for (u, v) in corners]}, colors={"Light": (light, 'FLOAT_COLOR')}, materials=slots, face_materials=[slot_of[m] for m in face_mats], duplicate_faces="drop")
    return mesh

def build_classic_level_mesh(level: dict, index: int, materials: ClassicMaterials) -> bpy.types.Mesh:
    m = trx_level_mesh(level, index) if level["game"] in (TR4, TR5) else level_mesh(level, index)
    return build_classic_mesh(f"{materials.name}_mesh_{index}", level, m["vertices"], m["textured_quads"], m["textured_triangles"], materials, None, m["colored_quads"], m["colored_triangles"])

def build_classic_room(level: dict, index: int, materials: ClassicMaterials) -> bpy.types.Mesh:
    room = level["rooms"][index]
    if "roomlets" in room: # TR5: merge the roomlets (their face indices are local to each roomlet)
        positions, light, quads, triangles = [], [], [], []
        for roomlet in room["roomlets"]:
            base = len(positions)
            positions.extend((v[0], v[1], v[2]) for v in roomlet["vertices"])
            light.extend(room_vertex_light(level, v) for v in roomlet["vertices"])
            quads.extend((q[0] + base, q[1] + base, q[2] + base, q[3] + base, q[4]) for q in roomlet["quads"])
            triangles.extend((t[0] + base, t[1] + base, t[2] + base, t[3]) for t in roomlet["triangles"])
    else:
        positions = [(v[0], v[1], v[2]) for v in room["vertices"]] # x/z relative to the room origin, y absolute
        light = [room_vertex_light(level, v) for v in room["vertices"]]
        quads, triangles = room["quads"], room["triangles"]
    return build_classic_mesh(f"{materials.name}_room_{index}", level, positions, quads, triangles, materials, light)

# ------------------------------------------------------------------------------------------
# HD ROOMS (.TRG)
# ------------------------------------------------------------------------------------------

class HDMaterials:
    """(layer, pass) -> material. Game shading = the remaster's room shader: tex.rgb * (aLight + aColor) * 2 (both gamma 2.2,
    i.e. sRGB color attributes read linear), minus its dynamic lights, contact AO, shadow and fog."""
    def __init__(self, trg: dict, tex_dir: str, name: str, game_shading: bool):
        self.trg, self.tex_dir, self.name, self.game_shading = trg, tex_dir, name, game_shading
        self.cache = {}

    def get(self, layer: int, render_pass: str) -> bpy.types.Material:
        key = (layer, render_pass)
        if key not in self.cache:
            tile = self.trg["tiles"][layer - 1] if 0 < layer <= len(self.trg["tiles"]) else None
            image = load_image(os.path.join(self.tex_dir, f"{tile}.DDS")) if tile is not None else None
            mat = level_material(f"{self.name}_hd_{tile if tile is not None else 'none'}_{render_pass}", image, render_pass, vertex_color_light("Light", 2.0, add="Color"), self.game_shading)
            mat["tr_hd_tile"] = int(tile) if tile is not None else -1
            self.cache[key] = mat
        return self.cache[key]

def build_hd_room(trg: dict, verts: np.ndarray, indices: np.ndarray, room_index: int, name: str, materials: HDMaterials) -> bpy.types.Mesh | None:
    """One room's HD triangles (its mesh chunk ranges, every pass) with UVs, per-face texture/pass materials and the baked Light / Color."""
    parts, passes = [], []
    for chunk in trg["rooms"][room_index]["chunks"]:
        for render_pass, (start, count) in chunk["ranges"].items():
            if count >= 3:
                parts.append(indices[start:start + count - count % 3])
                passes.extend([render_pass] * (count // 3))
    if not parts: return None

    corner_index = np.concatenate(parts).astype(np.int64)
    unique, local = np.unique(corner_index, return_inverse=True)
    triangles = local.reshape(-1, 3)[:, ::-1]
    corners = corner_index.reshape(-1, 3)[:, ::-1].ravel()

    room_verts = verts[unique]
    layers = verts["layer"][corner_index.reshape(-1, 3)[:, 0]].tolist()
    keys = list(zip(layers, passes))
    slots = list(dict.fromkeys(keys))
    slot_of = {key: index for index, key in enumerate(slots)}
    mesh, _ = build_mesh(name, room_verts["pos"][:, :3], triangles,
                         corner_uvs={"UV_01": np.stack([verts["u"][corners] / 255.0, 1.0 - verts["v"][corners] / 255.0], axis=1)},
                         colors={"Light": room_verts["light"] / 255.0, "Color": room_verts["color"] / 255.0},
                         materials=[materials.get(*key) for key in slots], face_materials=[slot_of[key] for key in keys])
    return mesh

# ------------------------------------------------------------------------------------------
# MOVEABLES
# ------------------------------------------------------------------------------------------

def build_original_model(level: dict, moveable: tuple, library: bpy.types.Collection, name: str, materials: ClassicMaterials, mesh_cache: dict) -> bpy.types.Collection:
    """The original game's model: the rig plus each mesh piece parented to its bone."""
    collection = bpy.data.collections.new(name); library.children.link(collection)
    arm_obj, heads = build_rig(level, moveable, collection, name, show_in_front=False)
    first_mesh = moveable[2]
    for i, head in enumerate(heads):
        key = first_mesh + i
        if key not in mesh_cache: mesh_cache[key] = build_classic_level_mesh(level, key, materials)
        piece = bpy.data.objects.new(f"{name}_mesh_{i}", mesh_cache[key])
        collection.objects.link(piece)
        piece.parent, piece.parent_type, piece.parent_bone = arm_obj, 'BONE', f"bone_{i}"
        bone = arm_obj.data.bones[f"bone_{i}"]
        # BONE parenting puts the child in the bone's frame at its TAIL; undo that so at rest the mesh sits at its node, unrotated.
        piece.matrix_parent_inverse = (bone.matrix_local @ Matrix.Translation((0.0, bone.length, 0.0))).inverted() @ Matrix.Translation(head)
    return collection

def build_hd_model(level: dict, moveable: tuple, library: bpy.types.Collection, name: str, trm_path: str, tex_dir: str, trm_materials: dict) -> bpy.types.Collection:
    """The remaster's model: the same rig, with ITEM\\<name>.TRM skinned to it (its vertex groups bone_<i> are the mesh-tree joints).
    `trm_materials` is the level's (texture, pass) material cache, shared by every HD model."""
    collection = bpy.data.collections.new(name); library.children.link(collection)
    arm_obj = build_rig(level, moveable, collection, name, show_in_front=False)[0] if moveable is not None else None # None: a single-piece model (I-III sprite pickups)
    build_trm_object(TRM(trm_path, verbose=False).mesh_data[0], f"{name}_mesh", collection, tex_dir, trm_materials, armature=arm_obj)
    return collection

def is_pickup(object_name: str) -> bool:
    """IV-V objects the game sets up as pickups: every *_ITEM* (puzzle/key/pickup items and combos, weapons,
    ammo, medipacks, FLARE_INV_ITEM) plus a few named ones. Puzzle holes / done slots are not pickups."""
    name = object_name.upper()
    if "HOLE" in name or "DONE" in name: return False
    return "_ITEM" in name or name.startswith(PICKUP_NAMES)

def load_level_map(path: str) -> dict:
    """<LEVEL>.MAP: KEY=VALUE overrides of TR_NAMES for this level (VALUE DUMMY = not drawn in HD)."""
    overrides = {}
    try:
        with open(path, "r", encoding="latin-1") as map_file:
            for line in map_file:
                if "=" in line:
                    key, value = line.strip().split("=", 1)
                    overrides[key.strip().upper()] = value.strip().upper()
    except OSError: pass
    return overrides


def read_any_tr_level(path: str) -> dict: return read_trx_level(path) if os.path.splitext(path)[1].upper() in (".TR4", ".TRC") else read_level(path)

def tr_trm_owner(stem: str) -> str | None:
    """The object whose skeleton a Lara part TRM is drawn with ("LARA" / "HAIR"), or None for a model drawn by its own object."""
    if stem.startswith("HAIR_") or stem in LARA_HAIR_NAMES: return "HAIR"
    if stem.startswith(LARA_PART_PREFIXES): return "LARA"
    return None

def tr_is_classic_trilogy(trm_path: str) -> bool:
    """Whether a TRM sits in the I-III install (game folders 1-3) rather than IV-V's (4-5)."""
    return os.path.basename(os.path.dirname(os.path.dirname(trm_path))) in ("1", "2", "3")

def tr_find_item(trm_path: str, stem: str) -> str | None:
    """ITEM/<stem>.TRM next to `trm_path`, else in the install's other game folders (I-III keep Lara's parts in 1/ITEM, IV-V in 4/ITEM)."""
    item_dir = os.path.dirname(trm_path)
    candidates = [item_dir] + [os.path.join(os.path.dirname(data_dir), "ITEM") for data_dir in tr_data_dirs(trm_path)[1:]]
    for folder in candidates:
        try: names = {name.upper(): name for name in os.listdir(folder)}
        except OSError: continue
        if f"{stem}.TRM" in names: return os.path.join(folder, names[f"{stem}.TRM"])
    return None

def tr_lara_outfit_parts(outfit_path: str) -> tuple[str | None, str | None]:
    """(head, hair) model names the game draws with an outfit TRM."""
    stem = os.path.splitext(os.path.basename(outfit_path))[0].upper()
    if tr_is_classic_trilogy(outfit_path): return TR13_PARTS
    return TR45_OUTFIT_PARTS.get(stem, TR45_DEFAULT_PARTS)

def tr_lara_hair_offsets(hair_stem: str, outfit_stem: str | None, classic_trilogy: bool) -> tuple:
    """Where the hair hangs from Lara's head bone (one offset per drawn copy)."""
    if classic_trilogy: return TR13_TIED_HAIR_OFFSETS if outfit_stem in TR13_TIED_HAIR_OUTFITS else TR13_HAIR_OFFSETS
    return TR45_HAIR_OFFSETS.get(hair_stem, TR45_DEFAULT_HAIR_OFFSETS)

def tr_data_dirs(trm_path: str) -> list[str]:
    """DATA folders to search for a TRM's object: its own game's, then the other games sharing the install (I-III's and IV-V's
    shared models live in the first game's ITEM folder only, e.g. I-III hair, which TR1's levels don't carry)."""
    game_dir = os.path.dirname(os.path.dirname(trm_path))
    install, own = os.path.dirname(game_dir), os.path.basename(game_dir)
    dirs = [os.path.join(game_dir, "DATA")]
    try: siblings = sorted(d for d in os.listdir(install) if d.isdigit() and d != own and d in "12345")
    except OSError: siblings = []
    return dirs + [os.path.join(install, d, "DATA") for d in siblings]

def find_tr_level_moveable(trm_path: str, bone_count: int = 1, owner: str | None = None):
    """(level, moveable, level path) of the object an ITEM\\<name>.TRM draws, from the levels in the game folder's DATA: an object matches
    when its TR_NAMES name, after that level's .MAP override, is the TRM's name and its mesh tree has at least `bone_count` joints.
    Lara parts (outfits, hands, holsters, hair; see tr_trm_owner) match Lara's / the hair object instead. Levels whose .MAP names the TRM
    are tried first, and a level that places the object wins over one that only carries it (those are often stripped copies with a single
    animation). None when no level has it (sprites in the original data, unused models)."""
    stem = os.path.splitext(os.path.basename(trm_path))[0].upper()
    owner = owner or tr_trm_owner(stem)
    known = {name.upper() for names in TR_NAMES.values() for name in names if name}
    for data_dir in tr_data_dirs(trm_path) if owner else tr_data_dirs(trm_path)[:1]:
        try: files = sorted(f for f in os.listdir(data_dir) if os.path.splitext(f)[1].upper() in TR_LEVEL_EXTENSIONS)
        except OSError: continue
        maps = {f: load_level_map(os.path.join(data_dir, os.path.splitext(f)[0] + ".MAP")) for f in files}
        if not owner and stem not in known and not any(stem in overrides.values() for overrides in maps.values()): return None
        files.sort(key=lambda f: stem not in maps[f].values())

        fallback = None
        for file_name in files:
            path = os.path.join(data_dir, file_name)
            try: level = read_any_tr_level(path)
            except Exception as error:
                print(f"  WARNING: Could not read {file_name}, skipping it: {error}")
                continue
            names = TR_NAMES.get(level["game"], [])
            for moveable in level["moveables"]:
                type_id = moveable[0]
                base = names[type_id].upper() if type_id < len(names) and names[type_id] else None
                if not base or moveable[1] < bone_count: continue
                if (base != owner) if owner else (maps[file_name].get(base, base) != stem): continue
                if any(entity[0] == type_id for entity in level["entities"]) or owner: return level, moveable, path
                if fallback is None: fallback = (level, moveable, path)
        if fallback is not None: return fallback
    return None

# ------------------------------------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------------------------------------

def import_tr_level(file_path: str, scale: float = TR_LEVEL_DEFAULT_SCALE, import_statics: bool = True, import_entities: bool = True, hd_rooms: bool = True, import_original: bool = True, show: str = "HD", game_shading: bool = True) -> set[str]:
    """Import any Tomb Raider I-V Remastered level. `hd_rooms` builds the HD set (when the level has a .TRG), `import_original`
    the original one; `show` picks which set is visible (the other is hidden with the Outliner eye)."""
    print(f"\nIMPORTING LEVEL: {file_path}...\n")
    print("Parsing level data...\n")
    try: level = read_any_tr_level(file_path)
    except (OSError, ValueError, ReadError) as error: return fail_import(str(error))

    name = os.path.splitext(os.path.basename(file_path))[0]
    game_dir = os.path.dirname(os.path.dirname(file_path))
    tex_dir, item_dir = os.path.join(game_dir, "TEX"), os.path.join(game_dir, "ITEM")
    level["name"] = name
    print(f"Game: Tomb Raider {level['game']}")
    print(f"Room Count: {len(level['rooms'])}")
    print(f"Mesh Count: {len(level['mesh_pointers'])}")
    print(f"Moveable Count: {len(level['moveables'])}")
    print(f"Entity Count: {len(level['entities'])}")

    trg = None
    trg_path = os.path.splitext(file_path)[0] + ".TRG"
    if hd_rooms and os.path.exists(trg_path):
        try: trg = read_trg(trg_path)
        except (OSError, ValueError, ReadError) as error: print(f"WARNING: Could not read {os.path.basename(trg_path)}, skipping the HD set: {error}")
    if trg is None and not import_original: import_original = True # Always import something
    print("\nLEVEL PARSING COMPLETE!")

    top = bpy.data.collections.new(name); bpy.context.scene.collection.children.link(top)
    library = bpy.data.collections.new(f"{name}_Models"); top.children.link(library)

    def make_set(label: str):
        collection = bpy.data.collections.new(f"{name}_{label}"); top.children.link(collection)
        root = bpy.data.objects.new(f"{name}_{label}_ROOT", None)
        root.empty_display_type = 'ARROWS'
        root.rotation_euler = (-math.pi / 2.0, 0.0, 0.0) # raw (x, y down, z) -> Blender (x, z, -y)
        root.scale = (scale, scale, scale)
        collection.objects.link(root)
        return collection, root

    def sub(parent, label):
        collection = bpy.data.collections.new(f"{parent.name}_{label}"); parent.children.link(collection)
        return collection

    flipped_sets = {}
    def target(collection, room_index: int):
        """`collection`, or its set's `_Flipped` twin when the object belongs to an alternate (flip-map) room."""
        if room_index not in flipped: return collection
        if collection.name not in flipped_sets: flipped_sets[collection.name] = sub(collection, "Flipped")
        return flipped_sets[collection.name]

    def place(obj, collection, root, location, angle=0.0):
        obj.location, obj.rotation_euler, obj.parent = location, (0.0, angle * TR_ANGLE_TO_RADIANS, 0.0), root
        collection.objects.link(obj)

    # Flip maps: a room with alternate_room >= 0 is swapped for that room when its flipmap triggers (FlipMap: rooms trade places,
    # same position). The alternates are complete rooms on the same spot as their base room, so drawing both is what z-fought
    # (ANDREA1.TRC: 295 of the 313 coplanar faces shared between rooms are its 6 flip pairs). They, their statics and the entities
    # standing in them go to a `_Flipped` collection hidden with the eye, in both sets.
    flipped = {room["alternate_room"] for room in level["rooms"] if 0 <= room["alternate_room"] < len(level["rooms"])}

    moveables = {m[0]: m for m in level["moveables"]}
    names = TR_NAMES.get(level["game"], [])
    original_models, hd_models = {}, {}

    def entity_placement(entity):
        """(location, hidden) as the game places it. IV-V pickups: when OCB & 0x3F is 0, 3 or 4 the item is
        raised by its first frame's lowest point (bounds[3]) so it rests on the floor; OCB & 0x100 hides its meshes."""
        type_id, x, y, z = entity[0], entity[2], entity[3], entity[4]
        hidden = False
        if level["game"] in (TR4, TR5) and type_id in moveables and is_pickup((names[type_id] if type_id < len(names) else None) or ""):
            ocb = entity[7]
            if (ocb & 0x3F) in (0, 3, 4):
                frame = moveable_first_frame(level, moveables[type_id])
                if frame is not None: y -= frame["bbox"][3]
            hidden = bool(ocb & 0x100)
        return (x, y, z), hidden

    def place_entity(obj, collection, root, entity):
        location, hidden = entity_placement(entity)
        obj["tr_type_id"], obj["tr_room"], obj["tr_flags"] = int(entity[0]), int(entity[1]), int(entity[-1])
        if level["game"] in (TR4, TR5): obj["tr_ocb"] = int(entity[7])
        place(obj, target(collection, int(entity[1])), root, location, entity[5])
        if hidden: obj.hide_viewport = obj.hide_render = True

    sets = {}

    # -- ORIGINAL SET --
    if import_original:
        print("\nBuilding the original set...")
        original, root = make_set("Original")
        sets["Original"] = original
        materials = ClassicMaterials(level, name, game_shading)
        mesh_cache = {}
        rooms = sub(original, "Rooms")
        for index, room in enumerate(level["rooms"]):
            obj = bpy.data.objects.new(f"{name}_room_{index}", build_classic_room(level, index, materials))
            obj["tr_room"], obj["tr_alternate_room"], obj["tr_room_flags"] = index, room["alternate_room"], room["flags"]
            place(obj, target(rooms, index), root, (room["x"], 0.0, room["z"]))
        print(f"  Room Count: {len(rooms.objects)}")

        if import_statics:
            static = sub(original, "Static")
            by_id = {s[0]: s[1] for s in level["static_meshes"]}
            for room_index, room in enumerate(level["rooms"]):
                for placed in room["statics"]:
                    x, y, z, rotation, mesh_id = placed[0], placed[1], placed[2], placed[3], placed[-1]
                    if mesh_id not in by_id: continue
                    mesh_index = by_id[mesh_id]
                    if mesh_index not in mesh_cache: mesh_cache[mesh_index] = build_classic_level_mesh(level, mesh_index, materials)
                    obj = bpy.data.objects.new(f"{name}_static_{mesh_id}", mesh_cache[mesh_index])
                    obj["tr_static_id"], obj["tr_room"] = int(mesh_id), room_index
                    place(obj, target(static, room_index), root, (x, y, z), rotation)
            print(f"  Static Mesh Count: {len(static.objects)}")

        if import_entities:
            entities = sub(original, "Entities")
            for entity in level["entities"]:
                type_id = entity[0]
                if type_id in moveables and moveables[type_id][1] > 0:
                    if type_id not in original_models:
                        label = names[type_id] if type_id < len(names) and names[type_id] else f"obj_{type_id}"
                        original_models[type_id] = build_original_model(level, moveables[type_id], library, f"{name}_Model_OG_{label}", materials, mesh_cache)
                    obj = bpy.data.objects.new(f"{name}_entity_{type_id}", None)
                    obj.instance_type, obj.instance_collection = 'COLLECTION', original_models[type_id]
                else:
                    obj = bpy.data.objects.new(f"{name}_entity_{type_id}", None)
                    obj.empty_display_type, obj.empty_display_size = 'SPHERE', 128.0
                place_entity(obj, entities, root, entity)
            print(f"  Entity Count: {len(entities.objects)}")
            print(f"  Model Count: {len(original_models)}")

    # -- HD SET --
    if trg is not None:
        print("\nBuilding the HD set...")
        hd, root = make_set("HD")
        sets["HD"] = hd
        trg_reader = Reader(trg["data"])
        hd_verts   = trg_reader.seek(trg["vertices_offset"]).read_numpy(TRG_VERTEX_DTYPE, trg["vertex_count"])
        hd_indices = trg_reader.seek(trg["indices_offset"]).read_numpy("<u4", trg["index_count"])
        hd_materials = HDMaterials(trg, tex_dir, name, game_shading)
        print(f"  Vertex Count: {trg['vertex_count']}")
        print(f"  Face Count: {trg['index_count'] // 3}")
        print(f"  Tile Count: {len(trg['tiles'])}")

        rooms = sub(hd, "Rooms")
        for index in range(len(trg["rooms"])):
            mesh = build_hd_room(trg, hd_verts, hd_indices, index, f"{name}_hd_room_{index}" if index < len(level["rooms"]) else f"{name}_hd_sky_{index}", hd_materials)
            if mesh is None: continue
            if index < len(level["rooms"]):
                obj = bpy.data.objects.new(f"{name}_hd_room_{index}", mesh)
                obj["tr_room"] = index
                place(obj, target(rooms, index), root, (level["rooms"][index]["x"], 0.0, level["rooms"][index]["z"]))
            else: place(bpy.data.objects.new(f"{name}_hd_sky_{index}", mesh), rooms, root, (0.0, 0.0, 0.0)) # sky: drawn camera-centred in game
        print(f"  Room Count: {len(rooms.objects)}")

        if import_entities:
            entities = sub(hd, "Entities")
            overrides = load_level_map(os.path.splitext(file_path)[0] + ".MAP")
            hd_materials_classic = None
            trm_materials = {}
            for entity in level["entities"]:
                type_id = entity[0]
                obj = None
                base = names[type_id].upper() if type_id < len(names) and names[type_id] else None
                model = overrides.get(base, base) if base else None
                if model == "DUMMY": continue # The remaster draws nothing here (bridges etc. are part of the HD rooms)
                trm_path = os.path.join(item_dir, f"{model}.TRM") if model else None
                if type_id in moveables and moveables[type_id][1] > 0:
                    if type_id not in hd_models:
                        if trm_path and os.path.exists(trm_path):
                            try: hd_models[type_id] = build_hd_model(level, moveables[type_id], library, f"{name}_Model_HD_{model}", trm_path, tex_dir, trm_materials)
                            except Exception as error: print(f"  WARNING: Could not build {model}.TRM, using the original model instead: {error}")
                        if type_id not in hd_models: # No HD model: the remaster falls back to the level's own meshes
                            if type_id not in original_models:
                                hd_materials_classic = hd_materials_classic or ClassicMaterials(level, f"{name}_hdfallback", game_shading)
                                original_models[type_id] = build_original_model(level, moveables[type_id], library, f"{name}_Model_OG_{base or type_id}", hd_materials_classic, {})
                            hd_models[type_id] = original_models[type_id]
                    obj = bpy.data.objects.new(f"{name}_hd_entity_{type_id}", None)
                    obj.instance_type, obj.instance_collection = 'COLLECTION', hd_models[type_id]
                elif trm_path and os.path.exists(trm_path):
                    # A sprite in the original data (I-III pickups) that the remaster draws as an HD model.
                    if type_id not in hd_models:
                        try: hd_models[type_id] = build_hd_model(level, None, library, f"{name}_Model_HD_{model}", trm_path, tex_dir, trm_materials)
                        except Exception as error: print(f"  WARNING: Could not build {model}.TRM: {error}")
                    obj = bpy.data.objects.new(f"{name}_hd_entity_{type_id}", None)
                    if type_id in hd_models: obj.instance_type, obj.instance_collection = 'COLLECTION', hd_models[type_id]
                else:
                    obj = bpy.data.objects.new(f"{name}_hd_entity_{type_id}", None)
                    obj.empty_display_type, obj.empty_display_size = 'SPHERE', 128.0
                place_entity(obj, entities, root, entity)
            print(f"  Entity Count: {len(entities.objects)}")
            print(f"  Model Count: {len(hd_models)}")

    # -- VISIBILITY -- the model library is only instanced; the unchosen set and the flip-map rooms get the Outliner eye turned off.
    layers = bpy.context.view_layer.layer_collection.children[top.name].children
    if library.name in layers: layers[library.name].exclude = True
    shown = "HD" if (show == "HD" and trg is not None) else "Original"
    for label, collection in sets.items(): layers[collection.name].hide_viewport = (label != shown) # by its name: a second import of the level gets a .001
    hide_layer_collections(bpy.context.view_layer.layer_collection, set(flipped_sets.values()))

    # Objects made through the API keep identity world matrices until the depsgraph runs; settle them so scripts reading
    # matrix_world right after an import (or an exporter run straight away) see the root's transform.
    bpy.context.view_layer.update()
    if flipped: print(f"\nNOTE: {len(flipped)} flip-map alternate room(s) are in the hidden _Flipped collections: {sorted(flipped)}")
    print(f"\nVisible Set: {shown}")
    print("\nLEVEL BUILDING COMPLETE!")
    collapse_outliner_after_import()
    return {'FINISHED'}

# ==========================================================================================
# LEGACY OF KAIN: SOUL REAVER I-II / DEFIANCE
# ==========================================================================================

# An area unit imported like a Tomb Raider level: two sets toggled with the Outliner eye, each under its own root empty (raw game units,
# Z up, scaled), models kept in an excluded <UNIT>_Models library and instanced by the unit's intros.
#   <UNIT>_Original   the terrain with the original textures (TEXTURES.BIG pages / the unit's .vrm), intros as the original objects
#   <UNIT>_HD         the SAME terrain geometry (the remasters keep the original meshes for areas) with the HD textures the remaster
#                     swaps in, intros as the remastered models (SRM LOD 0), falling back to the original object where there's none
# HD texture tables:
#   Soul Reaver     AREA\TEX_HD.MAP: int[6000 pages][16 cells of 64x64 texels] -> TEX\[M\|B\]<n/16>_<n%16>.DDS (lok_bigfile). A face's
#                   cell is the one holding (umin + 8, vmin + 8); its UV box is stretched over the whole HD tile (98% of faces span 62x62
#                   texels of their cell). Pages listed in AREA\TILED.TXT tile across cells: their UVs are taken relative to the cell of
#                   (umin, vmin), /64, repeating (the game picks a layer per corner; one per face is the approximation here).
#   Soul Reaver 2   AREA\TEX_HD.MAP: image id -> TEX\<name>.DDS, same UVs
#   Defiance        tex.map in bigfilehd.dat: image id -> tex_hd/<name>.dds, same UVs
# Intro transforms: position, then rotation Z, Y, X (Blender 'ZYX');
# Soul Reaver stores 4096 per turn, the others radians. Terrain trees carry no offsets in any shipped unit (checked on every Defiance
# unit), so the terrain is used as stored.


# ------------------------------------------------------------------------------------------
# HD TERRAIN
# ------------------------------------------------------------------------------------------

def sr1_hd_face(face: dict, hd_map: list, tiled: set) -> tuple[int, list] | None:
    """(TEX_HD.MAP value, HD UVs in tile space) for one textured Soul Reaver terrain face, or None when the remaster has no tile for it."""
    page = face["page"]
    if not 0 <= page < SR1_HD_PAGES: return None
    us, vs = [u for u, _ in face["uvs"]], [v for _, v in face["uvs"]]
    umin, vmin = min(us), min(vs)
    if page in tiled:
        base_u, base_v = umin & 0xC0, vmin & 0xC0
        value = hd_map[page * 16 + 4 * (base_u >> 6) + (base_v >> 6)]
        uvs = [((u - base_u) / 64.0, (v - base_v) / 64.0) for u, v in face["uvs"]]
    else:
        value = hd_map[page * 16 + 4 * (min(umin + 8, 255) >> 6) + (min(vmin + 8, 255) >> 6)]
        su, sv = max(us) - umin, max(vs) - vmin
        uvs = [((u - umin) / su if su else 0.5, (v - vmin) / sv if sv else 0.5) for u, v in face["uvs"]]
    return (value, uvs) if value >= 0 else None

def build_sr1_hd_terrain(name: str, area, lok: LoKGame, prefix: str, game_shading: bool) -> tuple[bpy.types.Mesh, int, int]:
    """The terrain with TEX_HD.MAP tiles; faces without one keep their original page. Returns (mesh, HD faces, fallback faces)."""
    table = lok.remaster_bytes("AREA\\TEX_HD.MAP", "")
    hd_map = read_sr1_tex_hd_map(table) if table and len(table) >= SR1_HD_PAGES * 64 else None
    tiled_text = lok.remaster_bytes("AREA\\TILED.TXT", "")
    tiled = read_sr1_tiled_pages(tiled_text) if tiled_text else set()
    if hd_map is None: print("  WARNING: No AREA\\TEX_HD.MAP in the install; The HD terrain uses the original pages.")

    faces = area.faces
    uv = np.zeros((len(faces), 3, 2), dtype=np.float32)
    colors = np.ones((len(faces), 3, 4), dtype=np.float32)
    keys, hd_count, fallback = [], 0, 0
    images = {}
    for i, face in enumerate(faces):
        for k, v in enumerate(face["indices"]):
            if v < len(area.colors): colors[i, k, :3] = [c / 255.0 for c in area.colors[v]]
        if "uvs" not in face:
            keys.append(None); continue
        hit = sr1_hd_face(face, hd_map, tiled) if hd_map else None
        if hit is not None:
            tile = sr1_hd_tile_name(hit[0])
            if tile not in images: images[tile] = lok.hd_image(f"TEX\\{tile}.DDS", "", f"SR1_HD_{tile.replace(chr(92), '_')}")
            if images[tile] is not None:
                for k, (u, v) in enumerate(hit[1]): uv[i, k] = (u, 1.0 - v)
                keys.append(("hd", tile)); hd_count += 1
                continue
        for k, (u, v) in enumerate(face["uvs"]): uv[i, k] = sr1_page_uv(u, v)
        keys.append(("page", face["page"])); fallback += 1

    textures = lok.page_textures()
    def material_of(key):
        if key is None: return build_page_material(f"{prefix}_untextured", None, 2.0, game_shading)
        kind, value = key
        if kind == "hd": return build_page_material(f"SR1_HD_{value.replace(chr(92), '_')}", images[value], 2.0, game_shading)
        return build_page_material(f"{prefix}_page_{value}", sr1_page_image(textures, value), 2.0, game_shading)
    mesh, _ = build_lok_mesh(name, area.vertices, faces, uv, keys, material_of, colors)
    return mesh, hd_count, fallback

def drm_hd_images(lok: LoKGame, original: dict) -> tuple[dict, int]:
    """Soul Reaver 2 / Defiance: {image id: HD image} for the unit's textures (the original image where the remaster has none)."""
    if lok.hd_names is None:
        if lok.defiance:
            data = lok.files.read_defiance_hd("tex.map")
            lok.hd_names = read_defiance_tex_map(data) if data else {}
        else:
            data = lok.remaster_bytes("AREA\\TEX_HD.MAP", "")
            lok.hd_names = read_sr2_tex_hd_map(data) if data else {}
        if not lok.hd_names: print("  WARNING: No HD texture table found (SR2 AREA\\TEX_HD.MAP / Defiance tex.map); The HD terrain uses the original textures.")
    images, hits = {}, 0
    for image_id, fallback in original.items():
        name = lok.hd_names.get(image_id)
        image = lok.hd_image(f"TEX\\{name}.DDS", f"tex_hd/{name.lower()}.dds", f"{lok.tag}_HD_{name}") if name else None
        if image is not None: hits += 1
        images[image_id] = image or fallback
    return images, hits

# ------------------------------------------------------------------------------------------
# INTRO MODELS
# ------------------------------------------------------------------------------------------

def lok_original_model(lok: LoKGame, name: str, library: bpy.types.Collection, unit: str, cache: dict):
    """Collection holding object `name`'s first drawn model as the original game draws it (None when the source lacks the object)."""
    key = ("OG", name)
    if key in cache: return cache[key]
    collection = None
    parsed = lok.read_object(name)
    model = next((m for m in parsed.models if m["faces"]), None) if parsed is not None else None
    if model is not None:
        collection = bpy.data.collections.new(f"{unit}_Model_OG_{name}"); library.children.link(collection)
        mesh, _ = build_lok_model_mesh(f"{lok.tag}_{name}", model, lok, name)
        collection.objects.link(bpy.data.objects.new(mesh.name, mesh))
    cache[key] = collection
    return collection

def lok_hd_model(lok: LoKGame, name: str, library: bpy.types.Collection, unit: str, cache: dict, srm_materials: dict):
    """Collection holding object `name`'s remastered model (SRM LOD 0), or its original model when the remaster has none."""
    key = ("HD", name)
    if key in cache: return cache[key]
    collection = None
    srm = lok.srm(name)
    if srm is not None and srm.mesh_data:
        collection = bpy.data.collections.new(f"{unit}_Model_HD_{name}"); library.children.link(collection)
        build_srm_object(srm.mesh_data[0], f"{lok.tag}_HD_{name}", collection, GAME_SR3 if lok.defiance else GAME_SRX, lok.srm_texture, srm_materials)
    cache[key] = collection or lok_original_model(lok, name, library, unit, cache)
    return cache[key]

# ------------------------------------------------------------------------------------------
# ENTRY POINT
# ------------------------------------------------------------------------------------------

def lok_unit_path(lok: LoKGame, unit: str) -> str: return sr1_area_path(unit) if lok.game == SR1 else drm_path(unit, lok.defiance)

def defiance_intro_names(lok: LoKGame) -> dict[int, str]:
    data = lok.files.read(DEFIANCE_OBJECT_LIST)
    if data is None: print("WARNING: No objectlist.txt (\\SR3\\PCEnglish\\ in the tree, beside the unit or in bigfile.x64.dat); The intros stay unnamed.")
    return read_defiance_object_names(data) if data else {}

def import_lok_area(file_path: str, unit_name: str = "", game: str | None = None, import_intros: bool = True, scale: float = LOK_LEVEL_DEFAULT_SCALE, hd: bool = True, import_original: bool = True, show: str = "HD", game_shading: bool = True) -> set[str]:
    """A Legacy of Kain area unit: the picked loose file (.pcm / .drm / .x64.drm) or `unit_name` from a picked BIGFILE, as an HD and an
    Original set (see the section comment). `show` picks the visible set; `game_shading` emits the baked vertex lighting."""
    print(f"\nIMPORTING AREA: {file_path}...\n")
    lok = LoKGame(file_path, game)
    try:
        data, name = lok.files.read_picked(unit_name, lambda unit: lok_unit_path(lok, unit))
        if data is None: return fail_import(f"{unit_name or file_path} wasn't found in {os.path.basename(file_path)}.")
        print("Parsing area data...\n")
        area = SR1Area(data, name) if lok.game == SR1 else DefianceArea(data, name) if lok.defiance else SR2Area(data, name)
        label = area.world_name or name
        print(f"Unit Name: {label}")
        print(f"Vertex Count: {len(area.vertices)}")
        print(f"Face Count: {len(area.faces)}")
        if hasattr(area, "trees"): print(f"Terrain Tree Count: {len(area.trees)}")
        print(f"Intro Count: {len(area.intros)}")
        if getattr(area, "skipped_faces", 0): print(f"NOTE: {area.skipped_faces} strip face(s) past their tree's vertices were skipped.")
        if lok.defiance:
            names = defiance_intro_names(lok) if import_intros else {}
            for intro in area.intros: intro["name"] = names.get(intro["object_id"], f"object_{intro['object_id']}")
        for intro in area.intros:
            intro.setdefault("intro_num", intro["unique_id"]); intro.setdefault("flags", 0)
        if not hd and not import_original: import_original = True # Always import something
        print("\nAREA PARSING COMPLETE!")

        top = bpy.data.collections.new(label); bpy.context.scene.collection.children.link(top)
        library = bpy.data.collections.new(f"{label}_Models"); top.children.link(library)
        unit_images = lok.vrm_images(name) if lok.game != SR1 else {}
        models = {}

        def make_set(set_label: str):
            collection = bpy.data.collections.new(f"{label}_{set_label}"); top.children.link(collection)
            root = bpy.data.objects.new(f"{label}_{set_label}_ROOT", None)
            root.empty_display_type, root.scale = 'ARROWS', (scale, scale, scale)
            collection.objects.link(root)
            return collection, root

        def add_terrain(collection, root, mesh):
            terrain = bpy.data.objects.new(mesh.name, mesh); terrain.parent = root
            terrain["lok_game"], terrain["lok_unit"] = lok.game, label
            if lok.game == SR1: terrain["sr1_version"] = f"{area.version:08X}"
            collection.objects.link(terrain)

        def add_intros(collection, root, model_of):
            intros = bpy.data.collections.new(f"{collection.name}_Intros"); collection.children.link(intros)
            for intro in area.intros:
                obj = bpy.data.objects.new(f"{intro['name']}_{intro['intro_num']}", None)
                obj.empty_display_type, obj.empty_display_size = 'PLAIN_AXES', 64.0
                model = model_of(intro["name"].lower())
                if model is not None: obj.instance_type, obj.instance_collection = 'COLLECTION', model
                obj.parent, obj.location = root, intro["position"]
                obj.rotation_mode = 'ZYX'
                obj.rotation_euler = [a * SR1_ANGLE for a in intro["rotation"]] if lok.game == SR1 else intro["rotation"]
                obj["lok_intro"], obj["lok_unique_id"], obj["lok_flags"] = intro["name"], intro["unique_id"], intro["flags"]
                intros.objects.link(obj)

        built = {}
        if import_original:
            print("\nBuilding the original set...")
            original, root = make_set("Original")
            if lok.game == SR1: mesh, _ = build_sr1_mesh(f"{label}_terrain", area.vertices, area.faces, lok, f"SR1_{label}", area.colors, 2.0, baked=game_shading)
            else: mesh, _ = build_drm_mesh(f"{label}_terrain", area.vertices, area.uvs, area.faces, unit_images, f"{lok.tag}_{label}", False, area.colors, 2.0, baked=game_shading)
            add_terrain(original, root, mesh)
            if import_intros: add_intros(original, root, lambda object_name: lok_original_model(lok, object_name, library, label, models))
            built["Original"] = original

        if hd:
            print("\nBuilding the HD set...")
            hd_set, root = make_set("HD")
            if lok.game == SR1:
                mesh, hits, fallback = build_sr1_hd_terrain(f"{label}_terrain_HD", area, lok, f"SR1_{label}", game_shading)
                print(f"  Faces on HD Tiles: {hits}")
                print(f"  Faces on Original Pages: {fallback}")
            else:
                images, hits = drm_hd_images(lok, unit_images)
                mesh, _ = build_drm_mesh(f"{label}_terrain_HD", area.vertices, area.uvs, area.faces, images, f"{lok.tag}_HD_{label}", False, area.colors, 2.0, baked=game_shading)
                print(f"  HD Texture Count: {hits} of {len(unit_images)}")
            add_terrain(hd_set, root, mesh)
            if import_intros:
                srm_materials = {}
                add_intros(hd_set, root, lambda object_name: lok_hd_model(lok, object_name, library, label, models, srm_materials))
                print(f"  Remastered Model Count: {sum(1 for key, c in models.items() if key[0] == 'HD' and c is not None and c.name.startswith(f'{label}_Model_HD'))}")
            built["HD"] = hd_set

        layers = bpy.context.view_layer.layer_collection.children[top.name].children
        if library.name in layers: layers[library.name].exclude = True
        shown = "HD" if show == "HD" and "HD" in built else next(iter(built))
        for set_label, collection in built.items(): layers[collection.name].hide_viewport = set_label != shown # by its name: a second import of the unit gets a .001
        bpy.context.view_layer.update()

        print(f"\nVisible Set: {shown}")
        print("\nAREA BUILDING COMPLETE!")
    finally: lok.close()
    collapse_outliner_after_import()
    return {'FINISHED'}

def import_sr1_area(file_path: str, unit_name: str = "", import_intros: bool = True, scale: float = LOK_LEVEL_DEFAULT_SCALE, hd: bool = True, import_original: bool = True, show: str = "HD", game_shading: bool = True) -> set[str]:
    return import_lok_area(file_path, unit_name, SR1, import_intros, scale, hd, import_original, show, game_shading)

def import_sr2_area(file_path: str, unit_name: str = "", import_intros: bool = True, scale: float = LOK_LEVEL_DEFAULT_SCALE, hd: bool = True, import_original: bool = True, show: str = "HD", game_shading: bool = True) -> set[str]:
    """Soul Reaver 2 or Defiance (the DRM version / the BIGFILE says which)."""
    return import_lok_area(file_path, unit_name, None, import_intros, scale, hd, import_original, show, game_shading)

