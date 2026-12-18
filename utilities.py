# ==========================================================================================
#   SHARED BLENDER HELPERS
#       Format-agnostic pieces every handler uses: Game IDs, Collections, The export-side
#       geometry flattener (scene meshes -> deduplicated vertices + faces grouped by material settings),
#       Import / export reports, Material blend settings and DDS loading fixes.
#
#       Scene BUILDING lives in data_handlers/ (model_handler: meshes and materials, skeleton_handler: armatures, animation_handler: actions);
#       Material settings and panels in xrm_ui.py; binary packing helpers in io.py.
# ==========================================================================================

import bpy, os, time, numpy as np
from pathlib import Path

from .io import Reader, Writer

IS_BLENDER_4_1 = bpy.app.version >= (4, 1, 0)

# ------------------------------------------------------------------------------------------
# GAMES
# ------------------------------------------------------------------------------------------

GAME_SRX = 'Soul Reaver I-II'
GAME_SR3 = 'Defiance'
GAME_TRX = 'Tomb Raider I-V'

# ------------------------------------------------------------------------------------------
# SHARED CONSTANTS
# ------------------------------------------------------------------------------------------

BLEND_MODES = ("OPAQUE", "ALPHA", "ADDITIVE")
"""The three render passes of every remaster shader table (SRM, TRM, Defiance), in file order. Faces are exported in this order inside each shader so its (offset, length) pairs describe contiguous index ranges."""

MAX_VERTEX_COUNT = 65535
"""Ceiling of the 16-bit index buffers."""

MAX_TEXTURE_COUNT = 255
"""Ceiling of the vertices' 8-bit (1-based) material index."""

LOD_SORT_FALLBACK = 10_000
"""Objects without a `_LOD_<n>` suffix sort to the end rather than failing the export."""

BONE_SLOTS = {GAME_SRX: 3, GAME_SR3: 4, GAME_TRX: 3}
"""Bone influences per vertex."""

MATERIAL_INDEX_BASE = {GAME_SRX: 1, GAME_SR3: 0, GAME_TRX: 1}
"""The vertex MaterialIndex is 1-based in SR I-II and TRM, 0-based in Defiance (RAZIEL_1.SRM: 1..12 for 12 textures; Defiance raziel_1.srm 0..7)."""

FACE_WINDING_REVERSED = {GAME_SRX: True, GAME_SR3: False, GAME_TRX: True}
"""Whether the FORMAT stores triangles reversed relative to Blender's winding. SR I-II / TRM: i3 -> i1; Defiance: i1 -> i3. The parsers and the writers both read this table so import and export can't drift apart."""

XRM_SPACE_ROOT = "xrm_space_root"
"""Custom property on the root empty an importer puts a model under to show it in Blender's orientation and scale (TRM: Y-down -> Z-up, 1/1024). Exporters work relative to it so the file keeps the game's own coordinates."""

DDS_PATCHED_FLAGS = 659463
"""DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | DDSD_MIPMAPCOUNT | DDSD_LINEARSIZE."""

# ------------------------------------------------------------------------------------------
# MATERIAL BLEND SETTINGS
# ------------------------------------------------------------------------------------------

def set_material_blend_mode(material: bpy.types.Material, mode: str) -> None:
    """Viewport / EEVEE blend settings for a game blend mode (any case): OPAQUE (and CLIP) render dithered, everything else blended.

    Blender 4.2 replaced blend_method with surface_render_method; whichever exists is set. The ADDITIVE / SUBTRACT look itself comes from the node graph (model_handler.build_material), not from these settings."""
    opaque = mode.upper() in ("OPAQUE", "CLIP")
    if hasattr(material, "blend_method"):          material.blend_method = 'OPAQUE' if opaque else 'BLEND'
    if hasattr(material, "surface_render_method"): material.surface_render_method = 'DITHERED' if opaque else 'BLENDED'
    if hasattr(material, "shadow_method"):         material.shadow_method = 'OPAQUE' if opaque else 'HASHED'

# ------------------------------------------------------------------------------------------
# VERTEX GROUPS / ARMATURES
# ------------------------------------------------------------------------------------------

def get_attached_skeleton(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The armature driving an object (itself, its Armature modifier's, or its armature parent), or None."""
    if obj.type == 'ARMATURE': return obj
    for modifier in obj.modifiers:
        if modifier.type == 'ARMATURE' and modifier.object: return modifier.object
    if obj.parent and obj.parent.type == 'ARMATURE': return obj.parent
    return None

def bone_group_ids(obj: bpy.types.Object, resolver=None) -> dict[int, int]:
    """{vertex group index: palette index}. `resolver(name) -> index or None` maps group names (default: the `bone_<id>` convention of the
    SRM / TRM importers)."""
    if resolver is None:
        def resolver(name):
            stem = name.split(".")[0]
            return int(stem[5:]) if stem.startswith("bone_") and stem[5:].isdigit() else None
    ids = {}
    for group in obj.vertex_groups:
        index = resolver(group.name)
        if index is not None: ids[group.index] = index
    return ids

def vertex_bone_data(obj: bpy.types.Object, mesh: bpy.types.Mesh, bone_slots: int, resolver=None, report: "ExportReport | None" = None) -> tuple[np.ndarray, np.ndarray]:
    """Per vertex, the strongest `bone_slots` influences as (palette indices, weights 0-255), shape (vertices, bone_slots); groups mapped by
    bone_group_ids(obj, resolver). Weighted groups that map to no bone, and vertices left without one in a skinned mesh, go to `report`.

    Dropped influences are the weakest; the kept ones are renormalised to sum to 255 (rounding remainder on the strongest), so a vertex with
    more influences than the format holds doesn't lose weight, and imported weights (n / 255) come back as the same bytes."""
    count = len(mesh.vertices)
    indices = np.zeros((count, bone_slots), dtype=np.uint8)
    weights = np.zeros((count, bone_slots), dtype=np.uint8)
    ids = bone_group_ids(obj, resolver)
    unmapped, unweighted = set(), 0

    for vertex in mesh.vertices:
        unmapped.update(group.group for group in vertex.groups if group.group not in ids and group.weight > 0.0)
        influences = sorted(((group.weight, ids[group.group]) for group in vertex.groups if group.group in ids and group.weight > 0.0), reverse=True)[:bone_slots]
        if not influences:
            unweighted += 1
            continue
        total = sum(weight for weight, _ in influences)
        quantised = [int(round(weight / total * 255.0)) for weight, _ in influences]
        quantised[0] += 255 - sum(quantised)
        for slot, ((_, bone), weight) in enumerate(zip(influences, quantised)):
            indices[vertex.index, slot] = bone & 0xFF
            weights[vertex.index, slot] = max(0, min(255, weight))

    if report is not None and unmapped:
        names = [obj.vertex_groups[index].name for index in sorted(unmapped) if index < len(obj.vertex_groups)]
        report.warn(f"'{obj.name}': {len(names)} vertex group(s) match no bone of the exported skeleton, their weights are dropped: {', '.join(names[:8])}{' ...' if len(names) > 8 else ''}")
    if report is not None and ids and unweighted: report.warn(f"'{obj.name}': {unweighted} vertices have no bone weights and won't follow the skeleton.")
    return indices, weights

# ------------------------------------------------------------------------------------------
# SCENE / OBJECTS
# ------------------------------------------------------------------------------------------

def format_elapsed(start_time: float) -> str:
    """'3 minutes and 12.40 seconds', or just '4.21 seconds'."""
    elapsed = time.time() - start_time
    minutes, seconds = int(elapsed // 60), elapsed % 60
    if minutes > 0: return f"{minutes} minute{'s' if minutes > 1 else ''} and {seconds:.2f} seconds"
    return f"{seconds:.2f} seconds"

import_failures: list[str] = []
"""Why the import that's running failed (fail_import), for the operator to report (BatchImportHelper.run_batch)."""

def fail_import(message: str) -> set[str]:
    """An importer's way out: the reason goes to the console and to the operator's report."""
    print(f"ERROR: {message}")
    import_failures.append(message)
    return {'CANCELLED'}

class ExportReport:
    """Collects an export's diagnostics. They're printed as they happen; finish() then folds them into the operator's reports, so an export
    with problems doesn't look like a good one when the console is closed."""

    def __init__(self, operator):
        self.operator = operator
        self.warnings: list[str] = []
        """Problems the file was still written with."""

    def warn(self, message: str) -> None:
        """A non-fatal problem, printed once however often it comes up."""
        if message in self.warnings: return
        self.warnings.append(message)
        print(f"WARNING: {message}")

    def error(self, message: str) -> set[str]:
        """A fatal problem; the exporter returns what this returns."""
        print(f"ERROR: {message}")
        self.operator.report({'ERROR'}, f"Export failed: {message}")
        return {'CANCELLED'}

    def finish(self, kind: str, file_path: str, start_time: float, detail: str = "") -> set[str]:
        """The success message, with every warning in the Info log and their count in the status bar."""
        message = f'Successfully exported {kind}: "{Path(file_path).name}" in {format_elapsed(start_time)}.'
        if detail: message = f"{message} {detail}"
        for warning in self.warnings: self.operator.report({'WARNING'}, warning)
        if self.warnings: self.operator.report({'WARNING'}, f"{message} {len(self.warnings)} warning(s); See the System Console.")
        else: self.operator.report({'INFO'}, message)
        print(f"\n{message}")
        return {'FINISHED'}

def leave_edit_mode() -> None:
    """Edit Mode keeps its changes to itself until it's left, so an export from it would write the mesh as it was before."""
    obj = bpy.context.active_object
    if obj is not None and obj.mode == 'EDIT': bpy.ops.object.mode_set(mode='OBJECT')

def collapse_outliner_after_import(depth: int = 2) -> None:
    """Fold every Outliner down to `depth` levels once it has redrawn (Scene Collection, then its collections): a level's parent collection
    shows its sub-collections (rooms, objects, characters, ...) folded instead of every object in them. Blender keeps the open / closed
    state out of Python's reach, so this runs the Outliner's own "one level" operator: fold everything, then open `depth` levels.
    Nothing happens without a UI (background runs)."""
    if bpy.app.background: return
    def fold():
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                if area.type != 'OUTLINER': continue
                region = next((r for r in area.regions if r.type == 'WINDOW'), None)
                if region is None: continue
                try:
                    with bpy.context.temp_override(window=window, area=area, region=region):
                        for _ in range(12): bpy.ops.outliner.show_one_level(open=False)
                        for _ in range(depth): bpy.ops.outliner.show_one_level(open=True)
                except RuntimeError as error: print(f"WARNING: Could not fold the Outliner: {error}")
                area.tag_redraw()
        return None
    bpy.app.timers.register(fold, first_interval=0.2)

def get_or_create_collection(name: str) -> bpy.types.Collection:
    """A scene collection by name, created and linked to the scene if it doesn't exist yet."""
    collection = bpy.data.collections.get(name)
    if not collection:
        collection = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(collection)
    return collection

def get_lod_index(name: str) -> int:
    """The trailing n of a `<base>_LOD_<n>` object name (LOD_SORT_FALLBACK without one)."""
    marker = name.rfind("_LOD_")
    if marker < 0: return LOD_SORT_FALLBACK
    try: return int(name[marker + 5:].split(".")[0])
    except ValueError: return LOD_SORT_FALLBACK

def collect_exportable_meshes(context, sort_by_lod: bool = False) -> list[bpy.types.Object]:
    """Every visible mesh in the scene, optionally ordered by its `_LOD_<n>` suffix."""
    meshes = [obj for obj in context.scene.objects if obj.type == 'MESH' and not obj.hide_get()]
    if sort_by_lod: meshes.sort(key=lambda o: get_lod_index(o.name))
    return meshes

def export_matrix(obj: bpy.types.Object):
    """The object's matrix in the game's space: matrix_world, relative to the nearest ancestor marked XRM_SPACE_ROOT when there is one."""
    parent = obj.parent
    while parent is not None:
        if parent.get(XRM_SPACE_ROOT): return parent.matrix_world.inverted_safe() @ obj.matrix_world
        parent = parent.parent
    return obj.matrix_world

def import_under_space_root(import_one, path: str, scale: float) -> set[str]:
    """Run `import_one(path)` and parent the top-level objects it created to a `<collection>_Root` empty that scales game units to Blender
    ones. The root is marked XRM_SPACE_ROOT, so exporting from under it writes the original coordinates back."""
    before = {obj.as_pointer() for obj in bpy.data.objects}
    result = import_one(path)
    top = [obj for obj in bpy.data.objects if obj.as_pointer() not in before and obj.parent is None]
    if not top: return result

    collection = top[0].users_collection[0] if top[0].users_collection else bpy.context.scene.collection
    root = bpy.data.objects.new(f"{collection.name}_Root", None)
    root.empty_display_type, root.empty_display_size = 'ARROWS', 0.25
    root.scale = (scale, scale, scale)
    root[XRM_SPACE_ROOT] = True
    collection.objects.link(root)
    for obj in top: obj.parent = root
    return result

def world_positions(obj: bpy.types.Object) -> np.ndarray:
    """The object's vertex positions in export space (world, or relative to an XRM_SPACE_ROOT ancestor), (n, 3) float64."""
    mesh = obj.data
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(export_matrix(obj), dtype=np.float64)
    return co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]

def compute_bounding_sphere(objects: list[bpy.types.Object]) -> tuple[float, float, float, float]:
    """World-space (center xyz, radius) over every vertex: the box centre and the farthest vertex from it (Defiance header culling sphere)."""
    points = [world_positions(obj) for obj in objects if len(obj.data.vertices)]
    if not points: return (0.0, 0.0, 0.0, 0.0)
    points = np.concatenate(points)
    center = (points.max(axis=0) + points.min(axis=0)) * 0.5
    return (*center.tolist(), float(np.sqrt(((points - center) ** 2).sum(axis=1).max())))

# ------------------------------------------------------------------------------------------
# EXPORT GEOMETRY
# ------------------------------------------------------------------------------------------

def loop_normals(mesh: bpy.types.Mesh) -> np.ndarray:
    """Per-corner normals, (loops, 3): the custom split normals an import set (vertex normals would lose them and hard edges).
    Mesh.corner_normals on 4.1+, MeshLoop.normal before that."""
    values = np.empty(len(mesh.loops) * 3, dtype=np.float32)
    corner_normals = getattr(mesh, "corner_normals", None)
    if corner_normals is not None and len(corner_normals) == len(mesh.loops): corner_normals.foreach_get("vector", values)
    else:
        if hasattr(mesh, "calc_normals_split"): mesh.calc_normals_split()
        mesh.loops.foreach_get("normal", values)
    return values.reshape(-1, 3)

def verify_exported_winding(positions: np.ndarray, normals: np.ndarray, faces: np.ndarray, report: ExportReport) -> None:
    """Check, on a sample, that the triangles (Blender winding) face the way their normals point, and warn if most don't.

    Every retail model imports with ~100% agreement (SR I-II, Defiance, TRM alike once the writer's FACE_WINDING_REVERSED is applied), so a
    low score means flipped faces or normals: the model renders inside out in game while Blender (no backface culling) shows it fine."""
    if not len(faces): return
    sample = faces[::max(1, len(faces) // 2000)]
    p = positions[sample]
    geometric = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    valid = (geometric ** 2).sum(axis=1) > 1e-12
    if not valid.any(): return
    agree = float(((geometric * normals[sample].sum(axis=1)).sum(axis=1) > 0.0)[valid].mean())
    print(f"  Winding Check: {agree:.1%} of the triangles face along their normals")
    if agree <= 0.5: report.warn(f"Only {agree:.1%} of the triangles face along their normals: the model will very likely render inside out in game "
                                 "(Blender doesn't backface-cull, so it looks fine there). Recalculate the normals or flip the faces before exporting.")

def collect_export_geometry(objects: list[bpy.types.Object], game: str, report: ExportReport, chunk_key=lambda settings: (), bone_resolver=None, texture_order=()) -> dict:
    """Flatten meshes into what SRM / TRM writers need: deduplicated vertices, triangles in BLENDER winding, the texture table and the
    shader chunks.

    Faces are grouped by their material's settings (xrm_ui.material_settings), never by material names:
        chunk_key(settings) -> hashable   which shader record a face lands in (Defiance: one per material, SR I-II: one per type/draw group, TRM: a single one)
        inside a chunk: blend mode (BLEND_MODES order), then texture
    so every chunk's three blend-mode ranges are contiguous. Vertices are split wherever position, normal, UV, weights or texture differ.
    bone_resolver: vertex group name -> palette index (see bone_group_ids).
    texture_order: texture names to list first, in this order (the reference's table, so a round trip keeps every texture index).
    Check the result with geometry_limit_error before writing it.

    Returns {positions (n,3), normals (n,3) unit, tangents (n,3), uvs (n,2) Blender convention, bone_indices / bone_weights (n, slots) uint8,
    texture_index (n,) 0-based, faces (m,3), textures [name], texture_maps [set], chunks [{settings, ranges {mode: (offset, length)}}]}
    (ranges in INDEX units, ready for the shader record)."""
    from .xrm_ui import material_settings

    bone_slots = BONE_SLOTS[game]
    textures: list[str] = []
    texture_maps: list[set] = []
    chunk_keys: dict = {}          # key -> representative settings
    parts = []                     # per object arrays, concatenated below
    face_groups = []               # per object (chunk key id, mode, texture) per triangle

    for obj in objects:
        mesh = obj.data
        if not len(mesh.polygons): continue
        mesh.calc_loop_triangles()

        # -- per material slot: settings -> (chunk id, mode, texture index) --
        slot_info = []
        for slot in obj.material_slots or [None]:
            settings = material_settings(slot.material if slot else None)
            texture = settings["texture"] or "DEFAULT"
            if texture not in textures:
                textures.append(texture); texture_maps.append(set())
            texture_index = textures.index(texture)
            texture_maps[texture_index] |= settings["maps"]
            key = chunk_key(settings)
            if key not in chunk_keys: chunk_keys[key] = settings
            slot_info.append((list(chunk_keys).index(key), BLEND_MODES.index(settings["blend_mode"]) if settings["blend_mode"] in BLEND_MODES else 0, texture_index))
        slot_info = np.asarray(slot_info, dtype=np.int64)

        # -- triangles --
        tri_count = len(mesh.loop_triangles)
        tri_loops = np.empty(tri_count * 3, dtype=np.int64); mesh.loop_triangles.foreach_get("loops", tri_loops)
        tri_poly = np.empty(tri_count, dtype=np.int64); mesh.loop_triangles.foreach_get("polygon_index", tri_poly)
        poly_material = np.empty(len(mesh.polygons), dtype=np.int64); mesh.polygons.foreach_get("material_index", poly_material)
        tri_info = slot_info[np.clip(poly_material[tri_poly], 0, len(slot_info) - 1)]
        tri_loops = tri_loops.reshape(-1, 3)

        # -- per corner attributes --
        loop_count = len(mesh.loops)
        loop_vertex = np.empty(loop_count, dtype=np.int64); mesh.loops.foreach_get("vertex_index", loop_vertex)
        loop_totals = np.empty(len(mesh.polygons), dtype=np.int64); mesh.polygons.foreach_get("loop_total", loop_totals)
        loop_poly = np.repeat(np.arange(len(mesh.polygons)), loop_totals)
        loop_texture = slot_info[np.clip(poly_material[loop_poly], 0, len(slot_info) - 1), 2]

        object_matrix = export_matrix(obj)
        matrix = np.array(object_matrix, dtype=np.float64)
        normal_matrix = np.array(object_matrix.inverted_safe().transposed().to_3x3(), dtype=np.float64)
        if object_matrix.determinant() < 0.0: tri_loops = tri_loops[:, ::-1] # a mirrored object turns its faces over
        positions = world_positions(obj)[loop_vertex]
        normals = loop_normals(mesh).astype(np.float64) @ normal_matrix.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

        uvs = np.zeros((loop_count, 2), dtype=np.float32)
        tangents = np.zeros((loop_count, 3), dtype=np.float32)
        if mesh.uv_layers.active:
            mesh.uv_layers.active.data.foreach_get("uv", uvs.ravel())
            try:
                mesh.calc_tangents(uvmap=mesh.uv_layers.active.name)
                mesh.loops.foreach_get("tangent", tangents.ravel())
            except RuntimeError as error: report.warn(f"'{obj.name}': tangents couldn't be calculated ({error}); Writing flat ones.")
        tangents = tangents.astype(np.float64) @ matrix[:3, :3].T
        tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)

        bone_indices, bone_weights = vertex_bone_data(obj, mesh, bone_slots, bone_resolver, report)
        parts.append((positions, normals, tangents, uvs, bone_indices[loop_vertex], bone_weights[loop_vertex], loop_texture))
        face_groups.append((tri_loops, tri_info))

    if not parts: return {"positions": np.zeros((0, 3)), "normals": np.zeros((0, 3)), "tangents": np.zeros((0, 3)), "uvs": np.zeros((0, 2)),
                          "bone_indices": np.zeros((0, bone_slots), np.uint8), "bone_weights": np.zeros((0, bone_slots), np.uint8), "texture_index": np.zeros(0, np.int64),
                          "faces": np.zeros((0, 3), np.int64), "textures": [], "texture_maps": [], "chunks": []}

    positions, normals, tangents, uvs, bone_indices, bone_weights, loop_texture = (np.concatenate(column) for column in zip(*parts))

    # -- texture table: the reference's names first, in its order; new ones after, in first-use order --
    ranked = [name for name in texture_order if name in textures] + [name for name in textures if name not in texture_order]
    remap = np.array([ranked.index(name) for name in textures], dtype=np.int64)
    texture_maps = [texture_maps[textures.index(name)] for name in ranked]
    textures, loop_texture = ranked, remap[loop_texture]
    for _, tri_info in face_groups: tri_info[:, 2] = remap[tri_info[:, 2]]

    # -- deduplicate corners into vertices (first occurrence order, so output is stable) --
    keys = np.column_stack([np.round(positions, 6), np.round(normals, 4), np.round(uvs.astype(np.float64), 6), bone_indices, bone_weights, loop_texture])
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    loop_to_vertex, keep = rank[inverse.ravel()], first[order]

    # -- order triangles: chunk, then blend mode, then texture --
    offsets = np.cumsum([0] + [len(part[0]) for part in parts[:-1]])
    faces = np.concatenate([loop_to_vertex[tris + offset] for (tris, _), offset in zip(face_groups, offsets)])
    info = np.concatenate([tri_info for _, tri_info in face_groups])
    sort = np.lexsort((info[:, 2], info[:, 1], info[:, 0]))
    faces, info = faces[sort], info[sort]

    chunks = []
    settings_by_id = list(chunk_keys.values())
    for chunk_id in range(len(chunk_keys)):
        rows = np.nonzero(info[:, 0] == chunk_id)[0]
        if not len(rows): continue
        end = int(rows[-1] + 1) * 3
        ranges = {}
        for mode_index, mode in enumerate(BLEND_MODES):
            mode_rows = rows[info[rows, 1] == mode_index]
            ranges[mode] = (int(mode_rows[0]) * 3, len(mode_rows) * 3) if len(mode_rows) else (end, 0)
        chunks.append({"settings": settings_by_id[chunk_id], "ranges": ranges, "textures": sorted(set(info[rows, 2].tolist()))})

    result = {"positions": positions[keep], "normals": normals[keep], "tangents": tangents[keep], "uvs": uvs[keep],
              "bone_indices": bone_indices[keep], "bone_weights": bone_weights[keep], "texture_index": loop_texture[keep],
              "faces": faces, "textures": textures, "texture_maps": texture_maps, "chunks": chunks}

    verify_exported_winding(result["positions"], result["normals"], faces, report)
    return result

def geometry_limit_error(geometry: dict) -> str | None:
    """Why collect_export_geometry's result can't be written (the formats index vertices with 16 bits and textures with 8), or None."""
    vertices, textures = len(geometry["positions"]), len(geometry["textures"])
    if not vertices: return "Every mesh was empty; there is nothing to export."
    if vertices > MAX_VERTEX_COUNT: return f"{vertices} vertices after splitting UV / normal seams; a mesh can hold {MAX_VERTEX_COUNT} at most. Decimate or split it."
    if textures > MAX_TEXTURE_COUNT: return f"{textures} textures; a mesh can hold {MAX_TEXTURE_COUNT} at most."
    return None

# ------------------------------------------------------------------------------------------
# TEXTURES
# ------------------------------------------------------------------------------------------

dds_checked: set = set()
"""Paths patch_dds_flags already handled this session."""

def patch_dds_flags(path: str) -> None:
    """Give a DDS the header flags Blender needs (The games ship without DDSD_CAPS which Blender needs it to render properly).

    Reads the flags first and writes only when they differ: A level references hundreds of DDS files and rewriting and logging each one on every import was a large part of the import time."""
    key = os.path.normcase(os.path.abspath(path))
    if key in dds_checked: return
    try:
        with open(path, "rb") as f:
            f.seek(8)
            current = f.read(4)
        if len(current) != 4 or Reader(current).uint32() != DDS_PATCHED_FLAGS:
            with open(path, "r+b") as f:
                f.seek(8)
                Writer(f).uint32(DDS_PATCHED_FLAGS)
            print(f"  Patched the DDS flags of {os.path.basename(path)}")
        dds_checked.add(key)
    except OSError as error: print(f"  WARNING: Could not patch the DDS flags of {path}: {error}")

# ==========================================================================================
#   PATH FIELDS
#       Blender can't open a second file browser while an import or export browser is open, so
#       a path field has no folder button: it is a text field (type or paste a path) with an
#       eyedropper. Click the eyedropper, then the file in the browser's list: the field gets
#       that file and the browser goes back to the file it had, so the main path stays. For a
#       folder field, click the eyedropper, then the folder (which opens it): the field gets
#       that folder and the browser goes back to where it was.
# ==========================================================================================

class XRM_OT_pick_browser_file(bpy.types.Operator):
    """Pick this field's file or folder: click here, then it in the list (Esc or right-click cancels)"""
    bl_idname = "xrm.pick_browser_file"
    bl_label = "Pick a File"
    bl_options = {'INTERNAL'}
    target: bpy.props.StringProperty(options={'HIDDEN'}) # type: ignore
    extensions: bpy.props.StringProperty(options={'HIDDEN'}, description="Accepted endings, separated by ';'") # type: ignore
    folder: bpy.props.BoolProperty(options={'HIDDEN'}, description="The field takes a folder") # type: ignore

    def invoke(self, context, event):
        space = context.space_data
        operator = getattr(space, "active_operator", None) if space and space.type == 'FILE_BROWSER' else None
        if operator is None or not hasattr(operator, self.target):
            self.report({'ERROR'}, "Use it from the import or export file browser."); return {'CANCELLED'}
        self.space, self.operator = space, operator
        self.main_file, self.main_directory = space.params.filename, space.params.directory
        self.endings = tuple(e for e in self.extensions.lower().split(";") if e)
        self.timer = context.window_manager.event_timer_add(0.05, window=context.window)
        context.window_manager.modal_handler_add(self)
        context.window.cursor_modal_set('EYEDROPPER')
        if self.folder: self.report({'INFO'}, "Click the folder to use (Esc cancels).")
        else: self.report({'INFO'}, f"Click the {' / '.join(self.endings) or ''} file to use (Esc cancels).")
        return {'RUNNING_MODAL'}

    def finish(self, context) -> None:
        context.window_manager.event_timer_remove(self.timer)
        context.window.cursor_modal_restore()

    def restore_main_file(self) -> None:
        if self.space.params.directory != self.main_directory: self.space.params.directory = self.main_directory
        self.space.params.filename = self.main_file
        try:
            self.space.deselect_all()
            if self.main_file: self.space.activate_file_by_relative_path(relative_path=self.main_file)
        except RuntimeError: pass  # the list of the folder just restored may not be loaded yet

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            self.restore_main_file(); self.finish(context); return {'CANCELLED'}
        if event.type != 'TIMER': return {'PASS_THROUGH'}
        directory = self.space.params.directory
        if self.folder:
            # A click on a folder opens it: the folder the browser moved to is the pick.
            if directory == self.main_directory: return {'PASS_THROUGH'}
            if isinstance(directory, bytes): directory = directory.decode("utf-8", "replace")
            setattr(self.operator, self.target, bpy.path.abspath(directory))
        else:
            name = self.space.params.filename
            if not name or name == self.main_file: return {'PASS_THROUGH'}
            if self.endings and not name.lower().endswith(self.endings):
                self.report({'WARNING'}, f"{name} isn't a {' / '.join(self.endings)} file; pick another (Esc cancels).")
                self.restore_main_file()
                return {'PASS_THROUGH'}
            if isinstance(directory, bytes): directory = directory.decode("utf-8", "replace")
            setattr(self.operator, self.target, os.path.join(bpy.path.abspath(directory), name))
        self.restore_main_file()
        self.finish(context)
        return {'FINISHED'}

def draw_path_field(layout, operator, name: str, label: str, extensions: str = "", folder: bool = False) -> None:
    """A path field: its label (written here, not looked up from the operator), the text field and the eyedropper."""
    column = layout.column(align=True)
    column.label(text=label)
    row = column.row(align=True)
    row.prop(operator, name, text="")
    pick = row.operator(XRM_OT_pick_browser_file.bl_idname, text="", icon='EYEDROPPER')
    pick.target, pick.extensions, pick.folder = name, extensions, folder
