# ==========================================================================================
#   io_scene_xrm - LEGACY OF KAIN AND TOMB RAIDER REMASTERS MODDING PLUGIN
#       Operator definitions, menu wiring and registration.
#
#       The actual work lives elsewhere:
#           data_format_parsers/   binary readers and writers, one module per format (no bpy)
#           data_handlers/         Blender-side scene building and export, by concern:
#                                    model_handler      meshes, materials; TRM, SRM, LoK original objects
#                                    skeleton_handler   armatures, skinning; TR rigs, LoK segment skeletons
#                                    animation_handler  Actions; TR head rig animation / lip sync
#                                    level_handler      TR I-V levels, LoK area units (HD + Original sets)
#                                    aod_handler        Angel of Darkness: CHR / TMT / MSH / GMX
#           xrm_ui.py              material settings (material.xrm), panels and tools
#           utilities.py           shared export helpers and constants
#           aod_common.py          the Angel of Darkness format layer (pure Python)
# ==========================================================================================

import bpy, bpy.utils.previews, os, time, traceback
from bpy_extras.io_utils import ImportHelper, ExportHelper
from bpy.props import StringProperty, BoolProperty, FloatProperty, EnumProperty, CollectionProperty
from bpy.types import Operator, OperatorFileListElement

from .utilities import XRM_OT_pick_browser_file, draw_path_field, GAME_SRX, GAME_SR3, fail_import, format_elapsed, import_failures, import_under_space_root, leave_edit_mode
from .xrm_ui import register_ui, unregister_ui
from .data_handlers.model_handler import import_sr_model, export_sr_model, import_tr_model, import_tr_lara, import_tr_animations, tr_lara_part_kind, tr_lara_rig_of, export_tr_model, import_sr1_object, import_sr2_object, import_lok_animations
from .data_handlers.animation_handler import import_tr_lipsync
from .data_handlers.aod_handler import import_aod_model, import_aod_morph, import_aod_msh, export_aod_model, export_aod_morph, export_aod_msh, import_aod_level, import_aod_animations, aod_export_armature
from .data_handlers.level_handler import import_tr_level, import_sr1_area, import_sr2_area

# Plugin Information / Metadata
bl_info = {
    "name": "Legacy of Kain and Tomb Raider Remasters Modding Plugin",
    "description": "Import and export models, skeletons, animations and levels of the Tomb Raider I-VI and Legacy of Kain Remasters",
    "author": "Dodylectable",
    "blender": (4, 0, 0),
    "version": (2, 0, 0),
    "location": "File > Import-Export",
    "support": "COMMUNITY",
    "category": "Import-Export"
}

# ==========================================================================================
# ICONS
# Oooh, fancy!
# ==========================================================================================

custom_icons = None
"""The loaded preview collection. None until register_icons() runs, so an unregister after a failed registration doesn't trip over a missing global."""

def register_icons() -> None:
    """Register the custom icon images that our plugin uses!"""
    global custom_icons

    icon_dir = os.path.join(os.path.dirname(__file__), "icons")
    preview_collection = bpy.utils.previews.new()

    for icon_name in ["SR3", "SRX", "TRX"]:
        path = os.path.join(icon_dir, icon_name + ".png")
        if os.path.exists(path): preview_collection.load(icon_name, path, 'IMAGE')

    custom_icons = preview_collection

def unregister_icons() -> None:
    """Unregister the custom icons we've loaded."""
    global custom_icons

    if custom_icons:
        bpy.utils.previews.remove(custom_icons)
        custom_icons = None

def get_icon(icon_name):
    """Get an icon from the list of custom icons!"""
    if not custom_icons: return None
    return custom_icons.get(icon_name)

def get_icon_by_id(icon_name) -> int:
    """Get a custom icon's ID, or 0 (no icon) if it isn't loaded."""
    icon = get_icon(icon_name)
    if icon is None:
        print(f"WARNING: Icon {icon_name} is missing or the icons were never loaded.")
        return 0

    return icon.icon_id

# ==========================================================================================
# SHARED OPERATOR MIXINS
# ==========================================================================================

def scene_has_mesh(operator_class, context, message: str = "The scene has no mesh to export") -> bool:
    """Poll of the model exporters and of the importers that add to a mesh: greyed out (with a tooltip saying why) until the scene has one."""
    if any(obj.type == 'MESH' for obj in context.scene.objects): return True
    operator_class.poll_message_set(message)
    return False

class ReferenceExportHelper:
    """Shared plumbing for the exporters that need a REFERENCE file (SRM, TRM).

    Both formats hold data we can't author from scratch yet (SRM's skeleton block, TRM's facial
    animation block) so the file the user picks in the browser is the file we COPY those blocks
    out of, not the file we write to. The output lands beside it, named after the active object."""

    @classmethod
    def poll(cls, context): return scene_has_mesh(cls, context)

    def resolve_export_paths(self, context, extension: str):
        """Returns (reference_path, output_path), or (None, None) if there's no active object."""
        reference_path = self.filepath

        obj = context.active_object
        if not obj:
            self.report({'ERROR'}, "Export failed: No active object; The export's file name is taken from it.")
            return None, None

        output_dir = os.path.dirname(reference_path)

        # Strip anything the filesystem might object to before using the object's name.
        clean_name  = "".join(c for c in obj.name if c.isalnum() or c in (' ', '_', '-')).rstrip()
        output_path = os.path.join(output_dir, f"{clean_name}{extension}")

        print(f"\nReference File: {reference_path}")
        return reference_path, output_path

class BatchImportHelper(ImportHelper):
    """ImportHelper that takes several files at once: select many in the file browser (Shift / Ctrl click, or A) and the importer runs
    once per file. A file that fails is reported and skipped; the rest still import."""
    files: CollectionProperty(name="File Path", type=OperatorFileListElement, options={'HIDDEN', 'SKIP_SAVE'}) # type: ignore
    directory: StringProperty(subtype='DIR_PATH', options={'HIDDEN', 'SKIP_SAVE'}) # type: ignore

    asset_kind: str = "model"
    """What the importer imports, in its messages."""

    option_order: tuple = ()
    """The order the options are drawn in within their group (empty = the order they're declared in)."""

    option_needs: dict = {}
    """{option: the option (or tuple of options) it needs}: an option is greyed out while one it needs is off."""

    @staticmethod
    def option_group(prop) -> int:
        """Every importer lays its options out the same way: the Blender Scale / Orientation toggle, the Scale it enables, then the names
        (text fields), the other values and last the checkboxes."""
        if prop.identifier == "blender_space": return 0
        if prop.identifier == "scale": return 1
        if prop.type == 'STRING': return 2
        if prop.type != 'BOOLEAN': return 3
        return 4

    def draw(self, context):
        layout = self.layout
        layout.use_property_split, layout.use_property_decorate = True, False
        props = self.properties.bl_rna.properties
        names = self.option_order or [prop.identifier for prop in props if prop.identifier != "rna_type" and not prop.is_hidden]
        names = sorted(names, key=lambda name: self.option_group(props[name])) # stable: option_order still decides within a group
        previous = None
        for name in names:
            group = self.option_group(props[name])
            if group == 4 and previous is not None and previous != 4: layout.separator()
            previous = group
            needs = self.option_needs.get(name, ())
            row = layout.row()
            row.enabled = all(getattr(self, need) for need in ((needs,) if isinstance(needs, str) else needs))
            row.prop(self, name)

    def in_blender_space(self, import_one):
        """`import_one` wrapped so what it creates lands under a scaled root when the operator's Blender Scale option is on."""
        if not getattr(self, "blender_space", False): return import_one
        return lambda path: import_under_space_root(import_one, path, self.scale)

    def import_paths(self) -> list[str]:
        paths = [os.path.join(self.directory, f.name) for f in self.files if f.name] if self.directory else []
        return paths or [self.filepath]

    def asset_label(self, path: str) -> str:
        """What a file is called in the messages: its name, or the asset's when it comes out of a BIGFILE."""
        name = os.path.basename(path)
        asset = getattr(self, "asset_name", "")
        return f"{asset} ({name})" if asset and name.upper().endswith(".DAT") else name

    def run_batch(self, import_one, paths: list[str] | None = None, label: str = "") -> set[str]:
        """Call import_one(path) for every selected file (or `paths`), reporting each one; FINISHED when at least one import finished.
        label: what to call it in the messages (default: the file)."""
        leave_edit_mode()
        paths = self.import_paths() if paths is None else paths
        if not any(os.path.basename(path) for path in paths): # Import pressed with only a folder open
            self.report({'ERROR'}, "No file selected.")
            return {'CANCELLED'}
        finished, failed, batch_start = 0, [], time.time()
        for path in paths:
            name, start_time = label or self.asset_label(path), time.time()
            import_failures.clear()
            try: result = import_one(path)
            except Exception as error:
                traceback.print_exc()
                result = fail_import(str(error) or type(error).__name__)
            if result and 'FINISHED' in result:
                finished += 1
                message = f'Successfully imported {self.asset_kind}: "{name}" in {format_elapsed(start_time)}.'
                print(f"\n{message}")
                if len(paths) == 1: self.report({'INFO'}, message)
            else: failed.append(f"Failed to import {name}: {' '.join(import_failures) or 'see the System Console.'}")
        if len(paths) > 1: self.report({'INFO'}, f"Successfully imported {finished} of {len(paths)} files in {format_elapsed(batch_start)}.")
        for message in failed: self.report({'WARNING'} if finished else {'ERROR'}, message)
        return {'FINISHED'} if finished else {'CANCELLED'}

# Property blocks that every importer shares, defined once so the wording can't drift.
def recalculate_normals_prop():
    return BoolProperty(
        name="Recalculate Normals",
        description="Ignore the normals stored in the file and let Blender calculate smooth ones (off = the game's normals, hard edges included)",
        default=False,
    )

def material_colors_prop():
    return BoolProperty(
        name="Assign Material Colors",
        description="Assign random colors to the model's materials to help with distinguishing submeshes.",
        default=True,
    )

def blender_scale_prop():
    return BoolProperty(
        name="Blender Scale",
        description="Scale the model to metres under a <name>_Root empty, like the level importers. Exporting from under that root writes the original coordinates back, so the option can stay on for round trips",
        default=True,
    )

def scale_prop(default: float, description: str):
    return FloatProperty(name="Scale", description=description, default=default, min=1e-6, max=1.0, precision=6)

LOK_SCALE_DESCRIPTION = "Blender units per game unit (1/512, like the area importers)"
AOD_SCALE_DESCRIPTION = "Blender units per AoD unit (1/400: Lara is about 1.75 m)"

def import_textures_prop():
    return BoolProperty(
        name="Import Textures",
        description="Import the model's textures while we're at it. IMPORTANT: You must be importing from the game's directory for it to work properly.",
        default=True,
    )

# ==========================================================================================
# IMPORTERS
# ==========================================================================================

class LoKSourceMixin:
    """Legacy of Kain originals come from LOOSE files (an extracted tree that keeps the game's paths) or straight from the game's BIGFILE:
    pick a BIGFILE.DAT / bigfile.x64.dat and type the name. Whatever else the import needs (textures, an area's objects, HD data) is read
    from the same source, falling back to the install's BIGFILE for loose trees that live under it."""
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="") # type: ignore

def area_props():
    """Shared by the LoK area importers (same options as the TR level importer)."""
    return dict(
        scale=FloatProperty(name="Scale", description="Blender units per game unit", default=1.0 / 512.0, min=1e-6, max=1.0, precision=6),
        hd_set=BoolProperty(name="HD Set", description="The remaster: the terrain with its HD textures and the remastered models", default=True),
        import_original=BoolProperty(name="Original Set", description="The original game: the terrain with its original textures and the original objects", default=True),
        show=EnumProperty(name="Show", description="Which set starts visible (switch with the eye icon in the Outliner)", items=(("HD", "HD", "Show the remastered set"), ("ORIGINAL", "Original", "Show the original set")), default="HD"),
        game_shading=BoolProperty(name="Game Shading", description="Emit texture x baked vertex light (the game's look); off = textures on Principled BSDFs lit by Blender", default=True),
        import_intros=BoolProperty(name="Objects (Intros)", description="Place the unit's intros as instances of their objects (the remastered model in the HD set when there is one)", default=True),
    )

AREA_OPTION_ORDER = ("scale", "asset_name", "hd_set", "import_original", "show", "game_shading", "import_intros")
AREA_OPTION_NEEDS = {"show": ("hd_set", "import_original")}
OBJECT_OPTION_ORDER = ("blender_space", "scale", "asset_name", "import_skeleton", "import_animations", "root_motion")
OBJECT_OPTION_NEEDS = {"scale": "blender_space", "import_animations": "import_skeleton", "root_motion": ("import_skeleton", "import_animations")}
MESH_OPTION_NEEDS = {"scale": "blender_space"}

class ImportSR1Original(Operator, BatchImportHelper, LoKSourceMixin):
    """Import Soul Reaver (original) objects: loose kain2/object/<name>/<name>.pcm files, or <name> from 1/BIGFILE.DAT (the install's loose OBJECT/ files win, like the game). Textures from TEXTURES.BIG"""
    bl_idname = "import_sr1.original"
    bl_label = "Legacy of Kain: Soul Reaver (Original) Object (.PCM / BIGFILE.DAT)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".PCM"
    filter_glob: StringProperty(default="*.PCM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="raziel") # type: ignore
    import_skeleton: BoolProperty(name="Import Skeleton", description="One bone per model segment (bone_<segment>, the names the remastered SRMs use), vertices weighted to their segment", default=True) # type: ignore
    import_animations: BoolProperty(name="Import Animations", description="The object's animations as Actions on its armature (needs Import Skeleton)", default=False) # type: ignore
    root_motion: BoolProperty(name="Root Motion", description="Move the root segment along the animation's root translation (the game moves the object instead)", default=False) # type: ignore
    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 512.0, LOK_SCALE_DESCRIPTION) # type: ignore

    option_order, option_needs = OBJECT_OPTION_ORDER, OBJECT_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_sr1_object(path, self.asset_name, self.import_skeleton, self.import_animations, self.root_motion)))

# ------------------------------------------------------------------------------------------

class ImportSR1Area(Operator, BatchImportHelper, LoKSourceMixin):
    """Import Soul Reaver area units as an HD and an Original set: loose kain2/area/<area>/bin/<unit>.pcm files, or <unit> from 1/BIGFILE.DAT (the install's loose AREA/ units win, like the game)"""
    bl_idname = "import_sr1.area"
    bl_label = "Legacy of Kain: Soul Reaver Area (.PCM / BIGFILE.DAT)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "area"

    filename_ext = ".PCM"
    filter_glob: StringProperty(default="*.PCM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="under1") # type: ignore
    __annotations__.update(area_props())
    option_order, option_needs = AREA_OPTION_ORDER, AREA_OPTION_NEEDS

    def execute(self, context): return self.run_batch(lambda path: import_sr1_area(path, self.asset_name, self.import_intros, self.scale, self.hd_set, self.import_original, self.show, self.game_shading))

# ------------------------------------------------------------------------------------------

class ImportSR2Original(Operator, BatchImportHelper, LoKSourceMixin):
    """Import Soul Reaver 2 (original) objects: loose PCEnglish/<name>.drm files (the .vrm beside them), or <name> from 2/BIGFILE.DAT"""
    bl_idname = "import_sr2.original"
    bl_label = "Legacy of Kain: Soul Reaver 2 (Original) Object (.DRM / BIGFILE.DAT)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".DRM"
    filter_glob: StringProperty(default="*.DRM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="raziel") # type: ignore
    import_skeleton: BoolProperty(name="Import Skeleton", description="One bone per model segment (bone_<segment>, the names the remastered SRMs use), vertices weighted to their segment", default=True) # type: ignore
    import_animations: BoolProperty(name="Import Animations", description="The object's animations as Actions on its armature (needs Import Skeleton)", default=False) # type: ignore
    root_motion: BoolProperty(name="Root Motion", description="Move the root segment along the animation's root translation (the game moves the object instead)", default=False) # type: ignore
    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 512.0, LOK_SCALE_DESCRIPTION) # type: ignore

    option_order, option_needs = OBJECT_OPTION_ORDER, OBJECT_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_sr2_object(path, self.asset_name, self.import_skeleton, self.import_animations, self.root_motion)))

# ------------------------------------------------------------------------------------------

class ImportSR2Area(Operator, BatchImportHelper, LoKSourceMixin):
    """Import Soul Reaver 2 area units as an HD and an Original set: loose PCEnglish/<unit>.drm files (.vrm and objects beside them), or <unit> from 2/BIGFILE.DAT"""
    bl_idname = "import_sr2.area"
    bl_label = "Legacy of Kain: Soul Reaver 2 Area (.DRM / BIGFILE.DAT)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "area"

    filename_ext = ".DRM"
    filter_glob: StringProperty(default="*.DRM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="pillars6a") # type: ignore
    __annotations__.update(area_props())
    option_order, option_needs = AREA_OPTION_ORDER, AREA_OPTION_NEEDS

    def execute(self, context): return self.run_batch(lambda path: import_sr2_area(path, self.asset_name, self.import_intros, self.scale, self.hd_set, self.import_original, self.show, self.game_shading))

# ------------------------------------------------------------------------------------------

class ImportDefianceOriginal(Operator, BatchImportHelper, LoKSourceMixin):
    """Import Defiance (original) objects: loose PCEnglish/<name>.x64.drm files (the .x64.vrm beside them), or <name> from bigfile.x64.dat"""
    bl_idname = "import_sr3.original"
    bl_label = "Legacy of Kain: Defiance (Original) Object (.X64.DRM / BIGFILE.X64.DAT)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".DRM"
    filter_glob: StringProperty(default="*.DRM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="raziel") # type: ignore
    import_skeleton: BoolProperty(name="Import Skeleton", description="One bone per model segment (bone_<segment>, the names the remastered SRMs use), vertices weighted to their segment", default=True) # type: ignore
    import_animations: BoolProperty(name="Import Animations", description="The object's animations as Actions on its armature (needs Import Skeleton)", default=False) # type: ignore
    root_motion: BoolProperty(name="Root Motion", description="Move the root segment along the animation's root translation (the game moves the object instead)", default=False) # type: ignore
    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 512.0, LOK_SCALE_DESCRIPTION) # type: ignore

    option_order, option_needs = OBJECT_OPTION_ORDER, OBJECT_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_sr2_object(path, self.asset_name, self.import_skeleton, self.import_animations, self.root_motion)))

# ------------------------------------------------------------------------------------------

class ImportDefianceArea(Operator, BatchImportHelper, LoKSourceMixin):
    """Import Defiance area units as an HD and an Original set: loose PCEnglish/<unit>.x64.drm files, or <unit> from bigfile.x64.dat (HD textures and models from bigfilehd.dat, mods/ first; intro names from objectlist.txt)"""
    bl_idname = "import_sr3.area"
    bl_label = "Legacy of Kain: Defiance Area (.X64.DRM / BIGFILE.X64.DAT)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "area"

    filename_ext = ".DRM"
    filter_glob: StringProperty(default="*.DRM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    asset_name: StringProperty(name="Name (BIGFILE)", description="The object / unit to read when a BIGFILE is picked (ignored for loose files)", default="cemetery1a") # type: ignore
    __annotations__.update(area_props())
    option_order, option_needs = AREA_OPTION_ORDER, AREA_OPTION_NEEDS

    def execute(self, context): return self.run_batch(lambda path: import_sr2_area(path, self.asset_name, self.import_intros, self.scale, self.hd_set, self.import_original, self.show, self.game_shading))

# ------------------------------------------------------------------------------------------

class ImportSRRMesh(Operator, BatchImportHelper):
    bl_idname = "import_srr.mesh"
    bl_label = "Legacy of Kain: Soul Reaver I-II Remastered Mesh (.SRM)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".SRM"

    filter_glob: StringProperty(default="*.SRM", options={'HIDDEN'}, maxlen=1024) # type: ignore

    import_skeleton: BoolProperty(
        name="Import Skeleton",
        description="Import the model's skeleton.",
        default=True,
    ) # type: ignore

    recalculate_normals: recalculate_normals_prop() # type: ignore
    assign_material_colors: material_colors_prop() # type: ignore
    import_textures: import_textures_prop() # type: ignore

    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 512.0, LOK_SCALE_DESCRIPTION) # type: ignore

    option_needs = MESH_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_sr_model(path, GAME_SRX, self.import_skeleton, True, self.recalculate_normals, self.assign_material_colors, self.import_textures)))

# ------------------------------------------------------------------------------------------

class ImportSR3RMesh(Operator, BatchImportHelper):
    bl_idname = "import_sr3r.mesh"
    bl_label = "Legacy of Kain: Defiance Remastered Mesh (.SRM)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".SRM"

    filter_glob: StringProperty(default="*.SRM", options={'HIDDEN'}, maxlen=1024) # type: ignore

    import_skeleton: BoolProperty(
        name="Import Skeleton",
        description="Import the model's skeleton.",
        default=True,
    ) # type: ignore

    import_lods: BoolProperty(
        name="Import LODs",
        description="Import the model's LODs. (If it has any)",
        default=True,
    ) # type: ignore

    recalculate_normals: recalculate_normals_prop() # type: ignore
    assign_material_colors: material_colors_prop() # type: ignore
    import_textures: import_textures_prop() # type: ignore

    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 512.0, LOK_SCALE_DESCRIPTION) # type: ignore

    option_needs = MESH_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_sr_model(path, GAME_SR3, self.import_skeleton, self.import_lods, self.recalculate_normals, self.assign_material_colors, self.import_textures)))

# ------------------------------------------------------------------------------------------

class ImportTRRMesh(Operator, BatchImportHelper):
    bl_idname = "import_trr.mesh"
    bl_label = "Tomb Raider I-V Remastered Mesh (.TRM)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".TRM"

    filter_glob: StringProperty(default="*.TRM", options={'HIDDEN'}, maxlen=1024) # type: ignore

    recalculate_normals: recalculate_normals_prop() # type: ignore
    assign_material_colors: material_colors_prop() # type: ignore
    import_textures: import_textures_prop() # type: ignore

    import_head_expressions: BoolProperty(
        name="Import Face Rig",
        description=("For rigged heads (LARA_HEAD.TRM, VON_CROY_HEAD.TRM, the I-III cutscene heads...) - build the skin bones and face joints as an armature and bake the head's built-in animation into an Action (the idle face in IV-V, the whole cutscene face animation for I-III heads). IV-V lip-sync tracks (.TRL) can then be imported onto that armature"),
        default=True,
    ) # type: ignore

    blender_space: BoolProperty(
        name="Blender Orientation",
        description=("Stand the model up (TR is Y-down) and scale it to metres under a root empty. Exporting from under that root writes the original TR coordinates back, so the option can stay on for round trips"),
        default=True,
    ) # type: ignore
    scale: FloatProperty(name="Scale", description="Blender units per TR unit (1/1024 = one floor square per metre)", default=1.0 / 1024.0, min=1e-6, max=1.0, precision=6) # type: ignore
    rig_from_level: BoolProperty(
        name="Skeleton From Level",
        description=("Find the object this model replaces in the game's levels (DATA folder next to ITEM) and skin the model to its original skeleton: one bone per mesh-tree joint, named like the model's vertex groups. Rigged heads keep their face rig instead"),
        default=True,
    ) # type: ignore
    import_animations: BoolProperty(
        name="Animations",
        description="With the level skeleton: every animation of the object as an Action (keys spaced like the game's 30 fps keyframes)",
        default=False,
    ) # type: ignore
    root_motion: BoolProperty(
        name="Root Motion",
        description="Move the root along the animation's travel (the game moves the object instead): forward, or sideways / backwards for Lara's sidesteps, backsteps and shimmies. Jump arcs aren't in the data",
        default=False,
    ) # type: ignore
    assemble_lara: BoolProperty(
        name="Assemble Lara",
        description=("Lara's parts (outfits, hands, holsters, her heads, hair) share one Lara skeleton: picking an outfit also brings the head and hair the game draws with it, the head's face rig follows her body and the hair hangs from her head. "
                     "Picking only heads / hands / holsters / hair with a Lara skeleton active adds them to it"),
        default=True,
    ) # type: ignore

    option_needs = {"scale": "blender_space", "import_animations": "rig_from_level", "root_motion": ("rig_from_level", "import_animations"), "assemble_lara": "rig_from_level"}

    def execute(self, context):
        paths = self.import_paths()
        lara = [path for path in paths if tr_lara_part_kind(os.path.splitext(os.path.basename(path))[0])] if self.rig_from_level and self.assemble_lara else []
        others = [path for path in paths if path not in lara]
        result = set()
        if lara:
            target = tr_lara_rig_of(context.active_object)
            result |= self.run_batch(lambda _path: import_tr_lara(lara, self.recalculate_normals, self.assign_material_colors, self.import_textures, self.import_head_expressions,
                                                                  self.blender_space, self.scale, self.import_animations, self.root_motion, True, target), lara[:1], "Lara")
        if others:
            result |= self.run_batch(lambda path: import_tr_model(path, self.recalculate_normals, self.assign_material_colors, self.import_textures, self.import_head_expressions, self.blender_space, self.scale, self.rig_from_level, self.import_animations, self.root_motion), others)
        return {'FINISHED'} if 'FINISHED' in result else {'CANCELLED'}

# ------------------------------------------------------------------------------------------

class ImportTRLevel(Operator, BatchImportHelper):
    """Import a Tomb Raider I-V Remastered level (.PHD / .TR2 / .TR4 / .TRC) as an HD set and an Original set (toggle them with the Outliner eye): rooms, Static meshes, posed models and entities"""
    bl_idname = "import_trr.level"
    bl_label = "Tomb Raider I-V Level (.PHD / .TR2 / .TR4 / .TRC)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "level"

    filename_ext = ".PHD"
    filter_glob: StringProperty(default="*.PHD;*.TR2;*.TR4;*.TRC", options={'HIDDEN'}, maxlen=1024) # type: ignore

    scale: FloatProperty(name="Scale", description="Blender units per TR unit (1/1024 = one floor square per metre)", default=1.0 / 1024.0, min=1e-6, max=1.0, precision=6) # type: ignore
    hd_rooms: BoolProperty(name="HD Set", description="The remaster: HD rooms from <LEVEL>.TRG and HD models (ITEM\\*.TRM)", default=True) # type: ignore
    import_original: BoolProperty(name="Original Set", description="The original game: classic rooms, Static meshes and the level's own models", default=True) # type: ignore
    show: EnumProperty(name="Show", description="Which set starts visible (switch with the eye icon in the Outliner)", items=(("HD", "HD", "Show the remastered set"), ("ORIGINAL", "Original", "Show the original set")), default="HD") # type: ignore
    game_shading: BoolProperty(name="Game Shading", description="Materials reproduce the games' baked lighting (texture x vertex light, emitted); off = textures on Principled BSDFs lit by Blender", default=True) # type: ignore
    import_statics: BoolProperty(name="Static Meshes", description="The original set's Static meshes (the HD rooms already contain them)", default=True) # type: ignore
    import_entities: BoolProperty(name="Entities and Models", description="Place every entity; moveables become armatures built from the level's mesh trees, posed with their first animation frame", default=True) # type: ignore

    option_needs = {"show": ("hd_rooms", "import_original"), "import_statics": "import_original"}

    def execute(self, context): return self.run_batch(lambda path: import_tr_level(path, self.scale, self.import_statics, self.import_entities, self.hd_rooms, self.import_original, self.show, self.game_shading))

# ------------------------------------------------------------------------------------------

class ImportTRLipSync(Operator, BatchImportHelper):
    """Import a Tomb Raider IV-V lip-sync track (.TRL) onto the selected head rig as a new Action"""
    bl_idname = "import_trr.lipsync"
    bl_label = "Tomb Raider IV-V Remastered Lip Sync (.TRL)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "lip sync"

    filename_ext = ".TRL"
    filter_glob: StringProperty(default="*.TRL", options={'HIDDEN'}, maxlen=1024) # type: ignore

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context): return self.run_batch(lambda path: import_tr_lipsync(path, context.active_object))

# ------------------------------------------------------------------------------------------

class ImportTRAnimations(Operator, BatchImportHelper):
    """Import an object's animations from a Tomb Raider I-V level onto the selected skeleton (a .TRM imported with Skeleton From Level, an
    assembled Lara, a level entity's rig): pick a level (the object defaults to the skeleton's), or a .TRM to use the level its skeleton
    comes from"""
    bl_idname = "import_trr.animations"
    bl_label = "Tomb Raider I-V Animations (.PHD / .TR2 / .TR4 / .TRC / .TRM)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "animations"

    filename_ext = ".PHD"
    filter_glob: StringProperty(default="*.PHD;*.TR2;*.TR4;*.TRC;*.TRM", options={'HIDDEN'}, maxlen=1024) # type: ignore
    object_name: StringProperty(name="Object", description="Whose animations: an object name (LARA, DOG, BADDY_1, ...) or number. Empty: the object the skeleton was built for", default="") # type: ignore
    animation_numbers: StringProperty(name="Animations", description="Which animations by number, e.g. 0-20, 38 (empty = all)", default="") # type: ignore
    root_motion: BoolProperty(name="Root Motion", description="Move the root along the animation's travel (the game moves the object instead): forward, or sideways / backwards for Lara's sidesteps, backsteps and shimmies. Jump arcs aren't in the data", default=False) # type: ignore

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context): return self.run_batch(lambda path: import_tr_animations(path, context.active_object, self.object_name, self.root_motion, self.animation_numbers))

# ------------------------------------------------------------------------------------------

class ImportAoDMesh(Operator, BatchImportHelper):
    bl_idname = "import_aod.mesh"
    bl_label = "Tomb Raider: Angel of Darkness (Remastered) Mesh (.CHR)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".CHR"

    filter_glob: StringProperty(default="*.CHR", options={'HIDDEN'}, maxlen=1024) # type: ignore

    recalculate_normals: recalculate_normals_prop() # type: ignore
    assign_material_colors: material_colors_prop() # type: ignore
    import_textures: import_textures_prop() # type: ignore

    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 400.0, AOD_SCALE_DESCRIPTION) # type: ignore

    option_needs = MESH_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_aod_model(path, self.recalculate_normals, self.assign_material_colors, self.import_textures)))

# ------------------------------------------------------------------------------------------

class ImportAoDMorph(Operator, BatchImportHelper):
    bl_idname = "import_aod.morph"
    bl_label = "Tomb Raider: Angel of Darkness (Remastered) Morph Target (.TMT)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "morph targets"

    filename_ext = ".TMT"

    filter_glob: StringProperty(default="*.TMT", options={'HIDDEN'}, maxlen=1024) # type: ignore

    @classmethod
    def poll(cls, context): return scene_has_mesh(cls, context, "The scene has no mesh to add the morphs to: import the .CHR first")

    def execute(self, context): return self.run_batch(import_aod_morph)

# ------------------------------------------------------------------------------------------

class ImportLoKAnimations(Operator, BatchImportHelper, LoKSourceMixin):
    """Import an original object's animations onto the selected Legacy of Kain armature (an original object's or a remastered SRM's: both use
    bone_<segment> bones): pick the object's loose .pcm / .drm / .x64.drm, or the game's BIGFILE (the name defaults to the armature's object)"""
    bl_idname = "import_lok.animations"
    bl_label = "Legacy of Kain (Original) Animations (.PCM / .DRM / BIGFILE)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "animations"

    filename_ext = ".DRM"
    filter_glob: StringProperty(default="*.PCM;*.DRM;*.DAT", options={'HIDDEN'}, maxlen=1024) # type: ignore
    root_motion: BoolProperty(name="Root Motion", description="Move the root segment along the animation's root translation (the game moves the object instead)", default=False) # type: ignore
    name_filter: StringProperty(name="Name Contains", description="Only animations whose action name contains this (empty = all)", default="") # type: ignore

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context): return self.run_batch(lambda path: import_lok_animations(path, context.active_object, self.asset_name, self.root_motion, self.name_filter))

# ------------------------------------------------------------------------------------------

class ImportAoDAnimations(Operator, BatchImportHelper):
    """Import a character's animations onto the selected armature (imported from its .CHR): a .CAL, or a level / cutscene .GMX that
    carries the character's animation set"""
    bl_idname = "import_aod.animations"
    bl_label = "Tomb Raider: Angel of Darkness (Remastered) Animations (.GMX / .CAL)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "animations"

    filename_ext = ".GMX"
    filter_glob: StringProperty(default="*.GMX;*.CAL", options={'HIDDEN'}, maxlen=1024) # type: ignore

    set_name: StringProperty(
        name="Animation Set",
        description="Name of the set inside a .GMX (e.g. LARA or LARA_CS_10_8). Empty: <CHR>.CAL / <CHR>_<GMX>.CAL, else every set that fits the skeleton",
        default="",
    ) # type: ignore
    name_filter: StringProperty(name="Name Contains", description="Only animations whose name contains this (empty = all)", default="") # type: ignore
    include_mirrored: BoolProperty(name="Mirrored Copies", description="Also import the _MIRROR animations (left / right swapped copies of others)", default=False) # type: ignore
    root_motion: BoolProperty(name="Root Motion", description="Move and turn the skeleton along the animation's own motion (walks, turns, climbs; the game moves the character instead)", default=False) # type: ignore

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == 'ARMATURE'

    def execute(self, context): return self.run_batch(lambda path: import_aod_animations(path, context.active_object, self.set_name, self.name_filter, self.include_mirrored, self.root_motion))

# ------------------------------------------------------------------------------------------

class ImportAoDStaticMesh(Operator, BatchImportHelper):
    bl_idname = "import_aod.staticmesh"
    bl_label = "Tomb Raider: Angel of Darkness Remastered Static Mesh (.MSH)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".MSH"

    filter_glob: StringProperty(default="*.MSH", options={'HIDDEN'}, maxlen=1024) # type: ignore

    recalculate_normals: recalculate_normals_prop() # type: ignore
    assign_material_colors: material_colors_prop() # type: ignore
    import_textures: import_textures_prop() # type: ignore

    blender_space: blender_scale_prop() # type: ignore
    scale: scale_prop(1.0 / 400.0, AOD_SCALE_DESCRIPTION) # type: ignore

    option_needs = MESH_OPTION_NEEDS

    def execute(self, context): return self.run_batch(self.in_blender_space(lambda path: import_aod_msh(path, self.recalculate_normals, self.assign_material_colors, self.import_textures)))

class ImportAoDLevel(Operator, BatchImportHelper):
    """Import a Tomb Raider: Angel of Darkness Remastered level (DATA/MAPS/<LEVEL>.GMX): rooms, static objects, background scenery, lights and every other node"""
    bl_idname = "import_aod.level"
    bl_label = "Tomb Raider: Angel of Darkness Remastered Level (.GMX)"
    bl_options = {'REGISTER', 'UNDO'}
    asset_kind = "level"

    filename_ext = ".GMX"
    filter_glob: StringProperty(default="*.GMX", options={'HIDDEN'}, maxlen=1024) # type: ignore

    scale: FloatProperty(name="Scale", description="Blender units per AoD unit (1/400: Lara is about 1.75 m)", default=1.0 / 400.0, min=1e-6, max=1.0, precision=6) # type: ignore
    use_hd: BoolProperty(name="HD Meshes", description="Use the remaster's DATA/MESHES/*.MSH replacements like the game does (off = the GMX's original geometry)", default=True) # type: ignore
    game_shading: BoolProperty(name="Game Shading", description="Materials reproduce the room shader (texture x vertex color x lightmap, emitted); off = textures on Principled BSDFs lit by Blender", default=True) # type: ignore
    import_objects: BoolProperty(name="Static Objects", description="Object nodes, each an instance of its zone's mesh group", default=True) # type: ignore
    import_background: BoolProperty(name="Background", description="The zones' fake nodes: distant scenery drawn outside the rooms", default=True) # type: ignore
    import_lights: BoolProperty(name="Lights", description="Light nodes as point lights (color, radius)", default=True) # type: ignore
    import_scenery: BoolProperty(name="Scenery Bounds", description="Scenery nodes (collision / effect bounds, not drawn by the game) as box empties", default=False) # type: ignore
    import_nodes: BoolProperty(name="Other Nodes", description="Character locations, actors, triggers, waypoints, water, emitters, cameras and audio as typed empties carrying the node data", default=True) # type: ignore
    import_characters: BoolProperty(name="Characters", description="Fill character and actor nodes with their model from the game's DATA/CHAR (through DATA/ACTOR.DB), each imported once and instanced (needs Other Nodes)", default=True) # type: ignore

    option_needs = {"import_characters": "import_nodes"}

    def execute(self, context): return self.run_batch(lambda path: import_aod_level(path, self.scale, self.import_objects, self.import_background, self.import_lights, self.import_nodes, self.import_scenery, self.use_hd, self.game_shading, self.import_characters))

# ==========================================================================================
# EXPORTERS
# ==========================================================================================

class ExportSRRMesh(Operator, ImportHelper, ReferenceExportHelper):
    bl_idname = "export_srr.mesh"
    bl_label = "Legacy of Kain: Soul Reaver I-II Remastered Mesh (.SRM)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".SRM"

    filter_glob: StringProperty(default="*.SRM", options={'HIDDEN'}, maxlen=1024) # type: ignore

    def execute(self, context):
        # The file picked in the browser is the REFERENCE we copy the skeleton out of. The
        # export is written next to it, named after the active object.
        reference_path, output_path = self.resolve_export_paths(context, self.filename_ext)
        if output_path is None: return {'CANCELLED'}

        return export_sr_model(self, context, output_path, reference_path, GAME_SRX)

# ------------------------------------------------------------------------------------------

class ExportSR3RMesh(Operator, ImportHelper, ReferenceExportHelper):
    bl_idname = "export_sr3r.mesh"
    bl_label = "Legacy of Kain: Defiance Remastered Mesh (.SRM)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".SRM"

    filter_glob: StringProperty(default="*.SRM", options={'HIDDEN'}, maxlen=1024) # type: ignore

    export_lods: BoolProperty(
        name="Export LODs",
        description="Export every visible mesh as its own LOD, ordered by the _LOD_<n> suffix on the object name. Turn this off to export only the first one.",
        default=True,
    ) # type: ignore

    def execute(self, context):
        reference_path, output_path = self.resolve_export_paths(context, self.filename_ext)
        if output_path is None: return {'CANCELLED'}

        # Same function as Soul Reaver I-II; the game argument drives the header, the vertex layout, and the LOD handling.
        return export_sr_model(self, context, output_path, reference_path, GAME_SR3, self.export_lods)

# ------------------------------------------------------------------------------------------

class ExportTRRMesh(Operator, ImportHelper, ReferenceExportHelper):
    bl_idname = "export_trr.mesh"
    bl_label = "Tomb Raider I-V Remastered Mesh (.TRM)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".TRM"

    filter_glob: StringProperty(default="*.TRM", options={'HIDDEN'}, maxlen=1024) # type: ignore

    head_model: BoolProperty(
        name="Head Model",
        description=("Export as a head model. The facial animation block is copied verbatim out of the reference TRM you picked, so a custom head skinned to the ORIGINAL rig keeps its working photo mode expressions. The reference MUST be a head model."),
        default=False,
    ) # type: ignore

    hd_model: BoolProperty(
        name="HD Model",
        description="Export using the Magic Media HD vertex layout (full float UVs) added in the Challenge Mode update, instead of the default packed-byte UVs.",
        default=False,
    ) # type: ignore

    def execute(self, context):
        reference_path, output_path = self.resolve_export_paths(context, self.filename_ext)
        if output_path is None: return {'CANCELLED'}

        return export_tr_model(self, context, output_path, reference_path, self.head_model, self.hd_model)

# ------------------------------------------------------------------------------------------

def aod_default_export_path(context, extension: str) -> str:
    """The name an AoD export dialog starts with: the character the armature was imported from, else empty (ExportHelper then uses the
    .blend's name). It goes beside the .blend when there is one."""
    arm = aod_export_armature(context)
    stem = str(arm.get("aod_chr", "")) if arm is not None else ""
    if not stem: return ""
    folder = os.path.dirname(context.blend_data.filepath) if context.blend_data.filepath else ""
    return os.path.join(folder, stem + extension) if folder else stem + extension

class ExportAoDMesh(Operator, ExportHelper):
    """Export the scene's character to an Angel of Darkness (Remastered) .CHR, with its .MAP texture list and .TMT morphs. The file name is the
    character's name in the game (LARA_HD.CHR, ...)"""
    bl_idname = "export_aod.mesh"
    bl_label = "Tomb Raider: Angel of Darkness (Remastered) Mesh (.CHR)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".CHR"
    check_extension = True

    filter_glob: StringProperty(default="*.CHR", options={'HIDDEN'}, maxlen=1024) # type: ignore

    # The skeleton comes from the armature's AoD data (Bone / Armature properties); the reference .CHR is only needed for armatures without it
    # (imported by older versions, or hand-made), and otherwise seeds the materials, the block order and the skin of a scene without one.
    reference_chr: StringProperty(
        name="Reference .CHR",
        description=("Optional. A .CHR to take the materials, the block order and (when the scene has no Skin_ object) the skin from, and the skeleton when the armature has "
                     "no Angel of Darkness bone data. Leave empty to write everything from the scene"),
        default="") # type: ignore

    rebuild_materials: BoolProperty(
        name="Rebuild Materials and .MAP",
        description=("Rewrite the material section from the scene's materials (Material > XRM Material: the texture name and ticked maps give the <Texture>_D / _S / _N entries) and write the matching <model>.MAP texture list beside the .CHR and into Game/AREA. Off = the reference's materials and .MAP are kept as they are, for geometry-only edits"),
        default=True,
    ) # type: ignore

    export_morphs: BoolProperty(
        name="Export Morph Targets (.TMT)",
        description=("For every exported submesh that has Shape Keys, write a <model>.TMT beside the .CHR (Basis = base shape, each 'Key n' = a morph). The game needs the morph vertex count to EXACTLY match the submesh: hard edges / UV seams split corners and change the count, so weld those first if a morph is rejected."),
        default=True,
    ) # type: ignore

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "rebuild_materials")
        layout.prop(self, "export_morphs")
        draw_path_field(layout, self, "reference_chr", "Reference .CHR", ".chr")

    @classmethod
    def poll(cls, context): return scene_has_mesh(cls, context)

    def invoke(self, context, event):
        if not self.filepath: self.filepath = aod_default_export_path(context, self.filename_ext)
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        # Whatever name the user typed, with .CHR added when it's missing.
        output_path = bpy.path.ensure_ext(self.filepath, self.filename_ext, case_sensitive=False)
        reference_path = bpy.path.abspath(self.reference_chr) if self.reference_chr else None

        options = {"rebuild_materials": self.rebuild_materials, "export_morphs": self.export_morphs}
        return export_aod_model(self, context, output_path, reference_path, options)

# ------------------------------------------------------------------------------------------

class ExportAoDMorph(Operator, ExportHelper):
    """Export only the morph targets (.TMT) of the active mesh: its Basis and other shape keys, for a CHR you aren't re-exporting. The mesh
    must keep its imported vertex count and order (morphs address the CHR block's vertices by index)"""
    bl_idname = "export_aod.morph"
    bl_label = "Tomb Raider: Angel of Darkness (Remastered) Morph Targets (.TMT)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".TMT"
    check_extension = True
    filter_glob: StringProperty(default="*.TMT;*.CHR", options={'HIDDEN'}, maxlen=1024) # type: ignore
    # SKIP_SAVE: the last export's character would otherwise be kept as the next one's reference.
    reference_chr: StringProperty(
        name="Reference .CHR",
        description="The character the morphs belong to (bone anchors and the block's bone; its .TMT next to it gives the file's own hash). Defaults to the .CHR the armature was imported from",
        default="", options={'SKIP_SAVE'}) # type: ignore

    def draw(self, context): draw_path_field(self.layout, self, "reference_chr", "Reference .CHR", ".chr")

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        if obj is not None and obj.type == 'MESH' and obj.data.shape_keys is not None: return True
        cls.poll_message_set("Make a mesh with shape keys active")
        return False

    def invoke(self, context, event):
        arm = aod_export_armature(context)
        if not self.reference_chr and arm is not None: self.reference_chr = str(arm.get("aod_chr_path", ""))
        # Default name: the character the armature came from (the game loads <model>.TMT), else the .blend's name.
        if not self.filepath: self.filepath = aod_default_export_path(context, self.filename_ext)
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        if not self.reference_chr or not os.path.exists(bpy.path.abspath(self.reference_chr)):
            self.report({'ERROR'}, "Export failed: Pick the reference .CHR (the character the morphs belong to).")
            return {'CANCELLED'}
        output_path = bpy.path.ensure_ext(self.filepath, self.filename_ext, case_sensitive=False)
        return export_aod_morph(self, context, output_path, bpy.path.abspath(self.reference_chr))

# ------------------------------------------------------------------------------------------

class ExportAoDStaticMesh(Operator, ExportHelper):
    """Export the selected mesh to an Angel of Darkness Remastered static mesh / room (.MSH). The file name must be the ShapeHash (or room
    BindHash) of the mesh it replaces: it defaults to the active object's, when it was imported from an .MSH"""
    bl_idname = "export_aod.staticmesh"
    bl_label = "Tomb Raider: Angel of Darkness Remastered Static Mesh (.MSH)"
    bl_options = {'REGISTER', 'UNDO'}

    filename_ext = ".MSH"
    filter_glob: StringProperty(default="*.MSH", options={'HIDDEN'}, maxlen=1024) # type: ignore

    selected_only: BoolProperty(name="Selected Only", description="Export the selected meshes (off = every visible mesh), merged into one file", default=True) # type: ignore

    @classmethod
    def poll(cls, context):
        return scene_has_mesh(cls, context)

    def invoke(self, context, event):
        obj = context.active_object
        for holder in (obj, getattr(obj, "data", None)) if obj is not None else ():
            if holder is not None and "aod_shape_hash" in holder:
                self.filepath = f"{holder['aod_shape_hash']}.MSH" # set by the .MSH and level importers
                break
        return ExportHelper.invoke(self, context, event)

    def execute(self, context): return export_aod_msh(self, context, self.filepath, self.selected_only)

# ==========================================================================================
# MENUS
# ==========================================================================================

class IMPORT_MT_lok_remasters(bpy.types.Menu):
    bl_idname = "IMPORT_MT_lok_remasters"
    bl_label = "Legacy of Kain Remasters"

    def draw(self, context):
        layout = self.layout
        layout.operator(ImportSRRMesh.bl_idname, text="Soul Reaver I-II Mesh (.SRM)", icon_value=get_icon_by_id("SRX"))
        layout.operator(ImportSR3RMesh.bl_idname, text="Defiance Mesh (.SRM)", icon_value=get_icon_by_id("SR3"))

        layout.separator()

        layout.operator(ImportSR1Original.bl_idname, text="Soul Reaver (Original) Object (.PCM / BIGFILE)", icon_value=get_icon_by_id("SRX"))
        layout.operator(ImportSR1Area.bl_idname, text="Soul Reaver Area (.PCM / BIGFILE)", icon_value=get_icon_by_id("SRX"))

        layout.separator()

        layout.operator(ImportSR2Original.bl_idname, text="Soul Reaver 2 (Original) Object (.DRM / BIGFILE)", icon_value=get_icon_by_id("SRX"))
        layout.operator(ImportSR2Area.bl_idname, text="Soul Reaver 2 Area (.DRM / BIGFILE)", icon_value=get_icon_by_id("SRX"))

        layout.separator()

        layout.operator(ImportDefianceOriginal.bl_idname, text="Defiance (Original) Object (.X64.DRM / BIGFILE)", icon_value=get_icon_by_id("SR3"))
        layout.operator(ImportDefianceArea.bl_idname, text="Defiance Area (.X64.DRM / BIGFILE)", icon_value=get_icon_by_id("SR3"))

        layout.separator()

        layout.operator(ImportLoKAnimations.bl_idname, text="Original Animations (.PCM / .DRM / BIGFILE)", icon_value=get_icon_by_id("SRX"))

class IMPORT_MT_tr_remasters(bpy.types.Menu):
    bl_idname = "IMPORT_MT_tr_remasters"
    bl_label = "Tomb Raider Remasters"

    def draw(self, context):
        layout = self.layout
        layout.operator(ImportTRRMesh.bl_idname, text="Tomb Raider I-V Mesh (.TRM)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportTRLipSync.bl_idname, text="Tomb Raider IV-V Lip Sync (.TRL)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportTRAnimations.bl_idname, text="Tomb Raider I-V Animations (Level / .TRM)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportTRLevel.bl_idname, text="Tomb Raider I-V Level (.PHD / .TR2 / .TR4 / .TRC)", icon_value=get_icon_by_id("TRX"))

        layout.separator()

        layout.operator(ImportAoDMesh.bl_idname, text="Angel of Darkness (Remastered) Mesh (.CHR)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportAoDMorph.bl_idname, text="Angel of Darkness (Remastered) Morph Target (.TMT)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportAoDAnimations.bl_idname, text="Angel of Darkness (Remastered) Animations (.GMX / .CAL)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportAoDStaticMesh.bl_idname, text="Angel of Darkness Remastered Static Mesh (.MSH)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ImportAoDLevel.bl_idname, text="Angel of Darkness (Remastered) Level (.GMX)", icon_value=get_icon_by_id("TRX"))

class EXPORT_MT_lok_remasters(bpy.types.Menu):
    bl_idname = "EXPORT_MT_lok_remasters"
    bl_label = "Legacy of Kain Remasters"

    def draw(self, context):
        layout = self.layout
        layout.operator(ExportSRRMesh.bl_idname, text="Soul Reaver I-II Mesh (.SRM)", icon_value=get_icon_by_id("SRX"))
        layout.operator(ExportSR3RMesh.bl_idname, text="Defiance Mesh (.SRM)", icon_value=get_icon_by_id("SR3"))

class EXPORT_MT_tr_remasters(bpy.types.Menu):
    bl_idname = "EXPORT_MT_tr_remasters"
    bl_label = "Tomb Raider Remasters"

    def draw(self, context):
        layout = self.layout
        layout.operator(ExportTRRMesh.bl_idname, text="Tomb Raider I-V Mesh (.TRM)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ExportAoDMesh.bl_idname, text="Angel of Darkness (Remastered) Mesh (.CHR)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ExportAoDMorph.bl_idname, text="Angel of Darkness (Remastered) Morph Targets (.TMT)", icon_value=get_icon_by_id("TRX"))
        layout.operator(ExportAoDStaticMesh.bl_idname, text="Angel of Darkness Remastered Static Mesh (.MSH)", icon_value=get_icon_by_id("TRX"))

def menu_func_import_lok(self, context): self.layout.menu(IMPORT_MT_lok_remasters.bl_idname, icon_value=get_icon_by_id("SRX"))
def menu_func_import_tr(self, context):  self.layout.menu(IMPORT_MT_tr_remasters.bl_idname,  icon_value=get_icon_by_id("TRX"))

def menu_func_export_lok(self, context): self.layout.menu(EXPORT_MT_lok_remasters.bl_idname, icon_value=get_icon_by_id("SRX"))
def menu_func_export_tr(self, context):  self.layout.menu(EXPORT_MT_tr_remasters.bl_idname,  icon_value=get_icon_by_id("TRX"))

# ==========================================================================================
# REGISTRATION
# ==========================================================================================
# Import / export operators and menus. Panels, properties and tools live in xrm_ui (register_ui).
# ReferenceExportHelper and BatchImportHelper are plain mixins, not bpy types.

classes = (
    XRM_OT_pick_browser_file,
    ImportSRRMesh,
    ImportSR1Original,
    ImportSR1Area,
    ImportSR2Original,
    ImportSR2Area,
    ImportDefianceOriginal,
    ImportDefianceArea,
    ImportSR3RMesh,

    ImportTRRMesh,
    ImportTRLipSync,
    ImportTRAnimations,
    ImportTRLevel,
    ImportAoDMesh,
    ImportAoDMorph,
    ImportAoDAnimations,
    ImportLoKAnimations,
    ImportAoDStaticMesh,
    ImportAoDLevel,

    ExportSRRMesh,
    ExportSR3RMesh,
    ExportTRRMesh,
    ExportAoDMesh,
    ExportAoDMorph,
    ExportAoDStaticMesh,

    IMPORT_MT_lok_remasters,
    IMPORT_MT_tr_remasters,
    EXPORT_MT_lok_remasters,
    EXPORT_MT_tr_remasters,
)

def register():
    """Entry point for enabling the addon."""
    print("io_scene_xrm: Initializing the plugin...")
    register_icons()
    register_ui()
    for cls in classes: bpy.utils.register_class(cls)

    bpy.types.TOPBAR_MT_file_import.append(menu_func_import_lok)
    bpy.types.TOPBAR_MT_file_import.append(menu_func_import_tr)

    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_lok)
    bpy.types.TOPBAR_MT_file_export.append(menu_func_export_tr)

def unregister():
    """Entry point for disabling the addon."""
    print("io_scene_xrm: Tearing down the plugin...")
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import_lok)
    bpy.types.TOPBAR_MT_file_import.remove(menu_func_import_tr)

    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_lok)
    bpy.types.TOPBAR_MT_file_export.remove(menu_func_export_tr)

    for cls in reversed(classes): bpy.utils.unregister_class(cls)
    unregister_ui()
    unregister_icons()
