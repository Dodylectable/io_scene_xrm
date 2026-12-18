# ==========================================================================================
#   XRM UI: CUSTOM PROPERTIES, PANELS AND TOOLS
#       Everything the add-on shows inside Blender that isn't an import/export dialog:
#           Material > XRM Material: the game-side settings of a material (texture, blend mode, shader fields)
#                                    that both the importers fill in and the exporters read back
#           3D View > Sidebar > Tomb Raider Angel of Darkness Name Hashes
#           Bone / Armature / Object > Angel of Darkness: .CHR bone data, chains and attachment nodes
#
#       DESIGN RULE: A material's game data lives in material.xrm, never in its name or its image nodes.
#       Names are free for the user to change; The importer only picks a readable one and the exporters read the panel only.
#       A material nobody set up exports with the panel's defaults: see material_settings().
# ==========================================================================================

import bpy, os
from bpy.app.handlers import persistent
from bpy.props import StringProperty, EnumProperty, IntProperty, FloatProperty, FloatVectorProperty, BoolProperty, PointerProperty, CollectionProperty
from bpy.types import Operator, Panel, PropertyGroup

from .aod_common import get_hash_value, aod_wad_hash
from .utilities import set_material_blend_mode
from .aod_names import AOD_NAMES

# ------------------------------------------------------------------------------------------
# MATERIAL SETTINGS
# ------------------------------------------------------------------------------------------

BLEND_MODE_ITEMS = (
    ("OPAQUE",   "Opaque",   "Drawn in the opaque pass"),
    ("ALPHA",    "Alpha",    "Drawn in the alpha-blended pass (texture alpha = opacity)"),
    ("ADDITIVE", "Additive", "Drawn in the additive pass (glows, flashes, energy)"),
)

TEXTURE_MAP_ITEMS = (
    ("D", "Diffuse",  "<texture>_D: Color + Alpha", 1),
    ("N", "Normal",   "<texture>_N: Tangent Space Normal Map", 2),
    ("S", "Specular", "<texture>_S: Specular Color + Gloss in Alpha", 4),
    ("E", "Emissive", "<texture>_E: Colored Emissive", 8),
)
"""The texture flag byte of an SRM texture entry. Defiance loads tex_hd\\<name>_<suffix> only for the bits that are set so a texture written without one never gets its respective map."""

TEXTURE_MAP_BITS = {item[0]: item[3] for item in TEXTURE_MAP_ITEMS}
ROLE_SUFFIXES    = {"diffuse": ("_D", "_DIFFUSE"), "normal": ("_N", "_NORMAL", "_NRM"), "specular": ("_S", "_SPEC", "_SPECULAR"), "emissive": ("_E", "_EMISSIVE")}
ROLE_TO_MAP      = {"diffuse": "D", "normal": "N", "specular": "S", "emissive": "E"}

def maps_to_flag(maps) -> int:
    """{'D', 'N', 'S', 'E'} -> The SRM texture flag byte."""
    return sum(TEXTURE_MAP_BITS[m] for m in maps if m in TEXTURE_MAP_BITS)

def flag_to_maps(flag: int) -> set[str]:
    """The inverse of the above."""
    return {name for name, bit in TEXTURE_MAP_BITS.items() if flag & bit}

def mark_initialized(self, context):
    """Any edit in the panel makes it's settings the ones that get exported."""
    if not self.initialized: self.initialized = True

AOD_MAP_NAME_PROPS = (("D", "aod_diffuse_name"), ("S", "aod_specular_name"), ("N", "aod_normal_name"))

def sync_aod_map_names(xrm, fill_empty: bool = True) -> None:
    """Keep the AoD .MAP name fields on <Texture>_D / _S / _N: a field still holding the previous texture's default follows the texture
    (Ticked or not so re-ticking a map doesn't bring back an old name) an empty one is filled when its map is ticked and a name typed in (A shared map) stays."""
    material = xrm.id_data
    base = (xrm.texture.strip() or (material.name.split(".")[0] if isinstance(material, bpy.types.Material) else "")).upper()
    old = xrm.aod_names_base
    for letter, prop in AOD_MAP_NAME_PROPS:
        current = getattr(xrm, prop).strip()
        follows = bool(old) and current.upper() == f"{old}_{letter}".upper()
        fills = not current and fill_empty and letter in xrm.texture_maps
        if base and (follows or fills) and current != f"{base}_{letter}": setattr(xrm, prop, f"{base}_{letter}")
    if xrm.aod_names_base != base: xrm.aod_names_base = base

def texture_changed(self, context):
    mark_initialized(self, context)
    sync_aod_map_names(self)

def blend_mode_changed(self, context):
    mark_initialized(self, context)
    material = self.id_data
    if isinstance(material, bpy.types.Material): set_material_blend_mode(material, self.blend_mode)

class XRMMaterialSettings(PropertyGroup):
    """Game-side settings of one material. Shared by every format; each exporter reads the fields its format has."""
    initialized: BoolProperty(name="Initialized", description="Set by the importers and by any edit here; while off, exporters use the defaults and the material's name", default=False) # type: ignore

    texture: StringProperty(
        name="Texture",
        description=("The game texture: a name for SRM / Defiance / AoD (WRAITHRAZIEL1 = tex_hd\\wraithraziel1_d.dds and friends), the numeric DDS ID for TRM (512 = TEX\\512.DDS). Empty = the material's name"),
        default="", maxlen=31, update=texture_changed,
    ) # type: ignore

    blend_mode: EnumProperty(name="Blend Mode", description="Which render pass the faces using this material are drawn in", items=BLEND_MODE_ITEMS, default="OPAQUE", update=blend_mode_changed) # type: ignore
    texture_maps: EnumProperty(name="Texture Maps", description="Which texture maps the game loads for this texture (the SRM texture flag)", items=TEXTURE_MAP_ITEMS, options={'ENUM_FLAG'}, default={"D", "N", "S"}, update=texture_changed) # type: ignore

    # -- Soul Reaver I-II / Defiance shader (one shader record per material on export) --
    shader_type: IntProperty(name="Shader Type", description="0 = always drawn; 2 = belongs to a draw group the game can hide (see Draw Group); 1 appears once (Defiance srxraziel)", default=0, min=0, max=255, update=mark_initialized) # type: ignore
    draw_group: IntProperty(name="Draw Group", description=("Type-2 shaders only: bit in the instance's hidden-group mask. Optional pieces (Kain's wounds / bloody mouth = 8-10, Raziel's 1-3) live in their own groups"), default=0, min=0, max=31, update=mark_initialized) # type: ignore
    shader_flag: IntProperty(name="Flag (0x04)", description="Defiance shader buffer +0x04. When 0 the draw call adds render flag 0x40000; meaning not confirmed yet", default=1, min=0, max=0xFFFF, update=mark_initialized) # type: ignore
    shader_param: FloatProperty(name="Param (0x10)", description="Defiance shader buffer +0x10, handed to the renderer per draw. 2.0 on plain shaders; 1.0-4.0 on env-mapped ones", default=2.0, update=mark_initialized) # type: ignore
    uv_scroll: FloatVectorProperty(name="UV Scroll", description="Defiance shader buffer +0x08 / +0x0C: texture scroll speed in U and V (game time x speed / 122880)", size=2, default=(0.0, 0.0), update=mark_initialized) # type: ignore
    env_map: StringProperty(name="Env Map", description="Defiance shader buffer +0x24: reflection texture loaded from tex_hd (envmap_test1, dc_envmap_928...). Empty = none", default="", maxlen=15, update=mark_initialized) # type: ignore

    # -- Angel of Darkness (.CHR material table) --
    aod_flags: IntProperty(name="Flags", description="The CHR material's render flags (blend, two-sided, ...); -1 = take them from a reference material with the same diffuse", default=-1, update=mark_initialized) # type: ignore
    source_index: IntProperty(name="Source Slot", description="Material slot in the model this was imported from (-1 = new). A round trip re-emits that slot unchanged", default=-1, min=-1) # type: ignore
    source_model: StringProperty(name="Source Model", description="Model file this material was imported from (stem). Source Slot only applies when exporting against that model", default="") # type: ignore

    # -- Angel of Darkness Remastered (.MAP texture names) --
    # A CHR material's .MAP entries, one per ticked map. The remaster's own characters name them <Texture>_D / _S / _N in 643 of 676
    # materials; the other 33 borrow another texture's specular or normal map (eyes use LARA_EYE_N, BOXER2 uses BOXER1's). The fields
    # hold the actual names: the importer fills them, and they follow Texture (sync_aod_map_names) until a different name is typed in.
    # 31 characters so nothing is cut silently here; the exporter warns past the 15 a .MAP entry holds.
    aod_diffuse_name: StringProperty(name="Diffuse", description="The diffuse's .MAP entry (the TEX\\<name>.DDS the game loads). Follows Texture as <Texture>_D until you type another name. At most 15 characters", default="", maxlen=31, update=mark_initialized) # type: ignore
    aod_specular_name: StringProperty(name="Specular", description="The specular's .MAP entry. Follows Texture as <Texture>_S until you type another name, e.g. a map shared with another texture. At most 15 characters", default="", maxlen=31, update=mark_initialized) # type: ignore
    aod_normal_name: StringProperty(name="Normal", description="The normal map's .MAP entry. Follows Texture as <Texture>_N until you type another name, e.g. a map shared with another texture. At most 15 characters", default="", maxlen=31, update=mark_initialized) # type: ignore
    aod_names_base: StringProperty(name="Names Follow", description="The texture the .MAP name fields were last filled from (internal)", default="", maxlen=31) # type: ignore

    # -- Angel of Darkness Remastered (.MSH run material) --
    msh_material: IntProperty(name="MSH Material", description=("The run material of an .MSH: k >= 0 = synthetic material k, textured by WEAPONS.MAP entries 3k / 3k+1 / 3k+2 (diffuse / specular / normal; 0-103); negative = original GMX zone material (room meshes only)"), default=0, update=mark_initialized) # type: ignore

# ------------------------------------------------------------------------------------------
# READING SETTINGS FOR EXPORT
# ------------------------------------------------------------------------------------------

def image_stem(image: bpy.types.Image) -> str:
    """BASE name of an image as the games store it: file stem (or datablock name), upper-cased, without Blender's .001."""
    path = bpy.path.abspath(image.filepath) if image.filepath else ""
    stem = os.path.splitext(os.path.basename(path))[0] if path else image.name.split(".")[0]
    return stem.upper()

def suffix_role(stem: str) -> str | None:
    """The role a texture name's suffix implies (LARA_BODY_D -> 'diffuse'), or None."""
    stem = stem.upper()
    for name, suffixes in ROLE_SUFFIXES.items():
        if stem.endswith(suffixes): return name
    return None

def image_role(node, stem: str) -> str | None:
    """The role the importer tagged on an image node (`aod_role` on files from older versions), else the role its file suffix implies."""
    return node.get("xrm_role") or node.get("aod_role") or suffix_role(stem)

def material_images(material: bpy.types.Material) -> dict[str, str]:
    """{role: image stem} for every image node of a material ('diffuse', 'normal', 'specular', 'emissive'). An unsuffixed lone image is the diffuse."""
    roles = {}
    if material is None or not material.use_nodes: return roles
    for node in material.node_tree.nodes:
        if node.type != 'TEX_IMAGE' or node.image is None: continue
        stem = image_stem(node.image)
        role = image_role(node, stem)
        if role is None and "diffuse" not in roles: role = "diffuse"
        if role is not None: roles.setdefault(role, stem)
    return roles

def strip_role_suffix(stem: str) -> str:
    for suffixes in ROLE_SUFFIXES.values():
        for suffix in suffixes:
            if stem.endswith(suffix): return stem[:-len(suffix)]
    return stem

def material_settings(material: bpy.types.Material | None) -> dict:
    """What an exporter needs from a material, as a plain dict, read from the panel (`material.xrm`) only. The image nodes don't count:
    the Set Up From Nodes button is how they get into the panel. A material nobody set up exports with the panel's defaults and its
    own name as the texture."""
    if material is None:
        return {"texture": "", "blend_mode": "OPAQUE", "maps": {"D", "N", "S"}, "shader_type": 0, "draw_group": 0, "shader_flag": 1, "shader_param": 2.0,
                "uv_scroll": (0.0, 0.0), "env_map": "", "aod_flags": -1, "source_index": -1, "source_model": "", "msh_material": 0, "aod_names": {"D": "", "S": "", "N": ""}, "name": "", "initialized": False}

    xrm = material.xrm
    texture = xrm.texture.strip() or material.name.split(".")[0]
    return {"texture": texture, "blend_mode": xrm.blend_mode, "maps": set(xrm.texture_maps), "shader_type": xrm.shader_type, "draw_group": xrm.draw_group,
            "shader_flag": xrm.shader_flag, "shader_param": xrm.shader_param, "uv_scroll": tuple(xrm.uv_scroll), "env_map": xrm.env_map, "aod_flags": xrm.aod_flags,
            "source_index": xrm.source_index, "source_model": xrm.source_model, "msh_material": xrm.msh_material,
            "aod_names": {"D": xrm.aod_diffuse_name.strip(), "S": xrm.aod_specular_name.strip(), "N": xrm.aod_normal_name.strip()}, "name": material.name, "initialized": xrm.initialized}

def settings_from_nodes(material: bpy.types.Material) -> dict:
    """What the image nodes suggest for the panel (Set Up From Nodes): texture from the diffuse image (role suffix stripped), else the
    material name; texture maps from which image roles exist; blend mode from the material's own blend setting."""
    images = material_images(material)
    texture = strip_role_suffix(images["diffuse"]) if "diffuse" in images else material.name.split(".")[0]
    maps = {ROLE_TO_MAP[role] for role in images if role in ROLE_TO_MAP} or {"D", "N", "S"}
    method = getattr(material, "surface_render_method", None) or getattr(material, "blend_method", "OPAQUE")
    blend = "ALPHA" if method in ("BLEND", "BLENDED") else "OPAQUE"
    return {"texture": texture, "maps": maps, "blend_mode": blend}

def apply_material_settings(material: bpy.types.Material, **values) -> None:
    """Fill `material.xrm` from an importer (any subset of the PropertyGroup's fields) and mark it set up."""
    xrm = material.xrm
    for key, value in values.items():
        if key == "maps": xrm.texture_maps = set(value)
        elif value is not None: setattr(xrm, key, value)
    xrm.initialized = True

# ------------------------------------------------------------------------------------------
# MATERIAL PANEL
# ------------------------------------------------------------------------------------------

class XRM_OT_material_from_nodes(Operator):
    """Fill this material's XRM settings from its image nodes (texture name from the diffuse image, texture maps from which images exist)"""
    bl_idname = "xrm.material_from_nodes"
    bl_label = "Set Up From Nodes"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context): return getattr(context, "material", None) is not None

    def execute(self, context):
        material = context.material
        derived = settings_from_nodes(material)
        material.xrm.texture = derived["texture"][:31]
        material.xrm.texture_maps = derived["maps"]
        material.xrm.blend_mode = derived["blend_mode"]
        material.xrm.initialized = True
        self.report({'INFO'}, f"{material.name}: texture {derived['texture']}, maps {''.join(sorted(derived['maps']))}")
        return {'FINISHED'}

class XRM_OT_aod_fill_map_names(Operator):
    """Fill the empty .MAP name fields of the ticked maps with <Texture>_D / _S / _N"""
    bl_idname = "xrm.aod_fill_map_names"
    bl_label = "Fill In .MAP Names"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context): return getattr(context, "material", None) is not None

    def execute(self, context):
        sync_aod_map_names(context.material.xrm)
        return {'FINISHED'}

class MATERIAL_PT_xrm(Panel):
    """Game settings of the active material, read by every exporter"""
    bl_idname = "MATERIAL_PT_xrm"
    bl_label = "XRM Material"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"

    @classmethod
    def poll(cls, context): return getattr(context, "material", None) is not None

    def draw(self, context):
        layout = self.layout
        material = context.material
        xrm = material.xrm

        if not xrm.initialized:
            derived = settings_from_nodes(material)
            box = layout.box()
            box.label(text="Not set up: exports use the values below (texture = material name)", icon='INFO')
            box.label(text=f"The nodes suggest: texture {derived['texture'] or '?'}, maps {''.join(sorted(derived['maps']))}, {derived['blend_mode'].lower()}")
            box.operator(XRM_OT_material_from_nodes.bl_idname, icon='NODETREE')

        layout.use_property_split = True
        layout.prop(xrm, "texture")
        layout.prop(xrm, "blend_mode")
        row = layout.row(heading="Texture Maps")
        row.prop(xrm, "texture_maps")

class MATERIAL_PT_xrm_soul_reaver(Panel):
    bl_idname = "MATERIAL_PT_xrm_soul_reaver"
    bl_label = "Soul Reaver / Defiance Shader"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"
    bl_parent_id = "MATERIAL_PT_xrm"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        xrm = context.material.xrm
        layout.prop(xrm, "shader_type")
        row = layout.row(); row.enabled = xrm.shader_type == 2; row.prop(xrm, "draw_group")
        layout.label(text="Defiance only:")
        layout.prop(xrm, "env_map")
        layout.prop(xrm, "shader_param")
        layout.prop(xrm, "uv_scroll")
        layout.prop(xrm, "shader_flag")

class MATERIAL_PT_xrm_angel_of_darkness(Panel):
    bl_idname = "MATERIAL_PT_xrm_angel_of_darkness"
    bl_label = "Angel of Darkness"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "material"
    bl_parent_id = "MATERIAL_PT_xrm"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        layout.use_property_split = True
        xrm = context.material.xrm
        layout.label(text="Character (.CHR):")
        layout.prop(xrm, "aod_flags")
        layout.prop(xrm, "source_model")
        layout.prop(xrm, "source_index")
        layout.label(text="Remaster textures (.MAP entries):")
        for letter, prop in AOD_MAP_NAME_PROPS: row = layout.row(); row.enabled = letter in xrm.texture_maps; row.prop(xrm, prop)
        if any(letter in xrm.texture_maps and not getattr(xrm, prop).strip() for letter, prop in AOD_MAP_NAME_PROPS): layout.operator(XRM_OT_aod_fill_map_names.bl_idname, icon='FILE_REFRESH')
        layout.label(text="Static Mesh (.MSH):")
        layout.prop(xrm, "msh_material")

# ------------------------------------------------------------------------------------------
# ANGEL OF DARKNESS NAME HASH TOOLS
# The engine's name hash (aod_common.get_hash_value): bone IDs, rigged-submesh mesh IDs, TMT hashes and upper-cased / .GMX entries.
# ------------------------------------------------------------------------------------------

class AOD_OT_hash_copy(Operator):
    """Copy the hash of the sidebar's name to the clipboard"""
    bl_idname = "aod.hash_copy"
    bl_label = "Copy Hash"
    bl_options = {'REGISTER'}

    def execute(self, context):
        text = context.window_manager.aod_hash_text
        if not text: return {'CANCELLED'}
        name_hash = get_hash_value(text)
        context.window_manager.clipboard = f"{name_hash:08X}"
        self.report({'INFO'}, f"'{text}' -> 0x{name_hash:08X} ({name_hash}); copied to the clipboard")
        return {'FINISHED'}

class AOD_OT_assign_mesh_hash(Operator):
    """Rename the selected custom meshes to Mesh_<hash of their name>, the ID their rigged block is exported under"""
    bl_idname = "aod.assign_mesh_hash"
    bl_label = "Assign AoD Mesh Hashes"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        renamed = 0
        for obj in context.selected_objects:
            if obj.type != 'MESH': continue
            stem = obj.name.split(".")[0]
            if stem.upper().startswith(("SKIN_", "MESH_")): continue # Already carries an ID
            obj["aod_source_name"] = stem
            obj["aod_hash"] = f"{get_hash_value(stem):08X}"
            obj.name = f"Mesh_{get_hash_value(stem):X}"
            renamed += 1
        self.report({'INFO'}, f"Renamed {renamed} mesh(es) to their AoD mesh hash (original names kept in 'aod_source_name').")
        return {'FINISHED'}

class VIEW3D_PT_aod_hash(Panel):
    """Angel of Darkness name hashes, live, in the 3D View sidebar (N) under the Tomb Raider tab"""
    bl_idname = "VIEW3D_PT_aod_hash"
    bl_label = "TR: Angel of Darkness Name Hash"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "XRM: TRAoD Name Hash"

    def draw(self, context):
        layout = self.layout
        layout.prop(context.window_manager, "aod_hash_text", text="Name")
        text = context.window_manager.aod_hash_text
        if text:
            name_hash, wad_hash = get_hash_value(text), aod_wad_hash(text)
            column = layout.column(align=True)
            column.label(text=f"Hash: 0x{name_hash:08X}  ({name_hash})")
            column.label(text=f"GMX entry: 0x{wad_hash:08X}  ({wad_hash})")
            column.label(text=f"Mesh object: Mesh_{name_hash:X}")
            try: typed = int(text.strip().upper().removeprefix("MESH_").removeprefix("SKIN_").removeprefix("0X"), 16)
            except ValueError: typed = None
            if typed is not None and typed in AOD_NAMES: column.label(text=f"0x{typed:08X} is {AOD_NAMES[typed]}")
            layout.operator(AOD_OT_hash_copy.bl_idname, icon='COPYDOWN')
        layout.separator()
        layout.operator(AOD_OT_assign_mesh_hash.bl_idname, text="Assign Mesh Hashes to Selected", icon='SORTALPHA')

# ------------------------------------------------------------------------------------------
# ANGEL OF DARKNESS SKELETONS: BONE DATA AND ATTACHMENT NODES
# ------------------------------------------------------------------------------------------
# A .CHR bone entry is loaded by the game as is. Besides the bind matrices it reads:
#   Flags 1/2  : Hierarchy push / pop (Written from the armature's parenting so not stored here)
#   Flags 0x08 : The bone has no animation track (The tracks drive the other bones in file order)
#   Flags 0x20 : Physics driven (Ponytail, "jugs", cloth bones): Animations leave it alone, its bounds sphere is 32 units at its origin
#   Flags 0x80 : Collision sphere: Hand-to-hand hits, Projectiles, Gunshots and the character's bounds use it
#   Flags 0x40 : Set next to 0x80 on every bone in the game
#   Flags 0x400: Fingers: Held at their bind pose while the character's hand pose override is on
# ------------------------------------------------------------------------------------------
# The word after the sphere is filled at run time (cleared at load, numbered by the cloth / rope setup) so it isn't exposed.
# Attachment nodes (Lara's eyes, props) are Empties parented to their chain's bone; The meshes they carry are parented to them.
# ------------------------------------------------------------------------------------------

AOD_BONE_FLAG_UNTRACKED, AOD_BONE_FLAG_DYNAMIC, AOD_BONE_FLAG_EXTRA, AOD_BONE_FLAG_COLLISION, AOD_BONE_FLAG_HAND = 0x08, 0x20, 0x40, 0x80, 0x400
AOD_BONE_FLAG_STACK = 0x03
IDENTITY_3 = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
IDENTITY_4 = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)

class XRMAoDBone(PropertyGroup):
    """One .CHR bone's game data (Bone > Angel of Darkness). Positions and the hierarchy come from the armature itself."""
    order: IntProperty(name="File Order", description="The bone's place in the .CHR bone array (-1 = a new bone, written after its siblings). Animation tracks drive the bones in this order, so changing it breaks the character's existing animations", default=-1, min=-1) # type: ignore
    collision: BoolProperty(name="Collision Sphere", description="Flag 0x80: hand-to-hand hits, projectiles, gunshots and the character's bounds test this sphere", default=False) # type: ignore
    collision_extra: BoolProperty(name="Flag 0x40", description="Set next to the collision flag on every shipped bone; nothing in the game tests it", default=False) # type: ignore
    sphere_origin: FloatVectorProperty(name="Origin", description="Sphere centre in the bone's space (game units)", size=3, default=(0.0, 0.0, 0.0), subtype='TRANSLATION') # type: ignore
    sphere_radius: FloatProperty(name="Radius", description="Sphere radius (game units)", default=32.0, min=0.0) # type: ignore
    untracked: BoolProperty(name="No Animation Track", description="Flag 0x08: the animations have no track for this bone (it keeps its bind pose)", default=False) # type: ignore
    dynamic: BoolProperty(name="Physics Driven", description="Flag 0x20: moved by the character's physics (ponytail, cloth) instead of the animation", default=False) # type: ignore
    hand_pose: BoolProperty(name="Hand Pose", description="Flag 0x400: a finger bone, held at its bind pose while the character's hand pose override is on", default=False) # type: ignore
    other_flags: IntProperty(name="Other Flags", description="Any other flag bits, written back as they are", default=0, min=0) # type: ignore
    bind_rotation: FloatVectorProperty(name="Bind Rotation", description="Rotation part of the bone's bind matrix (rows, row vectors). The armature only sets the bind translation", size=9, default=IDENTITY_3) # type: ignore
    bind_correction: FloatVectorProperty(name="Bind Correction", description="Fixed offset between the bone's inverse bind and its exact inverse (rows, row vectors): identity in most characters, slightly off in the ones authored at another pose. Kept when the bone moves", size=16, default=IDENTITY_4) # type: ignore

    def flag_bits(self) -> int:
        """The stored flags minus push / pop."""
        bits = self.other_flags & ~(AOD_BONE_FLAG_STACK | AOD_BONE_FLAG_UNTRACKED | AOD_BONE_FLAG_DYNAMIC | AOD_BONE_FLAG_EXTRA | AOD_BONE_FLAG_COLLISION | AOD_BONE_FLAG_HAND)
        for flag, on in ((AOD_BONE_FLAG_UNTRACKED, self.untracked), (AOD_BONE_FLAG_DYNAMIC, self.dynamic), (AOD_BONE_FLAG_EXTRA, self.collision_extra), (AOD_BONE_FLAG_COLLISION, self.collision), (AOD_BONE_FLAG_HAND, self.hand_pose)):
            if on: bits |= flag
        return bits

    def set_flag_bits(self, flags: int) -> None:
        self.untracked, self.dynamic = bool(flags & AOD_BONE_FLAG_UNTRACKED), bool(flags & AOD_BONE_FLAG_DYNAMIC)
        self.collision_extra, self.collision, self.hand_pose = bool(flags & AOD_BONE_FLAG_EXTRA), bool(flags & AOD_BONE_FLAG_COLLISION), bool(flags & AOD_BONE_FLAG_HAND)
        self.other_flags = flags & ~(AOD_BONE_FLAG_STACK | AOD_BONE_FLAG_UNTRACKED | AOD_BONE_FLAG_DYNAMIC | AOD_BONE_FLAG_EXTRA | AOD_BONE_FLAG_COLLISION | AOD_BONE_FLAG_HAND)

class XRMAoDChain(PropertyGroup):
    """One attachment chain: the bone its nodes hang off. A chain may be empty (some characters ship unused ones)."""
    bone: StringProperty(name="Bone", description="Skeleton bone the chain's nodes hang off", default="") # type: ignore

class XRMAoDSkeleton(PropertyGroup):
    """The .CHR header data of an armature (Armature > Angel of Darkness)."""
    enabled: BoolProperty(name="Angel of Darkness Skeleton", description="The armature carries .CHR bone data: the exporter writes the skeleton and attachment chains from it, so no reference .CHR is needed", default=False) # type: ignore
    skeleton_flags: IntProperty(name="Skeleton Flags", description="Header skeleton flags (1 in every shipped character)", default=1, min=0) # type: ignore
    chains: CollectionProperty(name="Attachment Chains", type=XRMAoDChain) # type: ignore
    active_chain: IntProperty(name="Active Chain", default=0, min=0) # type: ignore

class XRMAoDNode(PropertyGroup):
    """An attachment node's game data (Object > Angel of Darkness Attachment). The node's name and ID are the Empty's name."""
    enabled: BoolProperty(name="Attachment Node", description="This Empty is a .CHR attachment node: meshes parented to it export as blocks that follow it", default=False) # type: ignore
    chain: IntProperty(name="Chain", description="Attachment chain the node belongs to (Armature > Angel of Darkness lists them)", default=0, min=0) # type: ignore
    order: IntProperty(name="Order", description="Position within the chain", default=0, min=0) # type: ignore
    stack_flags: IntProperty(name="Stack Flags", description="1 = push, 2 = pop back to the chain's bone first (two siblings are 1 then 2, more are 1, 3, ..., 3, 2); 0 = a child of the node before it", default=0, min=0, max=3) # type: ignore
    pivot: FloatVectorProperty(name="Pivot", description="Rotation pivot", size=3, default=(0.0, 0.0, 0.0)) # type: ignore
    scale_pivot: FloatVectorProperty(name="Scale Pivot", size=3, default=(0.0, 0.0, 0.0)) # type: ignore
    bind_offset: FloatVectorProperty(name="Bind Offset", size=3, default=(0.0, 0.0, 0.0)) # type: ignore
    offset: FloatVectorProperty(name="Offset", size=3, default=(0.0, 0.0, 0.0)) # type: ignore
    pre_rotation: FloatVectorProperty(name="Pre-Rotation", description="Matrix applied before the rotation (rows, row vectors)", size=16, default=IDENTITY_4) # type: ignore
    rotation: FloatVectorProperty(name="Rotation", description="Default rotation quaternion (x, y, z, w); an animation's track for this node replaces it", size=4, default=(0.0, 0.0, 0.0, 1.0)) # type: ignore
    translation: FloatVectorProperty(name="Translation", size=3, default=(0.0, 0.0, 0.0)) # type: ignore
    scale: FloatVectorProperty(name="Scale", size=3, default=(1.0, 1.0, 1.0)) # type: ignore
    rest_location: FloatVectorProperty(name="Imported Location", description="Where the importer put the Empty: moving it moves the pivot by the same amount on export", size=3, default=(0.0, 0.0, 0.0), subtype='TRANSLATION') # type: ignore

def aod_armature_of(context):
    """The armature whose bone the Bone tab shows, when it carries AoD data."""
    arm = context.armature if getattr(context, "armature", None) is not None else getattr(context.object, "data", None)
    return arm if isinstance(arm, bpy.types.Armature) and arm.xrm_aod.enabled else None

def draw_matrix(layout, owner, name: str, size: int, label: str):
    """A flat row-major `size` x `size` FloatVectorProperty as a grid."""
    column = layout.column(align=True)
    column.label(text=label)
    for row in range(size):
        line = column.row(align=True)
        for col in range(size): line.prop(owner, name, index=row * size + col, text="")

class BONE_PT_xrm_aod(Panel):
    """The active bone's .CHR data: collision sphere and flags (Pose or Edit Mode, or the Bone tab of an armature in Object Mode)"""
    bl_idname = "BONE_PT_xrm_aod"
    bl_label = "Angel of Darkness"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "bone"

    @classmethod
    def poll(cls, context): return aod_armature_of(context) is not None and (context.bone is not None or context.edit_bone is not None)

    def draw(self, context):
        layout = self.layout
        layout.use_property_split, layout.use_property_decorate = True, False
        bone = context.edit_bone or context.bone
        data = bone.xrm_aod
        layout.label(text=f"Bone ID: 0x{get_hash_value(bone.name):08X} (the hash of its name)")
        layout.prop(data, "order")

        box = layout.box()
        box.prop(data, "collision")
        column = box.column()
        column.enabled = data.collision
        column.prop(data, "sphere_origin")
        column.prop(data, "sphere_radius")
        column.prop(data, "collision_extra")

        box = layout.box()
        box.prop(data, "untracked")
        box.prop(data, "dynamic")
        box.prop(data, "hand_pose")
        box.prop(data, "other_flags")

class BONE_PT_xrm_aod_bind(Panel):
    bl_idname = "BONE_PT_xrm_aod_bind"
    bl_label = "Bind"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "bone"
    bl_parent_id = "BONE_PT_xrm_aod"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        data = (context.edit_bone or context.bone).xrm_aod
        draw_matrix(self.layout, data, "bind_rotation", 3, "Bind Rotation")
        draw_matrix(self.layout, data, "bind_correction", 4, "Bind Correction")

class AOD_OT_chain_add(Operator):
    """Add an attachment chain on the active bone"""
    bl_idname = "aod.chain_add"
    bl_label = "Add Attachment Chain"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context): return getattr(context, "armature", None) is not None

    def execute(self, context):
        skeleton = context.armature.xrm_aod
        chain = skeleton.chains.add()
        active = context.armature.bones.active
        chain.bone = active.name if active else (context.armature.bones[0].name if context.armature.bones else "")
        skeleton.active_chain = len(skeleton.chains) - 1
        return {'FINISHED'}

class AOD_OT_chain_remove(Operator):
    """Remove the last attachment chain (its nodes' Chain numbers aren't changed)"""
    bl_idname = "aod.chain_remove"
    bl_label = "Remove Attachment Chain"
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context): return getattr(context, "armature", None) is not None

    def execute(self, context):
        skeleton = context.armature.xrm_aod
        if skeleton.chains: skeleton.chains.remove(len(skeleton.chains) - 1)
        return {'FINISHED'}

class DATA_PT_xrm_aod(Panel):
    """The armature's .CHR header data and attachment chains"""
    bl_idname = "DATA_PT_xrm_aod"
    bl_label = "Angel of Darkness"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "data"

    @classmethod
    def poll(cls, context): return getattr(context, "armature", None) is not None

    def draw(self, context):
        layout = self.layout
        layout.use_property_split, layout.use_property_decorate = True, False
        skeleton = context.armature.xrm_aod
        layout.prop(skeleton, "enabled")
        column = layout.column()
        column.enabled = skeleton.enabled
        column.prop(skeleton, "skeleton_flags")
        column.label(text="Attachment Chains:")
        for index, chain in enumerate(skeleton.chains):
            nodes = [obj.name for obj in (context.object.children if context.object is not None else ()) if obj.xrm_aod_node.enabled and obj.xrm_aod_node.chain == index]
            row = column.row(align=True)
            row.prop_search(chain, "bone", context.armature, "bones", text=f"{index}")
            row.label(text=", ".join(nodes) if nodes else "(empty)")
        row = column.row(align=True)
        row.operator(AOD_OT_chain_add.bl_idname, text="Add", icon='ADD')
        row.operator(AOD_OT_chain_remove.bl_idname, text="Remove Last", icon='REMOVE')

class OBJECT_PT_xrm_aod_node(Panel):
    """An attachment node's .CHR data"""
    bl_idname = "OBJECT_PT_xrm_aod_node"
    bl_label = "Angel of Darkness Attachment"
    bl_space_type = 'PROPERTIES'
    bl_region_type = 'WINDOW'
    bl_context = "object"

    @classmethod
    def poll(cls, context): return context.object is not None and context.object.type == 'EMPTY' and context.object.xrm_aod_node.enabled

    def draw(self, context):
        layout = self.layout
        layout.use_property_split, layout.use_property_decorate = True, False
        obj = context.object
        node = obj.xrm_aod_node
        layout.label(text=f"Node ID: 0x{get_hash_value(obj.name.split('.')[0]):08X} (the hash of the Empty's name)")
        layout.label(text=f"Follows bone: {obj.parent_bone or '(none)'}")
        for name in ("chain", "order", "stack_flags", "pivot", "scale_pivot", "bind_offset", "offset", "rotation", "translation", "scale"): layout.prop(node, name)
        draw_matrix(layout, node, "pre_rotation", 4, "Pre-Rotation")

# ------------------------------------------------------------------------------------------
# TIMELINE FOLLOWS THE ACTIVE ACTION
# Every importer here makes one Action per animation.
# Picking one in the Dope Sheet's Action Editor (or making another armature active) sets the scene's start / end to that Action's frame range (its manual range when set, else its keys) so playback covers exactly it.
# ------------------------------------------------------------------------------------------

last_seen_action: dict[str, tuple] = {}

def active_action_key(scene, view_layer) -> tuple:
    obj = view_layer.objects.active if view_layer is not None else None
    action = obj.animation_data.action if obj is not None and obj.animation_data is not None else None
    return (obj.name if obj else "", action.name if action else ""), action

@persistent
def sync_action_frame_range(scene, depsgraph=None):
    if not getattr(scene, "xrm_sync_action_range", False) or depsgraph is None: return
    key, action = active_action_key(scene, depsgraph.view_layer)
    if last_seen_action.get(scene.name) == key: return
    last_seen_action[scene.name] = key
    if action is None: return
    start, end = action.frame_range
    start, end = int(round(start)), max(int(round(start)), int(round(end)))
    if (scene.frame_start, scene.frame_end) != (start, end):
        scene.frame_start, scene.frame_end = start, end

@persistent
def remember_loaded_actions(_dummy=None):
    """Opening a file keeps its saved frame range: only later Action changes move it."""
    last_seen_action.clear()
    last_armature_action.clear()
    for obj in bpy.data.objects:
        if obj.type == 'ARMATURE': last_armature_action[obj.name] = obj.animation_data.action.name if obj.animation_data is not None and obj.animation_data.action is not None else ""
    for scene in bpy.data.scenes:
        for view_layer in scene.view_layers: last_seen_action[scene.name] = active_action_key(scene, view_layer)[0]; break

# ------------------------------------------------------------------------------------------
# ATTACHMENT NODES FOLLOW THEIR ARMATURE'S ACTION
# An AoD animation keys its attachment nodes (the eyes) in the armature's own Action, one slot per node named after the node's Empty.
# Picking another Action for the armature hands it to the nodes too; a node without a slot in it goes back to its rest rotation.
# ------------------------------------------------------------------------------------------

last_armature_action: dict[str, str] = {}

def assign_node_action(node: bpy.types.Object, action) -> None:
    slots = getattr(action, "slots", ()) if action is not None else ()
    slot = next((s for s in slots if s.target_id_type == 'OBJECT' and s.name_display == node.name.split(".")[0]), None)
    if slot is None:
        if node.animation_data is not None and node.animation_data.action is not None: node.animation_data.action = None
        if node.rotation_mode == 'QUATERNION': node.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        return
    data = node.animation_data or node.animation_data_create()
    if data.action != action: data.action = action
    if data.action_slot != slot: data.action_slot = slot

@persistent
def sync_attachment_actions(scene, depsgraph=None):
    for obj in scene.objects:
        if obj.type != 'ARMATURE' or not obj.data.xrm_aod.enabled: continue
        action = obj.animation_data.action if obj.animation_data is not None else None
        key = action.name if action is not None else ""
        if last_armature_action.get(obj.name, "") == key: continue # one never seen and without an Action: its nodes may be posed by hand
        last_armature_action[obj.name] = key
        for child in obj.children:
            if child.type == 'EMPTY' and child.xrm_aod_node.enabled: assign_node_action(child, action)

def draw_sync_action_toggle(self, context):
    if context.space_data.mode != 'ACTION': return
    self.layout.prop(context.scene, "xrm_sync_action_range", text="", icon='PREVIEW_RANGE')

# ------------------------------------------------------------------------------------------
# REGISTRATION
# ------------------------------------------------------------------------------------------

ui_classes = (
    XRMMaterialSettings,
    XRM_OT_material_from_nodes,
    XRM_OT_aod_fill_map_names,
    MATERIAL_PT_xrm,
    MATERIAL_PT_xrm_soul_reaver,
    MATERIAL_PT_xrm_angel_of_darkness,
    AOD_OT_hash_copy,
    AOD_OT_assign_mesh_hash,
    VIEW3D_PT_aod_hash,
    XRMAoDBone,
    XRMAoDChain,
    XRMAoDSkeleton,
    XRMAoDNode,
    BONE_PT_xrm_aod,
    BONE_PT_xrm_aod_bind,
    AOD_OT_chain_add,
    AOD_OT_chain_remove,
    DATA_PT_xrm_aod,
    OBJECT_PT_xrm_aod_node,
)

def register_ui():
    for cls in ui_classes: bpy.utils.register_class(cls)
    bpy.types.Material.xrm = PointerProperty(type=XRMMaterialSettings)
    bpy.types.Bone.xrm_aod = PointerProperty(type=XRMAoDBone)
    bpy.types.EditBone.xrm_aod = PointerProperty(type=XRMAoDBone)
    bpy.types.Armature.xrm_aod = PointerProperty(type=XRMAoDSkeleton)
    bpy.types.Object.xrm_aod_node = PointerProperty(type=XRMAoDNode)
    bpy.types.WindowManager.aod_hash_text = StringProperty(name="Name", description="Bone, mesh or file name to hash (e.g. HIP, LARA_HD.CHR)", default="")
    bpy.types.Scene.xrm_sync_action_range = BoolProperty( name="Timeline Follows Action", description="Set the scene's start / end frame to the range of the Action picked in the Action Editor (or of the active object's Action)", default=True)
    bpy.app.handlers.depsgraph_update_post.append(sync_action_frame_range)
    bpy.app.handlers.load_post.append(remember_loaded_actions)
    bpy.app.handlers.depsgraph_update_post.append(sync_attachment_actions)
    bpy.types.DOPESHEET_HT_header.append(draw_sync_action_toggle)

def unregister_ui():
    bpy.types.DOPESHEET_HT_header.remove(draw_sync_action_toggle)
    for handlers, function in ((bpy.app.handlers.depsgraph_update_post, sync_action_frame_range), (bpy.app.handlers.load_post, remember_loaded_actions), (bpy.app.handlers.depsgraph_update_post, sync_attachment_actions)):
        if function in handlers: handlers.remove(function)
    del bpy.types.Scene.xrm_sync_action_range
    del bpy.types.WindowManager.aod_hash_text
    del bpy.types.Material.xrm
    del bpy.types.Object.xrm_aod_node
    del bpy.types.Armature.xrm_aod
    del bpy.types.EditBone.xrm_aod
    del bpy.types.Bone.xrm_aod
    for cls in reversed(ui_classes): bpy.utils.unregister_class(cls)
