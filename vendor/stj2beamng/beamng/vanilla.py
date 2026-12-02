"""Vanilla BeamNG asset catalog: STJ semantics → paths of assets that ship with the game.

Paths are referenced, never copied. Terrain texture families live under /assets/ (BeamNG 0.37+;
verified by mapng against 0.40). Each family folder holds <stem>_{b,nm,r,ao,h}.png at 1024².

Shapes and materials of vanilla levels are a separate concern (phase 3): a vanilla level's Material
definitions are not loaded by other levels, so using its shapes needs those definitions copied
from the user's install (see docs/PLAN.md).
"""

from __future__ import annotations

ASSETS_TERRAIN = "/assets/materials/terrain"
VANILLA_TEX_PX = 1024
MIN_VERSION_ASSETS = "0.37"

# family → (folder, stem)
_FAMILIES = {
    "asphalt": ("asphalt/t_asphalt_02", "t_asphalt_02"),
    "asphalt_old": ("asphalt/asphalt", "t_asphalt"),
    "concrete": ("concrete/concrete", "t_concrete_damaged"),
    "grass": ("grass/t_grass_01", "t_grass_01"),
    "grass_dry": ("grass/t_dirt_dry_grass", "t_dirt_dry_grass"),
    "forest_floor": ("forest/t_moss", "t_moss"),
    "dirt": ("soil/dirt_loose_dusty", "t_dirt_loose_dusty"),
    "dirt_crumbly": ("soil/dirt_crumbly", "t_dirt_crumbly"),
    "gravel": ("soil/t_gravel", "t_gravel"),
    "gravels": ("soil/t_gravels", "t_gravels"),
    "rock": ("rock/t_dirt_rocky", "t_dirt_rocky"),
    "pebbles": ("rock/t_pebbles", "t_pebbles"),
    "sand": ("sand/t_sand", "t_sand"),
    "mud": ("soil/t_dirt_sandy", "t_dirt_sandy"),
}
_MACROS = {
    "asphalt": ("asphalt/macro_asphalt", "t_macro_asphalt"),
    "concrete": ("concrete/macro_concrete", "t_macro_concrete"),
    "grass": ("grass/macro_grass", "t_macro_grass"),
    "rock": ("rock/macro_rocky", "t_macro_rocky"),
    "sand": ("sand/t_macro_sand", "t_macro_sand"),
    "soil": ("soil/macro_clumply", "t_macro_clumpy"),
}

# STJ surface class → (detail family, macro family)
CLASS_TERRAIN = {
    "asphalt": ("asphalt", "asphalt"), "painted_line": ("asphalt", "asphalt"), "kerb": ("concrete", "concrete"),
    "concrete": ("concrete", "concrete"), "cobblestone": ("pebbles", "rock"), "artificial_grass": ("grass", "grass"),
    "grass": ("grass", "grass"), "dirt": ("dirt", "soil"), "gravel": ("gravel", "soil"), "sand": ("sand", "sand"),
    "mud": ("mud", "soil"), "snow": ("sand", "sand"), "ice": ("concrete", "concrete"), "rock": ("rock", "rock"),
    "water": ("mud", "soil"), "metal": ("concrete", "concrete"), "wood": ("dirt", "soil"), "wall": ("rock", "rock"),
    "other": ("dirt", "soil"),
}

# texture group → file suffix
_SUFFIX = {"baseColor": "b", "normal": "nm", "roughness": "r", "ao": "ao", "height": "h"}


def _paths(folder, stem):
    return {g: f"{ASSETS_TERRAIN}/{folder}/{stem}_{s}.png" for g, s in _SUFFIX.items()}


def terrain_family(surface_class: str | None, hint: str | None = None):
    """{'detail': {group: path}, 'macro': {group: path}} for a surface class.
    `hint` (e.g. 'forest_floor' from an id or x_beamng) picks a closer family when known."""
    det, mac = CLASS_TERRAIN.get(surface_class or "other", CLASS_TERRAIN["other"])
    if hint and hint in _FAMILIES:
        det = hint
    return {"detail": _paths(*_FAMILIES[det]), "macro": _paths(*_MACROS[mac])}


def object_textures(surface_class: str | None):
    """Base colour / normal / roughness / AO for a mesh Material of this class (vanilla road look)."""
    fam = terrain_family(surface_class)["detail"]
    return {"base_color": fam["baseColor"], "normal": fam["normal"], "roughness": fam["roughness"],
            "occlusion": fam["ao"]}


# Global decal road materials (art/shapes/common/decalroads)
DECAL_INVISIBLE = "road_invisible"
DECAL_ASPHALT = "road_asphalt_2lane"
DECAL_LINE_WHITE = "m_line_white"
