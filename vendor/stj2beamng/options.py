"""Export options shared by the CLI and the Blender add-on."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# Where each kind of asset comes from.
#   "auto"    the STJ's own asset where it carries a real one (textures, meshes), else BeamNG's (default)
#   "stj"     always the STJ's: flat colours / generic shapes where it carries nothing better
#   "beamng"  always the nearest BeamNG asset by semantics (class, species, style); "vanilla" is the old spelling
ASSET_SOURCES = ("auto", "stj", "beamng")


def normalize_source(v):
    """The converter's internal name for a source: BeamNG's own assets are "vanilla" inside, "beamng" outside."""
    return "vanilla" if v == "beamng" else v


def _normalize_mapping(m: dict) -> dict:
    out = {}
    for sect, body in (m or {}).items():
        if isinstance(body, dict) and sect in ("prototypes", "classes", "materials", "terrain_layers"):
            out[sect] = {k: ({**v, "source": normalize_source(v["source"])} if isinstance(v, dict) and "source" in v else v)
                         for k, v in body.items()}
        else:
            out[sect] = body
    return out
ASSET_CATEGORIES = (
    "terrain",     # terrain material textures (TerrainMaterial + texture set)
    "road",        # visual materials of road / collision meshes and of generated road ribbons
    "vegetation",  # trees, bushes, grass: forest items and groundcover
    "objects",     # props, barriers, edges, signs, buildings
)


@dataclass
class ExportOptions:
    level_name: str = ""                 # folder name under levels/; derived from the track name if empty
    title: str = ""                      # shown in the level selector; track name if empty
    layout: str | None = None            # STJ layout id (spec §3.5)
    variant: str | None = None           # STJ variant id (spec §3.6)
    assets: dict = field(default_factory=lambda: {c: "auto" for c in ASSET_CATEGORIES})
    vanilla_level: str = "west_coast_usa"  # vanilla level whose art is referenced for "vanilla" assets
    beamng_path: str | None = None       # optional game install, used only to check vanilla paths exist
    zip_non_redistributable: bool = False  # write the zip even when licence.redistributable is false (personal use)
    collect_outlines: bool = False       # scan mode: record a point sample of each prototype's STJ mesh in the mapping template
    zip_mod: bool = True                 # also write <level>.zip ready for the mods folder
    # terrain
    terrain_size: int | None = None      # force a power-of-two size; None = from the STJ grid
    terrain_margin: float = 0.05         # m the terrain is pushed below road meshes where they overlap
    # roads / AI
    instances_as_scenery: bool = True     # rcx2beamng: USD instance sets become BeamNG objects, not part of the level mesh
    ai_roads: bool = True                # invisible DecalRoads along the reference line for the AI navgraph
    foliage_collision: str = "trunk"    # trunk | full: trees collide by their trunk only and bushes not at all (full = the whole mesh, branches and leaves too)
    breakable_collision: str = "none"   # none | solid: objects the source lets break or move (signs, gates, cloth, poles) cannot move in a BeamNG level: no collision, or rigid
    boundary_walls: str = "auto"        # auto | always | never: invisible collision walls beside the road (auto = when the STJ has no scenery)
    boundary_distance: float = 14.0      # m from the road edge to the wall
    visible_collision: bool = False      # also render collision-only meshes (STJ says they are invisible proxies)
    generated_terrain: str = "auto"      # auto | line | floor: terrain made when the STJ has none (floor = flat safety floor below the meshes)
    ribbon_when_no_mesh: bool = True     # build a road ribbon from centerline + bands when there is no collision mesh
    # surfaces
    surface_physics: str = "beamng"      # beamng = vanilla ground model per STJ class | stj = level ground models from the STJ friction (estimate)
    decal_fill_cut: bool = False         # also cut fill decals (sand patches) so they receive shadows; soft fringes are lost
    decal_cutout: bool = False           # decals as alphaTest cut-outs (receive shadows) instead of translucent blends
    dr2_tint: bool = False               # DR2 ground colour tint (macro map) as vertex colours, stage by stage
    soft_snow: bool = False              # snow that sinks (SNOWBANK) where the STJ says deep/slushy; off = packed SNOW only
    custom_groundmodels: bool = False    # old name of surface_physics="stj"
    # scenery
    scatter_mode: str = "groundcover"    # groundcover | forest | none
    max_scatter_items: int = 200_000
    no_scenery: bool = False             # leave out every scenery prototype, instance and scatter (trees, props, grass): test the rest
    sky_meshes: bool = False             # keep the source's sky dome / skybox / cloud meshes (BeamNG has its own sky: they float in the air)
    knockable_props: bool = False        # objects the source lets move or break (cones, bales, bins) become BeamNG's own physical props (BeamNGVehicle) where one matches
    knockable_props_max: int = 300       # at most this many prop vehicles per level (each is a real physics body)
    patch_scale: float = 1.0             # multiplier on the scale of flat ground-patch scatter prototypes (stone/dirt discs under 5 cm thick)
    detail_distance: float = 0.0         # m from the reference line beyond which a visual mesh tile counts as far; 0 = every tile full detail
    far_mode: str = "keep"               # what far tiles get: keep (full detail) | decimate (--far-ratio of the vertices) | drop
    far_ratio: float = 0.25              # fraction of the vertices a decimated far tile keeps
    visible_distance: float = 0.0        # m: LevelInfo visibleDistance (camera far plane); 0 = from the STJ visibility, else BeamNG default 4000
    far_terrain: str = "mesh"            # STJ background terrain declared native_ok: mesh (as meshes) | native (one low-resolution BeamNG TerrainBlock)
    water_meshes: str = "keep"           # the STJ water body meshes (flat opaque planes in BeamNG): keep | drop
    sea_level: float | None = None       # STJ z of a BeamNG sea (WaterPlane, covers everything lower); needs beamng_path
    distant_canopy: str = "drop"         # huge far-forest canopy card sets (DR2 vista/dist trees): drop (default) | keep
    grass_distance: float = 15.0         # m from the reference line: grass (grass, groundcover, flowers) farther out is left out; 0 = no limit
    # race
    rally_mission: bool = True           # point-to-point stages with race.pacenotes: write a BeamNG rally stage mission + co-driver notebook
    write_race: bool = True              # checkpoints / time-trial data from timing
    seed: int = 1
    dds_min_bytes: int | None = None     # PNG textures this big are written as BC1/BC3 DDS (None = keep PNGs, the default)
    # per-item substitutions (see load_mapping): {"prototypes": {id: {...}}, "classes": {cls: {...}}}
    mapping: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.patch_scale <= 0:
            raise ValueError("patch_scale must be greater than 0")
        if self.grass_distance < 0:
            raise ValueError("grass_distance must be 0 (no limit) or a distance in metres")
        if self.detail_distance < 0:
            raise ValueError("detail_distance must be 0 (all full detail) or a distance in metres")
        if self.visible_distance < 0:
            raise ValueError("visible_distance must be 0 (automatic) or a distance in metres")
        if self.far_terrain not in ("mesh", "native"):
            raise ValueError("far_terrain must be mesh or native")
        if self.water_meshes not in ("keep", "drop"):
            raise ValueError("water_meshes must be keep or drop")
        if self.distant_canopy not in ("drop", "keep"):
            raise ValueError("distant_canopy must be drop or keep")
        if self.far_mode not in ("keep", "decimate", "drop"):
            raise ValueError("far_mode must be keep, decimate or drop")
        if not 0.02 <= self.far_ratio <= 1.0:
            raise ValueError("far_ratio must be between 0.02 and 1")
        if self.foliage_collision not in ("trunk", "full"):
            raise ValueError("foliage_collision must be trunk or full")
        if self.breakable_collision not in ("none", "solid"):
            raise ValueError("breakable_collision must be none or solid")
        if self.boundary_walls not in ("auto", "always", "never"):
            raise ValueError("boundary_walls must be auto, always or never")
        for k, v in self.assets.items():
            if k not in ASSET_CATEGORIES:
                raise ValueError(f"unknown asset category '{k}' (use {ASSET_CATEGORIES})")
            if v not in ASSET_SOURCES + ("vanilla",):
                raise ValueError(f"asset source for {k} must be one of {ASSET_SOURCES}, got '{v}'")
        self.assets = {k: normalize_source(v) for k, v in self.assets.items()}
        self.mapping = _normalize_mapping(self.mapping)
        for c in ASSET_CATEGORIES:
            self.assets.setdefault(c, "auto")

    def source(self, category: str) -> str:
        return self.assets.get(category, "auto")

    def use_stj(self, category: str, stj_has_asset: bool) -> bool:
        """True to use the STJ's asset for this item, False for BeamNG's."""
        v = self.source(category)
        return stj_has_asset if v == "auto" else v == "stj"

    def as_dict(self):
        return asdict(self)


MAPPING_SOURCES = ("stj", "beamng", "skip")


def load_mapping(path) -> dict:
    """Read a mapping file (JSON). Engine-neutral, one entry per scenery prototype id or per class:

        {"prototypes": {"<prototype id>": {"source": "stj" | "beamng" | "skip",
                                           "shape": "<BeamNG catalog key or /levels/... .dae path>",
                                           "scale": 1.0, "collision": true}},
         "classes":    {"tree": {"source": "beamng"}},
         "materials":  {"<STJ material name>": {"source": "stj" | "beamng", "class": "gravel"}}}

    "vanilla" is accepted as the old spelling of "beamng".

    A prototype entry wins over a class entry; keys starting with "_" are comments. The converter writes
    stj_mapping.json (every prototype with its current choice) next to its report as a ready-made template."""
    import json
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict):
        raise ValueError("mapping file must be a JSON object")
    for sect in ("prototypes", "classes", "materials"):
        for k, v in (d.get(sect) or {}).items():
            if not isinstance(v, dict):
                raise ValueError(f"mapping {sect}.{k} must be an object")
            if "source" in v and v["source"] not in MAPPING_SOURCES + ("vanilla", "generated") or (sect == "materials" and v.get("source") == "skip"):
                raise ValueError(f"mapping {sect}.{k}.source must be one of {MAPPING_SOURCES}, got {v['source']!r}")
    return d


def level_folder_name(name: str) -> str:
    """BeamNG level folders are lowercase ASCII with underscores."""
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "stj_track"
