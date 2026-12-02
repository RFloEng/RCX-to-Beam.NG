"""Shared state of one conversion, passed to every convert/* module."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..beamng.level import Level
from ..beamng.materials import MaterialLibrary
from ..options import ExportOptions
from ..report import Report
from ..source.track import Track
from .surfaces import SurfaceResolver

# SimGroup paths below MissionGroup
G_LEVEL = "Level_objects"
G_ENV = "Level_objects/environment"
G_TERRAIN = "Level_objects"
G_TRACK = "track"
G_AI = "track/ai_roads"
G_SPAWNS = "PlayerDropPoints"
G_VEGETATION = "vegetation"
G_OBJECTS = "objects"
G_PROPS = "props"
G_RACE = "race"


@dataclass
class Ctx:
    track: Track
    opts: ExportOptions
    report: Report
    level: Level
    surf: SurfaceResolver
    mats: MaterialLibrary
    prefix: str                                   # unique prefix for global names (materials, items)
    terrain_grid: object | None = None            # source.terrain_grid.TerrainGrid once built
    terrain_layer_names: list = field(default_factory=list)  # internalName per terrain layer index
    terrain_layer_surfaces: list = field(default_factory=list)
    spawn_names: list = field(default_factory=list)
    has_collision_mesh: bool = False
    visual_ground_tris: int = 0                   # triangles in visual meshes (STJ ships its own ground when large)
    mesh_zmin: float | None = None                # lowest z over all STJ meshes
    solid_zmin: float | None = None               # lowest z over the STJ meshes the car collides with
    mat_choices: dict = field(default_factory=dict)   # STJ material name → texture choice made (for stj_mapping.json)
    mapping_doc: dict | None = None               # scenery's mapping template, completed by the pipeline
    terrain_from_stj: bool = False                # the terrain is the STJ's own heightmap (trees may follow it); a generated one is not ground
    far_terrain: dict | None = None               # background terrain meshes taken out of the level meshes for a native TerrainBlock
    far_cover: list = field(default_factory=list)  # xy of the detailed ground meshes: where a native far terrain must leave holes
    sea_prims: list = field(default_factory=list)  # STJ water meshes replaced by the BeamNG sea
    temp_dirs: list = field(default_factory=list)  # TemporaryDirectory objects that must outlive the stage that filled them
    terrain_is_floor: bool = False                # generated terrain is only a safety floor, not ground

    @property
    def doc(self) -> dict:
        return self.track.doc

    def name(self, *parts) -> str:
        """Prefixed, sanitized global name."""
        import re
        s = "_".join(str(p) for p in (self.prefix, *parts) if p)
        return re.sub(r"[^A-Za-z0-9_]+", "_", s)
