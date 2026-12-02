"""Forest data (art/forest/managedItemData.json, forest/*.forest4.json) and GroundCover objects.

Verified formats (mapng, BeamNG levels):
- managedItemData.json: {internalName: {class: "TSForestItemData", internalName, shapeFile, ...}}
- forest/<internalName>.forest4.json: one JSON object per line
  {"type": internalName, "pos": [x, y, z], "rotationMatrix": [9], "scale": float}
- GroundCover.Types is an array of 8 objects, unused slots are {}.
"""

from __future__ import annotations

import json
import re
import uuid

import numpy as np

MAX_TYPES = 8
FOREST_DIR = "forest"
MANAGED_ITEMS = "art/forest/managedItemData.json"


def forest_item(internal: str, shape: str, *, radius=0.5, collidable=True, wind_scale=0.4, mass=10.0,
                rigidity=10.0, tightness=0.0, damping=0.0, trunk_bend=0.0, branch_amp=0.0,
                detail_amp=0.0, detail_freq=0.0, annotation="NATURE", level_name="") -> dict:
    """A TSForestItemData definition."""
    pid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"stj2beamng/{level_name}/forest/{internal}"))
    return {"name": internal, "internalName": internal, "class": "TSForestItemData", "persistentId": pid,
            "shapeFile": shape, "radius": round(float(radius), 4), "collidable": bool(collidable),
            "windScale": float(wind_scale), "mass": float(mass), "rigidity": float(rigidity),
            "tightnessCoefficient": float(tightness), "dampingCoefficient": float(damping),
            "trunkBendScale": float(trunk_bend), "branchAmp": float(branch_amp),
            "detailAmp": float(detail_amp), "detailFreq": float(detail_freq), "annotation": annotation}


def clean_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", s)


class ForestWriter:
    """Collects item definitions and placed items; writes them into a Level."""

    def __init__(self):
        self.items: dict[str, dict] = {}
        self.placed: dict[str, list] = {}

    def define(self, definition: dict):
        self.items.setdefault(definition["internalName"], definition)

    def add(self, internal: str, pos, rotation, scale: float = 1.0):
        self.placed.setdefault(internal, []).append(
            {"type": internal, "pos": [round(float(p), 3) for p in pos],
             "rotationMatrix": [round(float(r), 6) for r in rotation], "scale": round(float(scale), 4)})

    @property
    def count(self) -> int:
        return sum(len(v) for v in self.placed.values())

    def write(self, level):
        """managedItemData.json and one forest4 file per item type. Returns the number of items."""
        if not self.items:
            return 0
        level.write_json(MANAGED_ITEMS, self.items)
        for name, rows in self.placed.items():
            p = level.path(f"{FOREST_DIR}/{name}.forest4.json")
            with open(p, "w", encoding="utf-8", newline="\n") as f:
                for row in rows:
                    f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
            level.track(p)
        return self.count


def forest_object() -> dict:
    return {"class": "Forest", "name": "theForest", "lodReflectScalar": 2}


def wind_emitter() -> dict:
    return {"class": "ForestWindEmitter", "name": "theWind", "position": [0, 0, 0], "windEnabled": True,
            "radius": 1000000, "strength": 0.5, "isDirectional": True, "scale": [1, 1, 1],
            "rotationMatrix": [1, 0, 0, 0, 1, 0, 0, 0, 1]}


# ── GroundCover ──────────────────────────────────────────────────────────────

def grass_type(uvs, layer: str, probability=1.0, size_min=0.3, size_max=0.6, wind=0.08, clump_radius=None,
               clump_min=None, clump_max=None) -> dict:
    """A billboard Type (grass / flowers) cut from an atlas rect [u, v, w, h]."""
    t = {"billboardUVs": [float(u) for u in uvs], "layer": layer, "probability": round(float(probability), 4),
         "sizeMax": round(float(size_max), 4), "sizeMin": round(float(size_min), 4), "windScale": float(wind)}
    if clump_radius:
        t["clumpRadius"] = float(clump_radius)
    if clump_min:
        t["minClumpCount"] = int(clump_min)
    if clump_max:
        t["maxClumpCount"] = int(clump_max)
    return t


def shape_type(shape: str, layer: str, probability=1.0, size_min=0.8, size_max=1.2, wind=0.0,
               max_slope=None) -> dict:
    """A shape Type: the .dae is drawn as a real mesh (no billboard)."""
    t = {"shapeFilename": shape, "layer": layer, "probability": round(float(probability), 4),
         "sizeMax": round(float(size_max), 4), "sizeMin": round(float(size_min), 4), "windScale": float(wind)}
    if max_slope is not None:
        t["maxSlope"] = float(max_slope)
    return t


def pad_types(types: list) -> list:
    """The serialized form: always 8 entries, empties as {}."""
    types = list(types)[:MAX_TYPES]
    return types + [{}] * (MAX_TYPES - len(types))


def grid_size(radius: float, max_elements: int) -> int:
    """mapng gridSizeForCover: cells of ~25 m, at most 10000 elements per cell, capped at 16."""
    cell = int(np.ceil(2 * radius / 25.0))
    needed = max(2, int(np.ceil(np.sqrt(max(1, max_elements) / 10000.0))))
    return int(min(16, max(needed, cell)))


def groundcover(name: str, material: str, types: list, position, radius: float, max_elements: int,
                seed: int = 1, shapes: bool = False, billboard_tilt: float = 40.0) -> dict:
    """A GroundCover SimObject in the form mapng writes (and BeamNG loads)."""
    max_elements = int(max(1000, min(650000, max_elements)))
    radius = float(max(10.0, radius))
    return {"class": "GroundCover", "name": name, "position": [round(float(p), 3) for p in position],
            "material": material, "gridSize": grid_size(radius, max_elements), "radius": round(radius, 3),
            "dissolveRadius": round(max(30.0, radius * 0.92), 3), "shapeCullRadius": round(radius, 3),
            "maxBillboardTiltAngle": billboard_tilt, "maxElements": max_elements, "noShapes": not shapes,
            "shapesCastShadows": False, "seed": int(seed) & 0x7FFFFFFF,
            "windGustFrequency": 0.1, "windGustLength": 1.7, "windGustStrength": 0.1,
            "windTurbulenceFrequency": 0.2, "windTurbulenceStrength": 0.05, "Types": pad_types(types)}
