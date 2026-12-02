"""BeamNG sea: a WaterPlane (endless water surface at one height).

Its look (textures, waves, colours) is read at conversion time from an ocean of the user's own install; no game
values are stored in this project."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

_SOURCE_LEVEL = "italy"    # its ocean uses textures under /assets, which every level can load


def load_ocean(beamng_path) -> dict | None:
    """The first WaterPlane object of the install's Italy level, or None when not readable."""
    if not beamng_path:
        return None
    try:
        with zipfile.ZipFile(Path(beamng_path) / "content" / "levels" / f"{_SOURCE_LEVEL}.zip") as z:
            for name in z.namelist():
                if name.endswith("items.level.json"):
                    for line in z.read(name).decode("utf8", "replace").splitlines():
                        if '"WaterPlane"' in line:
                            obj = json.loads(line)
                            if obj.get("class") == "WaterPlane":
                                return obj
    except (OSError, ValueError, zipfile.BadZipFile):
        return None
    return None


def sea_plane(ocean: dict, z: float) -> dict:
    obj = {k: v for k, v in ocean.items() if k not in ("__parent", "persistentId", "cloneOrigin")}
    obj.update({"name": "stj_sea", "class": "WaterPlane", "position": [0, 0, float(z)]})
    return obj
