"""A local list of the shapes in a BeamNG.drive install, so the chooser can offer all of them.

`scan_install` reads the file names (not the files) of `content/art_shapes.zip`, the other `content/*.zip` that carry
shapes, and every `content/levels/*.zip`, and `save` writes the .dae paths to `_cache/beamng_assets.json` next to this
package. The list names BeamNG content, so the folder is git-ignored: it is made on the user's machine from their own
install and is not part of the repository.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

CACHE_FILE = Path(__file__).resolve().parents[1] / "_cache" / "beamng_assets.json"
_LOD = re.compile(r"(_lod\d+|_col(mesh)?|_collision|_billboard)\.dae$", re.I)
_SHAPE_DIRS = ("art/shapes/", "/art/shapes/")


def _dae_paths(zpath: Path, prefix_virtual: bool) -> list:
    out = []
    with zipfile.ZipFile(zpath) as z:
        for n in z.namelist():
            n = n.replace("\\", "/")
            if not n.lower().endswith(".dae") or _LOD.search(n):
                continue
            if "/art/shapes/" not in "/" + n.lower():
                continue
            out.append("/" + n.lstrip("/"))
    return out


def scan_install(beamng_path, progress=None) -> dict:
    content = Path(beamng_path) / "content"
    if not content.is_dir():
        raise FileNotFoundError(f"{content} not found: is this the BeamNG.drive folder?")
    zips = [p for p in sorted(content.glob("*.zip"))] + [p for p in sorted((content / "levels").glob("*.zip"))]
    shapes, stamp = [], {}
    for i, z in enumerate(zips):
        if progress:
            progress(f"reading {z.name} ({i + 1}/{len(zips)})")
        try:
            found = _dae_paths(z, True)
        except zipfile.BadZipFile:
            continue
        shapes += found
        stamp[z.name] = z.stat().st_size
    return {"beamng_path": str(beamng_path), "stamp": stamp, "shapes": sorted(set(shapes))}


def save(data: dict) -> Path:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CACHE_FILE.write_text(json.dumps(data), encoding="utf-8")
    return CACHE_FILE


def load() -> dict | None:
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def shapes() -> list:
    d = load()
    return list(d["shapes"]) if d else []


def is_stale(beamng_path) -> bool:
    """True when there is no cache or the install's zips changed size since it was made."""
    d = load()
    if not d:
        return True
    content = Path(beamng_path) / "content"
    for name, size in d.get("stamp", {}).items():
        p = content / name if (content / name).is_file() else content / "levels" / name
        if not p.is_file() or p.stat().st_size != size:
            return True
    return False
