"""A .blend that follows the STJ Blender profile as converter input.

The STJ repository's own exporter (tools/blender/stj_blender.py, also inside the "STJ Track" Blender extension)
turns the scene into an STJ document plus USD meshes. This runs it in a headless Blender and returns the
document path, so `stj2beamng track.blend -o out` works. Blender 5.2+ and the exporter script are needed.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

BLENDER_CANDIDATES = (r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe",)


class BlendInputError(RuntimeError):
    pass


def find_blender(explicit=None) -> str:
    for cand in (explicit, os.environ.get("STJ_BLENDER"), shutil.which("blender"), *BLENDER_CANDIDATES):
        if cand and Path(cand).is_file():
            return str(cand)
    raise BlendInputError("Blender 5.2+ not found: pass --blender or set STJ_BLENDER")


def find_exporter(explicit=None) -> str:
    """tools/blender/stj_blender.py of the STJ repository (STJ_REPO), or the copy inside an installed STJ Track extension."""
    cands = [explicit, os.environ.get("STJ_BLENDER_SCRIPT")]
    if os.environ.get("STJ_REPO"):
        cands.append(str(Path(os.environ["STJ_REPO"]) / "tools" / "blender" / "stj_blender.py"))
    appdata = os.environ.get("APPDATA")
    if appdata:
        base = Path(appdata) / "Blender Foundation" / "Blender"
        cands += [str(p) for p in sorted(base.glob("*/extensions/*/*/lib/stj_blender.py"))]
    for c in cands:
        if c and Path(c).is_file():
            return str(c)
    raise BlendInputError("the STJ Blender exporter (stj_blender.py) was not found: pass --stj-blender-script, "
                          "or set STJ_REPO to the STJ repository")


def export_blend(blend, work_dir, blender=None, script=None) -> Path:
    """Run the profile export; return the path of the written <name>.stj.json (USD meshes sit next to it)."""
    blend = Path(blend)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    cmd = [find_blender(blender), "-b", str(blend), "--python", find_exporter(script), "--", "export", str(work), blend.stem]
    run = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    doc = work / f"{blend.stem}.stj.json"
    if run.returncode != 0 or not doc.is_file():
        tail = "\n".join((run.stdout + run.stderr).strip().splitlines()[-12:])
        raise BlendInputError(f"the STJ Blender export of {blend.name} failed (the scene has a lint ERROR, or it is not an "
                              f"STJ profile scene):\n{tail}")
    return doc
