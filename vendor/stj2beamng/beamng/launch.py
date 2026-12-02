"""Start BeamNG.drive on a level (no MCP or other tool needed). The game takes `-level <level folder name>`: its own
startup code (lua/ge/main.lua) turns the name into levels/<name>/info.json, so a path breaks it ("levels//")."""

from __future__ import annotations

import subprocess
from pathlib import Path

_EXES = ("BeamNG.drive.exe", "Bin64/BeamNG.drive.x64.exe")


def find_exe(beamng_path) -> Path:
    base = Path(beamng_path)
    for rel in _EXES:
        if (base / rel).is_file():
            return base / rel
    raise FileNotFoundError(f"BeamNG.drive.exe not found in {base}: is this the BeamNG.drive folder?")


def launch_level(beamng_path, level_name: str) -> subprocess.Popen:
    """Start the game straight into /levels/<level_name>/. The level must already be installed (mods folder)."""
    exe = find_exe(beamng_path)
    return subprocess.Popen([str(exe), "-level", level_name], cwd=str(exe.parent))
