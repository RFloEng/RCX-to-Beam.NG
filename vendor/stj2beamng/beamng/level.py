"""A BeamNG level on disk: SimGroup tree → main/**/items.level.json, info.json, mod zip.

Format (verified against working levels, see docs/PLAN.md):
- main/items.level.json holds only the root MissionGroup SimGroup line
- each SimGroup X has a folder X/ whose items.level.json lists its children, one JSON object
  per line, every one with "__parent": "X"; a child SimGroup's own children go in X/<child>/
"""

from __future__ import annotations

import json
import math
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1]


def yaw_matrix(theta: float) -> list:
    """rotationMatrix for a counter-clockwise rotation θ about +Z (basis vectors X', Y', Z' in sequence)."""
    c, s = math.cos(theta), math.sin(theta)
    return [round(c, 7), round(s, 7), 0, round(-s, 7), round(c, 7), 0, 0, 0, 1]


def matrix_from_rows(r) -> list:
    """BeamNG rotationMatrix from a textbook 3x3 rotation R (columns = rotated basis vectors)."""
    return [float(r[i][j]) for j in range(3) for i in range(3)]


def heading_to_vehicle_yaw(heading: float) -> float:
    """Yaw of an object so a vehicle on it (forward = local −Y) drives along `heading` (rad CCW from +X)."""
    return heading + math.pi / 2


@dataclass
class Group:
    name: str
    fields: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)   # plain dicts (SimObjects)
    children: dict = field(default_factory=dict)  # name -> Group


class Level:
    def __init__(self, name: str, out_dir):
        self.name = name
        self.out_dir = Path(out_dir)
        self.dir = self.out_dir / "levels" / name
        self.root = Group("MissionGroup")
        self._names: set[str] = {"missiongroup"}  # lowercase: names are case-insensitive
        self.files: list[Path] = []          # every file written, for the zip
        self.info: dict = {}

    # ── paths ──
    def vpath(self, rel: str) -> str:
        """Virtual path the engine uses: /levels/<name>/<rel>."""
        return f"/levels/{self.name}/{rel.lstrip('/')}"

    def path(self, rel: str) -> Path:
        p = self.dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def track(self, p: Path) -> Path:
        self.files.append(Path(p))
        return p

    def write_json(self, rel: str, data, indent=2) -> Path:
        p = self.path(rel)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=indent, ensure_ascii=False)
        return self.track(p)

    # ── scene tree ──
    def unique(self, name: str) -> str:
        base, n, out = name, 2, name
        while out.lower() in self._names:
            out = f"{base}_{n}"
            n += 1
        self._names.add(out.lower())
        return out

    def group(self, path: str) -> Group:
        """Group by slash path below MissionGroup, created on demand: 'Level_objects/track'."""
        g = self.root
        for part in [p for p in path.split("/") if p and p != "MissionGroup"]:
            if part not in g.children:
                self._names.add(part.lower())
                g.children[part] = Group(part)
            g = g.children[part]
        return g

    def add(self, group_path: str, obj: dict) -> dict:
        """Add a SimObject dict (needs 'class'; 'name' optional and made unique)."""
        obj = dict(obj)
        if obj.get("name"):
            obj["name"] = self.unique(obj["name"])
        g = self.group(group_path)
        g.objects.append(obj)
        return obj

    def find(self, cls: str) -> list:
        out, stack = [], [self.root]
        while stack:
            g = stack.pop()
            out += [o for o in g.objects if o.get("class") == cls]
            stack += list(g.children.values())
        return out

    def _pid(self, key: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"stj2beamng/{self.name}/{key}"))

    @staticmethod
    def _line(obj: dict) -> str:
        # class, name, __parent first (as the editor writes them), strict single-line JSON
        order = {"class": 0, "name": 1, "__parent": 2, "persistentId": 3}
        items = sorted(obj.items(), key=lambda kv: order.get(kv[0], 9))
        return json.dumps(dict(items), ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    def _write_group(self, g: Group, folder: Path):
        lines = []
        for i, obj in enumerate(g.objects):
            o = {**obj, "__parent": g.name}
            o.setdefault("persistentId", self._pid(f"{g.name}/{obj.get('name') or obj['class']}/{i}"))
            lines.append(self._line(o))
        for child in g.children.values():
            lines.append(self._line({"class": "SimGroup", "name": child.name, "__parent": g.name,
                                     "persistentId": self._pid(f"group/{child.name}"), **child.fields}))
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / "items.level.json"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
        self.track(p)
        for child in g.children.values():
            self._write_group(child, folder / child.name)

    def write(self):
        main = self.dir / "main"
        main.mkdir(parents=True, exist_ok=True)
        p = main / "items.level.json"
        p.write_text(self._line({"class": "SimGroup", "name": "MissionGroup", "enabled": "1",
                                 "persistentId": self._pid("MissionGroup")}) + "\n", encoding="utf-8", newline="\n")
        self.track(p)
        self._write_group(self.root, main / "MissionGroup")
        if self.info:
            self.write_json("info.json", self.info)

    def write_zip(self, zip_path) -> Path:
        zip_path = Path(zip_path)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(set(self.files)):
                z.write(f, f.relative_to(self.out_dir).as_posix())
        return zip_path
