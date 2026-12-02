"""Read-only access to a user's BeamNG.drive install, to copy vanilla Material *definitions*.

Shapes of another level can be referenced by path from any level, but the Material definitions
they use are only loaded together with their own level. So when a level of ours uses such a shape
we need the definitions in our own materials.json. They are read from the user's install:

    <beamng>/content/levels/<level>.zip          (a plain zip; a loose folder is accepted too)
    <beamng>/content/<name>.zip                  ("art", "gameplay", ...: common materials)

Nothing is written to the install and no texture or mesh is copied: definitions keep pointing
at their textures by vanilla virtual path.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

_COMMON_ZIPS = ("art", "art_shapes", "gameplay", "shared", "common")


class _Source:
    """A zip file or a folder with a uniform case-insensitive file listing."""

    def __init__(self, path: Path):
        self.path = path
        self._zip = zipfile.ZipFile(path) if path.is_file() else None
        if self._zip:
            self.names = {n.replace("\\", "/").lower(): n for n in self._zip.namelist() if not n.endswith("/")}
        else:
            self.names = {p.relative_to(path).as_posix().lower(): p.relative_to(path).as_posix()
                          for p in path.rglob("*") if p.is_file()}

    def read(self, rel: str) -> bytes | None:
        real = self.names.get(rel.replace("\\", "/").lstrip("/").lower())
        if real is None:
            return None
        if self._zip:
            return self._zip.read(real)
        return (self.path / real).read_bytes()

    def close(self):
        if self._zip:
            self._zip.close()


def _loads(raw: bytes):
    """Material files are JSON; tolerate a BOM and // comments, return None when unreadable."""
    text = raw.decode("utf-8-sig", errors="replace")
    try:
        return json.loads(text)
    except ValueError:
        pass
    try:
        return json.loads(re.sub(r"(?m)^\s*//.*$", "", text))
    except ValueError:
        return None


class VanillaInstall:
    def __init__(self, root):
        self.root = Path(root)
        self.content = self.root / "content"
        self._src: dict[str, _Source | None] = {}
        self._mats: dict[str, dict] = {}

    @property
    def valid(self) -> bool:
        return (self.content / "levels").is_dir()

    def _source(self, key: str, path: Path) -> _Source | None:
        if key not in self._src:
            self._src[key] = _Source(path) if path.exists() else None
        return self._src[key]

    def level_source(self, level: str) -> _Source | None:
        base = self.content / "levels"
        for cand in (base / f"{level}.zip", base / level):
            if cand.exists():
                return self._source(f"level:{level}", cand)
        # folder names are case-sensitive on some systems and not in the shape path
        if base.is_dir():
            for p in base.iterdir():
                if p.stem.lower() == level.lower():
                    return self._source(f"level:{level}", p)
        return None

    def common_sources(self):
        for name in _COMMON_ZIPS:
            s = self._source(f"common:{name}", self.content / f"{name}.zip")
            if s is not None:
                yield s

    # ── shape → material names ──
    def shape_bytes(self, vpath: str) -> bytes | None:
        """The .dae of a virtual path /levels/<lvl>/<rel> (or a common path), or None."""
        m = re.match(r"^/?levels/([^/]+)/(.*)$", vpath, re.I)
        if m:
            src = self.level_source(m.group(1))
            if src is None:
                return None
            return src.read(f"levels/{m.group(1)}/{m.group(2)}") or src.read(m.group(2))
        for src in self.common_sources():
            raw = src.read(vpath.lstrip("/"))
            if raw is not None:
                return raw
        return None

    @staticmethod
    def dae_material_names(raw: bytes) -> list:
        """Material names a Collada file uses (library_materials/material @name, else @id)."""
        try:
            root = ElementTree.fromstring(raw)
        except ElementTree.ParseError:
            return []
        out = []
        for el in root.iter():
            if el.tag.rsplit("}", 1)[-1] == "material" and el.get("id") is not None and \
                    el.find("{*}instance_effect") is not None:
                nm = el.get("name") or re.sub(r"-material$", "", el.get("id"))
                if nm not in out:
                    out.append(nm)
        return out

    def shape_materials(self, vpath: str) -> list | None:
        """Material names used by a vanilla shape; None when the shape is not in the install."""
        raw = self.shape_bytes(vpath)
        return None if raw is None else self.dae_material_names(raw)

    # ── material definitions ──
    def _materials_of(self, src: _Source) -> dict:
        key = str(src.path)
        if key in self._mats:
            return self._mats[key]
        defs: dict = {}
        for low, real in src.names.items():
            if not low.endswith("materials.json"):
                continue
            data = _loads(src.read(real))
            if isinstance(data, dict):
                for k, v in data.items():
                    if isinstance(v, dict) and v.get("class", "Material") == "Material":
                        defs.setdefault(k, v)
        self._mats[key] = defs
        return defs

    @staticmethod
    def _match(defs: dict, name: str):
        """(key, definition) whose key, name or mapTo is `name`."""
        if name in defs:
            return name, defs[name]
        for k, v in defs.items():
            if v.get("mapTo") == name or v.get("name") == name:
                return k, v
        return None

    def find_materials(self, level: str | None, names) -> dict:
        """{name: definition} for the materials `names`, from the level's own files first, then the common zips."""
        found: dict = {}
        sources = []
        if level:
            s = self.level_source(level)
            if s is not None:
                sources.append(s)
        sources += list(self.common_sources())
        for name in names:
            for s in sources:
                hit = self._match(self._materials_of(s), name)
                if hit:
                    found[hit[0]] = hit[1]
                    break
        return found

    def close(self):
        for s in self._src.values():
            if s is not None:
                s.close()
        self._src.clear()
