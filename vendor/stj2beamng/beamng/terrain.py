"""BeamNG terrain: .ter v9, .terrain.json, TerrainBlock, TerrainMaterial + TerrainMaterialTextureSet.

.ter v9 (little-endian): u8 version=9, u32 size, u16 heights[size*size], u8 layers[size*size]
(255 = hole), u32 materialCount, materialCount x (u8 len + bytes; len >= 255: 0xFF + u16 len).
Index = x + y*size, row 0 = south edge, sample (0,0) at TerrainBlock.position.
Height = position.z + stored * maxHeight / 65536.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

HOLE = 255


def encode_heights(h: np.ndarray):
    """(u16 array, z_base, maxHeight) for metres heights (row 0 = south)."""
    zmin, zmax = float(np.min(h)), float(np.max(h))
    span = max(zmax - zmin, 1.0)
    max_height = span * 65536.0 / 65535.0
    stored = np.clip(np.round((h - zmin) * 65536.0 / max_height), 0, 65535).astype("<u2")
    return stored, zmin, max_height


def write_ter(path, heights_u16: np.ndarray, layers_u8: np.ndarray, material_names):
    size = heights_u16.shape[0]
    if heights_u16.shape != (size, size) or layers_u8.shape != (size, size):
        raise ValueError("terrain arrays must be square and the same size")
    if size & (size - 1):
        raise ValueError(f"terrain size {size} is not a power of two")
    if len(material_names) > 254:
        raise ValueError("at most 254 terrain materials")
    with open(path, "wb") as f:
        f.write(struct.pack("<BI", 9, size))
        f.write(np.ascontiguousarray(heights_u16, dtype="<u2").tobytes())   # row-major: index x + y*size
        f.write(np.ascontiguousarray(layers_u8, dtype=np.uint8).tobytes())
        f.write(struct.pack("<I", len(material_names)))
        for name in material_names:
            b = name.encode("utf-8")
            f.write(struct.pack("<B", len(b)) if len(b) < 255 else struct.pack("<BH", 255, len(b)))
            f.write(b)


def read_ter(path):
    """(heights u16, layers u8, names) — for tests and round trips."""
    blob = Path(path).read_bytes()
    ver, size = struct.unpack_from("<BI", blob, 0)
    off = 5
    n = size * size
    h = np.frombuffer(blob, dtype="<u2", count=n, offset=off).reshape(size, size); off += 2 * n
    lay = np.frombuffer(blob, dtype=np.uint8, count=n, offset=off).reshape(size, size); off += n
    (count,) = struct.unpack_from("<I", blob, off); off += 4
    names = []
    for _ in range(count):
        ln = blob[off]; off += 1
        if ln == 255:
            (ln,) = struct.unpack_from("<H", blob, off); off += 2
        names.append(blob[off:off + ln].decode("utf-8")); off += ln
    if off != len(blob):
        raise ValueError(f"{path}: {len(blob) - off} trailing bytes")
    return ver, h, lay, names


def terrain_json(level, ter_rel: str, size: int, names) -> dict:
    return {
        "version": 9, "datafile": level.vpath(ter_rel), "size": size,
        "binaryFormat": "version(char), size(unsigned int), heightMap(heightMapSize * heightMapItemSize), "
                        "layerMap(layerMapSize * layerMapItemSize), layerTextureMap(layerMapSize * layerMapItemSize), materialNames",
        "heightMapSize": size * size, "heightMapItemSize": 2, "layerMapSize": size * size, "layerMapItemSize": 1,
        "materials": list(names),
    }


def terrain_block(level, ter_rel: str, square_size: float, max_height: float, position, texture_set: str,
                  base_tex_size: int) -> dict:
    return {
        "class": "TerrainBlock", "name": "theTerrain",
        "terrainFile": level.vpath(ter_rel),
        "materialTextureSet": texture_set,
        "squareSize": float(square_size), "maxHeight": float(max_height),
        "baseTexSize": int(base_tex_size), "castShadows": True,
        "position": [float(position[0]), float(position[1]), float(position[2])],
        "rotationMatrix": [1, 0, 0, 0, 1, 0, 0, 0, 1],
    }


SLOT_GROUPS = ("baseColor", "normal", "roughness", "ao", "height")


def terrain_material(internal_name: str, pid: str, textures: dict, groundmodel: str, terrain_size_sq: int,
                     detail_size_sq: float, macro_size_sq: float = 100.0, strengths: dict | None = None) -> dict:
    """A v1.5 TerrainMaterial. `textures` maps '<group><Base|Detail|Macro>Tex' → virtual path; every
    one of the 15 slots must be present (callers fill neutral textures for missing ones)."""
    m = {
        "name": f"{internal_name}-{pid}", "internalName": internal_name, "class": "TerrainMaterial",
        "persistentId": pid, "groundmodelName": groundmodel, "annotation": groundmodel,
        "detailDistances": [0, 0, 30, 60], "detailDistAtten": [0, 0.9],
        "macroDistances": [0, 0, 400, 3000], "macroDistAtten": [0.35, 0],
    }
    st = {"baseColorDetailStrength": [0.6, 0], "normalDetailStrength": [0.8, 0], "roughnessDetailStrength": [0.9, 0],
          "aoDetailStrength": [0.8, 0], "heightDetailStrength": [1, 0],
          "baseColorMacroStrength": [0.15, 0.35], "normalMacroStrength": [0.4, 0.6],
          "roughnessMacroStrength": [0.2, 0.5], "aoMacroStrength": [0.2, 0.5], "heightMacroStrength": [0, 1]}
    st.update(strengths or {})
    m.update(st)
    for g in SLOT_GROUPS:
        for kind in ("Base", "Detail", "Macro"):
            key = f"{g}{kind}Tex"
            if key not in textures:
                raise ValueError(f"terrain material {internal_name}: missing {key}")
            m[key] = textures[key]
        m[f"{g}BaseTexSize"] = int(terrain_size_sq)
        m[f"{g}DetailTexSize"] = float(detail_size_sq)
        m[f"{g}MacroTexSize"] = float(macro_size_sq)
    return m


def texture_set(name: str, pid: str, base_px: int, detail_px: int, macro_px: int) -> dict:
    return {"name": name, "class": "TerrainMaterialTextureSet", "persistentId": pid,
            "baseTexSize": [base_px, base_px], "detailTexSize": [detail_px, detail_px],
            "macroTexSize": [macro_px, macro_px]}
