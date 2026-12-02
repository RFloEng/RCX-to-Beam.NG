"""Ground models: STJ surface class → BeamNG vanilla ground model, and optional level ground models.

Friction in BeamNG comes from `Material.groundType` (meshes) and `TerrainMaterial.groundmodelName`
(terrain). Vanilla names (0.40.2): METAL, PLASTIC, RUBBER, GLASS, WOOD, FOLIAGE, CLOTH, WATER, ASPHALT,
ASPHALT_WET, SLIPPERY, ROCK, DIRT_DUSTY, DIRT, SAND, SANDY_ROAD, MUD, GRAVEL, GRASS, ICE, SNOW,
RUMBLE_STRIP, COBBLESTONE, FOLIAGE_THIN, SPIKE_STRIP.
"""

from __future__ import annotations

import json
import re
import zipfile
from pathlib import Path

# STJ surface class (spec §6.3) → vanilla ground model
CLASS_TO_GROUNDMODEL = {
    "asphalt": "ASPHALT", "concrete": "ASPHALT", "kerb": "RUMBLE_STRIP", "painted_line": "ASPHALT",
    "cobblestone": "COBBLESTONE", "artificial_grass": "GRASS", "grass": "GRASS", "dirt": "DIRT",
    "gravel": "GRAVEL", "sand": "SAND", "mud": "MUD", "snow": "SNOW", "ice": "ICE", "rock": "ROCK",
    "water": "WATER", "metal": "METAL", "wood": "WOOD", "wall": "ROCK", "other": "ASPHALT",
}

def _lenient_json(text: str) -> dict:
    """BeamNG's groundmodels.json has /* */ and // comments and missing commas between members."""
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)

    def strip(line: str) -> str:
        quoted = False
        for i, c in enumerate(line):
            if c == '"':
                quoted = not quoted
            elif not quoted and line.startswith("//", i):
                return line[:i]
        return line
    text = "\n".join(strip(l) for l in text.splitlines())
    text = re.sub(r'([}\]"\dle])([ \t]*\r?\n\s*)(")', r"\1,\2\3", text)
    text = re.sub(r",(\s*[}\]])", r"\1", text)
    return json.loads(text)


def load_vanilla(beamng_path) -> dict | None:
    """The install's own ground models (`gameengine.zip` → art/groundmodels.json), or None when not readable."""
    if not beamng_path:
        return None
    try:
        with zipfile.ZipFile(Path(beamng_path) / "gameengine.zip") as z:
            return _lenient_json(z.read("art/groundmodels.json").decode("utf8"))
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return None


# Rally Championship Xtreme terrain profiles (`x_rcx.profile`) whose STJ class alone picks the wrong ground model:
# water, dust, "rough" (class other) and thick snow (SNOWBANK, so wheels sink as BeamNG defines it, without
# needing soft_snow). The other profiles follow their class.
RCX_PROFILE_TO_GROUNDMODEL = {5: "GRAVEL_WET", 6: "DIRT_DUSTY", 8: "GRASS", 11: "SNOWBANK"}

# DR2's own friction number of its reference tarmac (TSD+/TRD+/CON+ = 0.7). STJ factors are relative to a reference
# tyre and road; DR2 stores absolute numbers untranslated in x_dr2.dr2.friction, so this ratio is the stand-in.
DR2_REFERENCE_FRICTION = 0.7


def stj_friction_factor(surface: dict) -> float | None:
    """Friction of an STJ surface relative to dry asphalt: STJ `mf_scaling` (LMUX/LMUY) when present, else the
    DR2 friction number over the DR2 reference tarmac; None when the surface carries neither."""
    bt = surface.get("by_tyre_class") or {}
    if bt:     # RBR: real grip per tyre; dry tarmac on road tyres = 1.0, so mu.peak is already the factor
        cls = surface.get("class")
        tyre = "road" if cls == "asphalt" else "gravel"   # BeamNG cars rarely have studded snow tyres
        mu = ((bt.get(tyre) or {}).get("mu") or {}).get("peak")
        if mu:
            return float(mu)
    mf = surface.get("mf_scaling") or {}
    if mf:
        return 0.5 * (float(mf.get("LMUX", 1.0)) + float(mf.get("LMUY", 1.0)))
    fr = ((surface.get("x_dr2") or {}).get("dr2") or {}).get("friction")
    return float(fr) / DR2_REFERENCE_FRICTION if fr else None


def groundmodel_for_class(cls: str | None) -> str:
    return CLASS_TO_GROUNDMODEL.get(cls or "other", "ASPHALT")


def custom_groundmodel(surface_id: str, surface: dict, base: str, vanilla: dict | None = None):
    """(name, definition, k) of a level ground model whose friction is the vanilla asphalt's times the STJ factor,
    or None when the surface has no factor or the game's values are unknown. `vanilla` = load_vanilla() (read from
    the user's own install; no game values are stored in this project)."""
    table = {k: v for k, v in (vanilla or {}).items() if isinstance(v, dict)}
    params = table.get(base)
    k = stj_friction_factor(surface)
    if not params or k is None or not table.get("ASPHALT"):
        return None
    asph = table["ASPHALT"]
    d = dict(params)
    d["staticFrictionCoefficient"] = round(asph["staticFrictionCoefficient"] * k, 4)
    d["slidingFrictionCoefficient"] = round(asph["slidingFrictionCoefficient"] * k, 4)
    rr = surface.get("rolling_resistance")
    if rr and surface.get("class") not in ("snow", "ice"):     # raised roughness makes snow/ice vibrate the car
        d["roughnessCoefficient"] = round(max(d.get("roughnessCoefficient", 0.0), float(rr) * 10.0), 4)
    name = f"STJ_{surface_id}".upper()[:31]
    return name, d, k


# Snow is not one thing: BeamNG's SNOW is hard-packed (no sinkage), SNOWBANK is soft and sinks (defaultDepth 0.1 m).
# DR2 names the snow kind in x_dr2.dr2.mechanics, RBR in the surface name (shallow / medium / deep, on gravel / on ice).
_DR2_SNOW = {"SNOW_SLUSHY": "SNOWBANK", "SNOW": "SNOWBANK", "SNOW_COMPACTED": "SNOW", "ICE_SMOOTH": "ICE"}


def groundmodel_for_surface(surface: dict | None, surface_id: str = "", soft_snow: bool = False) -> str:
    """Like groundmodel_for_class, but tells packed snow from ice, and soft snow (SNOWBANK sinks 0.1 m) only when
    `soft_snow` is on: wheels sinking in and out of mixed snow/ice/grass strips make cars bounce on RBR snow stages."""
    surface = surface or {}
    base = groundmodel_for_class(surface.get("class"))
    rcx = (surface.get("x_rcx") or {}).get("profile")
    if rcx in RCX_PROFILE_TO_GROUNDMODEL:
        return RCX_PROFILE_TO_GROUNDMODEL[rcx]
    if surface.get("class") != "snow":
        return base
    def soft(m):
        return m if soft_snow or m != "SNOWBANK" else "SNOW"
    mech = (((surface.get("x_dr2") or {}).get("dr2") or {}).get("mechanics") or "").upper()
    if mech in _DR2_SNOW:
        return soft(_DR2_SNOW[mech])
    name = f"{surface_id} {surface.get('name', '')}".lower()
    if "snowwall" in name:
        return soft("SNOWBANK")
    if "snowonice" in name:
        return "ICE" if "shallow" in name else "SNOW"
    if "deep" in name or "medium" in name:
        return soft("SNOWBANK")
    return base
