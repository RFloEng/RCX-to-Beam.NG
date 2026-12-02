"""Asset choices for a conversion: what the track has, what BeamNG offers, and the options that carry the user's picks.

`scan` converts the track once (no zip) and reports its terrain layers and scenery prototypes with the converter's
current choice for each; the Blender panel and the desktop window (`python -m stj2beamng.gui`) show that and call
`options_from` to turn the picks back into ExportOptions.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from .beamng import vanilla, vanilla_shapes as vs
from .options import ASSET_CATEGORIES, ASSET_SOURCES, ExportOptions

SOURCES = ("auto", "stj", "beamng", "skip")       # per prototype (skip = leave it out)


def vanilla_catalog() -> dict:
    """The BeamNG assets a choice can name: trees / bushes / ferns, rocks, props, and terrain material families."""
    from .beamng import asset_cache
    return {"trees": sorted(vs.TREES), "rocks": sorted(vs.ROCKS), "props": sorted(vs.PROPS),
            "terrain_families": sorted(vanilla._FAMILIES),
            "installed": asset_cache.shapes()}      # every shape of the user's install, once scanned


def ground_types(beamng_path=None) -> list[str]:
    """BeamNG ground types a surface can become: the install's groundmodels.json when readable, else the converter's own set."""
    from .beamng import groundmodels as gm
    names = set(gm.CLASS_TO_GROUNDMODEL.values()) | {"SNOWBANK", "SAND", "MUD"}
    v = gm.load_vanilla(beamng_path) if beamng_path else None
    if v:
        names |= {k for k, d in v.items() if isinstance(d, dict)}
    return sorted(names)


def vanilla_outline(beamng_path, name_or_path: str):
    """Point sample (N, 3) of a BeamNG shape named in the catalog (or given as a virtual .dae path), read from the game
    install; None when the install, the shape or its mesh cannot be found."""
    if not beamng_path or not name_or_path:
        return None
    from .beamng.dae_read import read_dae_points
    from .beamng.vanilla_install import VanillaInstall
    shape = vs.by_name(name_or_path)
    vpath = shape.shape if shape is not None else name_or_path
    inst = VanillaInstall(beamng_path)
    try:
        if not inst.valid:
            return None
        raw = inst.shape_bytes(vpath)
        return read_dae_points(raw) if raw else None
    finally:
        inst.close()


def scan(track_path, options: ExportOptions | None = None, progress=None) -> dict:
    from .convert.pipeline import convert
    from .source.track import load_track
    opts = replace(options or ExportOptions(), collect_outlines=True, zip_mod=False, rally_mission=False, write_race=False, ai_roads=False)
    with tempfile.TemporaryDirectory(prefix="stj_scan_") as tmp:
        res = convert(track_path, tmp, opts, progress)
        mp = Path(res.level_dir) / "stj_mapping.json"
        template = json.loads(mp.read_text(encoding="utf-8")) if mp.is_file() else {"prototypes": {}}
    track = load_track(track_path, opts.layout, opts.variant)
    geo = track.doc.get("geometry") or {}
    terr = geo.get("terrain") or (geo.get("terrains") or [None])[0] or {}
    layers = [{"id": l.get("id"), "surface": l.get("surface")} for l in terr.get("layers") or []]
    protos = [{"id": pid, "class": e.get("_class"), "height": e.get("_height"), "instances": e.get("_instances", 0),
               "has_stj_mesh": bool(e.get("_has_stj_mesh")), "source": e.get("source", "auto"), "shape": e.get("shape"),
               "auto_yaw": e.get("_auto_yaw", 0.0), "auto_scale": e.get("_auto_scale", 1.0), "outline": e.get("_outline"),
               "placements": e.get("_placements") or []}
              for pid, e in sorted((template.get("prototypes") or {}).items())]
    surfaces = [{"id": sid, **c} for sid, c in sorted((template.get("surfaces") or {}).items())]
    return {"track": track.name, "categories": dict(opts.assets), "terrain_layers": layers, "prototypes": protos, "surfaces": surfaces,
            "vanilla": vanilla_catalog()}


def options_from(base: ExportOptions, categories: dict | None = None, prototypes: dict | None = None,
                 terrain_layers: dict | None = None, surfaces: dict | None = None) -> ExportOptions:
    """base + the picks. categories {terrain|road|vegetation|objects: auto|stj|beamng};
    prototypes {id: {"source": stj|beamng|skip, "shape": BeamNG asset name, "yaw": degrees, "scale": factor, "dz": metres}}
    (auto entries and neutral yaw / scale / dz are left out);
    terrain_layers {layer id: {"source": stj|beamng, "family": BeamNG terrain family}};
    surfaces {STJ surface id: {"groundmodel": BeamNG ground type, "friction": "stj"|"vanilla"|factor}} (auto entries left out).
    "vanilla" is accepted as the old spelling of "beamng"."""
    assets = dict(base.assets)
    for c, v in (categories or {}).items():
        if c in ASSET_CATEGORIES and v in ASSET_SOURCES + ("vanilla",):
            assets[c] = v
    mapping = {k: (dict(v) if isinstance(v, dict) else v) for k, v in (base.mapping or {}).items()}
    protos = dict(mapping.get("prototypes") or {})
    for pid, pick in (prototypes or {}).items():
        pick = {k: v for k, v in pick.items() if v not in (None, "", "auto")
                and not (k in ("yaw", "dz") and not float(v)) and not (k == "scale" and float(v) == 1.0)}
        if pick:
            protos[pid] = pick
    mapping["prototypes"] = protos
    layers = {k: {a: b for a, b in v.items() if b not in (None, "", "auto")} for k, v in (terrain_layers or {}).items()}
    mapping["terrain_layers"] = {k: v for k, v in layers.items() if v}
    surf = {k: {a: b for a, b in v.items() if b not in (None, "", "auto")} for k, v in (surfaces or {}).items()}
    surf = {k: v for k, v in surf.items() if v and v != {"friction": "stj"}}
    if surf:
        mapping["surfaces"] = surf
    return replace(base, assets=assets, mapping=mapping)
