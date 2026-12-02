"""convert(): the one entry point used by the CLI and the Blender add-on."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..beamng.level import Level
from ..beamng.materials import MaterialLibrary
from ..options import ExportOptions, level_folder_name
from ..report import Report
from ..source.track import load_track
from . import environment, race, roads, terrain
from .context import Ctx
from .surfaces import SurfaceResolver

# Optional stages: modules that later phases add. Each has build(ctx).
_OPTIONAL = ("scenery", "timing", "water", "rally")


@dataclass
class ConvertResult:
    level_dir: Path
    zip_path: Path | None
    report: Report
    level: Level


def _optional_stages():
    import importlib
    out = []
    for name in _OPTIONAL:
        try:
            out.append(importlib.import_module(f"{__package__}.{name}"))
        except ModuleNotFoundError as e:
            if e.name != f"{__package__}.{name}":
                raise
    return out


REPORT_NAME = "stj_conversion_report.json"


def _prepare_dir(d: Path):
    """Remove a level folder this tool wrote before; refuse to touch anything else."""
    if not d.exists() or not any(d.iterdir()):
        return
    if not (d / REPORT_NAME).is_file():
        raise FileExistsError(f"{d} exists and was not written by stj2beamng; choose another --name or folder")
    import shutil
    shutil.rmtree(d)


def convert(track_path, out_dir, options: ExportOptions | None = None, progress=None) -> ConvertResult:
    opts = options or ExportOptions()
    say = progress or (lambda msg: None)
    say("loading STJ")
    track = load_track(track_path, opts.layout, opts.variant)
    name = level_folder_name(opts.level_name or track.name)
    level = Level(name, out_dir)
    _prepare_dir(level.dir)
    report = Report()
    surf = SurfaceResolver(track, opts, report, name)
    mats = MaterialLibrary(level, "art/shapes/stj")
    mats.dds_min_bytes = opts.dds_min_bytes
    ctx = Ctx(track=track, opts=opts, report=report, level=level, surf=surf, mats=mats, prefix=name)

    info = track.doc.get("track_info") or {}
    title = opts.title or info.get("name") or name
    if info.get("layout") and not opts.title:
        title = f"{title} ({info['layout']})"
    from .._version import LABEL
    level.info.update({"converter": f"stj2beamng {LABEL}", "title": f"{title} [{LABEL}]",
                       "description": info.get("description") or f"Converted from STJ ({track.path.name}) by stj2beamng",
                       "authors": (track.doc.get("_metadata") or {}).get("author", ""),
                       "supportsTraffic": False, "supportsTimeOfDay": True})

    for label, stage in (("environment", environment), ("track meshes", roads), ("terrain", terrain), ("spawns", race)):
        say(label)
        stage.build(ctx)
    for stage in _optional_stages():
        say(stage.__name__.rsplit(".", 1)[-1])
        stage.build(ctx)

    if ctx.mat_choices or surf.choices:
        doc = ctx.mapping_doc or {"_help": "Edit and pass back with --mapping. materials.<STJ material>.source: stj | vanilla; "
                                           "class: vanilla surface look (asphalt, gravel, dirt, grass, sand, snow, rock...).",
                                  "prototypes": {}, "classes": {}}
        doc["materials"] = dict(sorted(ctx.mat_choices.items()))
        if surf.choices:
            doc["_surfaces_help"] = ("surfaces.<STJ surface id>.groundmodel: BeamNG ground type (ASPHALT, GRAVEL, DIRT, GRASS, SAND, MUD, "
                                     "SNOW, SNOWBANK, ICE, ROCK, COBBLESTONE, RUMBLE_STRIP...); friction: 'stj' (default), 'vanilla' or a "
                                     "factor over dry asphalt (1.0)")
            doc["surfaces"] = dict(sorted(surf.choices.items()))
        level.write_json("stj_mapping.json", doc)
    if surf.custom_models:
        level.write_json("groundModels/stj_groundmodels.json", surf.custom_models)
    if ctx.terrain_grid is not None:
        g = ctx.terrain_grid
        level.info["size"] = [round(g.size * g.square_size), round(g.size * g.square_size)]
    mats.write()
    level.write()

    lic = (track.doc.get("_metadata") or {}).get("licence") or {}
    no_zip = lic.get("redistributable") is False and not opts.zip_non_redistributable
    if no_zip:
        report.warn("licence.redistributable is false: no mod zip written; keep this level for your own use (spec §5.2)")
    elif lic.get("redistributable") is False:
        report.warn("licence.redistributable is false: zip written on request (--zip-anyway); do not share it")
    report.write(level.track(level.dir / REPORT_NAME))
    zip_path = None
    if opts.zip_mod and not no_zip:
        zip_path = level.write_zip(Path(out_dir) / f"{name}.zip")
    say("done")
    return ConvertResult(level_dir=level.dir, zip_path=zip_path, report=report, level=level)


def install_mod(zip_path) -> Path:
    """Copy a mod zip into BeamNG's user mods folder (Windows: %LOCALAPPDATA%/BeamNG/BeamNG.drive/current/mods)."""
    import os
    import shutil
    base = os.environ.get("LOCALAPPDATA")
    if not base:
        raise RuntimeError("cannot find BeamNG's user folder (only Windows is supported)")
    mods = Path(base) / "BeamNG" / "BeamNG.drive" / "current" / "mods"
    mods.mkdir(parents=True, exist_ok=True)
    dest = mods / Path(zip_path).name
    shutil.copy2(zip_path, dest)
    return dest
