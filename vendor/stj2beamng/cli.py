"""Command line: python -m stj2beamng <track.usda|.usdz|.stj.json> -o <out_dir> [options]"""

from __future__ import annotations

import argparse
import sys

from .options import ASSET_CATEGORIES, ASSET_SOURCES, ExportOptions, load_mapping


def build_parser():
    ap = argparse.ArgumentParser(prog="stj2beamng", description="Convert an STJ track into a BeamNG.drive level.")
    from ._version import LABEL
    ap.add_argument("--version", action="version", version=f"stj2beamng {LABEL}")
    ap.add_argument("track", help="STJ track: .usda / .usdc / .usdz / .stj.json, or a .blend that follows the STJ Blender profile")
    ap.add_argument("--blender", metavar="EXE", help="Blender 5.2+ executable for a .blend input (or set STJ_BLENDER)")
    ap.add_argument("--stj-blender-script", metavar="FILE", help="the STJ repo's tools/blender/stj_blender.py for a .blend input "
                    "(or set STJ_REPO to the repository)")
    ap.add_argument("-o", "--out", required=True, help="output folder (the level is written to <out>/levels/<name>)")
    ap.add_argument("--name", default="", help="level folder name (default: from the track name)")
    ap.add_argument("--title", default="", help="title in the level selector")
    ap.add_argument("--layout", help="STJ layout id")
    ap.add_argument("--variant", help="STJ variant id (night, wet, winter...)")
    ap.add_argument("--assets", type=_source, choices=ASSET_SOURCES, default="auto",
                    help="asset source for every category: stj = the track's own meshes and textures, "
                         "beamng = BeamNG's own assets, auto = stj where available")
    for c in ASSET_CATEGORIES:
        ap.add_argument(f"--{c}-assets", type=_source, choices=ASSET_SOURCES, help=f"override the asset source for {c}")
    ap.add_argument("--mapping", metavar="FILE", help="JSON file choosing, per scenery prototype or class, the STJ asset, "
                    "a BeamNG one (by catalog name) or skipping it; every conversion writes stj_mapping.json as a template")
    ap.add_argument("--no-rally-mission", action="store_true", help="do not write the rally stage mission and co-driver notes")
    ap.add_argument("--list-vanilla", "--list-beamng", action="store_true", dest="list_vanilla",
                    help="print the BeamNG trees, rocks and props a mapping can name, then exit")
    ap.add_argument("--vanilla-level", default="west_coast_usa", help="vanilla level whose art is referenced")
    ap.add_argument("--beamng-path", help="BeamNG.drive install folder (optional: checks vanilla paths exist)")
    ap.add_argument("--terrain-size", type=int, help="force a power-of-two terrain size")
    ap.add_argument("--visible-collision", action="store_true",
                    help="also render collision-only meshes with their materials (use when the STJ ships no visual road)")
    ap.add_argument("--zip-anyway", action="store_true",
                    help="write the mod zip even if the track says redistributable=false (for your own machine only)")
    ap.add_argument("--generated-terrain", choices=("auto", "line", "floor"), default="auto",
                    help="terrain made when the STJ has none: line = follows the road, floor = flat safety floor under the meshes, auto = floor if the STJ ships a big visual ground mesh")
    ap.add_argument("--no-ai-roads", action="store_true", help="do not write AI DecalRoads along the reference line")
    ap.add_argument("--surface-physics", choices=("beamng", "stj"), default="beamng",
                    help="beamng = the vanilla ground model of each surface class; stj = level ground models whose "
                         "friction comes from the STJ (mf_scaling, or DR2's friction number), based on the game's own "
                         "values when --beamng-path is given (an estimate, spec §14.2)")
    ap.add_argument("--dr2-tint", action="store_true", help="DR2 ground colour tint (section colour map) as vertex colours; off: layers without the tint")
    ap.add_argument("--decal-cutout", action="store_true", help="draw soft-alpha decals as hard cut-outs: they then receive sun shadows (translucent ones look unshadowed and glow)")
    ap.add_argument("--decal-fill-cut", action="store_true", help="with --decal-cutout, also cut fill decals (mostly opaque patches): they receive shadows but lose their soft edge")
    ap.add_argument("--far-terrain", choices=("mesh", "native"), default="mesh", help="background terrain the STJ declares (stj:background kind=terrain, native_ok): mesh = as meshes; native = one low-resolution BeamNG terrain with the far texture")
    ap.add_argument("--soft-snow", action="store_true", help="deep/slushy STJ snow uses BeamNG's sinking SNOWBANK (off: packed SNOW, no sinkage, no bouncing)")
    ap.add_argument("--custom-groundmodels", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--scatter", choices=("groundcover", "forest", "none"), default="groundcover")
    ap.add_argument("--no-race", action="store_true", help="do not write checkpoints / time-trial data")
    ap.add_argument("--dds-min-mb", type=float, default=0.0, help="write PNG textures at least this big as BC1/BC3 DDS with mipmaps "
                    "(needs the etcpak package; default 0 = keep every PNG, because these DDS showed pale patches in game)")
    ap.add_argument("--boundary-walls", choices=("auto", "always", "never"), default="auto",
                    help="invisible collision walls beside the road so the car cannot leave the stage "
                         "(auto: only when the STJ ships no scenery)")
    ap.add_argument("--boundary-distance", type=float, default=14.0, help="metres from the road edge to the boundary wall")
    ap.add_argument("--foliage-collision", choices=("trunk", "full"), default="trunk",
                    help="trunk: trees collide by the trunk only, bushes not at all (default); full: whole mesh")
    ap.add_argument("--breakable-collision", choices=("none", "solid"), default="none",
                    help="objects that break or move in the source cannot move here: none = no collision (default), solid = rigid")
    ap.add_argument("--install-mod", action="store_true",
                    help="copy the mod zip into BeamNG's user mods folder after converting (Windows)")
    ap.add_argument("--launch", action="store_true",
                    help="install the mod and start BeamNG.drive on the level (needs --beamng-path)")
    ap.add_argument("--grass-distance", type=float, default=15.0, metavar="M",
                    help="keep grass (grass, groundcover, flowers) only within M metres of the reference line; 0 = no limit (default 15)")
    ap.add_argument("--detail-distance", type=float, default=0.0, metavar="M",
                    help="terrain/visual tiles with no point within M metres of the reference line are 'far' and get --far-mode; 0 = all tiles full detail (default)")
    ap.add_argument("--far-mode", choices=("keep", "decimate", "drop"), default="keep",
                    help="far tiles: keep (full detail), decimate (vertex clustering, see --far-ratio) or drop (not exported)")
    ap.add_argument("--far-ratio", type=float, default=0.25, metavar="F", help="fraction of vertices a decimated far tile keeps (default 0.25)")
    ap.add_argument("--distant-canopy", choices=("drop", "keep"), default="drop",
                    help="huge far-away forest canopy card sets of the source (flat dark blobs in BeamNG): drop (default) or keep")
    ap.add_argument("--water-meshes", choices=("keep", "drop"), default="keep",
                    help="the STJ's water body meshes are exported as opaque planes (no BeamNG water yet): keep (default) or drop them")
    ap.add_argument("--sea-level", type=float, default=None, metavar="Z",
                    help="add a BeamNG sea (WaterPlane) at this STJ height in metres; it covers everything lower. Needs --beamng-path")
    ap.add_argument("--visible-distance", type=float, default=0.0, metavar="M",
                    help="camera far distance (LevelInfo visibleDistance) in metres; far mountains beyond it vanish. 0 = from the STJ visibility, else BeamNG's 4000 (default)")
    ap.add_argument("--patch-scale", type=float, default=1.0, metavar="F",
                    help="scale multiplier for flat ground-patch scatter (stone/dirt discs under 5 cm thick, DR2 scale 1.2-4 looks too big); 1 = as the STJ says (default 1)")
    ap.add_argument("--sky-meshes", action="store_true",
                    help="keep the source's sky dome, skybox and cloud meshes, whole meshes or sky prims inside a level mesh (left out by default: BeamNG draws its own sky and its sun lights the level)")
    ap.add_argument("--knockable-props", action="store_true",
                    help="objects the source marks breakable or movable (cones, hay bales, bins, tyres...) become BeamNG's own physical props where one matches, so they can be knocked over")
    ap.add_argument("--no-scenery", action="store_true",
                    help="leave out all scenery (trees, props, grass, scatter) to test the terrain, road and meshes alone")
    ap.add_argument("--no-zip", action="store_true", help="do not write the mod .zip")
    ap.add_argument("--seed", type=int, default=1)
    return ap


def options_from_args(a) -> ExportOptions:
    assets = {c: (getattr(a, f"{c}_assets") or a.assets) for c in ASSET_CATEGORIES}
    return ExportOptions(level_name=a.name, title=a.title, layout=a.layout, variant=a.variant, assets=assets,
                         vanilla_level=a.vanilla_level, beamng_path=a.beamng_path, zip_mod=not a.no_zip,
                         terrain_size=a.terrain_size, ai_roads=not a.no_ai_roads, generated_terrain=a.generated_terrain, zip_non_redistributable=a.zip_anyway or a.install_mod or a.launch, grass_distance=a.grass_distance, detail_distance=a.detail_distance, distant_canopy=a.distant_canopy, water_meshes=a.water_meshes, sea_level=a.sea_level, far_terrain=a.far_terrain, visible_distance=a.visible_distance, far_mode=a.far_mode, far_ratio=a.far_ratio, knockable_props=a.knockable_props, sky_meshes=a.sky_meshes, patch_scale=a.patch_scale, no_scenery=a.no_scenery, visible_collision=a.visible_collision,
                         surface_physics=a.surface_physics, soft_snow=a.soft_snow, dr2_tint=a.dr2_tint, decal_cutout=a.decal_cutout, decal_fill_cut=a.decal_fill_cut, custom_groundmodels=a.custom_groundmodels, scatter_mode=a.scatter,
                         write_race=not a.no_race, rally_mission=not a.no_rally_mission, seed=a.seed,
                         mapping=load_mapping(a.mapping) if a.mapping else {},
                         foliage_collision=a.foliage_collision, breakable_collision=a.breakable_collision, boundary_walls=a.boundary_walls, boundary_distance=a.boundary_distance,
                         dds_min_bytes=int(a.dds_min_mb * 1_000_000) if a.dds_min_mb > 0 else None)


def _list_vanilla():
    from .beamng import vanilla_shapes as vs
    for title, table in (("trees / bushes / ferns", vs.TREES), ("rocks", vs.ROCKS), ("props", vs.PROPS)):
        print(f"# {title}")
        for k, v in sorted(table.items()):
            print(f"{k:34s} {v.kind:5s} {'' if v.height is None else f'{v.height:g} m'}")


def _source(v):
    """--assets value: "vanilla" is accepted as the old spelling of "beamng"."""
    v = str(v).lower()
    return "beamng" if v == "vanilla" else v


def main(argv=None):
    if "--list-vanilla" in (sys.argv[1:] if argv is None else argv):
        _list_vanilla()
        return 0
    a = build_parser().parse_args(argv)
    from .convert.pipeline import convert
    track, tmp = a.track, None
    if str(track).lower().endswith(".blend"):
        import shutil
        from pathlib import Path
        from .blend_input import BlendInputError, export_blend
        tmp = Path(a.out) / "_stj_from_blend"
        try:
            track = str(export_blend(track, tmp, a.blender, a.stj_blender_script))
        except BlendInputError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    try:
        result = convert(track, a.out, options_from_args(a))
    finally:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
    print(f"level written to {result.level_dir}")
    if result.zip_path:
        print(f"mod zip: {result.zip_path}")
        if a.install_mod or a.launch:
            from .convert.pipeline import install_mod
            print(f"installed into: {install_mod(result.zip_path)}")
        if a.launch:
            if not a.beamng_path:
                print("error: --launch needs --beamng-path", file=sys.stderr)
                return 2
            from .beamng.launch import launch_level
            launch_level(a.beamng_path, result.level_dir.name)
            print("BeamNG.drive started")
    print(result.report.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
