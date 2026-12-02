"""geometry.terrain (spec §7.4) → .ter + TerrainBlock + terrain materials.

Without an STJ terrain, a terrain is generated that follows the reference line just below it,
so leaving the road lands on ground instead of falling into the void.
"""

from __future__ import annotations

import math
import re
import uuid

import numpy as np

from ..beamng import images, terrain as ter, vanilla
from ..source import terrain_grid as tg
from ..source import usd_mesh
from ..vendor import stj_core as core
from .context import G_TERRAIN, Ctx

DETAIL_PX = vanilla.VANILLA_TEX_PX   # every detail / macro texture is resized to this (texture set rule)
MACRO_PX = vanilla.VANILLA_TEX_PX
BASE_PX = 512                        # flat base-colour textures: the size only has to match the set
NEUTRAL = {"normal": (128, 128, 255), "roughness": (200, 200, 200), "ao": (255, 255, 255), "height": (128, 128, 128)}


def _pid(ctx, key):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"stj2beamng/{ctx.level.name}/terrain/{key}"))


def _layer_albedo(ctx: Ctx, layer):
    """(albedo path, height-in-alpha, tile m) from the STJ for a terrain layer, or (None, False, tile)."""
    tile = layer.get("tile")
    if layer.get("_albedo"):                      # the far-terrain layer built from the STJ's background mesh
        return layer["_albedo"], False, layer.get("tile") or 400.0
    gl_id = layer.get("ground_layer")
    if gl_id:
        gl = ((ctx.doc.get("ground") or {}).get("layers") or {}).get(gl_id) or {}
        alb = gl.get("albedo") or {}
        if alb.get("uri"):
            return ctx.track.uri(alb["uri"]), bool(alb.get("height_in_alpha")), gl.get("tile") or tile or 4.0
    mat = layer.get("material")
    if mat:
        mesh = ctx.track.mesh_entry(mat.get("mesh_ref", ""))
        if mesh and mesh.get("uri") and core.is_usd(ctx.track.uri(mesh["uri"])):
            try:
                stage = usd_mesh.open_stage(ctx.track.uri(mesh["uri"]), ctx.track.usd_variant_selections)
                info = usd_mesh.read_materials(stage).get(mat.get("material"))
                if info and "base_color" in info.textures:
                    return info.textures["base_color"].path, False, tile or 4.0
            except Exception as e:  # pragma: no cover
                ctx.report.warn(f"terrain layer {layer['id']}: cannot read material ({e})")
    return None, False, tile or 4.0


def _tex(ctx: Ctx, name: str, arr) -> str:
    """Write art/terrains/<name> once; returns its virtual path."""
    rel = f"art/terrains/{name}"
    p = ctx.level.path(rel)
    if not p.exists():
        images.save_png(p, arr)
        ctx.level.track(p)
    return ctx.level.vpath(rel)


def _stj_textures(ctx: Ctx, iname, albedo_path, height_in_alpha):
    """Detail textures from an STJ albedo; None when it cannot be read."""
    img = images.load_image(albedo_path)
    if img is None:
        ctx.report.warn(f"terrain {iname}: cannot read {albedo_path.name} (PNG without Pillow only); BeamNG's used")
        return None
    img = images.resize(img, DETAIL_PX)
    rgb = img[:, :, :3] if img.shape[2] >= 3 else np.repeat(img[:, :, :1], 3, axis=2)
    out = {"baseColorDetailTex": _tex(ctx, f"{iname}_d.color.png", images.to_u8(rgb))}
    if height_in_alpha and img.shape[2] == 4:
        h = images.to_u8(img[:, :, 3])
        out["heightDetailTex"] = _tex(ctx, f"{iname}_h.data.png", h)
    mean = tuple(float(c) for c in rgb.reshape(-1, 3).mean(axis=0))
    return out, mean


def _neutral(ctx: Ctx, group, px):
    if group == "baseColor":
        return _tex(ctx, f"neutral_color_{px}.color.png", images.flat(px, (128, 128, 128)))
    return _tex(ctx, f"neutral_{group}_{px}.data.png", images.flat(px, NEUTRAL[group]))


def build_materials(ctx: Ctx, grid: tg.TerrainGrid, layers):
    """One TerrainMaterial per layer; returns internal names in layer-index order."""
    sq = grid.square_size
    defs = {}
    set_name = ctx.name("TerrainMaterialTextureSet")
    defs[set_name] = ter.texture_set(set_name, _pid(ctx, "set"), BASE_PX, DETAIL_PX, MACRO_PX)
    names = []
    for li, layer in enumerate(layers):
        sid = ctx.surf.substitute(layer.get("surface"))
        cls = ctx.surf.surface_class(sid)
        iname = ctx.name("t", re.sub(r"[^a-z0-9_]", "_", layer.get("id", f"layer{li}")))
        names.append(iname)
        albedo, h_alpha, tile = _layer_albedo(ctx, layer)
        use_stj = ctx.opts.use_stj("terrain", albedo is not None)
        hint = (layer.get("x_beamng") or {}).get("vanilla_family") or layer.get("id")
        pick = ((ctx.opts.mapping or {}).get("terrain_layers") or {}).get(layer.get("id")) or {}   # the user's choice (chooser)
        if pick.get("source") == "stj":
            use_stj = albedo is not None
        elif pick.get("source") == "vanilla" or pick.get("family"):
            use_stj = False
        if pick.get("family") in vanilla._FAMILIES:
            hint = pick["family"]
        fam = vanilla.terrain_family(cls, hint if hint in vanilla._FAMILIES else None)
        tex, mean = {}, ctx.surf.class_color(sid)[:3]
        if use_stj and albedo is not None:
            got = _stj_textures(ctx, iname, albedo, h_alpha)
            if got:
                tex, mean = got
        src = "stj" if tex else "vanilla"
        for g in ter.SLOT_GROUPS:
            if f"{g}DetailTex" not in tex:   # STJ gives colour (and height); the rest is neutral or vanilla
                tex[f"{g}DetailTex"] = fam["detail"][g] if src == "vanilla" else _neutral(ctx, g, DETAIL_PX)
            tex[f"{g}MacroTex"] = fam["macro"][g] if src == "vanilla" else _neutral(ctx, g, MACRO_PX)
            tex[f"{g}BaseTex"] = (_tex(ctx, f"{iname}_base.color.png", images.flat(BASE_PX, tuple(mean)))
                                  if g == "baseColor" else _neutral(ctx, g, BASE_PX))
        if src == "vanilla":
            ctx.report.warn(f"terrain {iname}: BeamNG textures under /assets/ need BeamNG {vanilla.MIN_VERSION_ASSETS}+")
        gm = ctx.surf.groundmodel(sid) if sid else "GRASS"
        pid = _pid(ctx, iname)
        m = ter.terrain_material(iname, pid, tex, gm, terrain_size_sq=grid.size, detail_size_sq=tile / sq,
                                 macro_size_sq=60.0 / sq)
        defs[m["name"]] = m
        ctx.report.map(f"terrain layer {layer.get('id')}", f"{iname}: surface {sid} → {gm}, textures {src}")
    ctx.level.write_json("art/terrains/main.materials.json", defs)
    return names, set_name


FLOOR_MIN_TRIS = 20_000    # visual meshes this big are taken to be the STJ's own ground (a regenerated RBR stage has ~100k)
FLOOR_BELOW = 10.0


def _carve_corridor(ctx: Ctx, grid, radius: float, below: float = 0.15):
    """Under the road meshes, put terrain `below` m under the reference line (a strip as wide as the road): BeamNG's
    rally tools snap the driveline and pacenote points to the terrain height, and on a flat floor 10 m down they
    end up under the road and never lock onto it. The strip is hidden below the road meshes."""
    line = ctx.track.ref
    sq = grid.square_size
    n = grid.size
    r = int(math.ceil(radius / sq))
    painted = 0
    for s in np.arange(0.0, line.length, max(1.0, sq)):
        x, y, z = line.point(float(s))
        cx = int(round((x - grid.origin[0]) / sq))
        cy = int(round((y - grid.origin[1]) / sq))       # grid indices (south-first)
        for gy in range(max(cy - r, 0), min(cy + r + 1, n)):
            for gx in range(max(cx - r, 0), min(cx + r + 1, n)):
                if (gx - cx) ** 2 + (gy - cy) ** 2 <= r * r:
                    grid.heights[gy, gx] = z - below       # heights are south-first: [row = y index, col = x index]
                    painted += 1
    ctx.report.approx("terrain corridor", f"a road-wide terrain strip {below:g} m under the reference line ({painted} cells) "
                      "so the game's ground snapping finds the road, not the floor; the whole terrain is holes (invisible, no collision)")


FAR_SIZE = 2048


def _lowest_ground(ctx: Ctx):
    """What the safety floor goes under: the lowest collision mesh; every mesh only when nothing collides."""
    return ctx.solid_zmin if ctx.solid_zmin is not None else ctx.mesh_zmin


def _far_grid(ctx: Ctx):
    """--far-terrain native: a low-resolution heightmap of the STJ's background terrain meshes. Cells nearer to the reference
    line than the background's min_distance are holes (the detailed meshes are there), with a road-wide safety strip so the
    game's ground snapping finds the road."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    from scipy.ndimage import distance_transform_edt
    ft = ctx.far_terrain
    pts = np.concatenate([md.points for md in ft["mds"]])
    line = ctx.track.base_ref or ctx.track.ref
    lp = np.asarray(line.points, dtype=float) if line is not None else np.zeros((0, 3))
    allxy = np.concatenate([pts[:, :2], lp[:, :2]]) if len(lp) else pts[:, :2]
    x0, y0 = allxy.min(axis=0) - 50.0
    x1, y1 = allxy.max(axis=0) + 50.0
    size = FAR_SIZE
    sq = max(x1 - x0, y1 - y0) / (size - 1)
    xs, ys = x0 + np.arange(size) * sq, y0 + np.arange(size) * sq
    X, Y = np.meshgrid(xs, ys)
    z = LinearNDInterpolator(pts[:, :2], pts[:, 2])(X, Y)
    bad = np.isnan(z)
    if bad.any():
        z[bad] = NearestNDInterpolator(pts[:, :2], pts[:, 2])(X[bad], Y[bad])
    layer_idx = np.zeros((size, size), dtype=np.uint8)
    holes = np.zeros((size, size), dtype=bool)
    cover = np.concatenate(ctx.far_cover) if ctx.far_cover else None
    if cover is not None and len(cover):
        from scipy.ndimage import binary_closing, binary_dilation
        ix = np.rint((cover[:, 0] - x0) / sq).astype(int)
        iy = np.rint((cover[:, 1] - y0) / sq).astype(int)
        ok = (ix >= 0) & (ix < size) & (iy >= 0) & (iy < size)
        holes[iy[ok], ix[ok]] = True
        holes = binary_dilation(binary_closing(holes, iterations=3), iterations=2)     # the detailed ground's footprint, a little over
    elif len(lp):
        dense = np.array([line.point(float(v)) for v in np.arange(0.0, line.length, max(sq * 0.5, 2.0))])
        ref = np.ones((size, size), dtype=bool)
        ix = np.clip(np.rint((dense[:, 0] - x0) / sq).astype(int), 0, size - 1)
        iy = np.clip(np.rint((dense[:, 1] - y0) / sq).astype(int), 0, size - 1)
        ref[iy, ix] = False
        holes = distance_transform_edt(ref) * sq < float(ft.get("min_distance") or 1250.0) * 0.95
    if holes.any():
        low = _lowest_ground(ctx)
        z[holes] = (low if low is not None else float(z.min())) - FLOOR_BELOW
    ft["holes"] = holes        # written as holes; the grid the scenery reads keeps its layer 0 everywhere
    return tg.TerrainGrid(size=size, square_size=float(sq), origin=(float(x0), float(y0)), heights=z,
                          layer_index=layer_idx, resampled=True)


def build(ctx: Ctx):
    geo = ctx.doc.get("geometry") or {}
    t = geo.get("terrain")
    if t is None and geo.get("terrains"):
        t = geo["terrains"][0]
        ctx.report.drop("geometry.terrains[1:]", "only one TerrainBlock is written")
    if t:
        grid = tg.from_stj(t, ctx.track.base_dir, ctx.opts.terrain_size)
        ctx.terrain_from_stj = True
        layers = t.get("layers") or [{"id": "base", "surface": (ctx.doc.get("surfaces") or {}).get("default")}]
        if grid.resampled:
            ctx.report.approx("terrain", "resampled to a power-of-two grid; heights move by mm–cm (spec §14.11)")
        else:
            ctx.report.map("terrain", f"{grid.size}² exact crop of the 2^n+1 grid (north row and east column dropped)")
    elif ctx.far_terrain and ctx.track.ref is not None:
        hw = core.half_widths(ctx.doc, 0.0) or (6.0, 6.0)
        grid = _far_grid(ctx)
        _carve_corridor(ctx, grid, max(hw) + 1.0)
        grass = next((sid for sid, s in ((ctx.doc.get("surfaces") or {}).get("library") or {}).items()
                      if s.get("class") == "grass"), None)
        layers = [{"id": "far", "surface": grass or (ctx.doc.get("surfaces") or {}).get("default"),
                   "_albedo": ctx.far_terrain.get("albedo"),
                   "tile": float(np.median(ctx.far_terrain["tiles"])) if ctx.far_terrain.get("tiles") else 64.0}]
        ctx.report.approx("terrain", f"background terrain of the STJ as one native terrain ({grid.size}² cells of "
                          f"{grid.square_size:.1f} m, holes under the detailed ground meshes (their footprint) "
                          "); one far texture, no per-area colour")
    elif ctx.track.ref is not None:
        hw = core.half_widths(ctx.doc, 0.0) or (6.0, 6.0)
        mode = ctx.opts.generated_terrain
        if mode == "auto":
            mode = "floor" if ctx.visual_ground_tris >= FLOOR_MIN_TRIS and ctx.mesh_zmin is not None else "line"
        floor = mode == "floor" and ctx.mesh_zmin is not None
        # rcx2beamng: a flat safety floor overwrites every height, so the line is not followed for it
        grid = tg.from_reference(ctx.track.base_ref or ctx.track.ref, max(hw), follow=not floor)
        if floor:
            grid.heights[:] = _lowest_ground(ctx) - FLOOR_BELOW
            ctx.terrain_is_floor = True
            _carve_corridor(ctx, grid, max(hw) + 1.0)
        grass = next((sid for sid, s in ((ctx.doc.get("surfaces") or {}).get("library") or {}).items()
                      if s.get("class") == "grass"), None)
        layers = [{"id": "ground", "surface": grass or (ctx.doc.get("surfaces") or {}).get("default")}]
        if ctx.terrain_is_floor:
            ctx.report.approx("terrain", f"none in the STJ, which ships its own ground meshes ({ctx.visual_ground_tris} visual "
                              f"triangles); generated only a flat safety floor {FLOOR_BELOW:g} m below "
                              + ("the lowest collision mesh" if ctx.solid_zmin is not None else "the lowest mesh"))
        else:
            ctx.report.approx("terrain", "none in the STJ; generated one 0.15 m below the reference line")
    else:
        return
    names, set_name = build_materials(ctx, grid, layers)
    u16, zbase, max_h = ter.encode_heights(grid.heights)
    layer_idx = grid.layer_index.copy()
    layer_idx[(layer_idx != ter.HOLE) & (layer_idx >= len(names))] = 0
    if ctx.far_terrain and ctx.far_terrain.get("holes") is not None:
        layer_idx[ctx.far_terrain["holes"]] = ter.HOLE
    if ctx.terrain_is_floor:
        layer_idx[:] = ter.HOLE            # no render, no collision: the heights only serve the game's ground snapping
    rel = "theTerrain.ter"
    ter.write_ter(ctx.level.track(ctx.level.path(rel)), u16, layer_idx, names)
    ctx.level.write_json("theTerrain.terrain.json", ter.terrain_json(ctx.level, rel, grid.size, names))
    ctx.level.add(G_TERRAIN, ter.terrain_block(ctx.level, rel, grid.square_size, max_h,
                                               (grid.origin[0], grid.origin[1], zbase), set_name, BASE_PX))
    ctx.terrain_grid = grid
    ctx.terrain_layer_names = names
    ctx.terrain_layer_surfaces = [l.get("surface") for l in layers]
    ctx.report.stats.update({"terrain_size": grid.size, "terrain_square_size": round(grid.square_size, 4)})
