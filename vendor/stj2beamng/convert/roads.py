"""Track geometry: STJ meshes (spec §7.2, §7.7) and the road ribbon → TSStatic shapes; reference line → AI roads."""

from __future__ import annotations

import math
import re
import tempfile
from pathlib import Path

import numpy as np

from ..beamng import images, shapes, vanilla
from ..beamng.level import IDENTITY
from ..source import two_layer, usd_mesh
from ..source.ribbon import build_ribbon
from ..source.usd_mesh import TriGroup
from ..vendor import stj_core as core
from .context import G_AI, G_TRACK, Ctx
from .surfaces import dominant_layers, layer_weight


# ── materials ────────────────────────────────────────────────────────────────

def _layer_normal(ctx: Ctx, base_tex):
    """Normal map of the STJ ground layer whose albedo is this texture (the UsdPreviewSurface carries no normal input; the
    MaterialX graph does, which is not read). Green is flipped when the layer says 'down' (DirectX), as BeamNG wants OpenGL."""
    layers = (ctx.doc.get("ground") or {}).get("layers") or {}
    stem = base_tex.path.stem.lower()
    for lid, lay in (layers.items() if isinstance(layers, dict) else ((l.get("id"), l) for l in layers)):
        alb = (lay.get("albedo") or {}).get("uri")
        nrm = (lay.get("normal") or {}).get("uri")
        if not alb or not nrm or Path(alb).stem.lower() != stem:
            continue
        p = ctx.track.uri(nrm)
        if not Path(p).is_file() and Path(p).suffix.lower() == ".dds":
            p = Path(p).with_suffix(".png")
        if not Path(p).is_file():
            return None
        down = ((lay.get("x_dr2") or {}).get("normal_green") or "up") == "down"
        return ctx.mats.normal_texture(Path(p), flip_green=down)
    return None


def _visual_maps(ctx: Ctx, usd_mat, sid, src_name: str = ""):
    """slot → virtual path for a visual material. Per-material mapping entry > 'road' asset source > default."""
    has_tex = usd_mat is not None and bool(usd_mat.textures)
    plate = has_tex and any(t.path.stem.lower().startswith("tracktextureplate") for t in usd_mat.textures.values())
    entry = ((ctx.opts.mapping or {}).get("materials") or {}).get(src_name) or {}
    forced = entry.get("source")                       # "stj" | "vanilla" | None (= automatic)
    cls = entry.get("class") or ctx.surf.surface_class(sid or ctx.surf.default) or ("gravel" if plate else None)
    if forced == "vanilla":
        choice = "vanilla"
    elif forced == "stj":
        choice = "stj"
    elif plate and ctx.opts.source("road") == "vanilla":
        choice = "vanilla"
        ctx.report.approx("track texture plate", f"RBR ground atlas replaced by BeamNG '{cls}' textures (road assets = beamng)")
    else:
        choice = "stj" if ctx.opts.use_stj("road", has_tex) else "vanilla"
    ctx.mat_choices[src_name] = {"_has_stj_texture": has_tex, "_surface_class": cls, "source": choice,
                                 "class": cls or ""}
    if choice == "vanilla":
        cls = cls or ctx.surf.surface_class(sid)
        if cls in ("snow", "ice"):
            # BeamNG has no snow ground texture: the "sand" stand-in renders grey and glossy on a snow stage; flat white maps do not
            col = (236, 240, 244) if cls == "snow" else (214, 226, 236)
            return {"base_color": ctx.mats.write_texture(f"flat_{cls}.color.png", images.flat(16, col)),
                    "roughness": ctx.mats.write_texture(f"flat_{cls}.data.png", images.flat(16, (255, 255, 255)))}
        return vanilla.object_textures(cls) if cls else {}
    out = {}
    for slot, tex in (usd_mat.textures.items() if has_tex else ()):
        if _other_uv_set(ctx, usd_mat, slot, tex, src_name):
            continue
        vp = ctx.mats.texture_for(tex, slot)
        if vp:
            out[slot] = vp
        else:
            ctx.report.warn(f"texture not found: {tex.path}")
    if has_tex and "normal" not in out and "base_color" in usd_mat.textures:
        nm = _layer_normal(ctx, usd_mat.textures["base_color"])
        if nm:
            out["normal"] = nm
    return out


def _other_uv_set(ctx: Ctx, usd_mat, slot, tex, name) -> bool:
    """True for a map sampled with another UV set than the base colour (RBR bakes its shadow map on 'st_shadow'). BeamNG
    reads every map of a material with the one UV stream, so such a map would be painted over the wrong coordinates
    (black bands across the road); it is left out."""
    base = usd_mat.textures.get("base_color")
    if slot == "base_color" or base is None or not tex.uv_set or tex.uv_set == base.uv_set:
        return False
    ctx.report.approx("second UV set", f"'{slot}' map of {name or 'a material'} uses UV set '{tex.uv_set}', the base colour "
                      f"'{base.uv_set}': left out (a material has one UV stream in BeamNG)")
    return True


def _world_tile(ctx: Ctx, src_name: str):
    """Metres per texture repeat when the STJ projects this ground material's first layer on world XY (its mesh UVs are then
    not metric: DR2 infield materials span ~1270 m per UV unit, which blew the textures up ~180x), else None."""
    cache = ctx.__dict__.setdefault("_world_tiles", {})
    if src_name in cache:
        return cache[src_name]
    out = None
    gm = (ctx.doc.get("ground") or {}).get("materials") or []
    ent = next((m for m in gm if m.get("material") == src_name), None)
    pal = (ent or {}).get("palette") or []
    layers = (ctx.doc.get("ground") or {}).get("layers") or {}
    if pal:
        lay = layers.get(pal[0]) if isinstance(layers, dict) else next((l for l in layers if l.get("id") == pal[0]), None)
        proj = (lay or {}).get("projection")
        if (proj == "world_xy" or (isinstance(proj, dict) and proj.get("type") == "world_xy")) and float((lay or {}).get("tile") or 0) > 0:
            out = float(lay["tile"])
        elif len(pal) > 2 and float((lay or {}).get("tile") or 0) > 0 and (ent.get("weights") or {}).get("encoding") == "vertex_top3":
            # a layer array (3+ layers picked per vertex): the layer's `tile` is metres per repeat; the mesh UV set it names is
            # not metric (a set can span hundreds of metres per unit), so the layers are laid out on world XY like the others
            out = float(lay["tile"])
    cache[src_name] = out
    return out


def _tex_path(ctx: Ctx, uri):
    p = Path(ctx.track.uri(uri))
    if not p.is_file() and p.suffix.lower() == ".dds":
        p = p.with_suffix(".png")
    return p if p.is_file() else None


def _mask_layer(ctx: Ctx, src_name: str):
    """Second ground layer of an STJ ground material that blends two layers by a mask (DR2 2-layer terrain shaders):
    {'base_color', 'normal', 'opacity', 'tile'} (virtual paths, mask tile in metres) or None. The mask is placed on world XY
    by the STJ (projection world_xy), so BeamNG gets a second UV set = world XY / tile; the per-vertex layer weights
    (stj_surf_weights) are not used."""
    cache = ctx.__dict__.setdefault("_mask_layers", {})
    if src_name in cache:
        return cache[src_name]
    out = None
    gm = (ctx.doc.get("ground") or {}).get("materials") or []
    ent = next((m for m in gm if m.get("material") == src_name), None)
    pal = (ent or {}).get("palette") or []
    blend = (ent or {}).get("blend") or {}
    mask = blend.get("mask") or {}
    layers = (ctx.doc.get("ground") or {}).get("layers") or {}
    if ent and len(pal) >= 2 and blend.get("method") == "mask" and mask.get("uri") and             (mask.get("projection") or "world_xy") == "world_xy":
        lay = layers.get(pal[1]) if isinstance(layers, dict) else next((l for l in layers if l.get("id") == pal[1]), None)
        alb = _tex_path(ctx, ((lay or {}).get("albedo") or {}).get("uri") or "")
        mk = _tex_path(ctx, mask["uri"])
        tile = float(mask.get("tile") or 0.0)
        if alb is not None and mk is not None and tile > 0:
            nrm = _tex_path(ctx, ((lay or {}).get("normal") or {}).get("uri") or "")
            down = (((lay or {}).get("x_dr2") or {}).get("normal_green") or "up") == "down"
            out = {"base_color": ctx.mats.copy_texture(alb, "base_color"), "opacity": ctx.mats.copy_texture(mk, "opacity"),
                   "normal": ctx.mats.normal_texture(nrm, flip_green=down) if nrm is not None else None, "tile": tile}
    cache[src_name] = out
    return out


def _layer_array(ctx: Ctx, src_name: str):
    """(ground entry, palette) of a ground material that picks among MORE than two layers per vertex (`vertex_top3` over a
    palette of 3+ layers, e.g. a texture array): its triangles are split by the dominant layer, one material each."""
    gm = (ctx.doc.get("ground") or {}).get("materials") or []
    ent = next((m for m in gm if m.get("material") == src_name), None)
    pal = (ent or {}).get("palette") or []
    if ent and len(pal) > 2 and ((ent.get("weights") or {}).get("encoding") == "vertex_top3"):
        return ent, pal
    return None


def _two_layer(ctx: Ctx, src_name: str, usd_mat):
    """(ground entry, palette) of a two-layer mask-blended ground material whose mask sits on UV0 (the layers then share UV0
    with the single-layer materials), else None."""
    gm = (ctx.doc.get("ground") or {}).get("materials") or []
    ent = next((m for m in gm if m.get("material") == src_name), None)
    pal = (ent or {}).get("palette") or []
    if not ent or len(pal) != 2 or (ent.get("weights") or {}).get("encoding") != "vertex_top3"             or (ent.get("blend") or {}).get("method") != "mask" or usd_mat is None or ctx.opts.source("road") == "vanilla":
        return None
    ml, uv0_mask, _lm = _layer_plan(ctx, src_name, usd_mat)
    return (ent, pal) if ml and uv0_mask else None


def _layer_material(ctx: Ctx, src_name: str, usd_mat, ent, pal, pi: int):
    """BeamNG material of one layer of a layer-array ground material, or None when the layer has no usable albedo."""
    layers = (ctx.doc.get("ground") or {}).get("layers") or {}
    lid = pal[pi] if 0 <= pi < len(pal) else None
    lay = layers.get(lid) if isinstance(layers, dict) else next((l for l in layers if l.get("id") == lid), None)
    alb = _tex_path(ctx, ((lay or {}).get("albedo") or {}).get("uri") or "")
    if alb is None:
        return None
    name = ctx.name(src_name, f"L{pi}")
    if name in ctx.mats.defs:
        return name
    nrm = _tex_path(ctx, ((lay or {}).get("normal") or {}).get("uri") or "")
    down = (((lay or {}).get("x_dr2") or {}).get("normal_green") or "up") == "down"
    maps = {"base_color": ctx.mats.copy_texture(alb, "base_color")}
    if nrm is not None:
        maps["normal"] = ctx.mats.normal_texture(nrm, flip_green=down)
    lm = _lightmap(ctx, src_name)
    tint = _tint(ctx, src_name) if ctx.opts.dr2_tint else None
    ctx.mats.add(name, base_color=usd_mat.base_color if usd_mat is not None else (0.8, 0.8, 0.8, 1.0),
                 roughness=usd_mat.roughness if usd_mat is not None else 0.85, maps=maps,
                 lightmap=lm["texture"] if lm else None, vert_color=tint["boost"] if tint else None)
    return name


def _lightmap(ctx: Ctx, src_name: str):
    """DR2's per-section lightmap of a ground material (STJ `macro` kind 'occlusion', 'grey_centred': 0.5 = neutral),
    as {'texture': ambient-occlusion map (virtual path), 'uvset': name of the mesh UV set it is laid out on} or None.
    BeamNG's ambientOcclusionMap multiplies, so the centred map is stretched to 0..1 (x2, clamped)."""
    cache = ctx.__dict__.setdefault("_lightmaps", {})
    if src_name in cache:
        return cache[src_name]
    out = None
    gm = (ctx.doc.get("ground") or {}).get("materials") or []
    ent = next((m for m in gm if m.get("material") == src_name), None)
    for mac in (ent or {}).get("macro") or []:
        if mac.get("kind") == "occlusion" and mac.get("uri") and mac.get("texcoord"):
            p = _tex_path(ctx, mac["uri"])
            a = images.load_image(p) if p is not None else None
            if a is not None:
                ao = np.clip(a[:, :, 0] * 2.0, 0.0, 1.0)
                vp = ctx.mats.write_texture(f"{p.stem}_ao.data.png", np.repeat(images.to_u8(ao)[:, :, None], 3, axis=2))
                out = {"texture": vp, "uvset": mac["texcoord"]}
            break
    cache[src_name] = out
    return out


def _tint(ctx: Ctx, src_name: str):
    """DR2's per-section colour tint of a ground material (STJ `macro` kind 'tint' with its `decode` block: multiplier =
    texel * scale + offset per channel, multiplied into the layer colour) as {'image', 'scale', 'offset', 'uvset',
    'boost'} or None. A vertex colour cannot exceed 1, so the multiplier is divided by `boost` (its 98th percentile when
    that is above 1) and the material factor multiplies it back."""
    cache = ctx.__dict__.setdefault("_tints", {})
    if src_name in cache:
        return cache[src_name]
    out = None
    gm = (ctx.doc.get("ground") or {}).get("materials") or []
    ent = next((m for m in gm if m.get("material") == src_name), None)
    for mac in (ent or {}).get("macro") or []:
        dec = ((mac.get("x_dr2") or {}).get("decode") or {})
        if mac.get("kind") == "tint" and mac.get("uri") and mac.get("texcoord") and dec.get("scale") and dec.get("combine") == "multiply":
            p = _tex_path(ctx, mac["uri"])
            a = images.load_image(p) if p is not None else None
            if a is not None and a.shape[2] >= 3:
                sc = np.asarray(dec["scale"][:3], float)
                of = np.asarray(dec.get("offset") or [0, 0, 0], float)[:3]
                mult = a[:, :, :3] * sc + of
                boost = max(1.0, float(np.percentile(mult, 98)))
                out = {"image": mult, "uvset": mac["texcoord"], "boost": boost}
            break
    cache[src_name] = out
    return out


def _layer_plan(ctx: Ctx, src_name: str, usd_mat):
    """(mask layer, mask on UV0?, lightmap or None) of a source material. The source shader reads the blend mask from the
    mesh's first UV set, so the mask goes on UV0 when the base colour map has no UV transform baked into it (UV0 is then
    the source's own); that leaves UV1 free for the lightmap. With a baked transform the mask keeps its world-XY set on UV1
    and the lightmap is left out (a BeamNG material has two UV sets)."""
    ml = _mask_layer(ctx, src_name)
    lm = _lightmap(ctx, src_name)
    base = usd_mat.textures.get("base_color") if usd_mat is not None else None
    uv0_mask = bool(ml) and base is not None and not base.uv_xform and _world_tile(ctx, src_name) is None
    if ml and not uv0_mask:
        lm = None
    return ml, uv0_mask, lm


def _cutout_color(ctx: Ctx, usd_mat):
    """Colour map of a decal with its opacity written into the alpha channel (virtual path), for alphaTest: BeamNG's
    alpha test reads the colour map's own alpha, and a separate opacityMap only works with the translucent pass."""
    bt, ot = usd_mat.textures.get("base_color"), usd_mat.textures.get("opacity")
    if bt is None:
        return None
    cache = ctx.__dict__.setdefault("_cutout_cache", {})
    key = (ctx.opts.decal_fill_cut, str(bt.path), str(getattr(ot, "path", "")), str(getattr(ot, "channel", "")))
    if key in cache:
        return cache[key]
    def load(t):
        p = Path(t.path)
        if not p.is_file() and p.suffix.lower() == ".dds":
            p = p.with_suffix(".png")
        return images.load_image(p)
    base = load(bt)
    out = None
    if base is not None and base.shape[2] >= 3:
        h, w = base.shape[:2]
        if ot is not None:
            o = load(ot)
            if o is None:
                alpha = None
            else:
                ch = 3 if (str(getattr(ot, "channel", "")).lower() in ("a", "alpha") and o.shape[2] == 4) else 0
                oa = o[:, :, ch]
                alpha = oa[(np.arange(h) * oa.shape[0] // h)[:, None], (np.arange(w) * oa.shape[1] // w)[None, :]]
        else:
            alpha = base[:, :, 3] if base.shape[2] == 4 else None
        if alpha is not None and not ctx.opts.decal_fill_cut and float((alpha > 0.04).mean()) > 0.9:
            alpha = None      # a fill decal (no transparent background, e.g. a sand patch): a hard cut would leave a solid slab
        if alpha is not None:
            rgba = np.concatenate([images.to_u8(base[:, :, :3]), images.to_u8(alpha)[:, :, None]], axis=2)
            out = ctx.mats.write_texture(f"{Path(bt.path).stem.split('.')[0]}_cut.color.png", rgba)
    cache[key] = out
    return out


def _opaque_fill(ctx: Ctx, usd_mat) -> bool:
    """True when the opacity of a decal material is 1 almost everywhere (a patch of sand or gravel whose shape is the mesh
    itself): it is then drawn as a normal opaque material, with the game's own lighting and shadows, not as a translucent blend."""
    bt, ot = usd_mat.textures.get("base_color"), usd_mat.textures.get("opacity")
    t = ot or bt
    if t is None:
        return False
    cache = ctx.__dict__.setdefault("_opaque_cache", {})
    key = (str(t.path), str(getattr(t, "channel", "")))
    if key not in cache:
        p = Path(t.path)
        if not p.is_file() and p.suffix.lower() == ".dds":
            p = p.with_suffix(".png")
        im = images.load_image(p)
        ok = False
        if im is not None:
            ch = 3 if (str(getattr(t, "channel", "")).lower() in ("a", "alpha") or ot is None) and im.shape[2] == 4 else 0
            ok = bool((im[:, :, ch] > 0.98).mean() > 0.995) if (ot is not None or im.shape[2] == 4) else True
        cache[key] = ok
    return cache[key]


def _material(ctx: Ctx, src_name: str, sid, usd_mat, collision: bool, decal: bool = False, plain: bool = False) -> str:
    """BeamNG material name for (source material, surface) and its definition."""
    base = src_name or (f"surface_{sid}" if sid else "default")
    name = ctx.name(base, "P0" if plain else (sid if sid and sid not in base else None))
    if name in ctx.mats.defs:
        return name
    gt = ctx.surf.groundmodel(sid) if (collision and sid) else None
    if usd_mat is not None:
        color, rough, metal = usd_mat.base_color, usd_mat.roughness, usd_mat.metallic
        alpha = usd_mat.opacity_threshold if usd_mat.opacity_threshold > 0 else None
    else:
        color, rough, metal, alpha = ctx.surf.class_color(sid), 0.85, 0.0, None
    plan = _layer_plan(ctx, src_name, usd_mat) if not collision and not decal and usd_mat is not None         and ctx.opts.source("road") != "vanilla" else (None, False, None)
    if plain:         # the first layer alone (triangles the vertex weights give wholly to it): no mask, its lightmap kept
        plan = (None, False, _lightmap(ctx, src_name))
    ml, uv0_mask, lm = plan
    tint = _tint(ctx, src_name) if ctx.opts.dr2_tint and not collision and not decal else None
    maps = _visual_maps(ctx, usd_mat, sid, src_name)
    if decal and usd_mat is not None and alpha is None and "opacity" in maps and _opaque_fill(ctx, usd_mat):
        maps.pop("opacity", None)        # a fill decal: opaque material, lit and shadowed like the ground
    cut_ok = False
    if decal and ctx.opts.decal_cutout and usd_mat is not None and alpha is None and "base_color" in maps:
        cut = _cutout_color(ctx, usd_mat)
        if cut:
            maps["base_color"] = cut
            maps.pop("opacity", None)
            cut_ok = True
    ctx.mats.add(name, ground_type=gt, base_color=color, roughness=rough, metallic=metal,
                 maps=maps, alpha_test=alpha,
                 layer2=(dict(ml, uv=0 if uv0_mask else 1) if ml else None),
                 lightmap=lm["texture"] if lm else None,
                 # rcx2beamng: materials ending _rcxtint multiply the mesh's vertex colours, factor 2 as headroom
                 vert_color=2.0 if base.endswith("_rcxtint") else (tint["boost"] if tint else None),
                 cast_shadows=not decal, cutout=cut_ok)       # a flat decal floating over the road must not throw a shadow
    return name


def _merge_uv_sets(md, usd_mats):
    """One UV stream per mesh, but each material may sample a different primvar (UsdPrimvarReader varname).
    Build 'st' so every group's corners hold the set its own material reads."""
    if len(md.uvs) < 2:
        return
    default = next((k for k in ("st", "UVMap", "uv", "road") if k in md.uvs), next(iter(md.uvs)))
    wanted = {}
    for g in md.groups:
        um = usd_mesh.material_for(usd_mats, g)
        tex = (um.textures.get("base_color") if um else None)
        wanted[g.material] = tex.uv_set if tex is not None and tex.uv_set in md.uvs else default
    if len(set(wanted.values())) < 2 and default in set(wanted.values()):
        return
    ncorner = max((int(g.tri_corner.max()) + 1 for g in md.groups if len(g.tri_corner)), default=0)
    src = {k: v for k, v in md.uvs.items()}
    out = np.array(src[default][:ncorner], copy=True)
    for g in md.groups:
        s = src[wanted[g.material]]
        out[g.tri_corner.ravel()] = s[g.tri_corner.ravel()]
    md.uvs = {"st": out}


STEEP_COS = 0.7     # |normal.z| below this = a wall, not ground (about 45 degrees)


def _assign(ctx: Ctx, mesh_id, md, usd_mats, collision: bool, role_decal: bool = False):
    """Rewrite md.groups' material names to BeamNG names, splitting groups by surface maps."""
    new_groups = []
    decal = (not collision) and (role_decal or _is_flat_decal(md, usd_mats))
    orig_uvs = dict(md.uvs)
    _merge_uv_sets(md, usd_mats)
    n_uv = usd_mesh.apply_uv_transforms(md, usd_mats)
    if n_uv:
        ctx.report.count("uv_transforms_baked", n_uv)
    if not collision and md.uvs:
        uv0 = md.uvs.get("st")
        nw = 0
        for g in md.groups:
            wt = _world_tile(ctx, g.material)
            if wt and uv0 is not None:
                uv0[g.tri_corner.ravel()] = md.points[g.tri.ravel(), :2] / wt
                nw += len(g.tri)
        if nw:
            ctx.report.count("world_xy_uv_triangles", nw)
    if not collision and md.uvs and ctx.opts.source("road") != "vanilla":
        ncorner = max((int(g.tri_corner.max()) + 1 for g in md.groups if len(g.tri_corner)), default=0)
        uv2, n2, nlm = np.zeros((ncorner, 2)), 0, 0
        for g in md.groups:
            ml, uv0_mask, lm = _layer_plan(ctx, g.material, usd_mesh.material_for(usd_mats, g))
            if ml and not uv0_mask:
                uv2[g.tri_corner.ravel()] = md.points[g.tri.ravel(), :2] / ml["tile"]
                # the mask is projected along Z: on a steep face (rock wall, bank) that smears into streaks, so steep
                # triangles take the first UV set instead (where the source shader reads it)
                uv0m = md.uvs.get("st")
                if uv0m is not None:
                    P = md.points
                    nrm = np.cross(P[g.tri[:, 1]] - P[g.tri[:, 0]], P[g.tri[:, 2]] - P[g.tri[:, 0]])
                    ln = np.linalg.norm(nrm, axis=1)
                    steep = np.nonzero(ln > 1e-12)[0]
                    steep = steep[np.abs(nrm[steep, 2]) / ln[steep] < STEEP_COS]
                    if len(steep):
                        c = g.tri_corner[steep].ravel()
                        uv2[c] = uv0m[c]
                n2 += len(g.tri)
            elif lm and lm["uvset"] in orig_uvs and len(orig_uvs[lm["uvset"]]) >= ncorner:
                uv2[g.tri_corner.ravel()] = orig_uvs[lm["uvset"]][g.tri_corner.ravel()]
                nlm += len(g.tri)
        if n2 or nlm:
            md.uvs["st2"] = uv2
            if n2:
                ctx.report.count("mask_blend_triangles", n2)
            if nlm:
                ctx.report.count("lightmap_triangles", nlm)
    if not collision and not decal and ctx.opts.dr2_tint and md.uvs:
        ncorner = max((int(g.tri_corner.max()) + 1 for g in md.groups if len(g.tri_corner)), default=0)
        col, nt = np.ones((ncorner, 3)), 0
        for g in md.groups:
            t = _tint(ctx, g.material)
            if t and t["uvset"] in orig_uvs and len(orig_uvs[t["uvset"]]) >= ncorner:
                im = t["image"]
                h, w = im.shape[:2]
                uv = orig_uvs[t["uvset"]][g.tri_corner.ravel()]
                x = np.clip((uv[:, 0] * w).astype(np.int64), 0, w - 1)
                y = np.clip(((1.0 - uv[:, 1]) * h).astype(np.int64), 0, h - 1)
                col[g.tri_corner.ravel()] = np.clip(im[y, x] / t["boost"], 0.0, 1.0)
                nt += len(g.tri)
        if nt:
            md.colors = col
            ctx.report.count("tinted_triangles", nt)
    for g in md.groups:
        usd_mat = usd_mesh.material_for(usd_mats, g)
        smap = ctx.surf.surface_map_for(mesh_id, g.material) if collision else None
        parts = ctx.surf.split_by_map(md, g, smap) if smap else \
            [(ctx.surf.for_material(mesh_id, g.material, md.prim_path) if collision else None, np.arange(len(g.tri)))]
        arr = _layer_array(ctx, g.material) if not collision and not decal else None
        dom = dominant_layers(md, g, arr[0]["weights"]) if arr else None
        two = _two_layer(ctx, g.material, usd_mat) if not collision and not decal and not arr else None
        w1 = layer_weight(md, g, two[0]["weights"], 1) if two else None
        if w1 is not None:
            # a two-layer mask material: where the vertex weights give a triangle wholly to one layer it needs no mask; the
            # mask patch (the second layer showing through) is only wanted where the weights actually mix
            pure0, pure1 = w1 < 0.05, w1 > 0.95
            mixed = ~(pure0 | pure1)
            for sel, kind in ((np.nonzero(pure0)[0], 0), (np.nonzero(pure1)[0], 1), (np.nonzero(mixed)[0], 2)):
                if not len(sel):
                    continue
                if kind == 0:
                    nm = _material(ctx, g.material, None, usd_mat, collision, decal, plain=True)
                elif kind == 1:
                    nm = _layer_material(ctx, g.material, usd_mat, two[0], two[1], 1) or _material(ctx, g.material, None, usd_mat, collision, decal)
                else:
                    nm = _material(ctx, g.material, None, usd_mat, collision, decal)
                new_groups.append(TriGroup(nm, g.material_path, g.tri[sel], g.tri_corner[sel], g.face_ids[sel]))
            ctx.report.count("mask_pure_triangles", int((~mixed).sum()))
            ctx.report.count("mask_mixed_triangles", int(mixed.sum()))
            continue
        if dom is not None:
            made = 0
            for pi in np.unique(dom):
                lname = _layer_material(ctx, g.material, usd_mat, arr[0], arr[1], int(pi))
                if lname is None:
                    lname = _material(ctx, g.material, None, usd_mat, collision, decal)
                sel = np.nonzero(dom == pi)[0]
                new_groups.append(TriGroup(lname, g.material_path, g.tri[sel], g.tri_corner[sel], g.face_ids[sel]))
                made += 1
            ctx.report.count("layer_array_triangles", len(g.tri))
            continue
        for sid, sel in parts:
            if collision and sid is None:
                ctx.report.warn(f"{mesh_id}: material '{g.material}' has no surface; using ASPHALT")
            name = _material(ctx, g.material, sid, usd_mat, collision, decal)
            new_groups.append(TriGroup(name, g.material_path, g.tri[sel], g.tri_corner[sel], g.face_ids[sel]))
    md.groups = new_groups
    if "rcx_tint" in md.corner_primvars:
        # rcx2beamng: linear multiplier per corner. BeamNG reads a vertex colour as sRGB and turns it linear
        # (defaultMat.hlsl, toLinearColor), so it is stored encoded; half of it, the material doubles it back
        c = np.clip(np.asarray(md.corner_primvars["rcx_tint"], dtype=float)[:, :3] / 2.0, 0.0, 1.0)
        md.colors = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
        ctx.report.count("rcx_tinted_meshes", 1)
    return md


PLANAR_UV_TILE = 4.0   # m per texture repeat for meshes that ship no UVs


def _ensure_uvs(ctx: Ctx, mesh_id, mds):
    """Planar world-XY UVs for meshes without any (a collision ribbon has none; without UVs the texture
    collapses to one texel and the road renders as a flat colour)."""
    for md in mds:
        if md.uvs:
            continue
        ncorner = max((int(g.tri_corner.max()) + 1 for g in md.groups if len(g.tri_corner)), default=0)
        uv = np.zeros((ncorner, 2))
        for g in md.groups:
            uv[g.tri_corner.ravel()] = md.points[g.tri.ravel(), :2] / PLANAR_UV_TILE
        md.uvs["st"] = uv
        ctx.report.approx(f"mesh {mesh_id}", f"no UVs in the source; planar XY UVs, {PLANAR_UV_TILE:g} m per repeat")


# ── STJ meshes ───────────────────────────────────────────────────────────────

def _chunk_origin(ctx: Ctx, mesh):
    ch = mesh.get("chunk")
    if not ch:
        return None
    geo = ctx.doc.get("geometry") or {}
    for c in geo.get("chunks") or []:
        if c.get("id") == ch:
            return np.asarray(c.get("origin", [0, 0, 0]), dtype=float)
    tiles = geo.get("tiles") or {}
    if ch.startswith("tile_") and tiles:
        i, j = (int(v) for v in ch[5:].split("_"))
        o = tiles.get("origin", [0, 0, 0])
        return np.asarray([o[0] + i * tiles["size"], o[1] + j * tiles["size"], o[2] if len(o) > 2 else 0.0])
    return None


DECAL_LIFT = 0.015   # m a snapped decal sits above the surface (no polygon offset in BeamNG)


def _is_flat_decal(md, usd_mats) -> bool:
    """A mesh whose every material is alpha-tested and whose faces mostly point up: a road marking / decal."""
    if not md.groups:
        return False
    for g in md.groups:
        um = usd_mesh.material_for(usd_mats, g)
        if um is None or um.opacity_threshold <= 0:
            return False
    t = np.concatenate([g.tri for g in md.groups])
    p = md.points
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    return bool(ok.any() and np.mean(np.abs(n[ok, 2]) / ln[ok]) > 0.9)


def _ground_solids(ctx: Ctx, skip_id):
    """Opaque ground triangles of every visual / collision mesh of the STJ except `skip_id` (alpha-tested groups, which are
    foliage cards and fences, left out): what a decal mesh kept in a file of its own is dropped onto."""
    out = []
    for m in (ctx.doc.get("geometry") or {}).get("meshes") or []:
        roles = set(m.get("roles") or ["visual"])
        if m.get("id") == skip_id or not roles & {"visual", "collision"} or "decal" in roles or not m.get("uri"):
            continue
        path = ctx.track.uri(m["uri"])
        if path is None or not path.exists() or not core.is_usd(path):
            continue
        stage = usd_mesh.open_stage(path, ctx.track.usd_variant_selections)
        mats = usd_mesh.read_materials(stage)
        origin = _chunk_origin(ctx, m)
        for md in (usd_mesh.read_mesh(stage, q) for q in usd_mesh.iter_meshes(stage)):
            if not md or not md.groups:
                continue
            md.groups = [g for g in md.groups if not ((usd_mesh.material_for(mats, g) or None)
                         and usd_mesh.material_for(mats, g).opacity_threshold > 0)]
            if md.groups:
                if origin is not None:
                    md.points = md.points + origin
                out.append(md)
    return out


def snap_decals(ctx: Ctx, mds, usd_mats, mesh_id, ground=None) -> int:
    """Drop decal meshes onto the surface beneath them (the STJ keeps them at the source engine's offset, which floats
    5-15 cm above the road in BeamNG, and BeamNG has no depth bias to hide that). Each decal vertex moves to the highest
    solid surface within 1 m, plus DECAL_LIFT. `ground` = the solids of other meshes when the decals live in a mesh of
    their own (DR2 'decals'); else the flat alpha-tested meshes of this file are the decals. Returns vertices moved."""
    if ground is not None:
        decals = [md for md in mds if md.groups]
        solids = list(ground)
    else:
        decals = [md for md in mds if _is_flat_decal(md, usd_mats)]
        solids = [md for md in mds if md not in decals and not any(
            (usd_mesh.material_for(usd_mats, g) or None) and usd_mesh.material_for(usd_mats, g).opacity_threshold > 0
            for g in md.groups)]
    if not decals:
        return 0
    if not solids:
        return 0
    V = np.concatenate([md.points for md in decals])
    cell = 2.0
    ox, oy = V[:, 0].min() - cell, V[:, 1].min() - cell
    cells: dict = {}
    for i, (cx, cy) in enumerate(zip(((V[:, 0] - ox) // cell).astype(int), ((V[:, 1] - oy) // cell).astype(int))):
        cells.setdefault((int(cx), int(cy)), []).append(i)
    nx, ny = int((V[:, 0].max() - ox) // cell) + 2, int((V[:, 1].max() - oy) // cell) + 2
    occ = np.zeros((nx + 1, ny + 1), dtype=np.int64)
    for cx, cy in cells:
        occ[cx + 1, cy + 1] = 1
    sat = occ.cumsum(0).cumsum(1)       # summed-area table: does a triangle's box touch a cell holding decal vertices?
    best = np.full(len(V), np.nan)
    for md in solids:
        T = np.concatenate([g.tri for g in md.groups])
        P = md.points
        a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
        lo = np.minimum(np.minimum(a, b), c)
        hi = np.maximum(np.maximum(a, b), c)
        # keep triangles whose xy box reaches the decal area at all
        keep = (hi[:, 0] >= V[:, 0].min() - 1) & (lo[:, 0] <= V[:, 0].max() + 1) &                (hi[:, 1] >= V[:, 1].min() - 1) & (lo[:, 1] <= V[:, 1].max() + 1)
        gx0 = np.clip(((lo[:, 0] - ox) // cell).astype(np.int64), 0, nx - 1)
        gx1 = np.clip(((hi[:, 0] - ox) // cell).astype(np.int64), 0, nx - 1)
        gy0 = np.clip(((lo[:, 1] - oy) // cell).astype(np.int64), 0, ny - 1)
        gy1 = np.clip(((hi[:, 1] - oy) // cell).astype(np.int64), 0, ny - 1)
        hit = sat[gx1 + 1, gy1 + 1] - sat[gx0, gy1 + 1] - sat[gx1 + 1, gy0] + sat[gx0, gy0]
        keep &= hit > 0
        for k in np.nonzero(keep)[0]:
            x0, x1 = int((lo[k, 0] - ox) // cell), int((hi[k, 0] - ox) // cell)
            y0, y1 = int((lo[k, 1] - oy) // cell), int((hi[k, 1] - oy) // cell)
            idx = []
            for cx in range(x0, x1 + 1):
                for cy in range(y0, y1 + 1):
                    idx += cells.get((cx, cy), [])
            if not idx:
                continue
            q = V[idx]
            e1, e2 = b[k] - a[k], c[k] - a[k]
            den = e1[0] * e2[1] - e2[0] * e1[1]
            if abs(den) < 1e-12:
                continue
            u = ((q[:, 0] - a[k, 0]) * e2[1] - e2[0] * (q[:, 1] - a[k, 1])) / den
            v = (e1[0] * (q[:, 1] - a[k, 1]) - (q[:, 0] - a[k, 0]) * e1[1]) / den
            inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
            if not inside.any():
                continue
            z = a[k, 2] + u * e1[2] + v * e2[2]
            for j in np.nonzero(inside)[0]:
                gi = idx[j]
                d = abs(z[j] - V[gi, 2])
                if d < 1.0 and (np.isnan(best[gi]) or z[j] > best[gi]):
                    best[gi] = z[j]
    # vertices with no ground triangle under them (a ground tile edge, a gap, ground more than 1 m away) keep the height
    # offset of the nearest snapped vertex, so the decal follows the ground there instead of staying at the source height
    sel_all = ~np.isnan(best)
    zfinal = V[:, 2].copy()
    zfinal[sel_all] = best[sel_all] + DECAL_LIFT
    lost = int((~sel_all).sum())
    if lost and sel_all.any():
        from scipy.spatial import cKDTree
        tree = cKDTree(V[sel_all][:, :2])
        d, k = tree.query(V[~sel_all][:, :2], distance_upper_bound=8.0)
        okn = np.isfinite(d)
        src = np.nonzero(sel_all)[0][k[okn]]
        idx = np.nonzero(~sel_all)[0][okn]
        zfinal[idx] = V[idx, 2] + (zfinal[src] - V[src, 2])
    moved, off = 0, 0
    for md in decals:
        n = len(md.points)
        md.points = md.points.copy()
        md.points[:, 2] = zfinal[off:off + n]
        moved += int(sel_all[off:off + n].sum())
        off += n
    ctx.report.approx(f"mesh {mesh_id} decals", f"{len(decals)} decal meshes snapped onto the surface "
                      f"below ({moved} vertices, +{DECAL_LIFT * 100:.1f} cm; {lost} had no ground within 1 m and followed "
                      "their snapped neighbours): the source offset floats in BeamNG")
    return moved


def fix_collision_winding(ctx: Ctx, mds, mesh_id) -> int:
    """BeamNG collision triangles are one-sided: a face pointing down lets the car fall through. STJ spec 7.2: a collision
    prim with `doubleSided = true` is solid on both sides (RBR's collision mixes windings), so each near-horizontal face is
    turned up one by one and vertical faces stay as they are; flipping the whole mesh would make holes of the faces that
    already point up. A prim with `doubleSided = false` is never changed (the file says which side is solid). A prim that
    does not say (an older STJ) gets the old whole-mesh flip when its ground faces nearly all point down."""
    flipped, per_face = 0, 0
    for md in mds:
        if not md.groups or md.double_sided is False:
            continue
        p = md.points
        if md.double_sided:
            for g in md.groups:
                n = np.cross(p[g.tri[:, 1]] - p[g.tri[:, 0]], p[g.tri[:, 2]] - p[g.tri[:, 0]])
                ln = np.linalg.norm(n, axis=1)
                nz = np.divide(n[:, 2], ln, out=np.zeros(len(ln)), where=ln > 1e-12)
                flip = nz < -0.3
                if flip.any():
                    if md.normals is not None:      # stored normals follow the face they were drawn on
                        md.normals[np.unique(g.tri_corner[flip])] *= -1
                    g.tri = np.where(flip[:, None], g.tri[:, [0, 2, 1]], g.tri)
                    g.tri_corner = np.where(flip[:, None], g.tri_corner[:, [0, 2, 1]], g.tri_corner)
                    per_face += int(flip.sum())
            continue
        t = np.concatenate([g.tri for g in md.groups])
        n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
        a = np.linalg.norm(n, axis=1)
        tot = float(a.sum())
        if tot <= 0:
            continue
        flat = np.abs(n[:, 2]) > 0.5 * np.maximum(a, 1e-12)
        flat_area = float(a[flat].sum())
        mostly_down = flat_area > 0 and float(a[flat & (n[:, 2] > 0)].sum()) / flat_area < 0.1
        if (float(np.abs(n[:, 2]).sum()) / tot > 0.6 and float(a[n[:, 2] > 0].sum()) / tot < 0.2) or mostly_down:
            if md.normals is not None:
                md.normals = -md.normals
            for g in md.groups:
                g.tri = g.tri[:, [0, 2, 1]]
                g.tri_corner = g.tri_corner[:, [0, 2, 1]]
            flipped += len(t)
    if per_face:
        ctx.report.approx(f"mesh {mesh_id} collision winding", f"{per_face} ground triangles faced down in a doubleSided collision "
                          "mesh (both sides solid, STJ spec 7.2) and were turned up face by face (BeamNG collision is one-sided)")
    if flipped:
        ctx.report.approx(f"mesh {mesh_id} collision winding", f"{flipped} ground triangles faced down in the STJ (doubleSided not "
                          "declared) and the whole mesh was flipped up (BeamNG collision is one-sided: the car would fall through)")
    return flipped + per_face


def _split_marked(ctx: Ctx, stage, mds, mesh_id, origin=None):
    """STJ §7.2: in a file that is visual and collision at once only the prims carrying `stj:collision = true` (their own
    or an ancestor's) are collision surface. Returns (collision prims, visual-only prims, trunk cylinders), or None when
    the file marks nothing (older documents: every prim keeps colliding). Instances (usd form) of a prototype with
    `collision: trunk` get a cylinder of the prototype's `collision_radius` (§8.2)."""
    def marked(path):
        prim = stage.GetPrimAtPath(path)
        while prim and prim.IsValid() and not prim.IsPseudoRoot():
            attr = prim.GetAttribute("stj:collision")
            if attr and attr.Get() is True:
                return True
            prim = prim.GetParent()
        return False

    flags = [marked(md.prim_path) for md in mds]
    if not any(flags):
        return None
    solid = [md for md, f in zip(mds, flags) if f]
    visual_only = [md for md, f in zip(mds, flags) if not f]
    trunks = _instance_trunks(ctx, stage, visual_only, mesh_id, origin)
    ctx.report.map(f"mesh {mesh_id} collision", f"stj:collision (spec 7.2): {len(solid)} prims collide, {len(visual_only)} are "
                   f"visual only; {len(trunks)} trunk cylinders")
    return solid, visual_only, trunks


def _instance_trunks(ctx: Ctx, stage, mds, mesh_id, origin=None):
    """One cylinder per instance (under a `scenery.instances[].usd.prim` of this mesh file) whose prototype collides
    by its trunk: at the instance's own position, from the bottom to the top of its meshes."""
    from .scenery import _cylinder
    sc = ctx.doc.get("scenery") or {}
    protos = sc.get("prototypes") or {}
    parents = {}
    for inst in sc.get("instances") or []:
        ref = inst.get("usd") or {}
        proto = protos.get(inst.get("prototype")) or {}
        if ref.get("mesh_ref") == mesh_id and ref.get("prim") and proto.get("collision") == "trunk":
            parents[str(ref["prim"]).rstrip("/") + "/"] = proto
    if not parents:
        return []
    found = {}                                  # instance prim path -> (prototype, [meshes])
    for md in mds:
        for parent, proto in parents.items():
            if md.prim_path.startswith(parent):
                path = parent + md.prim_path[len(parent):].split("/")[0]
                found.setdefault(path, (proto, []))[1].append(md)
                break
    Usd, UsdGeom, *_ = usd_mesh._pxr()
    out = []
    for path, (proto, parts) in sorted(found.items()):
        prim = stage.GetPrimAtPath(path)
        m = usd_mesh._stage_to_stj(stage) @ usd_mesh._gf_to_np(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        x, y = float(m[0, 3]), float(m[1, 3])
        if origin is not None:
            x, y = x + float(origin[0]), y + float(origin[1])
        zlo = min(float(md.points[:, 2].min()) for md in parts)
        zhi = max(float(md.points[:, 2].max()) for md in parts)
        radius = proto.get("collision_radius")
        if not radius:
            radius = 0.3
            ctx.report.approx(f"mesh {mesh_id} trunks", "a trunk prototype has no collision_radius: 0.3 m used")
        t = _cylinder(float(radius), max(zhi - zlo, 0.5), "trunk", n=8)
        t.points = t.points + np.array([x, y, zlo])
        g0 = parts[0].groups[0]
        t.groups[0].material, t.groups[0].material_path = g0.material, g0.material_path
        out.append(t)
    return out


def _split_trees(ctx: Ctx, mds):
    """Trees baked into a visual + collision mesh (RCX instances, flattened) would catch the car on their branches. Tall,
    wide meshes (a crown, 6 m or more high and 1.5 m or more across) go to a visual-only shape without collision; the
    triangles are not changed. Each gets a trunk cylinder at its base as collision (`--foliage-collision trunk`, the
    default). Returns (rest, tree prims, trunk meshes)."""
    from .scenery import _cylinder
    rest, trees, trunks = [], [], []
    for md in mds:
        p = md.points
        if not 12 <= md.triangle_count <= 200 or not len(p):      # ground chunks are big meshes: never a tree
            rest.append(md)
            continue
        lo, hi = p.min(axis=0), p.max(axis=0)
        if hi[2] - lo[2] < 6.0 or not 1.5 <= max(hi[0] - lo[0], hi[1] - lo[1]) <= 20.0:
            rest.append(md)
            continue
        trees.append(md)
        t = _cylinder(0.3, min(float(hi[2] - lo[2]), 6.0), "trunk", n=8)
        t.points = t.points + np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        g0 = md.groups[0]
        t.groups[0].material, t.groups[0].material_path = g0.material, g0.material_path
        trunks.append(t)
    if trees:
        ctx.report.approx("tree collision", f"{len(trees)} trees in the stage mesh collide by a trunk cylinder only (0.3 m), not by their crowns "
                          "(--foliage-collision full keeps the whole mesh)")
    return rest, trees, trunks


_BAKED_OBJECT_PLATE = re.compile(r"^objecttextureplate", re.I)


def _drop_baked_vegetation(ctx: Ctx, mds) -> None:
    """RBR bakes its trees into the visual meshes ("object lanes") and lists them again as collision-only scenery
    prototypes. When the vegetation is replaced by BeamNG's own trees, the baked ones would stand beside them: drop the
    object-plate triangles that sit on a tree or bush instance (inside a canopy radius, about 0.3 x the tree's height, and the tree's height)."""
    sc = ctx.doc.get("scenery") or {}
    protos = sc.get("prototypes") or {}
    rows = []
    for inst in sc.get("instances") or []:
        p = protos.get(inst.get("prototype")) or {}
        if p.get("class") not in ("tree", "bush"):
            continue
        h = float(p.get("height") or (3.0 if p.get("class") == "bush" else 8.0))
        for t in inst.get("transforms") or []:
            k = float(t[4]) if len(t) > 4 and t[4] else 1.0
            rows.append((float(t[0]), float(t[1]), float(t[2]), min(8.0, max(3.0 if p.get("class") == "tree" else 2.0, 0.3 * h * k)), h * k))
    if not rows:
        return
    inst = np.array(rows)
    cell = 8.0
    grid: dict = {}
    for i, (x, y, *_r) in enumerate(inst):
        grid.setdefault((int(x // cell), int(y // cell)), []).append(i)
    dropped = 0
    for md in mds:
        for g in md.groups:
            if not _BAKED_OBJECT_PLATE.match(g.material or "") or not len(g.tri):
                continue
            c = md.points[g.tri].mean(axis=1)
            kill = np.zeros(len(c), dtype=bool)
            cx, cy = (c[:, 0] // cell).astype(np.int64), (c[:, 1] // cell).astype(np.int64)
            for (gx, gy), ids in grid.items():
                near = np.where((abs(cx - gx) <= 1) & (abs(cy - gy) <= 1))[0]
                if not len(near):
                    continue
                for i in ids:
                    x, y, z, r, h = inst[i]
                    d = np.hypot(c[near, 0] - x, c[near, 1] - y)
                    kill[near[(d <= r) & (c[near, 2] >= z - 1.0) & (c[near, 2] <= z + h + 2.0)]] = True
            if kill.any():
                keep = ~kill
                g.tri, g.tri_corner, g.face_ids = g.tri[keep], g.tri_corner[keep], g.face_ids[keep]
                dropped += int(kill.sum())
        md.groups = [g for g in md.groups if len(g.tri)]
    if dropped:
        ctx.report.count("baked_vegetation_triangles_dropped", dropped)
        ctx.report.approx("baked vegetation", f"{dropped} triangles of RBR's baked trees and bushes removed because "
                          "the vegetation is BeamNG's own (they would stand beside the vanilla ones)")


def _reduce_far(ctx: Ctx, mesh_id, mds):
    """--detail-distance / --far-mode: big visual tiles with no point within the distance of the reference line are 'far'
    and are kept, decimated (vertex clustering) or dropped. Small meshes (props, signs) are never touched."""
    o = ctx.opts
    if o.detail_distance <= 0 or o.far_mode == "keep":
        return mds
    line = ctx.track.base_ref or ctx.track.ref
    if line is None:
        ctx.report.warn("--detail-distance needs a reference line and the STJ has none: tiles keep full detail")
        return mds
    from .scenery import _RoadNear
    from ..source.decimate import decimate
    near = _RoadNear(line, float(o.detail_distance))
    if not near.ok:
        return mds
    out, far, dropped, tb, ta = [], 0, 0, 0, 0
    for md in mds:
        if md.triangle_count < 2000:
            out.append(md)
            continue
        pts = md.points[:: max(1, len(md.points) // 4000)]
        if near.near(pts[:, 0], pts[:, 1]).any():
            out.append(md)
            continue
        far += 1
        if o.far_mode == "drop":
            dropped += md.triangle_count
            continue
        b, a = decimate(md, float(o.far_ratio))
        tb, ta = tb + b, ta + a
        if md.groups:
            out.append(md)
    if far:
        ctx.report.approx(f"mesh {mesh_id} far tiles", f"{far} tile(s) beyond {o.detail_distance:g} m of the reference line "
                          + (f"dropped ({dropped} triangles)" if o.far_mode == "drop"
                             else f"decimated to ~{o.far_ratio:g} of their vertices ({tb} -> {ta} triangles)")
                          + " (--detail-distance / --far-mode)")
        ctx.report.count("far_tiles", far)
    return out


def _take_far_terrain(ctx: Ctx, stage, usd_mats, mds, m):
    """--far-terrain native: the prims the STJ declares as background terrain that a native terrain can replace
    (stj:background:kind = terrain, native_ok) leave the level meshes; terrain.py rasterises them into a TerrainBlock."""
    taken = []
    for md in mds:
        prim = stage.GetPrimAtPath(md.prim_path)
        info = {}
        while prim and prim.IsValid() and not info:      # the attributes sit on the prim or an ancestor (/Stage/Vista)
            info = {n[len("stj:background:"):]: prim.GetAttribute(n).Get() for n in prim.GetPropertyNames()
                    if n.startswith("stj:background:")}
            prim = prim.GetParent()
        if info.get("kind") == "terrain" and info.get("native_ok"):
            taken.append((md, info))
    if not taken:
        return mds
    ft = ctx.far_terrain or {"mds": [], "min_distance": None, "albedo": None}
    for md, info in taken:
        ft["mds"].append(md)
        if info.get("min_distance") is not None:
            ft["min_distance"] = min(ft["min_distance"] or 1e12, float(info["min_distance"]))
        if "st" in md.uvs and md.groups:
            g0 = md.groups[0]
            e = np.linalg.norm(md.points[g0.tri[:, 1]] - md.points[g0.tri[:, 0]], axis=1)
            uvc = md.uvs["st"]
            du = np.linalg.norm(uvc[g0.tri_corner[:, 1]] - uvc[g0.tri_corner[:, 0]], axis=1)
            ok = (e > 1e-3) & (du > 1e-9)
            if ok.any():
                ft.setdefault("tiles", []).append(float(np.median(e[ok] / du[ok])))     # metres per texture repeat
        um = usd_mats.get(md.groups[0].material) if md.groups else None
        if ft["albedo"] is None and um is not None and "base_color" in um.textures:
            ft["albedo"] = um.textures["base_color"].path
    ctx.far_terrain = ft
    ctx.report.approx(f"mesh {m['id']} background terrain", f"{len(taken)} prim(s) the STJ declares as terrain background "
                      "(native_ok) become one low-resolution BeamNG terrain (--far-terrain native)")
    return [md for md in mds if md not in [t[0] for t in taken]]


def _mix_two_layers(ctx: Ctx, stage, path, mesh_id):
    """Faces the STJ keeps as two unmixed layers become atlas pages (source/two_layer.py)."""
    work = tempfile.TemporaryDirectory(prefix="stj2beamng_mix_")
    done = two_layer.bake(stage, path.parent / "textures", Path(work.name), tag=str(mesh_id or ""))
    if done is None:
        work.cleanup()
        return
    ctx.temp_dirs.append(work)      # the textures are read when the materials are written
    if done["meshes"]:
        ctx.report.map(f"mesh {mesh_id} two-layer faces", f"{done['triangles']} triangles in {done['meshes']} meshes mixed "
                       f"into {done['pages']} atlas pages (the source's rules, on the stored sRGB values)")
    if done["skipped"]:
        ctx.report.warn(f"mesh {mesh_id}: {len(done['skipped'])} two-layer mesh(es) not mixed, they show one layer only "
                        f"(first: {done['skipped'][0]})")


_SKY_PRIM = re.compile(r"/(sky|sky_?dome|sky_?box)(/|$)", re.I)      # a whole path segment: "skyline" is not a sky


def build_meshes(ctx: Ctx):
    meshes = (ctx.doc.get("geometry") or {}).get("meshes") or []
    proto_refs = {}                                    # mesh id -> prim paths its placed prototypes use
    sc = ctx.doc.get("scenery") or {}
    # "placed" is a fact about the mesh file, so it is read from every layout: a prototype that only another layout
    # places (`with_mesh`, spec §3.5) is still a library entry, not level geometry of this one
    every = (ctx.track.full_doc or ctx.doc).get("scenery") or {}
    placed = {i.get("prototype") for i in every.get("instances") or []}
    placed |= {e.get("prototype") for l in every.get("scatter") or [] for e in l.get("prototypes") or []}
    for pid, p in (sc.get("prototypes") or {}).items():
        ref = p.get("mesh") or {}
        # a prototype nothing places is not a library entry: its prims are baked scenery (RBR "object lanes") and stay level geometry
        if ref.get("mesh_ref") and pid in placed:
            proto_refs.setdefault(ref["mesh_ref"], set()).add(str(ref.get("prim") or ref.get("node") or ""))
    # rcx2beamng: the instance sets are placed by the scenery stage, so their prims are not level geometry either
    for inst in every.get("instances") or []:
        ref = inst.get("usd") or {}
        if ref.get("mesh_ref") and ref.get("prim") and ctx.opts.instances_as_scenery:
            proto_refs.setdefault(ref["mesh_ref"], set()).add(str(ref["prim"]))
    for m in meshes:
        roles = set(m.get("roles") or ["visual"])
        uri = m.get("uri", "")
        path = ctx.track.uri(uri) if uri else None
        if path is None or not path.exists():
            ctx.report.warn(f"mesh {m.get('id')}: file not found ({uri})")
            continue
        if not core.is_usd(path):
            ctx.report.drop(f"mesh {m['id']}", f"{path.suffix} meshes are not read yet (USD only)")
            continue
        if roles == {"lod"}:
            ctx.report.drop(f"mesh {m['id']}", "separate LOD meshes not merged into the shape yet")
            continue
        if not ctx.opts.sky_meshes and re.search(r"sky_?dome|skybox|(^|_)clouds?($|_)", str(m.get("id")), re.I):
            ctx.report.drop(f"mesh {m['id']}", "sky / cloud dome of the source: BeamNG draws its own sky (--sky-meshes keeps it)")
            continue
        stage = usd_mesh.open_stage(path, ctx.track.usd_variant_selections)
        _mix_two_layers(ctx, stage, path, m.get("id"))
        usd_mats = usd_mesh.read_materials(stage)
        mds = [md for md in (usd_mesh.read_mesh(stage, p) for p in usd_mesh.iter_meshes(stage)) if md and md.groups]
        if not ctx.opts.sky_meshes:
            # a sky inside a level mesh file (RCX: /track/sky/dome) would hide BeamNG's sky and block its sun
            sky = [md for md in mds if _SKY_PRIM.search(md.prim_path)]
            if sky:
                ctx.report.drop(f"mesh {m['id']} sky", f"{len(sky)} sky prim(s) skipped (first: {sky[0].prim_path}): "
                                "BeamNG draws its own sky and its sun lights the level (--sky-meshes keeps them)")
                mds = [md for md in mds if md not in sky]
        drop_all = ctx.opts.water_meshes == "drop"
        wp = ([str(((b.get("mesh") or {}).get("prim")) or "") for b in ((ctx.doc.get("water") or {}).get("bodies") or [])]
              if drop_all else ctx.sea_prims)
        wd = [md for md in mds if any(x and (md.prim_path == x or md.prim_path.startswith(x.rstrip("/") + "/")) for x in wp)]
        if wd:
            ctx.report.drop(f"mesh {m['id']} water", f"{len(wd)} water body mesh(es) not exported "
                            + ("(--water-meshes drop)" if drop_all else "(the BeamNG sea takes their place)"))
            mds = [md for md in mds if md not in wd]
            if not mds:
                continue
        if (ctx.doc.get("scenery") or {}).get("scatter"):
            # the creator's merged grass-patch preview mesh (/Stage/GroundCover/*: millions of untextured triangles, some
            # of them 100 m long) duplicates what the scatter layers already plant; drawn as geometry it shows as grey spikes
            gc = [md for md in mds if md.prim_path.startswith("/Stage/GroundCover")]
            if gc:
                ctx.report.drop(f"mesh {m['id']} grass patches", f"{len(gc)} preview prim(s) under /Stage/GroundCover skipped (scatter layers plant the grass)")
                mds = [md for md in mds if md not in gc]
        if not mds:
            ctx.report.warn(f"mesh {m['id']}: no mesh prims in {path.name}")
            continue
        used = proto_refs.get(m.get("id"))
        if used is not None:
            # a prototype library (every prop's mesh at the origin) is placed by scenery instances, not as a level mesh;
            # prims no prototype uses (a mesh that also carries baked scenery, a sky dome, buildings) still are level geometry
            rest = [md for md in mds if not any(u and (md.prim_path == u or md.prim_path.startswith(u.rstrip("/") + "/")) for u in used)]
            if not rest or "visual" not in roles:
                ctx.report.map(f"mesh {m.get('id')}", "prototype library: used through scenery prototypes, not placed as a mesh")
                continue
            ctx.report.map(f"mesh {m.get('id')}", f"{len(mds) - len(rest)} prims go to scenery prototypes; {len(rest)} other prims placed as a mesh")
            mds = rest
        origin = _chunk_origin(ctx, m)
        if origin is not None:
            for md in mds:
                md.points = md.points + origin
        if ctx.opts.far_terrain == "native" and "visual" in roles and "collision" not in roles:
            mds = _take_far_terrain(ctx, stage, usd_mats, mds, m)
            if not mds:
                continue
        collision = "collision" in roles
        visual = "visual" in roles or "decal" in roles     # decal meshes (tyre marks, dirt, paint on the ground) are drawn, never collided
        for md in mds:
            if len(md.points):
                zmin = float(md.points[:, 2].min())
                ctx.mesh_zmin = zmin if ctx.mesh_zmin is None else min(ctx.mesh_zmin, zmin)
            if visual:
                ctx.visual_ground_tris += md.triangle_count
                if ctx.opts.far_terrain == "native" and not collision and "decal" not in roles and md.triangle_count >= 2000:
                    ctx.far_cover.append(md.points[:, :2].astype(np.float32))     # footprint of the detailed ground
        if visual and not collision and ctx.opts.source("vegetation") == "vanilla":
            _drop_baked_vegetation(ctx, mds)
        if visual and not collision and "collision" not in roles and "decal" not in roles:
            mds = _reduce_far(ctx, m["id"], mds)
        if visual and not collision:
            only_decal = "decal" in roles and "visual" not in roles
            snap_decals(ctx, mds, usd_mats, m["id"], ground=_ground_solids(ctx, m["id"]) if only_decal else None)
        # with `--foliage-collision trunk` the tree crowns go to their own visual-only shape (the triangles are not changed, only
        # which shape holds them) and the rest keeps "Visible Mesh Final" collision; a tiny collision shape holds a trunk per tree
        tree_parts = None
        marked = _split_marked(ctx, stage, mds, m.get("id"), origin) if collision and visual else None
        if marked is not None:           # the STJ says what collides: no guessing which meshes are trees
            mds, loose, trunks = marked
            if loose:
                tree_parts = (loose, trunks)
        elif collision and visual and ctx.opts.foliage_collision == "trunk":
            mds, tree_vis, trunks = _split_trees(ctx, mds)
            if tree_vis:
                tree_parts = (tree_vis, trunks)
        if collision:                    # after the split: a prim only drawn (a sky dome) must not set how deep the floor goes
            for md in mds:
                if len(md.points):
                    zmin = float(md.points[:, 2].min())
                    ctx.solid_zmin = zmin if ctx.solid_zmin is None else min(ctx.solid_zmin, zmin)
        if collision and not visual:
            fix_collision_winding(ctx, mds, m["id"])
        for md in mds:
            _assign(ctx, m["id"], md, usd_mats, collision, role_decal="decal" in roles and "visual" not in roles)
        if tree_parts:
            for md in tree_parts[0]:
                _assign(ctx, m["id"], md, usd_mats, False)
            for md in tree_parts[1]:
                _assign(ctx, m["id"], md, usd_mats, True)
        rel = f"art/shapes/stj/{shapes.node_name(m['id'])}.dae"
        dae = ctx.level.track(ctx.level.path(rel))
        if visual:
            # rcx2beamng: a drawn-only mesh with a face stored once per side (banners) flickers where BeamNG already
            # draws both sides: keep one. A mesh that also collides keeps both, BeamNG collision is one-sided.
            one_copy = None if collision else (lambda name: bool(ctx.mats.defs.get(name, {}).get("doubleSided")))
            shapes.write_shape(dae, visual=mds, one_copy=one_copy, one_sided=ctx.mats.one_sided)
            ctype = "Visible Mesh Final" if collision else "None"
        elif ctx.opts.visible_collision:
            _ensure_uvs(ctx, m['id'], mds)
            shapes.write_shape(dae, visual=mds, collision=mds)
            ctype = "Collision Mesh"
            ctx.report.approx(f"mesh {m['id']}", "collision-only mesh also rendered (--visible-collision); STJ treats it as invisible")
        else:
            shapes.write_shape(dae, collision=mds)
            ctype = "Collision Mesh"
        ctx.level.add(G_TRACK, {"class": "TSStatic", "name": ctx.name(m["id"]), "shapeName": ctx.level.vpath(rel),
                                "position": [0, 0, 0], "rotationMatrix": IDENTITY, "scale": [1, 1, 1],
                                "collisionType": ctype, "decalType": ctype, "prebuildCollisionData": collision})
        tris = sum(md.triangle_count for md in mds)
        ctx.report.count("mesh_triangles", tris)
        ctx.report.map(f"mesh {m['id']}", f"{len(mds)} prims, {tris} triangles → {rel} ({ctype})")
        ctx.has_collision_mesh |= collision
        if tree_parts:
            names = ("visual_only", "trunks") if marked is not None else ("crowns", "trunks")
            for suffix, kind, parts, ct in ((names[0], "visual", tree_parts[0], "None"), (names[1], "collision", tree_parts[1], "Collision Mesh")):
                if not parts:
                    continue
                nm = f"{m['id']}_{suffix}"
                trel = f"art/shapes/stj/{shapes.node_name(nm)}.dae"
                tdae = ctx.level.track(ctx.level.path(trel))
                if kind == "visual":
                    shapes.write_shape(tdae, visual=parts)
                else:
                    _ensure_uvs(ctx, nm, parts)
                    shapes.write_shape(tdae, collision=parts)
                ctx.level.add(G_TRACK, {"class": "TSStatic", "name": ctx.name(nm), "shapeName": ctx.level.vpath(trel),
                                        "position": [0, 0, 0], "rotationMatrix": IDENTITY, "scale": [1, 1, 1],
                                        "collisionType": ct, "decalType": ct, "prebuildCollisionData": kind == "collision"})
                ctx.report.map(f"mesh {nm}", f"{sum(x.triangle_count for x in parts)} triangles → {trel} ({ct})")


# ── ribbon for centerline-only tracks ───────────────────────────────────────

def build_ribbon_shape(ctx: Ctx):
    if ctx.has_collision_mesh or not ctx.opts.ribbon_when_no_mesh:
        return
    md = build_ribbon(ctx.track.base_doc, ctx.track.base_ref)
    if md is None:
        return
    for g in md.groups:
        sid = ctx.surf.substitute(g.material)
        g.material = _material(ctx, f"road_{sid}", sid, None, collision=True)
    rel = "art/shapes/stj/road_ribbon.dae"
    dae = ctx.level.track(ctx.level.path(rel))
    shapes.write_shape(dae, visual=[md])
    ctx.level.add(G_TRACK, {"class": "TSStatic", "name": ctx.name("road_ribbon"), "shapeName": ctx.level.vpath(rel),
                            "position": [0, 0, 0], "rotationMatrix": IDENTITY, "scale": [1, 1, 1],
                            "collisionType": "Visible Mesh Final", "decalType": "Visible Mesh Final",
                            "prebuildCollisionData": True})
    ctx.has_collision_mesh = True
    ctx.report.map("surfaces.bands", f"road ribbon {md.triangle_count} triangles, {len(md.groups)} surfaces → {rel}")


# ── AI navgraph ──────────────────────────────────────────────────────────────

def build_ai_road(ctx: Ctx, step: float = 8.0):
    line = ctx.track.ref
    if not ctx.opts.ai_roads or line is None:
        return
    n = max(2, int(math.ceil(line.length / step)))
    ss = [line.length * i / n for i in range(n if line.closed else n + 1)]
    nodes = []
    for s in ss:
        x, y, z = line.point(s)
        hw = core.half_widths(ctx.doc, s) or (4.0, 4.0)
        # nodes on the centre of the drivable width (t = (left − right) / 2)
        t = 0.5 * (hw[0] - hw[1])
        if abs(t) > 1e-6:
            x, y, z = line.point(s, t)
        nodes.append([round(x, 3), round(y, 3), round(z + 0.05, 3), round(hw[0] + hw[1], 2)])
    ctx.level.add(G_AI, {"class": "DecalRoad", "name": ctx.name("ai_line"), "position": nodes[0][:3],
                         "material": vanilla.DECAL_INVISIBLE, "drivability": 1, "oneWay": True,
                         "looped": bool(line.closed), "improvedSpline": True, "overObjects": True,
                         "textureLength": 5, "renderPriority": 10, "gatedRoad": True, "nodes": nodes})
    ctx.report.map("reference line", f"AI DecalRoad with {len(nodes)} nodes ({'looped' if line.closed else 'open'})")
    if (ctx.doc.get("race") or {}).get("racing_lines"):
        ctx.report.drop("race.racing_lines", "BeamNG AI follows its navgraph; racing lines are not a level format (spec §14.5)")


def build_boundary_walls(ctx: Ctx, step: float = 6.0, height: float = 7.0):
    """Invisible two-sided collision walls on both sides of the stage, `boundary_distance` m beyond the road edge.
    The STJ has no track-limit data, so a generated boundary stops the car leaving the stage."""
    line = ctx.track.ref
    mode = ctx.opts.boundary_walls
    if line is None or mode == "never":
        return
    if mode == "auto" and ((ctx.doc.get("scenery") or {}).get("prototypes") or {}):
        return                                   # the STJ ships its own props / barriers
    n = max(2, int(math.ceil(line.length / step)))
    ss = [line.length * i / n for i in range(n if line.closed else n + 1)]
    # the road centre sampled finely: a wall vertex must stay clear of it (the inner side of a tight bend would
    # otherwise cross the road)
    nl = max(2, int(math.ceil(line.length / 3.0)))
    L = np.array([line.point(line.length * i / nl)[:2] for i in range(nl + 1)])

    def clear(x, y, need):
        return float(np.min(np.hypot(L[:, 0] - x, L[:, 1] - y))) >= need

    pts, tris = [], []
    cut = dropped = 0
    for side in (+1, -1):
        base = len(pts)
        ok, edges = [], []
        for s in ss:
            hw = core.half_widths(ctx.doc, s) or (4.0, 4.0)
            edge = hw[0] if side > 0 else hw[1]
            far = ctx.opts.boundary_distance
            for frac in (1.0, 0.75, 0.55, 0.4, 0.25, 0.1, 0.0):
                off = edge + 2.0 + frac * max(far - 2.0, 0.0) if frac > 0 else edge + 2.0
                x, y, z = line.point(s, side * off if side > 0 else -off)
                if clear(x, y, edge + 1.5):
                    break
            else:
                frac = -1.0                      # no clear spot (a hairpin: the other leg is too close): no wall here
            ok.append(frac >= 0.0)
            edges.append(edge)
            if 0.0 <= frac < 1.0:
                cut += 1
            pts += [[x, y, z - 2.0], [x, y, z + height]]
        m = len(ss)
        for i in range(m if line.closed else m - 1):
            j = (i + 1) % m
            if not (ok[i] and ok[j]):
                dropped += 1
                continue
            mx = 0.5 * (pts[base + 2 * i][0] + pts[base + 2 * j][0])
            my = 0.5 * (pts[base + 2 * i][1] + pts[base + 2 * j][1])
            if not clear(mx, my, max(edges[i], edges[j]) + 1.0):         # a segment that cuts across the road between two clear vertices
                dropped += 1
                continue
            a0, a1, b0, b1 = base + 2 * i, base + 2 * i + 1, base + 2 * j, base + 2 * j + 1
            tris += [[a0, b0, b1], [a0, b1, a1], [a0, b1, b0], [a0, a1, b1]]      # both faces
    tri = np.asarray(tris, dtype=np.int64)
    name = ctx.name("boundary_wall")
    ctx.mats.add(name, base_color=(0.5, 0.5, 0.5, 1.0))
    md = usd_mesh.MeshData(name="boundary", prim_path="", points=np.asarray(pts, dtype=float),
                           groups=[TriGroup(name, "", tri, tri.copy(), np.arange(len(tri)))])
    rel = "art/shapes/stj/boundary_walls.dae"
    dae = ctx.level.track(ctx.level.path(rel))
    shapes.write_shape(dae, visual=(), collision=[md])
    ctx.level.add(G_TRACK, {"class": "TSStatic", "name": ctx.name("boundary_walls"), "shapeName": ctx.level.vpath(rel),
                            "position": [0, 0, 0], "rotationMatrix": IDENTITY, "scale": [1, 1, 1],
                            "collisionType": "Collision Mesh", "decalType": "None", "prebuildCollisionData": True})
    ctx.report.approx("boundary walls", f"the STJ has no track limits: invisible collision walls {ctx.opts.boundary_distance:g} m "
                      f"beyond each road edge ({len(tri) // 4} segments; {cut} vertices pulled in and {dropped} segments left out where a bend left no room) "
                      "keep the car on the stage")


def build(ctx: Ctx):
    build_meshes(ctx)
    build_boundary_walls(ctx)
    build_ribbon_shape(ctx)
    build_ai_road(ctx)
