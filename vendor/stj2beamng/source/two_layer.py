"""Mix two-layer faces into atlas pages when the level is built.

An STJ keeps the source's materials unmixed (spec 7.7); BeamNG cannot draw colour A, colour B and a per-corner weight
in one material (docs/BEAMNG_CAPABILITIES.md), so the mix is made here, as the last step. Read today: the Rally
Championship Xtreme form, a material with `customData x_rcx {shader: "... mode <m>", page_a, page_b}`, textures
`textures/A_TXnnnn.png`, and faceVarying `st` (layer A, or B when there is no A), `stj_st_b` and `stj_weight`.

The stage is changed in its session layer only (the files on disk are untouched): each such mesh gets new `st` into an
atlas page and a plain UsdPreviewSurface material, so everything after this reads an ordinary textured mesh.

The mix is the game's, on the stored (sRGB encoded) values, with w = weight x alpha of B and aA = alpha of A:
  alpha  alpha = w + aA(1-w); colour = (B w + A aA (1-w)) / alpha
  add    alpha = w + aA(1-w); colour = (B w + A aA) / alpha
  gloss  alpha = aA;          colour = A (1 - B w)
  fade   (no A) alpha = w;    colour = B
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..beamng import images

ATLAS, GUTTER = 1024, 2
ROOT = "/_stj2beamng_mix"


def corner_mix(values, n):
    """Four corner values over an n x n grid, corners 0, 1, 2, 3 at (0,0), (1,0), (0,1), (1,1): linear inside each of
    the two triangles (0, 1, 2) and (3, 2, 1)."""
    t = (np.arange(n) + 0.5) / n
    s, r = np.meshgrid(t, t)
    v = np.asarray(values, float)
    if v.ndim == 1:
        v = v[:, None]
    s, r = s[..., None], r[..., None]
    return np.where(s + r <= 1.0, v[0] + s * (v[1] - v[0]) + r * (v[2] - v[0]),
                    v[3] + (1 - s) * (v[2] - v[3]) + (1 - r) * (v[1] - v[3]))


def sample(img, corners, n, real=4):
    """An n x n bilinear picture of the part of a page spanned by four corners (page pixels, y down). Corners inside the
    page stay inside their own rectangle (a tile must not bleed into its neighbour); others repeat the page. `real` =
    how many of the corners come from the mesh (3 for a lone triangle: the fourth is extrapolated)."""
    h, w = img.shape[:2]
    xy = corner_mix(corners, n) - 0.5
    x, y = xy[..., 0], xy[..., 1]
    c = np.asarray(corners, float)[:real]
    lo, hi = c.min(axis=0), c.max(axis=0)
    inside = bool((lo >= -0.01).all() and hi[0] <= w + 0.01 and hi[1] <= h + 0.01)
    if inside:
        x = np.clip(np.clip(x, lo[0], max(lo[0], min(w - 1, hi[0] - 0.5))), 0, w - 1)
        y = np.clip(np.clip(y, lo[1], max(lo[1], min(h - 1, hi[1] - 0.5))), 0, h - 1)
    fx, fy = (x - np.floor(x))[..., None], (y - np.floor(y))[..., None]
    x0, y0 = np.floor(x).astype(int) % w, np.floor(y).astype(int) % h
    x1 = np.minimum(x0 + 1, w - 1) if inside else (x0 + 1) % w
    y1 = np.minimum(y0 + 1, h - 1) if inside else (y0 + 1) % h
    return (img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy)
            + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy)


def compose(a, b, weight, mode):
    """The mixed RGBA picture. a, b: (n, n, 4) in 0..1 (a may be None), weight: (n, n, 1) in 0..1."""
    wb = weight * b[..., 3:]
    colour = b[..., :3]
    if a is None:
        return np.clip(np.dstack([colour, wb]), 0.0, 1.0)
    aa = a[..., 3:]
    if mode == "gloss":
        alpha, rgb = aa, a[..., :3] * (1 - colour * wb)
    else:
        alpha = wb + aa * (1 - wb)
        over = colour * wb + a[..., :3] * aa * (1 if mode == "add" else 1 - wb)
        rgb = np.where(alpha > 1e-6, over / np.maximum(alpha, 1e-6), a[..., :3])
    return np.clip(np.dstack([rgb, alpha]), 0.0, 1.0)


class _Atlas:
    def __init__(self, tag):
        self.tag = tag
        self.done = {}
        self.sheets = {}                   # tile size -> [RGBA uint8 pages]
        self.used = {}

    def add(self, key, n, make):
        """(page name, (u0, v0, u1, v1) with v down) of the cell for `key`, composed by make() on first use."""
        if key not in self.done:
            cell = n + 2 * GUTTER
            side = ATLAS // cell
            k = self.used.get(n, 0)
            self.used[n] = k + 1
            sheet, k = divmod(k, side * side)
            pages = self.sheets.setdefault(n, [])
            if sheet == len(pages):
                pages.append(np.zeros((ATLAS, ATLAS, 4), np.uint8))
            x, y = (k % side) * cell, (k // side) * cell
            tile = np.rint(make() * 255.0).astype(np.uint8)
            pages[sheet][y:y + cell, x:x + cell] = np.pad(tile, ((GUTTER, GUTTER), (GUTTER, GUTTER), (0, 0)), "edge")
            u0, v0 = (x + GUTTER) / ATLAS, (y + GUTTER) / ATLAS
            self.done[key] = (self.name(n, sheet), (u0, v0, u0 + n / ATLAS, v0 + n / ATLAS))
        return self.done[key]

    def name(self, n, sheet):
        return f"blend_{self.tag}{n}_{sheet:02d}"

    def save(self, folder: Path):
        out = {}
        for n, pages in self.sheets.items():
            for k, page in enumerate(pages):
                out[self.name(n, k)] = folder / f"{self.name(n, k)}.png"
                images.save_png(out[self.name(n, k)], page)
        return out


def quads(corners):
    """Group a mesh's triangles into the quads they were cut from. `corners`: per triangle, three hashable corner
    keys. Yields (triangle indices, [(triangle, corner) of quad corners 0, 1, 2, 3 or None for a missing 3])."""
    i, n = 0, len(corners)
    while i < n:
        a = corners[i]
        if i + 1 < n:
            b = corners[i + 1]
            lone_a = [k for k in range(3) if a[k] not in b]
            lone_b = [k for k in range(3) if b[k] not in a]
            if len(lone_a) == 1 and len(lone_b) == 1 and len(set(a)) == 3 and len(set(b)) == 3:
                p = lone_a[0]
                yield (i, i + 1), [(i, p), (i, (p + 1) % 3), (i, (p + 2) % 3), (i + 1, lone_b[0])]
                i += 2
                continue
        yield (i,), [(i, 0), (i, 1), (i, 2), None]
        i += 1


def _material_info(mat):
    d = mat.GetPrim().GetCustomDataByKey("x_rcx") if mat else None
    if not d or "page_b" not in d or "mode" not in str(d.get("shader", "")):
        return None
    mode = str(d["shader"]).split()[-1]
    return (int(d.get("page_a", -1)), int(d["page_b"]), mode)


def bake(stage, texture_dir: Path, out_dir: Path, tag: str = ""):
    """Mix every two-layer mesh of `stage` (read from `texture_dir`, atlas pages written to `out_dir`). Returns
    {"meshes", "triangles", "pages", "skipped": [reason, ...]}, or None when the stage has no such mesh."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    found = []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            info = _material_info(mat)
            if info:
                # rcx2beamng: strength of a layer the STJ marks as a baked shadow (1 = as the source, 0 = without it)
                knob = mat.GetInput("stj_baked_strength") or mat.GetInput("x_rcx_baked_strength")
                value = knob.Get() if knob else None
                found.append((prim, mat, info, 1.0 if value is None else float(value)))
    if not found:
        return None

    tag = re.sub(r"[^A-Za-z0-9]", "", tag)
    atlas = _Atlas(f"{tag}_" if tag else "")
    textures = {}

    def texture(page):
        if page not in textures:
            p = Path(texture_dir) / f"A_TX{page:04d}.png"
            a = images.load_image(p) if p.is_file() else None
            if a is not None and a.shape[2] == 3:
                a = np.dstack([a, np.ones(a.shape[:2])])
            textures[page] = a
        return textures[page]

    skipped, work, triangles = [], [], 0
    for prim, mat, (page_a, page_b, mode), strength in found:
        mesh = UsdGeom.Mesh(prim)
        pv = UsdGeom.PrimvarsAPI(prim)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get() or [])
        index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get() or [])
        streams = []
        for name in ("st", "stj_st_b", "stj_weight"):
            var = pv.GetPrimvar(name)
            vals = var.ComputeFlattened() if var and var.HasValue() else None
            ok = vals is not None and var.GetInterpolation() == UsdGeom.Tokens.faceVarying and len(vals) == len(index)
            streams.append(np.asarray(vals, float) if ok else None)
        ta = texture(page_a) if page_a >= 0 else None
        tb = texture(page_b)
        if tb is None or (page_a >= 0 and ta is None):
            skipped.append(f"{prim.GetPath()}: texture page missing")
            continue
        if any(s is None for s in streams) or not len(counts) or not (counts == 3).all():
            skipped.append(f"{prim.GetPath()}: needs triangles with faceVarying st, stj_st_b and stj_weight")
            continue
        ua, ub, wg = streams
        ua, ub, wg = ua.reshape(-1, 3, 2), ub.reshape(-1, 3, 2), wg.reshape(-1, 3)
        tri = index.reshape(-1, 3)
        keys = [[(int(tri[t, k]), *np.round(ua[t, k], 5), *np.round(ub[t, k], 5), round(float(wg[t, k]), 4))
                 for k in range(3)] for t in range(len(tri))]
        new_uv = np.zeros((len(tri), 3, 2))
        page_of = {}
        for tris, corners in quads(keys):
            def four(values):
                c = [values[q[0], q[1]] for q in corners[:3]]
                c.append(values[corners[3][0], corners[3][1]] if corners[3] else c[1] + c[2] - c[0])
                return np.array(c, float)

            qa, qb, qw = four(ua), four(ub), four(wg)
            real = 4 if corners[3] else 3
            plain = strength == 0.0 and ta is not None      # rcx2beamng: layer A alone
            qw = qw * (0.0 if plain else strength)
            layers = [(ta, qa)] if ta is not None else []
            if not plain:
                layers.append((tb, qb))
            pixels = []                     # per layer: corner positions in page pixels, y down
            for img, uv in layers:
                h, w = img.shape[:2]
                pixels.append(np.stack([uv[:, 0] * w, (1.0 - uv[:, 1]) * h], axis=1))
            span = max(float(np.ptp(p[:real], axis=0).max()) for p in pixels)
            n = 256 if span > 192 else 128 if span > 80 else 64
            key = (page_a, -1 if plain else page_b, mode, n, real,
                   tuple(np.round(np.concatenate(pixels), 2).ravel()), tuple(np.round(qw, 4)))

            def make(pixels=pixels, layers=layers, qw=qw, n=n, real=real):
                pics = [sample(img, px, n, real) for (img, _), px in zip(layers, pixels)]
                weight = np.clip(corner_mix(qw, n), 0.0, 1.0)
                return compose(pics[0] if ta is not None else None, pics[-1], weight, mode)

            sheet, (u0, v0, u1, v1) = atlas.add(key, n, make)
            cell = [(u0, v0), (u1, v0), (u0, v1), (u1, v1)]
            for slot, q in enumerate(corners):
                if q:
                    new_uv[q[0], q[1]] = (cell[slot][0], 1.0 - cell[slot][1])
            # the second triangle's shared corners are the quad's corners 1 and 2
            if len(tris) == 2:
                t0, t1 = tris
                for k in range(3):
                    if keys[t1][k] in keys[t0]:
                        new_uv[t1, k] = new_uv[t0, keys[t0].index(keys[t1][k])]
            for t in tris:
                page_of[t] = sheet
        triangles += len(tri)
        work.append((prim, mat, new_uv, [page_of[t] for t in range(len(tri))]))
    if not work:
        return {"meshes": 0, "triangles": 0, "pages": 0, "skipped": skipped}

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = atlas.save(out_dir)

    stage.SetEditTarget(Usd.EditTarget(stage.GetSessionLayer()))
    UsdGeom.Scope.Define(stage, ROOT)
    made = {}

    def material(sheet, source):
        if sheet not in made:
            mat = UsdShade.Material.Define(stage, f"{ROOT}/{sheet}")
            for k, v in (source.GetPrim().GetCustomData() or {}).items():
                if k != "x_rcx":
                    mat.GetPrim().SetCustomDataByKey(k, v)
            reader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/st")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            tex = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/tex")
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(files[sheet].resolve().as_posix()))
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            pbr = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/pbr")
            pbr.CreateIdAttr("UsdPreviewSurface")
            pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.CreateOutput("a", Sdf.ValueTypeNames.Float))
            pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.5)
            pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
            pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput("surface", Sdf.ValueTypeNames.Token))
            made[sheet] = mat
        return made[sheet]

    for prim, source, new_uv, sheets in work:
        if prim.IsInstanceProxy():
            continue
        target = stage.OverridePrim(prim.GetPath())
        var = UsdGeom.PrimvarsAPI(target).GetPrimvar("st")
        if var.IsIndexed():
            var.BlockIndices()
        var.Set(Vt.Vec2fArray([tuple(map(float, uv)) for uv in new_uv.reshape(-1, 2)]))
        api = UsdShade.MaterialBindingAPI.Apply(target)
        names = sorted(set(sheets))
        if len(names) == 1:
            api.Bind(material(names[0], source))
        else:
            for sheet in names:
                faces = Vt.IntArray([i for i, s in enumerate(sheets) if s == sheet])
                subset = api.CreateMaterialBindSubset(sheet, faces)
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material(sheet, source))
    return {"meshes": len(work), "triangles": triangles, "pages": len(files), "skipped": skipped}
