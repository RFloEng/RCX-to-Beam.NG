"""Two-layer terrain without mixing: each face shows ONE of the game's own pictures, as it is.

BeamNG cannot draw RCX's two layers with a weight per corner, so keeping the mix means baking one picture per
combination of faces: thousands of tiles, about 1 GB on a long stage once upscaled. For the versions with improved
textures the mix is given up instead: every face takes the layer that shows MOST of it in the game, on the game's own
texture page and coordinates, so the few small pages are reused everywhere. What is lost: soft transitions between
surfaces become face-by-face edges, and the weaker layer of each face is not seen.
"""
import json

import numpy as np
from PIL import Image


def _alpha_at(page, uv):
    """Alpha (0..1) of an RGBA page at (n, 2) USD texture coordinates (v up), nearest texel, repeating."""
    h, w = page.shape[:2]
    x = np.floor(uv[:, 0] * w).astype(int) % w
    y = np.floor((1.0 - uv[:, 1]) * h).astype(int) % h
    return page[y, x]


def _inside(n=4):
    """Barycentric weights of points spread over a triangle."""
    out = [((i + 1 / 3) / n, (j + 1 / 3) / n) for i in range(n) for j in range(n - i)]
    out += [((i + 2 / 3) / n, (j + 2 / 3) / n) for i in range(n) for j in range(n - i - 1)]
    return np.array([(1 - a - b, a, b) for a, b in out])


BARY = _inside()


def b_dominates(alpha_a, alpha_b, ua, ub, weight, tris):
    """True when layer B shows more of these triangles than layer A. A shows aA(1-w), B shows w with w = weight x
    alpha of B, so a face where A is see-through and B is not also goes to B (no holes)."""
    show_a = show_b = 0.0
    for t in tris:
        w = BARY @ weight[t] * _alpha_at(alpha_b, BARY @ ub[t])
        show_b += float(w.sum())
        show_a += float((_alpha_at(alpha_a, BARY @ ua[t]) * (1 - w)).sum())
    return show_b > show_a


def single_layer(usda) -> tuple:
    """Rebind every two-layer mesh of the intermediate stage to plain materials. Returns (faces on layer A,
    faces on layer B), counted as triangles."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt
    from stj2beamng.source import two_layer

    doc_path = usda.parent / (usda.stem + '.stj.json') if not usda.name.endswith('.stj.usda') else \
        usda.with_suffix('').with_suffix('.stj.json')
    doc = json.loads(doc_path.read_text())
    textures = usda.parent / 'textures'
    alphas = {}

    def alpha(page):
        if page not in alphas:
            with Image.open(textures / ('A_TX%04d.png' % page)) as im:
                alphas[page] = np.asarray(im.convert('RGBA'), float)[:, :, 3] / 255.0
        return alphas[page]

    count = [0, 0]
    for entry in doc['geometry']['meshes']:
        stage = Usd.Stage.Open(str(usda.parent / entry['uri']))
        found = []
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                info = two_layer._material_info(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0])
                if info:
                    found.append((prim, info))
        if not found:
            continue

        def plain(page):
            name = 'TX%04d' % page
            path = '/track/materials/' + name
            if stage.GetPrimAtPath(path):
                return UsdShade.Material(stage.GetPrimAtPath(path))      # the reader's own, already on this page
            mat = UsdShade.Material.Define(stage, path)
            uv = UsdShade.Shader.Define(stage, path + '/st')
            uv.CreateIdAttr('UsdPrimvarReader_float2')
            uv.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
            tex = UsdShade.Shader.Define(stage, path + '/tex')
            tex.CreateIdAttr('UsdUVTexture')
            tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath('textures/A_%s.png' % name))
            tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('sRGB')
            tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
            tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
            tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv.CreateOutput('result', Sdf.ValueTypeNames.Float2))
            pbr = UsdShade.Shader.Define(stage, path + '/pbr')
            pbr.CreateIdAttr('UsdPreviewSurface')
            pbr.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
            pbr.CreateInput('opacity', Sdf.ValueTypeNames.Float).ConnectToSource(
                tex.CreateOutput('a', Sdf.ValueTypeNames.Float))
            pbr.CreateInput('opacityThreshold', Sdf.ValueTypeNames.Float).Set(0.5)
            pbr.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
            pbr.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
            mat.CreateSurfaceOutput().ConnectToSource(pbr.CreateOutput('surface', Sdf.ValueTypeNames.Token))
            return mat

        for prim, (page_a, page_b, mode) in found:
            mesh = UsdGeom.Mesh(prim)
            api = UsdGeom.PrimvarsAPI(prim)
            index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            st = api.GetPrimvar('st')
            ua = np.asarray(st.ComputeFlattened(), float).reshape(-1, 3, 2)
            ub = np.asarray(api.GetPrimvar('stj_st_b').ComputeFlattened(), float).reshape(-1, 3, 2)
            wg = np.asarray(api.GetPrimvar('stj_weight').ComputeFlattened(), float).reshape(-1, 3)
            use_b = np.zeros(len(index), bool)
            if page_a < 0:
                use_b[:] = True
            elif mode != 'gloss':                       # gloss only darkens A: A is what is seen
                keys = [[(int(index[t, k]), *np.round(ua[t, k], 5), *np.round(ub[t, k], 5),
                          round(float(wg[t, k]), 4)) for k in range(3)] for t in range(len(index))]
                for tris, _corners in two_layer.quads(keys):      # both halves of a quad together: no saw teeth
                    use_b[list(tris)] = b_dominates(alpha(page_a), alpha(page_b), ua, ub, wg, tris)
            count[0] += int((~use_b).sum())
            count[1] += int(use_b.sum())
            uv = np.where(use_b[:, None, None], ub, ua)
            if st.IsIndexed():
                st.BlockIndices()
            st.Set(Vt.Vec2fArray([(float(u), float(v)) for u, v in uv.reshape(-1, 2)]))
            if page_a == page_b:                        # both layers on one page: one material, only the UVs differ
                parts = [(page_b, np.arange(len(index)))]
            else:
                parts = [(page, np.nonzero(sel)[0]) for page, sel in ((page_a, ~use_b), (page_b, use_b)) if sel.any()]
            binding = UsdShade.MaterialBindingAPI.Apply(prim)
            binding.UnbindDirectBinding()
            if len(parts) == 1:
                binding.Bind(plain(parts[0][0]))
            else:
                for page, faces in parts:
                    subset = binding.CreateMaterialBindSubset('TX%04d' % page + ('_b' if page == page_b else '_a'),
                                                              Vt.IntArray([int(i) for i in faces]))
                    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(plain(page))
        stage.GetRootLayer().Save()
    return tuple(count)
