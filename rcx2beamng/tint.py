"""A colour per corner for ground that shows one picture per face (see flatten.py).

Where the game fades from one picture to another, one picture per face makes hard patches of colour. No picture is
mixed or baked here: each face keeps its own, and a colour per corner shifts it towards the colour the game's mix has
at that spot. Corners that meet share one target, so the shift is smooth; road and other ground have separate targets,
so neither bleeds into the other. The level writer stores the result as vertex colours.

Use: `plan()` on the stage as read (it needs both layers), then flatten, then `apply()`.
"""
import json
import re

import numpy as np
from PIL import Image

from .flatten import BARY, _alpha_at as _texels
from .ground import to_linear

ROAD_MESH = re.compile(r'_S(1|2|6|10|12)$')                    # tarmac, gravel, dust, cattle grid, snow-gravel
SUFFIX = '_rcxtint'                                            # the level writer tints materials with this ending
LOW, HIGH = 0.25, 2.0                                          # limits of the shift, in linear light
FLAT = 0.35                                                    # |normal z| above this: ground, not a standing face
NEAR = np.array([0.7 * np.eye(3)[k] + 0.3 * BARY for k in range(3)])     # points beside each corner of a triangle


class _Pages:
    def __init__(self, folder):
        self.folder, self.done = folder, {}

    def __call__(self, number):
        if number not in self.done:
            with Image.open(self.folder / ('A_TX%04d.png' % number)) as im:
                self.done[number] = np.asarray(im.convert('RGBA'), float) / 255.0
        return self.done[number]


def _mean(rgba):
    """Mean linear colour of the solid texels, and the share of texels that are solid."""
    ok = rgba[:, 3] >= 0.5
    if not ok.any():
        return None, 0.0
    return to_linear(rgba[ok, :3]).mean(axis=0), float(ok.mean())


def _game(pages, page_a, page_b, mode, bary, ua, ub, weight):
    """What the game shows at barycentric points, without painted shadows (RGBA, sRGB)."""
    if mode == 'gloss' and page_a >= 0:
        return _texels(pages(page_a), bary @ ua)
    b = _texels(pages(page_b), bary @ ub)
    wb = (bary @ weight)[:, None] * b[:, 3:]
    if page_a < 0:
        return np.hstack([b[:, :3], wb])
    a = _texels(pages(page_a), bary @ ua)
    aa = a[:, 3:]
    alpha = wb + aa * (1 - wb)
    over = b[:, :3] * wb + a[:, :3] * aa * (1 if mode == 'add' else 1 - wb)
    return np.hstack([np.clip(over / np.maximum(alpha, 1e-6), 0, 1), alpha])


def _geometry(usda):
    doc = json.loads((usda.parent / (usda.name.split('.')[0] + '.stj.json')).read_text())
    return doc['geometry']['meshes']


def _ground(stage):
    from pxr import UsdGeom
    scope = stage.GetPrimAtPath('/track/ground')
    if scope:
        for prim in scope.GetChildren():                       # the typed panels sit one level deeper: left alone
            if prim.IsA(UsdGeom.Mesh):
                yield prim


def plan(usda):
    """Read the game's colour beside every corner of the ground. Returns what apply() needs."""
    from pxr import Usd, UsdGeom, UsdShade
    from stj2beamng.source import two_layer

    pages = _Pages(usda.parent / 'textures')
    targets, corners = {}, {}
    for entry in _geometry(usda):
        stage = Usd.Stage.Open(str(usda.parent / entry['uri']))
        for prim in _ground(stage):
            mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            info = two_layer._material_info(mat)
            single = re.search(r'/TX(\d{4})$', str(mat.GetPath())) if mat and not info else None
            if not info and not (single and int(single.group(1))):
                continue
            mesh, api = UsdGeom.Mesh(prim), UsdGeom.PrimvarsAPI(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), float)
            index = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            ua = np.asarray(api.GetPrimvar('st').ComputeFlattened(), float).reshape(-1, 3, 2)
            if info:
                page_a, page_b, mode = info
                ub = np.asarray(api.GetPrimvar('stj_st_b').ComputeFlattened(), float).reshape(-1, 3, 2)
                weight = np.asarray(api.GetPrimvar('stj_weight').ComputeFlattened(), float).reshape(-1, 3)
            road = bool(ROAD_MESH.search(prim.GetName()))
            keys = []
            for t, face in enumerate(points[index]):
                cross = np.cross(face[1] - face[0], face[2] - face[0])
                length = float(np.linalg.norm(cross))
                if length < 1e-9 or abs(cross[2]) / length <= FLAT:
                    keys.append(None)
                    continue
                three = [tuple(int(v) for v in np.round(face[k] * 4)) + (road,) for k in range(3)]
                for k, key in enumerate(three):
                    if info:
                        shown = _game(pages, page_a, page_b, mode, NEAR[k], ua[t], ub[t], weight[t])
                    else:
                        shown = _texels(pages(int(single.group(1))), NEAR[k] @ ua[t])
                    colour, share = _mean(shown)
                    if colour is not None:
                        sums = corners.setdefault(key, [np.zeros(3), 0.0])
                        sums[0] += colour * length * share
                        sums[1] += length * share
                keys.append(three)
            targets[(entry['uri'], str(prim.GetPath()))] = keys
    return targets, {key: total / weight for key, (total, weight) in corners.items() if weight > 0}


def apply(usda, planned) -> int:
    """After flatten: write the faceVarying primvar `rcx_tint` (linear multiplier per corner) and bind the faces to
    copies of their materials named <material>_rcxtint. Returns the number of triangles tinted."""
    from pxr import Sdf, Usd, UsdGeom, UsdShade, Vt

    targets, corner_colour = planned
    pages = _Pages(usda.parent / 'textures')
    done = 0
    for entry in _geometry(usda):
        wanted = {path: keys for (uri, path), keys in targets.items() if uri == entry['uri']}
        if not wanted:
            continue
        stage = Usd.Stage.Open(str(usda.parent / entry['uri']))
        copies = {}

        def tinted(material):
            path = material.GetPath()
            if path not in copies:
                new = path.GetParentPath().AppendChild(path.name + SUFFIX)
                layer = stage.GetRootLayer()
                if not Sdf.CopySpec(layer, path, layer, new):
                    raise RuntimeError('could not copy the material %s' % path)
                copies[path] = UsdShade.Material(stage.GetPrimAtPath(new))
            return copies[path]

        for prim_path, keys in wanted.items():
            prim = stage.GetPrimAtPath(prim_path)
            mesh, api = UsdGeom.Mesh(prim), UsdGeom.PrimvarsAPI(prim)
            st = np.asarray(api.GetPrimvar('st').ComputeFlattened(), float).reshape(-1, 3, 2)
            binding = UsdShade.MaterialBindingAPI(prim)
            subsets = binding.GetMaterialBindSubsets()
            if subsets:
                parts = [(s.GetPrim(), list(s.GetIndicesAttr().Get())) for s in subsets]
            else:
                parts = [(prim, range(len(st)))]
            tint = np.ones((len(st), 3, 3))
            for owner, faces in parts:
                material = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0]
                page = re.search(r'^TX(\d{4})$', material.GetPrim().GetName()) if material else None
                if not page or not int(page.group(1)):
                    continue
                picture = pages(int(page.group(1)))
                for t in faces:
                    if keys[t] is None:
                        continue
                    shown, _share = _mean(_texels(picture, BARY @ st[t]))
                    if shown is None:
                        continue
                    for k, key in enumerate(keys[t]):
                        if key in corner_colour:
                            tint[t, k] = np.clip((corner_colour[key] + 0.002) / (shown + 0.002), LOW, HIGH)
                    done += 1
                UsdShade.MaterialBindingAPI.Apply(owner).Bind(tinted(material))
            var = api.CreatePrimvar('rcx_tint', Sdf.ValueTypeNames.Float3Array, UsdGeom.Tokens.faceVarying)
            var.Set(Vt.Vec3fArray([tuple(float(v) for v in c) for c in tint.reshape(-1, 3)]))
        stage.GetRootLayer().Save()
    return done
