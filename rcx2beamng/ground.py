"""Ground textures taken from BeamNG instead of the game's.

Each ground mesh of the intermediate stage is one (texture page, surface profile). Where the profile is a ground type
BeamNG has textures for, the mesh is bound to one material per type and mapped by world position (box projection).
BeamNG's ground pictures are GREY detail maps (its terrain lays them over a colour map), so used alone they give a
white-grey ground. Each material is therefore tinted with the average colour the game's own pictures have on this stage.
Grip is not affected: it follows the surface profile, which does not change. Meshes with see-through texels (fences,
hedges, leaves) and profiles without a clear ground type keep the game's own picture.
"""
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np

# RCX surface profile -> BeamNG texture class
PROFILE_CLASS = {1: 'asphalt', 2: 'gravel', 3: 'mud', 4: 'snow', 6: 'dirt', 7: 'grass', 8: 'grass', 11: 'snow',
                 12: 'snow'}
TILE = 4.0          # metres per texture repeat
CUTOUT_SHARE = 0.02  # a page with more see-through texels than this is a cut-out, not ground


def _page_files(stage, prim, folder):
    """The texture files a ground mesh shows."""
    from pxr import UsdShade
    mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if not mat:
        return []
    data = mat.GetPrim().GetCustomDataByKey('x_rcx')
    if data and 'page_b' in data:
        return [folder / 'textures' / ('A_TX%04d.png' % int(p))
                for p in (data.get('page_a', -1), data['page_b']) if int(p) >= 0]
    tex = stage.GetPrimAtPath(str(mat.GetPath()) + '/tex')
    if not tex:
        return []
    return [folder / UsdShade.Shader(tex).GetInput('file').Get().path]


def to_linear(srgb):
    """0..1 sRGB values to linear light."""
    c = np.asarray(srgb, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _colour_sum(image, uv, area):
    """(sum of weight x linear colour, sum of weight) of what triangles show: sampled at each centre and half way to each
    corner, weighted by triangle area; see-through texels do not count. image: RGBA 0..255, uv: (n, 3, 2)."""
    h, w = image.shape[:2]
    centre = uv.mean(axis=1, keepdims=True)
    at = np.concatenate([centre, (uv + centre) / 2], axis=1)            # (n, 4, 2)
    x = np.floor(at[..., 0] * w).astype(int) % w
    y = np.floor((1.0 - at[..., 1]) * h).astype(int) % h
    texels = image[y, x]
    weight = area[:, None] / 4 * (texels[..., 3] >= 128)
    return (to_linear(texels[..., :3] / 255.0) * weight[..., None]).sum(axis=(0, 1)), float(weight.sum())


def tint(level, colours, install, say=lambda m: None) -> int:
    """Tint the BeamNG ground materials of a finished level. colours: class -> linear colour wanted; the factor is that
    over the average of BeamNG's picture, so the ground averages the wanted colour and keeps BeamNG's detail."""
    from PIL import Image
    archive = Path(install) / 'content' / 'assets' / 'materials' / 'terrain.zip'
    averages, done = {}, 0
    with zipfile.ZipFile(archive) as z:
        for path in sorted((level.dir / 'art' / 'shapes').rglob('*.materials.json')):
            defs = json.loads(path.read_text(encoding='utf-8'))
            changed = False
            for name, d in defs.items():
                m = re.search(r'_beam_([a-z]+)_', name + '_')
                picture = (d.get('Stages') or [{}])[0].get('baseColorMap', '')
                if not m or m.group(1) not in colours or not picture.startswith('/assets/materials/terrain/'):
                    continue                                       # snow gets flat white maps from the writer
                if picture not in averages:
                    with Image.open(io.BytesIO(z.read(picture.lstrip('/')))) as im:
                        rgb = np.asarray(im.convert('RGB').resize((256, 256), Image.BOX), float) / 255.0
                    averages[picture] = to_linear(rgb).mean(axis=(0, 1))
                factor = np.clip(colours[m.group(1)] / np.maximum(averages[picture], 1e-3), 0.02, 2.5)
                d['Stages'][0]['baseColorFactor'] = [round(float(v), 4) for v in factor] + [1.0]
                changed = True
                done += 1
            if changed:
                path.write_text(json.dumps(defs, indent=2), encoding='utf-8', newline='\n')
    say('tinted %d BeamNG ground materials with the stage\'s own colours' % done)
    return done


def apply(stage, folder):
    """Rebind the ground meshes. Returns (material mapping for the level writer, meshes rebound, class -> average
    linear colour of the game's pictures that were replaced)."""
    from PIL import Image
    from pxr import Sdf, UsdGeom, UsdShade, Vt

    solid, pictures, sums = {}, {}, {}

    def opaque(path):
        if path not in solid:
            ok = path.is_file()
            if ok:
                im = Image.open(path)
                if im.mode == 'RGBA':
                    a = np.asarray(im)[:, :, 3]
                    ok = float((a < 128).mean()) <= CUTOUT_SHARE
            solid[path] = ok
        return solid[path]

    materials, mapping, meshes = {}, {}, 0
    for prim in list(stage.GetPrimAtPath('/track/ground').GetChildren()):
        m = re.search(r'_S(\d+)$', prim.GetName())
        cls = PROFILE_CLASS.get(int(m.group(1))) if m else None
        if not cls or prim.GetName().startswith('TX0000_'):
            continue
        # a two-layer mesh is judged by its base layer; the upper layer is faded in and may be see-through
        files = _page_files(stage, prim, folder)
        if not files or not opaque(files[0]):
            continue
        name = 'beam_%s' % cls
        if name not in materials:
            mat = UsdShade.Material.Define(stage, '/track/materials/' + name)
            shader = UsdShade.Shader.Define(stage, '/track/materials/%s/pbr' % name)
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(1.0)
            mat.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput('surface', Sdf.ValueTypeNames.Token))
            materials[name] = mat
            mapping[name] = {'source': 'vanilla', 'class': cls}
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), float)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        tri = pts[idx]
        normal = np.abs(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]))
        axis = np.argmax(normal, axis=1)                    # project along the axis the face looks most along
        uv = np.where((axis == 2)[:, None, None], tri[:, :, [0, 1]],
                      np.where((axis == 1)[:, None, None], tri[:, :, [0, 2]], tri[:, :, [1, 2]])) / TILE
        st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
        old = np.asarray(st.ComputeFlattened(), float)
        if len(old) == idx.size:                            # before the UVs are replaced: what colour was here?
            if files[0] not in pictures:
                pictures[files[0]] = np.asarray(Image.open(files[0]).convert('RGBA'), float)
            area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            total, weight = _colour_sum(pictures[files[0]], old.reshape(-1, 3, 2), area)
            have = sums.setdefault(cls, [np.zeros(3), 0.0])
            have[0] += total
            have[1] += weight
        if st.IsIndexed():
            st.BlockIndices()
        st.SetInterpolation(UsdGeom.Tokens.faceVarying)
        st.Set(Vt.Vec2fArray([(float(u), float(v)) for u, v in uv.reshape(-1, 2)]))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(materials[name])
        meshes += 1
    colours = {cls: total / weight for cls, (total, weight) in sums.items() if weight > 0}
    return mapping, meshes, colours
