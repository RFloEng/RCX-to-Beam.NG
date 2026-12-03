"""The 2001 game, Rally Championship Xtreme, read from the user's own disc image.

The track reader is `vendor/rcx2001_tools` (.rcx pack -> STJ). This module gets the files it needs out of the disc's
cabinets and adds what the BeamNG level needs on top of its output.
"""
import json
import math
import re
import sys

import numpy as np

from .disc import Cabinet, DiscError, Iso
from .game import VENDOR, GameError, cache_root

for _p in (VENDOR / 'rcx2001_tools', VENDOR / 'stj2beamng' / 'vendor'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# in the order of the stage names of English.txt, six to a rally
RALLIES = (('kenya', 'Kenya'), ('welsh', 'Wales'), ('scottish', 'Scotland'), ('manx', 'Manx'), ('arctic', 'Arctic'),
           ('usa', 'USA'))
LEVEL_FILE = re.compile(r'^DATA/LEVELS/((%s)[1-9])\.RCX$' % '|'.join(r.upper() for r, _ in RALLIES))
NOTE_FILE = re.compile(r'^DATA/PACENOTES/([A-Z0-9_]+\.PN)$')
# tracks the reader stops on (it does not guess): they are not offered
UNSUPPORTED = {'scottish4': 'its checkpoints are not in order along the driving line',
               'usa4': 'its checkpoint numbers are not 1 to n', 'welsh2': 'its checkpoint numbers are not 1 to n'}
# object types the game's hit routine only slows the car for, or does not test at all: not made solid
NOT_SOLID = {'NONE', 'BUSH', 'EASYBUSH', 'FLAT', 'FLATBIG', 'HAYBAIL', 'POST', 'FLASH', 'WATER', 'SKYREFLECTION', 'CONE'}


def is_2001_disc(iso: Iso) -> bool:
    return 'DATA1.HDR' in iso.files and 'DATA2.CAB' in iso.files


def extract(iso: Iso, path, say) -> 'Game2001':
    """The stage files from the disc's cabinets into the cache (once per disc image)."""
    st = path.stat()
    dest = cache_root() / ('disc2001_%x_%x' % (st.st_size, int(st.st_mtime)))
    done = dest / '.complete'
    if not done.exists():
        try:
            cab = Cabinet(iso.read)
            # the disc is untrusted: only names of these exact shapes are written
            wanted = {'RALLY.EXE': 'Rally.exe', 'DATA/ENGLISH.TXT': 'English.txt',
                      'DATA/CARSTATS/SURFACE.BIN': 'CarStats/surface.bin'}
            for name in cab.files:
                level, note = LEVEL_FILE.match(name), NOTE_FILE.match(name)
                if level:
                    wanted[name] = level.group(1).lower() + '.rcx'
                elif note:
                    wanted[name] = 'Pacenotes/' + note.group(1).lower()
            if not any(v.endswith('.rcx') for v in wanted.values()):
                raise GameError('No DATA/LEVELS tracks on this disc: it is not Rally Championship Xtreme.')
            for i, (name, rel) in enumerate(sorted(wanted.items())):
                if i % 10 == 0:
                    say('reading the disc image: %d of %d files' % (i, len(wanted)))
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(cab.extract(name))
        except (DiscError, KeyError, OSError) as e:
            raise GameError('could not read the files on the disc: %s' % e) from e
        done.write_text('ok')
    return Game2001(dest)


class Game2001:
    year = 2001

    def __init__(self, root):
        self.root = root

    def stages(self, arcade=False):
        """Like Game.stages. `number` counts through the game's list of stage names; there are no arcade layouts."""
        from rcx_disc_to_stj import stage_name
        out = []
        for r, (prefix, rally) in enumerate(RALLIES):
            for n in range(1, 7):
                track = '%s%d' % (prefix, n)
                if track in UNSUPPORTED or not (self.root / (track + '.rcx')).is_file():
                    continue
                out.append({'id': track.upper(), 'track': track, 'number': 6 * r + n, 'rally': rally,
                            'name': stage_name(str(self.root / 'English.txt'), track)[0]})
        return out

    def to_stj(self, stage, out_dir):
        """Run the reader for one stage and return its root layer."""
        import rcx_disc_to_stj as reader
        from pxr import Usd
        from stj_core import ConversionReport

        # 'Rough' is the one surface name the reader has no class for; 'other' claims nothing about it
        reader.SURFACE_CLASS.setdefault('Rough', 'other')
        table = reader.exe_surface_table(str(self.root / 'Rally.exe'))
        reader.convert(stage['track'], str(self.root), str(out_dir), ConversionReport, table)
        usda = out_dir / stage['track'] / (stage['track'] + '.usda')
        doc_path = usda.parent / (stage['track'] + '.stj.json')
        doc = json.loads(doc_path.read_text(encoding='utf-8'))
        add_start(doc, usda.parent / (stage['track'] + '_collision.usdc'))
        set_collision(doc)
        stage_file = Usd.Stage.Open(str(usda))
        close_tunnels(stage_file, np.array(doc['reference']['centerline']['points'], float))
        layer = stage_file.GetRootLayer()
        data = dict(layer.customLayerData)
        data['stj'] = json.dumps(doc, separators=(',', ':'))
        layer.customLayerData = data
        layer.Save()
        doc_path.write_text(json.dumps(doc), encoding='utf-8')
        return usda


def covered_route(triangles, line):
    """Points every 3 m along the route that have something between 2.5 and 25 m over them for more than 8 m."""
    points = [line[0]]
    for p, q in zip(line, line[1:]):
        n = max(1, int(np.linalg.norm(q - p) // 3))
        points += [p + (q - p) * k / n for k in range(1, n + 1)]
    points = np.array(points)
    a, e1, e2 = triangles[:, 0], triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    den = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    flat = np.abs(den) > 1e-9
    a, e1, e2, den = a[flat], e1[flat], e2[flat], den[flat]
    over = []
    for p in points:
        dx, dy = p[0] - a[:, 0], p[1] - a[:, 1]
        u = (dx * e2[:, 1] - dy * e2[:, 0]) / den
        v = (e1[:, 0] * dy - e1[:, 1] * dx) / den
        inside = (u >= 0) & (v >= 0) & (u + v <= 1)
        height = a[inside, 2] + u[inside] * e1[inside, 2] + v[inside] * e2[inside, 2] - p[2]
        over.append(bool(((height > 2.5) & (height < 25)).any()))
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    runs = []
    for k in np.flatnonzero(over):
        if runs and along[k] - along[runs[-1][-1]] < 8:
            runs[-1].append(k)
        else:
            runs.append([k])
    keep = [k for run in runs if along[run[-1]] - along[run[0]] > 8 for k in run]
    return points[keep]


def close_tunnels(stage, line):
    """Tunnel walls and roofs face inward only, so BeamNG's sun passes through them from behind. Give them an outer
    face (the same triangle turned round), so that the game casts the shadow itself; nothing is darkened by us.
    Cut-out pictures and ground are left alone. Returns the number of faces added."""
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    meshes = []
    for prim in stage.GetPrimAtPath('/track/visual').GetChildren():
        mesh = UsdGeom.Mesh(prim)
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        surface = UsdShade.Shader(stage.GetPrimAtPath(material.GetPath().AppendChild('surface')))
        if surface.GetInput('opacityThreshold'):
            continue
        points = np.asarray(mesh.GetPointsAttr().Get(), float)
        meshes.append((mesh, points, np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)))
    if not meshes:
        return 0
    triangles = np.concatenate([points[tri] for _, points, tri in meshes])
    covered = covered_route(triangles, line)
    if not len(covered):
        return 0

    def place(corners, normal):
        return tuple(sorted(map(tuple, np.round(corners, 2).tolist()))), tuple(np.round(normal, 1).tolist())

    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    unit = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
    there = {place(t, n) for t, n in zip(triangles, unit)}
    added = 0
    for mesh, points, tri in meshes:
        corners = points[tri]
        cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        unit = cross / np.maximum(np.linalg.norm(cross, axis=1, keepdims=True), 1e-12)
        centre = corners.mean(axis=1)
        delta = centre[:, None, :] - covered[None, :, :]
        near = ((np.hypot(delta[..., 0], delta[..., 1]) < 15) & (delta[..., 2] > -1) & (delta[..., 2] < 20)).any(axis=1)
        pick = [t for t in np.flatnonzero(near & (unit[:, 2] < 0.7))
                if place(corners[t], -unit[t]) not in there]         # the game has some faces on both sides already
        if not pick:
            continue
        turned = tri[pick][:, ::-1]
        used, index = np.unique(turned, return_inverse=True)       # own points: shared ones would cancel the normals
        index = index.reshape(-1) + len(points)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(
            np.ascontiguousarray(np.concatenate([points, points[used]]), np.float32)))
        mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([int(i) for i in tri.reshape(-1)] + [int(i) for i in index]))
        mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([3] * (len(tri) + len(pick))))
        for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvarsWithAuthoredValues():
            if primvar.GetInterpolation() == UsdGeom.Tokens.vertex:
                values = list(primvar.Get())
                primvar.Set(type(primvar.Get())(values + [values[i] for i in used]))
        added += len(pick)
    return added


def ground_below(collision_file, x, y, ceiling):
    """Height of the highest collision surface at (x, y) that is not above `ceiling`, or None."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(collision_file))
    best = None
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        tris = np.asarray(mesh.GetPointsAttr().Get(), float)[
            np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)]
        a, e1, e2 = tris[:, 0], tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
        den = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        ok = np.abs(den) > 1e-9
        dx, dy = x - a[ok, 0], y - a[ok, 1]
        u = (dx * e2[ok, 1] - dy * e2[ok, 0]) / den[ok]
        v = (e1[ok, 0] * dy - e1[ok, 1] * dx) / den[ok]
        inside = (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)
        z = a[ok, 2][inside] + u[inside] * e1[ok, 2][inside] + v[inside] * e2[ok, 2][inside]
        z = z[z <= ceiling]
        if len(z) and (best is None or z.max() > best):
            best = float(z.max())
    return best


def add_start(doc, collision_file):
    """The game's own start position (STRT) set down on the collision ground, facing along the driving line. The id is
    not 'start' on purpose: the level writer would move that one to the height of the line, which here can lie under
    the road."""
    from rcx_disc_to_stj import AXES
    matrix = np.array(doc['x_rcx']['start']['matrix']).reshape(4, 4)
    position = matrix[3, :3] @ AXES
    ground = ground_below(collision_file, position[0], position[1], position[2] + 1.0)
    if ground is None:
        return                       # the level writer then puts a start on the line
    line = np.array(doc['reference']['centerline']['points'])
    i = min(int(np.linalg.norm(line[:, :2] - position[:2], axis=1).argmin()), len(line) - 2)
    ahead = line[i + 1] - line[i]
    doc['race'] = {'spawns': [{'id': 'Start', 'pose': {'position': [float(position[0]), float(position[1]), ground],
                                                      'heading': math.atan2(ahead[1], ahead[0])}}]}


def set_collision(doc):
    """No object collision shape was found in the files. What the game only slows the car for is not made solid; the
    other types (trees, solid things, rocks) keep the level writer's own collision."""
    for proto in doc.get('scenery', {}).get('prototypes', {}).values():
        if proto.get('x_rcx', {}).get('type_name') in NOT_SOLID:
            proto['collision'] = 'none'
