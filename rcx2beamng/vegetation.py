"""Improved vegetation: BeamNG trees in place of RCX's flat ones, and extra trees, bushes and grass.

Everything is written into the stage's intermediate files (new scenery prototypes with explicit instance transforms,
plus a mapping that names the BeamNG shape of each), so the level writer treats it like any other scenery.

The added plants are NOT game data. They are placed only on ground the game itself marks as grass or rough, away
from the road line, from road surfaces and from the game's own objects.
"""
import math
import re

import numpy as np

_E = '/levels/east_coast_usa/art/shapes/'
_W = '/levels/west_coast_usa/art/shapes/'
_I = '/levels/italy/art/shapes/'


def _fir(*names):
    return [_E + 'trees/trees_douglasfir/tree_douglasfir_%s.dae' % n for n in names]


def _oak(*names):
    return [_E + 'trees/trees_oak/tree_oak_%s.dae' % n for n in names]


def _beech(*names):
    return [_E + 'trees/trees_beech/tree_beech_%s.dae' % n for n in names]


KINDS = {
    'broadleaf': _oak('large_a', 'large_b', 'large_c', 'sml_a', 'sml_b') + _beech('large_c', 'small_b', 'small_c'),
    'spreading': _oak('large_a', 'large_b') + _beech('large_b'),
    'conifer': _fir('large_a', 'large_b', 'large_c', 'large_d', 'small_a', 'small_b', 'small_c'),
    'pine': [_I + 'trees/trees_italy/scots_pine.dae'],
    'shrub': [_W + 'trees/trees_shrub/shrub_%s.dae' % c for c in 'abcdefg'],
    'sapling': _fir('bush_a') + _beech('bush_a'),
    'grass': [_E + 'groundcover/3d_grass_test/s_grass_green_%s.dae' % n
              for n in ('long_01', 'long_02', 'long_03', 'short_01', 'short_02')],
}

# RCX object model -> kind, judged from a render of each tree / bush model of the 36 stages. Not listed = the RCX
# model stays (blossom tree 12, small ornamental 13, potted conifer 16, snow bush 73: BeamNG has nothing alike).
MODEL_KIND = {2: 'spreading', 3: 'spreading', 7: 'spreading', 4: 'broadleaf', 6: 'broadleaf', 14: 'broadleaf',
              19: 'broadleaf', 20: 'broadleaf', 24: 'broadleaf', 26: 'broadleaf', 124: 'broadleaf',
              25: 'pine', 30: 'pine',
              5: 'conifer', 8: 'conifer', 9: 'conifer', 15: 'conifer', 18: 'conifer', 23: 'conifer', 27: 'conifer',
              28: 'conifer',
              10: 'sapling', 11: 'sapling', 17: 'shrub', 21: 'shrub', 22: 'shrub'}
CONIFER_KINDS = ('conifer', 'pine')

# RCX surface profiles (the number at the end of each ground mesh's name)
GRASSY = (7, 8)                      # grass, rough
ROADLIKE = (1, 2, 6, 10, 12)         # tarmac, gravel, dust, cattle grid, snow-gravel
SNOWY = (4, 11, 12)

DENSITY = {                          # plants per square metre of allowed ground
    'light': {'grass': 0.12, 'shrub': 0.004, 'tree': 0.0015, 'far': 0.0005},
    'medium': {'grass': 0.35, 'shrub': 0.010, 'tree': 0.0040, 'far': 0.0012},
    'dense': {'grass': 0.75, 'shrub': 0.020, 'tree': 0.0080, 'far': 0.0025},
}
# layer -> (nearest and farthest from the road line, clearance from road surfaces, spacing), metres.
# 'far' fills the wide country beyond the roadside trees, to the edge of the ground (no farthest distance); BeamNG
# draws distant trees with its own lower-detail models and flat impostors. They do not collide.
LAYERS = {'grass': (3.5, 22.0, 0.8, 0.45), 'shrub': (6.5, 40.0, 2.5, 2.0), 'tree': (10.0, 65.0, 4.5, 4.0),
          'far': (65.0, None, 5.0, 8.0)}
LIMIT = {'grass': 220000, 'shrub': 12000, 'tree': 14000, 'far': 30000}


class ShapeHeights:
    """Height above the origin of each BeamNG shape, read from the user's install."""

    def __init__(self, install):
        from stj2beamng.beamng.vanilla_install import VanillaInstall
        self.install = VanillaInstall(install)
        self.cache = {}

    def get(self, path):
        if path not in self.cache:
            from stj2beamng.beamng import dae_read
            raw = self.install.shape_bytes(path)
            pts = None if raw is None else dae_read.read_dae_points(raw, 4000)
            self.cache[path] = None if pts is None or not len(pts) else float(pts[:, 2].max())
        return self.cache[path]

    def available(self, kind):
        return [p for p in KINDS[kind] if (self.get(p) or 0) > 0.1]

    def close(self):
        self.install.close()


class PointGrid:
    """'Is there a point of the set within r of (x, y)?' for many query points at once."""

    def __init__(self, points, cell):
        self.cell = float(cell)
        pts = np.asarray(points, float).reshape(-1, 2)
        key = self._key(np.floor(pts / self.cell).astype(np.int64))
        order = np.argsort(key, kind='stable')
        self.keys, self.pts = key[order], pts[order]

    @staticmethod
    def _key(ij):
        return (ij[:, 0] << 32) + (ij[:, 1] + (1 << 20))

    def distance(self, xy, reach):
        """Distance from each of xy to the nearest point of the set, capped at `reach`."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        best = np.full(len(xy), float(reach))
        if not len(self.pts) or not len(xy):
            return best
        span = int(math.ceil(reach / self.cell))
        base = np.floor(xy / self.cell).astype(np.int64)
        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                key = self._key(base + (dx, dy))
                lo, hi = np.searchsorted(self.keys, key, 'left'), np.searchsorted(self.keys, key, 'right')
                rows = np.nonzero(hi > lo)[0]
                n = 0
                while len(rows):                    # one stored point per row and pass
                    i = lo[rows] + n
                    d = np.hypot(*(xy[rows] - self.pts[i]).T)
                    best[rows] = np.minimum(best[rows], d)
                    n += 1
                    rows = rows[lo[rows] + n < hi[rows]]
        return best


def ground_triangles(stage):
    """{surface profile: (n, 3, 3) triangle corners} of the stage's ground meshes."""
    from pxr import UsdGeom
    out = {}
    scope = stage.GetPrimAtPath('/track/ground')
    for prim in scope.GetChildren():
        m = re.search(r'_S(\d+)$', prim.GetName())
        if not m:
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = np.asarray(mesh.GetPointsAttr().Get(), float)
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        out.setdefault(int(m.group(1)), []).append(pts[idx])
    return {k: np.concatenate(v) for k, v in out.items()}


def sample_triangles(tri, density, rng):
    """Random points on triangles, `density` per square metre."""
    if not len(tri):
        return np.zeros((0, 3))
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(cross, axis=1) / 2
    want = area * density
    count = np.floor(want).astype(int) + (rng.random(len(tri)) < want - np.floor(want))
    which = np.repeat(np.arange(len(tri)), count)
    a, b = rng.random(len(which)), rng.random(len(which))
    flip = a + b > 1
    a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
    t = tri[which]
    return t[:, 0] + (t[:, 1] - t[:, 0]) * a[:, None] + (t[:, 2] - t[:, 0]) * b[:, None]


def walkable(tri, cos=0.8):
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.maximum(np.linalg.norm(cross, axis=1), 1e-12)
    return tri[np.abs(cross[:, 2]) / ln >= cos]


def resample_line(points, step=1.0):
    p = np.asarray(points, float)[:, :2]
    out = [p[:1]]
    for a, b in zip(p[:-1], p[1:]):
        k = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, k + 1) / k)[:, None])
    return np.concatenate(out)


def thin(points, spacing, rng):
    """Keep one point per spacing x spacing cell (in random order)."""
    if not len(points):
        return points
    p = points[rng.permutation(len(points))]
    ij = np.floor(p[:, :2] / spacing).astype(np.int64)
    _, first = np.unique(PointGrid._key(ij), return_index=True)
    return p[np.sort(first)]


def _object_footprints(stage, doc):
    """Points to keep new plants away from: every object the game placed, a disc of its own footprint."""
    from pxr import Usd, UsdGeom
    radius, discs = {}, []
    for pid, proto in (doc.get('scenery') or {}).get('prototypes', {}).items():
        ref = (proto.get('mesh') or {}).get('prim')
        r = 1.0
        prim = stage.GetPrimAtPath(ref) if ref else None
        if prim:
            pts = [np.asarray(UsdGeom.Mesh(c).GetPointsAttr().Get(), float)
                   for c in Usd.PrimRange(prim) if c.IsA(UsdGeom.Mesh)]
            if pts:
                a = np.concatenate(pts)
                r = float(np.hypot(a[:, 0], a[:, 1]).max())
        if proto.get('class') in ('tree', 'bush'):
            r = min(r, 2.0)                      # undergrowth below a crown is fine
        radius[pid] = min(r, 20.0)
    for inst in (doc.get('scenery') or {}).get('instances', []):
        ref = (inst.get('usd') or {}).get('prim')
        prim = stage.GetPrimAtPath(ref) if ref else None
        if not prim:
            continue
        for child in prim.GetChildren():
            m = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            at = m.ExtractTranslation()
            sc = np.linalg.norm([m[0][0], m[0][1], m[0][2]])
            r = radius.get(inst.get('prototype'), 1.0) * sc
            ring = [(at[0], at[1])]
            for rr in np.arange(1.0, r + 0.5, 1.0):
                n = max(6, int(2 * math.pi * rr))
                ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
                ring += list(zip(at[0] + rr * np.cos(ang), at[1] + rr * np.sin(ang)))
            discs += ring
    return discs


class Planter:
    """Collects the new prototypes, their instance transforms and the mapping that names their BeamNG shapes."""

    def __init__(self, doc, heights):
        self.doc, self.heights = doc, heights
        self.rows, self.mapping = {}, {}

    def add(self, pid, cls, shape, pos, heading, scale, collides):
        if pid not in self.rows:
            h = self.heights.get(shape)
            proto = {'class': cls, 'collision': 'trunk' if collides else 'none', 'height': round(h, 2)}
            if collides:
                proto['collision_radius'] = 0.25
            self.doc.setdefault('scenery', {}).setdefault('prototypes', {})[pid] = proto
            self.mapping[pid] = {'source': 'vanilla', 'shape': shape, 'collision': bool(collides)}
            self.rows[pid] = []
        self.rows[pid].append([round(float(pos[0]), 3), round(float(pos[1]), 3), round(float(pos[2]), 3),
                               round(float(heading), 4), round(float(scale), 4)])

    def finish(self):
        sets = self.doc.setdefault('scenery', {}).setdefault('instances', [])
        for pid, rows in self.rows.items():
            sets.append({'prototype': pid, 'transforms': rows})
        return {k: len(v) for k, v in self.rows.items()}


def _pid(kind, shape):
    return 'veg_%s_%s' % (kind, re.sub(r'\W+', '_', shape.rsplit('/', 1)[-1][:-4]).lower())


def replace_trees(stage, planter, rng):
    """Swap RCX's tree and bush models for BeamNG shapes of the same height at the same places.
    Returns the number of plants replaced. The replaced instance prims are removed from the stage."""
    from pxr import Usd, UsdGeom
    doc = planter.doc
    sc = doc.get('scenery') or {}
    protos, keep, done = sc.get('prototypes', {}), [], 0
    for inst in sc.get('instances', []):
        proto = protos.get(inst.get('prototype')) or {}
        kind = MODEL_KIND.get((proto.get('x_rcx') or {}).get('model'))
        ref = (inst.get('usd') or {}).get('prim')
        prim = stage.GetPrimAtPath(ref) if ref else None
        shapes = planter.heights.available(kind) if kind else []
        height = proto.get('height')
        if not (prim and shapes and height and proto.get('class') in ('tree', 'bush')):
            keep.append(inst)
            continue
        collides = proto.get('collision') != 'none'
        for child in prim.GetChildren():
            m = UsdGeom.Xformable(child).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            at = m.ExtractTranslation()
            target = height * float(np.linalg.norm([m[0][0], m[0][1], m[0][2]]))
            # among the shapes needing the least stretching, pick one at random
            ranked = sorted(shapes, key=lambda s: abs(math.log(target / planter.heights.get(s))))
            shape = ranked[int(rng.integers(0, min(3, len(ranked))))]
            scale = float(np.clip(target / planter.heights.get(shape), 0.3, 1.8))
            planter.add(_pid(kind if collides else kind + '_soft', shape), 'tree' if collides else 'bush', shape,
                        at, rng.uniform(-math.pi, math.pi), scale, collides)
            done += 1
        stage.RemovePrim(prim.GetPath())
    sc['instances'] = keep
    return done


def conifer_share(doc, stage):
    """Share of conifers among the trees the game itself put on this stage (0.5 when it placed none)."""
    protos = (doc.get('scenery') or {}).get('prototypes', {})
    conifer = total = 0
    for inst in (doc.get('scenery') or {}).get('instances', []):
        kind = MODEL_KIND.get(((protos.get(inst.get('prototype')) or {}).get('x_rcx') or {}).get('model'))
        prim = stage.GetPrimAtPath((inst.get('usd') or {}).get('prim') or '/none')
        if not prim or kind not in CONIFER_KINDS + ('broadleaf', 'spreading'):
            continue
        n = len(prim.GetChildren())
        total += n
        conifer += n if kind in CONIFER_KINDS else 0
    return conifer / total if total else 0.5


# The reader's typed see-through panels (customData / folder panels_<type>; the types are INFERRED from the pictures).
CLEAR_OF = ('fence', 'sign', 'banner', 'barrier', 'cable', 'structure')   # man-made: kept, nothing planted through them
CARD_SWAP = {'branch': None, 'undergrowth': 'shrub', 'tree': 'tree'}      # visual-only cards: None = just taken out


def _panels(usda, doc):
    """(geometry entry, its stage, mesh prim, card type, (n, 3, 3) triangles) of every typed panel mesh."""
    from pxr import Usd, UsdGeom
    for entry in doc['geometry']['meshes']:
        stage = Usd.Stage.Open(str(usda.parent / entry['uri']))
        for prim in list(stage.Traverse()):
            m = re.search(r'/panels_([a-z]+)/[^/]+$', str(prim.GetPath()))
            if not m or not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            pts = np.asarray(mesh.GetPointsAttr().Get(), float)
            idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            yield entry, stage, prim, m.group(1), pts[idx]


def panel_obstacles(usda, doc, rng):
    """Points along the man-made panels, for the planting to keep away from."""
    tris = [t for _e, _s, _p, kind, t in _panels(usda, doc) if kind in CLEAR_OF]
    if not tris:
        return np.zeros((0, 2))
    tris = np.concatenate(tris)
    return np.concatenate([sample_triangles(tris, 3.0, rng)[:, :2], tris.reshape(-1, 3)[:, :2]])


def replace_cards(usda, planter, rng, share):
    """Visual-only cards (a geometry file without the collision role): branches are taken out, undergrowth and single
    trees become BeamNG shrubs and trees at their foot. Cards the car can hit stay, or there would be unseen walls.
    Returns {'removed': {type: triangles}, 'planted': n}."""
    doc = planter.doc
    line = ((doc.get('reference') or {}).get('centerline') or {}).get('points')
    road = PointGrid(resample_line(line, 1.0), 8.0) if line else None
    removed, feet, gone, edited = {}, {}, set(), {}
    for entry, stage, prim, kind, tri in _panels(usda, doc):
        if 'collision' in (entry.get('roles') or ['collision']) or kind not in CARD_SWAP:
            continue
        removed[kind] = removed.get(kind, 0) + len(tri)
        want = CARD_SWAP[kind]
        if want:
            foot = tri.mean(axis=1)
            foot[:, 2] = tri[:, :, 2].min(axis=1)
            top = tri[:, :, 2].max(axis=1)
            feet.setdefault(want, []).append(np.column_stack([foot, top - foot[:, 2]]))
        gone.add(str(prim.GetPath()))
        stage.RemovePrim(prim.GetPath())
        edited[entry['uri']] = stage
    for stage in edited.values():
        stage.GetRootLayer().Save()
    if gone and (doc.get('surfaces') or {}).get('bindings'):
        doc['surfaces']['bindings'] = [b for b in doc['surfaces']['bindings'] if b.get('prim') not in gone]

    planted = 0
    for want, parts in feet.items():
        rows = np.concatenate(parts)
        rows = rows[np.argsort(-rows[:, 3])]                  # the tallest card of a clump sets its height
        ij = np.floor(rows[:, :2] / (1.6 if want == 'shrub' else 3.0)).astype(np.int64)
        _, first = np.unique(PointGrid._key(ij), return_index=True)
        rows = rows[np.sort(first)]
        if road is not None:
            rows = rows[road.distance(rows[:, :2], 4.0) >= 3.5]
        for x, y, z, height in rows:
            kind = want if want == 'shrub' else ('conifer' if rng.random() < share else 'broadleaf')
            shapes = planter.heights.available(kind)
            if not shapes or height < 0.3:
                continue
            ranked = sorted(shapes, key=lambda s: abs(math.log(height / planter.heights.get(s))))
            shape = ranked[int(rng.integers(0, min(3, len(ranked))))]
            scale = float(np.clip(height / planter.heights.get(shape), 0.3, 1.8))
            planter.add(_pid(kind + '_card', shape), 'bush' if want == 'shrub' else 'tree', shape,
                        (x, y, z - 0.05), rng.uniform(-math.pi, math.pi), scale, False)
            planted += 1
    return {'removed': removed, 'planted': planted}


def add_plants(stage, planter, level, rng, share, grass=True, shrubs=True, trees=True, obstacles=None):
    """Extra grass, bushes and trees beside the road. Returns {layer: count}."""
    doc = planter.doc
    line = ((doc.get('reference') or {}).get('centerline') or {}).get('points')
    if not line:
        return {}
    ground = ground_triangles(stage)
    area = lambda keys: sum(float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
                            for k, t in ground.items() if k in keys)
    snow = area(SNOWY) > area(GRASSY)
    soil = [walkable(ground[k]) for k in GRASSY if k in ground]
    if snow:                      # a snow stage: no grass or green bushes; conifers may stand on the snow
        soil = [walkable(ground[k]) for k in (4, 11) if k in ground]
        grass = shrubs = False
        share = 1.0
    if not soil:
        return {}
    soil = np.concatenate(soil)

    road = PointGrid(resample_line(line, 1.0), 8.0)
    hard = [ground[k] for k in ROADLIKE if k in ground]
    hard = sample_triangles(walkable(np.concatenate(hard), 0.7), 2.0, rng) if hard else np.zeros((0, 3))
    if len(hard):
        hard = thin(hard, 0.7, rng)
    hard = PointGrid(hard[:, :2], 2.5)
    footprints = np.asarray(_object_footprints(stage, doc), float).reshape(-1, 2)
    if obstacles is not None and len(obstacles):
        footprints = np.concatenate([footprints, obstacles])
    objects = PointGrid(footprints, 2.5)

    # only the ground that can be near enough: cuts the sampling of the far countryside
    everywhere = soil                                   # for the far layer
    reach_all = max(v[1] for v in LAYERS.values() if v[1] is not None)
    centre = soil.mean(axis=1)[:, :2]
    longest = np.linalg.norm(soil - soil.mean(axis=1, keepdims=True), axis=2).max(axis=1)
    near = road.distance(centre, reach_all + 40.0) <= reach_all + np.minimum(longest, 39.0)
    soil = soil[near | (longest >= 39.0)]

    counts = {}
    for layer, wanted in (('grass', grass), ('shrub', shrubs), ('tree', trees), ('far', trees)):
        if not wanted:
            continue
        near_d, far_d, clearance, spacing = LAYERS[layer]
        density = DENSITY[level][layer]
        pts = sample_triangles(everywhere if far_d is None else soil, density * 1.15, rng)
        if not len(pts):
            continue
        d = road.distance(pts[:, :2], (near_d if far_d is None else far_d) + 1.0)     # capped at that reach
        pts = pts[(d >= near_d) & (d <= (np.inf if far_d is None else far_d))]
        pts = pts[hard.distance(pts[:, :2], clearance) >= clearance]
        pts = pts[objects.distance(pts[:, :2], clearance) >= min(clearance, 1.5)]
        pts = thin(pts, spacing, rng)
        if len(pts) > LIMIT[layer]:
            pts = pts[np.sort(rng.choice(len(pts), LIMIT[layer], replace=False))]
        kinds = []
        if layer == 'grass':
            kinds = [('grass', 1.0)]
        elif layer == 'shrub':
            kinds = [('shrub', 0.65), ('sapling', 0.35)]
        else:                                            # 'tree' and 'far'
            kinds = [('conifer', share), ('broadleaf', 1.0 - share)]
        kinds = [(k, w, planter.heights.available(k)) for k, w in kinds if w > 0]
        kinds = [x for x in kinds if x[2]]
        if not kinds or not len(pts):
            continue
        weight = np.array([w for _k, w, _s in kinds])
        pick = rng.choice(len(kinds), len(pts), p=weight / weight.sum())
        low, high = {'grass': (0.7, 1.15), 'shrub': (0.3, 0.7), 'tree': (0.65, 1.05), 'far': (0.75, 1.15)}[layer]
        for p, k in zip(pts, pick):
            kind, _w, shapes = kinds[k]
            shape = shapes[int(rng.integers(0, len(shapes)))]
            size = rng.uniform(low, high)
            if kind == 'sapling':
                size = rng.uniform(0.6, 1.1)
            cls = {'grass': 'grass', 'shrub': 'bush', 'tree': 'tree', 'far': 'tree'}[layer]
            planter.add(_pid(kind + ('_far' if layer == 'far' else '_add'), shape), cls, shape,
                        (p[0], p[1], p[2] - 0.05), rng.uniform(-math.pi, math.pi), size, layer == 'tree')
        counts['distant trees' if layer == 'far' else layer] = len(pts)
    if snow:
        counts['snow_stage'] = True
    return counts
