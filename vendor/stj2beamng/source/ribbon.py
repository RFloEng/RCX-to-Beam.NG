"""Road ribbon from the reference line and surface bands (spec §6.3 level 3).

The same construction as STJ's tools/ribbon_usd.py, but returning MeshData directly so the
BeamNG side can write it as a Collada collision + visual shape. Without bands, the drivable
width (reference.centerline.width / width_profile) with surfaces.default is used.
"""

from __future__ import annotations

import math

import numpy as np

from ..vendor import stj_core as core
from .usd_mesh import MeshData, TriGroup


def _bands(doc, line):
    surf = doc.get("surfaces") or {}
    bands = list(surf.get("bands") or [])
    if bands:
        return bands
    default = surf.get("default")
    hw = core.half_widths(doc, 0.0)
    if default and hw:
        return [{"s_start": 0.0, "s_end": line.length, "t_min": -hw[1], "t_max": hw[0], "surface": default}]
    return []


def _in_band(line, band, s, t):
    lo, hi = band["s_start"], band["s_end"]
    on_s = lo <= s <= hi if lo <= hi else line.closed and (s >= lo or s <= hi)
    return on_s and band["t_min"] <= t <= band["t_max"]


def _smooth_offsetter(line):
    """point(s, t) with the heading blended across polyline vertices.

    ReferenceLine.point offsets with each segment's constant heading, so on the inner side of a
    bend the offset points of neighbouring segments overlap and the ribbon folds. Here each vertex
    takes the bisector heading of its two segments and the heading is interpolated along the
    segment, which keeps the offset curve smooth while |t| stays below the local bend radius.
    Lines with Hermite tangents are already smooth and use line.point directly.
    """
    if line.tangents:
        return line.point
    pts = line.points
    nseg = len(pts) - 1
    seg_h = [math.atan2(pts[i + 1][1] - pts[i][1], pts[i + 1][0] - pts[i][0]) for i in range(nseg)]

    def wrap(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    vh = []
    for i in range(nseg + 1):
        if i == 0:
            prev = seg_h[-1] if line.closed else seg_h[0]
            nxt = seg_h[0]
        elif i == nseg:
            prev = seg_h[-1]
            nxt = seg_h[0] if line.closed else seg_h[-1]
        else:
            prev, nxt = seg_h[i - 1], seg_h[i]
        vh.append(prev + 0.5 * wrap(nxt - prev))

    def point(s, t=0.0):
        i, s2 = line._segment(s)
        ds = line.s[i + 1] - line.s[i]
        u = 0.0 if ds < 1e-12 else (s2 - line.s[i]) / ds
        x, y, z = line._pos(i, u)
        h = vh[i] + u * wrap(vh[i + 1] - vh[i])
        return (x - t * math.sin(h), y + t * math.cos(h), z)

    return point


def build_ribbon(doc, line, step=4.0, uv_tile=4.0, z_offset=0.0) -> MeshData | None:
    """Quad strip along `line` split at every band edge; one TriGroup per surface id.

    Material names of the groups are the surface ids; UVs follow the road (u = t / tile, v = s / tile).
    """
    if line is None:
        return None
    bands = _bands(doc, line)
    if not bands:
        return None
    stations = set(line.s[:-1] if line.closed else line.s)
    stations.update(i * step for i in range(int(line.length // step) + 1))
    for b in bands:
        stations.update((b["s_start"], b["s_end"]))
    stations = sorted(s for s in stations if 0 <= s <= line.length)
    if line.closed and stations[-1] >= line.length - 1e-9:
        stations.pop()
    ts = sorted({b["t_min"] for b in bands} | {b["t_max"] for b in bands})
    k, n = len(ts), len(stations)
    offset = _smooth_offsetter(line)
    pts = np.array([offset(s, t) for s in stations for t in ts], dtype=float)
    pts[:, 2] += z_offset
    # one UV per point, except a closed ribbon needs its seam row duplicated for v continuity:
    # store UVs per point and an extra row for s = L
    uv = np.array([(t / uv_tile, s / uv_tile) for s in stations for t in ts], dtype=float)
    seam = None
    if line.closed:
        seam = len(uv)
        uv = np.vstack([uv, np.array([(t / uv_tile, line.length / uv_tile) for t in ts])])

    tris, tri_uv, sids = [], [], []
    for i in range(n if line.closed else n - 1):
        i1 = (i + 1) % n
        s0 = stations[i]
        s1 = stations[i1] if i1 else line.length
        s_mid = 0.5 * (s0 + s1)
        for j in range(k - 1):
            t_mid = 0.5 * (ts[j] + ts[j + 1])
            sid = None
            for b in bands:  # later bands win (spec §6.3)
                if _in_band(line, b, s_mid, t_mid):
                    sid = b["surface"]
            if sid is None:
                continue
            a, b_, c, d = i * k + j, i1 * k + j, i1 * k + j + 1, i * k + j + 1
            ua, ud = a, d
            ub, uc = (b_, c) if i1 else (seam + j, seam + j + 1)
            # CCW seen from above (+Z): along s, then to the left (+t)
            tris += [(a, b_, c), (a, c, d)]
            tri_uv += [(ua, ub, uc), (ua, uc, ud)]
            sids += [sid, sid]
    if not tris:
        return None
    tris = np.asarray(tris, dtype=np.int64)
    tri_uv = np.asarray(tri_uv, dtype=np.int64)
    sids = np.asarray(sids)
    # UV stream is indexed per corner in MeshData: build a corner array
    corner_uv = uv[tri_uv.reshape(-1)]
    corner_idx = np.arange(len(corner_uv), dtype=np.int64).reshape(-1, 3)
    md = MeshData(name="stj_road_ribbon", prim_path="", points=pts, uvs={"road": corner_uv})
    # flat-ish normals: per-corner from triangle normals
    e1 = pts[tris[:, 1]] - pts[tris[:, 0]]
    e2 = pts[tris[:, 2]] - pts[tris[:, 0]]
    fn = np.cross(e1, e2)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    md.normals = np.repeat(fn, 3, axis=0)
    for sid in dict.fromkeys(sids.tolist()):
        sel = np.nonzero(sids == sid)[0]
        md.groups.append(TriGroup(material=sid, material_path="", tri=tris[sel], tri_corner=corner_idx[sel],
                                  face_ids=sel))
    return md
