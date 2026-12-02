"""Mesh reduction by vertex clustering (no external library): vertices falling in the same 3-D grid cell merge into one,
triangles that collapse are dropped. Meant for far terrain tiles, which are close to a height field."""
from __future__ import annotations

import numpy as np


def _cluster(md, ratio: float) -> tuple[int, int]:
    """Fallback without libraries: reduce `md` (a MeshData) in place towards `ratio` (0..1) of its vertices. Per-corner streams (normals, UV sets,
    corner primvars) keep the values of the first corner that fell into each cluster, so material seams stay put and
    nothing is averaged across UV islands. Returns (triangles before, triangles after)."""
    before = md.triangle_count
    if ratio >= 0.999 or not md.groups or before == 0:
        return before, before
    T = np.concatenate([g.tri for g in md.groups])
    used = np.unique(T)
    P = md.points[used]
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = np.maximum(hi - lo, 1e-6)
    target = max(8.0, ratio * len(used))
    # terrain is ~2.5-D: size the cell on the plan area, the height only adds a little
    s = float(np.sqrt(ext[0] * ext[1] / target))
    if not np.isfinite(s) or s <= 0:
        return before, before
    for _ in range(6):                          # nudge the cell until the vertex count is near the target
        key = np.floor((P - lo) / s).astype(np.int64)
        flat = key[:, 0] * 73856093 ^ key[:, 1] * 19349663 ^ key[:, 2] * 83492791
        _, inv = np.unique(flat, return_inverse=True)
        n = int(inv.max()) + 1
        if n > target * 1.25:
            s *= 1.15
        elif n < target * 0.6:
            s /= 1.15
        else:
            break
    cluster = np.full(len(md.points), -1, dtype=np.int64)
    cluster[used] = inv
    new_points = np.zeros((n, 3))
    cnt = np.bincount(inv, minlength=n).astype(float)
    for k in range(3):
        new_points[:, k] = np.bincount(inv, weights=P[:, k], minlength=n) / cnt
    # first corner of each cluster supplies its per-corner attributes
    all_corner = np.concatenate([g.tri_corner for g in md.groups])
    c_of_corner = cluster[T]
    first = np.full(n, -1, dtype=np.int64)
    flatc, flatk = all_corner.ravel(), c_of_corner.ravel()
    order = np.arange(len(flatk))[::-1]
    first[flatk[order]] = flatc[order]               # earliest occurrence wins (written last)
    ok = first >= 0
    keep_src = np.where(ok, first, 0)
    if md.normals is not None:
        md.normals = np.asarray(md.normals)[keep_src]
    md.uvs = {k: np.asarray(v)[keep_src] for k, v in md.uvs.items()}
    md.corner_primvars = {k: np.asarray(v)[keep_src] for k, v in md.corner_primvars.items()}
    from .usd_mesh import TriGroup
    groups = []
    for g in md.groups:
        t = cluster[g.tri]
        good = (t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])
        if not good.any():
            continue
        groups.append(TriGroup(g.material, g.material_path, t[good], t[good].copy(), g.face_ids[good]))
    md.points = new_points
    md.groups = groups
    return before, md.triangle_count


_WELD_UV = ("st", "UVMap_001", "UVMap_002")      # the UV sets a material can sample; others only follow by proximity


def _quadric(md, ratio: float):
    """Quadric edge collapse (MeshLab, via pymeshlab) on the mesh with corners welded by position + sampled UV sets, so UV
    seams stay boundaries (kept in place: no cracks between tiles, no stretched UVs). Per-corner attributes come from the
    nearest corner of the nearest original triangle. Returns (before, after) or None when pymeshlab/scipy are missing."""
    try:
        import pymeshlab as pm
        from scipy.spatial import cKDTree
    except ImportError:
        return None
    from .usd_mesh import TriGroup
    before = md.triangle_count
    T = np.concatenate([g.tri for g in md.groups])
    C = np.concatenate([g.tri_corner for g in md.groups])
    gid = np.concatenate([np.full(len(g.tri), k) for k, g in enumerate(md.groups)])
    fid = np.concatenate([g.face_ids for g in md.groups])
    cols = [np.round(md.points[T.ravel()] * 1000)] + [np.round(np.asarray(v)[C.ravel()][:, :2] * 4096)
                                                          for k, v in md.uvs.items() if k in _WELD_UV]
    _, first, inv = np.unique(np.concatenate(cols, axis=1), axis=0, return_index=True, return_inverse=True)
    V = md.points[T.ravel()[first]]
    F = inv.reshape(-1, 3).astype(np.int32)
    ms = pm.MeshSet()
    ms.add_mesh(pm.Mesh(vertex_matrix=V, face_matrix=F))
    ms.apply_filter("meshing_decimation_quadric_edge_collapse", targetfacenum=max(8, int(len(F) * ratio)),
                    preserveboundary=True, boundaryweight=3.0, preservenormal=True, planarquadric=True, autoclean=False)
    cm = ms.current_mesh()
    V2, F2 = cm.vertex_matrix(), cm.face_matrix()
    if len(F2) == 0:
        return None
    # attribute transfer: nearest original triangle, then its corner nearest to each new corner
    ofp = md.points[T]                                         # (nf, 3 corners, 3)
    _, fi = cKDTree(ofp.mean(axis=1)).query(V2[F2].mean(axis=1))
    newp = V2[F2]                                              # (nf2, 3, 3)
    dist = np.linalg.norm(ofp[fi][:, None, :, :] - newp[:, :, None, :], axis=3)      # (nf2, new corner, old corner)
    pick = np.argmin(dist, axis=2)                             # (nf2, 3)
    src = C.reshape(-1, 3)[fi][np.arange(len(fi))[:, None], pick].ravel()           # original corner ids, (3*nf2,)
    if md.normals is not None:
        md.normals = np.asarray(md.normals)[src]
    md.uvs = {k: np.asarray(v)[src] for k, v in md.uvs.items()}
    md.corner_primvars = {k: np.asarray(v)[src] for k, v in md.corner_primvars.items()}
    corner = np.arange(len(F2) * 3).reshape(-1, 3)
    groups = []
    for k, g in enumerate(md.groups):
        sel = np.nonzero(gid[fi] == k)[0]
        if len(sel):
            groups.append(TriGroup(g.material, g.material_path, F2[sel], corner[sel], fid[fi][sel]))
    md.points = V2
    md.groups = groups
    return before, md.triangle_count


def decimate(md, ratio: float) -> tuple[int, int]:
    """Reduce `md` in place towards `ratio` of its triangles: UV-seam-preserving quadric collapse when pymeshlab and scipy
    are installed, otherwise plain vertex clustering. Returns (triangles before, triangles after)."""
    if ratio >= 0.999 or not md.groups or md.triangle_count == 0:
        n = md.triangle_count
        return n, n
    out = _quadric(md, ratio)
    return out if out is not None else _cluster(md, ratio)
