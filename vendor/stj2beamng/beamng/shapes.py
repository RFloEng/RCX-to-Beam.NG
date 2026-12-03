"""MeshData → BeamNG static shape (.dae) with the Torque node conventions.

    base00
      start01
        <name>_a<px>     visual meshes; the trailing number is the LOD size in pixels and must
                         follow a letter (an underscore before the digits breaks the shape)
        Colmesh-1        collision-only, invisible (the exact name is what makes it collision)

Materials are written as <material id="NAME-material" name="NAME">; the level's Material
definitions use mapTo = NAME.
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import numpy as np

from .collada import ColladaWriter, DaeGeometry, DaeGroup, DaeNode

LOD_PX = 500


def node_name(name: str) -> str:
    """A node name that does not end in digits (Torque would read them as a LOD size)."""
    s = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "mesh"
    if s[-1].isdigit():
        s += "x"
    return s


def smooth_normals(points: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted per-point normals."""
    n = np.zeros_like(points)
    fn = np.cross(points[tris[:, 1]] - points[tris[:, 0]], points[tris[:, 2]] - points[tris[:, 0]])
    weight = np.zeros(len(points))
    area = np.linalg.norm(fn, axis=1)
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
        np.add.at(weight, tris[:, k], area)
    length = np.linalg.norm(n, axis=1)
    # rcx2beamng: a face repeated with the opposite winding on the same points (RCX trees) cancels itself out, and a
    # zero normal renders black. Those points get "up", so both sides are lit alike.
    cancelled = length <= 1e-3 * weight
    n[~cancelled] /= length[~cancelled, None]
    n[cancelled] = (0.0, 0.0, 1.0)
    return n


def _pick_uv(md, prefer=("st", "UVMap", "uv", "road")):
    for k in prefer:
        if k in md.uvs:
            return md.uvs[k]
    return next((v for k, v in md.uvs.items() if k != "st2"), None)


def _welded(points: np.ndarray, tol: float = 0.001) -> list:
    """One number per point, the same for points within `tol` of each other (float coordinates far from the origin
    differ in their last digits)."""
    cells, ids, kept = {}, [], []
    for p in points:
        c = tuple(np.floor(p / tol).astype(np.int64).tolist())
        near = (i for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
                for i in cells.get((c[0] + dx, c[1] + dy, c[2] + dz), ()))
        found = next((i for i in near if np.abs(kept[i] - p).max() <= tol), None)
        if found is None:
            found = len(kept)
            kept.append(p)
            cells.setdefault(c, []).append(found)
        ids.append(found)
    return ids


def two_faced(md, g, keep: np.ndarray) -> np.ndarray:
    """rcx2beamng: mask of the kept triangles that still share their place with one facing the other way: the two sides
    are mapped differently, so each must be drawn from its own side only."""
    index = np.flatnonzero(keep)
    out = np.zeros(len(g.tri), bool)
    for order in (index, index[::-1]):       # one pass finds the later of each pair, the other the earlier
        part = SimpleNamespace(tri=g.tri[order], tri_corner=g.tri_corner[order])
        out[order[back_copies(md, part, looks=False)]] = True
    return out


def back_copies(md, g, looks: bool = True) -> np.ndarray:
    """rcx2beamng: mask of the group's triangles belonging to a flat patch that only repeats an earlier one from the
    other side (same corner positions, UVs and colours, same area, facing the opposite way). Whole patches are
    compared, because the two copies of a quad may be cut along different diagonals. `looks=False` compares places
    only."""
    streams = [md.uvs[k] for k in sorted(md.uvs)] if looks else []
    if looks and getattr(md, "colors", None) is not None:
        streams.append(md.colors)
    point = _welded(md.points[g.tri.reshape(-1)])
    keys = [[(point[3 * t + i],) + tuple(v for s in streams for v in np.round(s[g.tri_corner[t, i]], 3).tolist())
             for i in range(3)] for t in range(len(g.tri))]
    a, b, c = (md.points[g.tri[:, k]] for k in range(3))
    area = np.cross(b - a, c - a)
    unit = area / np.maximum(np.linalg.norm(area, axis=1, keepdims=True), 1e-12)

    # patches: triangles sharing an edge (run through in opposite directions) and facing the same way
    root = list(range(len(g.tri)))

    def find(t):
        while root[t] != t:
            root[t] = root[root[t]]
            t = root[t]
        return t

    edges = {}
    for t, k in enumerate(keys):
        for i in range(3):
            for other in edges.get((k[(i + 1) % 3], k[i]), ()):
                if np.dot(unit[t], unit[other]) > 0.999:
                    root[find(t)] = find(other)
            edges.setdefault((k[i], k[(i + 1) % 3]), []).append(t)
    patches = {}
    for t in range(len(g.tri)):
        patches.setdefault(find(t), []).append(t)

    waiting = {}                             # corner set -> area vectors of the patches that have no back copy yet
    drop = np.zeros(len(g.tri), bool)
    for tris in sorted(patches.values(), key=min):
        normal = area[tris].sum(axis=0)
        seen = waiting.setdefault(frozenset(k for t in tris for k in keys[t]), [])
        front = next((i for i, o in enumerate(seen)
                      if np.dot(normal, o) < 0 and np.linalg.norm(normal + o) <= 1e-3 * np.linalg.norm(o)), None)
        if front is None:
            seen.append(normal)
        else:
            del seen[front]
            drop[tris] = True

    # a patch can have more triangles than its back (a neighbour that is mapped differently): pair single triangles too
    paired = set()
    for tris in patches.values():
        if drop[tris].any():
            paired |= {t for t in tris}
            wanted = frozenset(k for t in tris for k in keys[t])
            paired |= {t for t in range(len(g.tri)) if set(keys[t]) <= wanted}
    single = {}
    for t in range(len(g.tri)):
        if t in paired:
            continue
        seen = single.setdefault(frozenset(keys[t]), [])
        front = next((i for i, o in enumerate(seen) if np.dot(area[t], area[o]) < 0), None)
        if front is None:
            seen.append(t)
        else:
            del seen[front]
            drop[t] = True
    return drop


def geometry_from_mesh(gid: str, md, material_name, origin=None, one_copy=None, one_sided=None) -> DaeGeometry:
    """One Collada geometry for a MeshData. `material_name(group) -> str` gives each group's material.
    `one_copy(material) -> bool` names the materials drawn from both sides: their back copies are left out.
    `one_sided(material) -> name` gives the one-sided twin used where both sides stay because they differ."""
    pts = md.points - (origin if origin is not None else 0.0)
    uv = _pick_uv(md)
    all_tris = np.concatenate([g.tri for g in md.groups]) if md.groups else np.zeros((0, 3), np.int64)
    if md.normals is not None:
        normals, per_corner = md.normals, True
    else:
        normals, per_corner = smooth_normals(md.points, all_tris), False
    uv2 = md.uvs.get("st2") if uv is not None else None
    colors = getattr(md, "colors", None)
    geo = DaeGeometry(id=gid, positions=pts, normals=normals, uvs=uv, uvs2=uv2, colors=colors)
    for g in md.groups:
        name = material_name(g)
        # normals were worked out above from both copies, so what is left is lit as before
        parts = [(name, slice(None))]
        if one_copy and one_copy(name):
            keep = ~back_copies(md, g)
            parts = [(name, keep)]
            if one_sided:
                twice = two_faced(md, g, keep)
                if twice.any():
                    parts = [(name, keep & ~twice), (one_sided(name), twice)]
        for material, mask in parts:
            tri, corner = g.tri[mask], g.tri_corner[mask]
            if not len(tri):
                continue
            geo.groups.append(DaeGroup(material=material, tri_pos=tri,
                                       tri_nrm=corner if per_corner else tri,
                                       tri_uv=corner if uv is not None else None,
                                       tri_uv2=corner if uv2 is not None else None,
                                       tri_col=corner if colors is not None else None))
    return geo


def merge_meshes(meshes, name="merged"):
    """Concatenate MeshData into one (keeps groups, re-indexes points and corners)."""
    from ..source.usd_mesh import MeshData, TriGroup
    pts, nrm, uvs, groups = [], [], [], []
    p_off = c_off = 0
    have_n = all(m.normals is not None for m in meshes)
    have_uv = all(_pick_uv(m) is not None for m in meshes)
    for m in meshes:
        ncorner = max((int(g.tri_corner.max()) + 1 for g in m.groups if len(g.tri_corner)), default=0)
        pts.append(m.points)
        if have_n:
            nrm.append(m.normals[:ncorner] if len(m.normals) >= ncorner else m.normals)
        if have_uv:
            uvs.append(_pick_uv(m)[:ncorner])
        for g in m.groups:
            groups.append(TriGroup(g.material, g.material_path, g.tri + p_off, g.tri_corner + c_off, g.face_ids))
        p_off += len(m.points)
        c_off += ncorner
    out = MeshData(name=name, prim_path="", points=np.concatenate(pts) if pts else np.zeros((0, 3)))
    if have_n and nrm:
        out.normals = np.concatenate(nrm)
    if have_uv and uvs:
        out.uvs = {"st": np.concatenate(uvs)}
    out.groups = groups
    return out


def write_shape(path, visual=(), collision=(), material_name=lambda g: g.material, origin=None,
                lod_px: int = LOD_PX, one_copy=None, one_sided=None) -> set:
    """Write a .dae; returns the set of material names it uses."""
    w = ColladaWriter()
    base = w.add_root(DaeNode("base00"))
    start = base.add(DaeNode("start01"))
    used = set()
    names = set()
    for i, md in enumerate(visual):
        nm = node_name(md.name)
        while nm in names:
            nm = node_name(f"{nm}_{chr(97 + i % 26)}")
        names.add(nm)
        geo = w.add_geometry(geometry_from_mesh(f"vis{i}_{nm}", md, material_name, origin, one_copy, one_sided))
        used |= {g.material for g in geo.groups}
        start.add(DaeNode(f"{nm}_a{lod_px}", geometry=geo.id))
    if collision:
        col = merge_meshes(list(collision), "collision") if len(collision) > 1 else collision[0]
        geo = w.add_geometry(geometry_from_mesh("Colmesh", col, material_name, origin))
        used |= {g.material for g in geo.groups}
        if not visual and geo.groups:
            # A shape with only Colmesh-1 has no detail level: BeamNG logs "Shape with invalid detail
            # levels". Add a 1 mm stub triangle as the visible LOD (collision type stays on the TSStatic).
            p0 = np.asarray(geo.positions[0], dtype=float)
            stub = np.array([p0, p0 + [0.001, 0, 0], p0 + [0, 0.001, 0]])
            sg = w.add_geometry(DaeGeometry(id="stub", positions=stub, normals=np.array([[0.0, 0.0, 1.0]]),
                                            groups=[DaeGroup(material=geo.groups[0].material,
                                                             tri_pos=np.array([[0, 1, 2]]),
                                                             tri_nrm=np.array([[0, 0, 0]]))]))
            start.add(DaeNode(f"stub_a{lod_px}", geometry=sg.id))
        start.add(DaeNode("Colmesh-1", geometry=geo.id))
    w.write(path)
    return used
