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
    for k in range(3):
        np.add.at(n, tris[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return n


def _pick_uv(md, prefer=("st", "UVMap", "uv", "road")):
    for k in prefer:
        if k in md.uvs:
            return md.uvs[k]
    return next((v for k, v in md.uvs.items() if k != "st2"), None)


def geometry_from_mesh(gid: str, md, material_name, origin=None) -> DaeGeometry:
    """One Collada geometry for a MeshData. `material_name(group) -> str` gives each group's material."""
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
        geo.groups.append(DaeGroup(material=material_name(g), tri_pos=g.tri,
                                   tri_nrm=g.tri_corner if per_corner else g.tri,
                                   tri_uv=g.tri_corner if uv is not None else None,
                                   tri_uv2=g.tri_corner if uv2 is not None else None,
                                   tri_col=g.tri_corner if colors is not None else None))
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
                lod_px: int = LOD_PX) -> set:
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
        geo = w.add_geometry(geometry_from_mesh(f"vis{i}_{nm}", md, material_name, origin))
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
