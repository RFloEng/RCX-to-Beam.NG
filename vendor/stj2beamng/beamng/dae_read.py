"""Read the vertex positions of a Collada (.dae) shape, for the asset preview of the chooser.

Only points are needed (a silhouette, not a render). BeamNG shapes carry several levels of detail, billboards and
collision meshes as separate nodes; the visible one with the highest detail number is used. Node transforms are applied,
and Y_UP files are turned to Z up (the frame of the STJ and of the converter).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np

_SKIP = re.compile(r"^(col|colmesh|collision|base|start|billboard|bb|ground_ao|shadow)", re.I)
_DETAIL = re.compile(r"(\d+)$")


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _floats(el) -> np.ndarray:
    return np.array((el.text or "").split(), dtype=np.float64)


def _geometry_points(geom) -> np.ndarray | None:
    mesh = next((c for c in geom if _local(c.tag) == "mesh"), None)
    if mesh is None:
        return None
    sources = {s.get("id"): s for s in mesh if _local(s.tag) == "source"}
    verts = next((v for v in mesh if _local(v.tag) == "vertices"), None)
    src_id = None
    if verts is not None:
        for inp in verts:
            if _local(inp.tag) == "input" and inp.get("semantic") == "POSITION":
                src_id = (inp.get("source") or "").lstrip("#")
    src = sources.get(src_id)
    if src is None:
        src = next(iter(sources.values()), None)
    if src is None:
        return None
    arr = next((a for a in src if _local(a.tag) == "float_array"), None)
    if arr is None:
        return None
    flat = _floats(arr)
    return flat[: len(flat) // 3 * 3].reshape(-1, 3) if len(flat) >= 3 else None


def _geometry_triangles(geom, npts_by_source) -> np.ndarray | None:
    """(M, 3) vertex indices of the triangles / polylists of a geometry (indices into its POSITION source)."""
    mesh = next((c for c in geom if _local(c.tag) == "mesh"), None)
    if mesh is None:
        return None
    out = []
    for prim in mesh:
        t = _local(prim.tag)
        if t not in ("triangles", "polylist", "polygons"):
            continue
        inputs = [i for i in prim if _local(i.tag) == "input"]
        if not inputs:
            continue
        stride = max(int(i.get("offset", 0)) for i in inputs) + 1
        vtx = next((i for i in inputs if i.get("semantic") == "VERTEX"), None)
        if vtx is None:
            continue
        off = int(vtx.get("offset", 0))
        if t == "triangles":
            p = next((c for c in prim if _local(c.tag) == "p"), None)
            if p is None or not p.text:
                continue
            idx = np.array(p.text.split(), dtype=np.int64).reshape(-1, stride)[:, off]
            out.append(idx[: len(idx) // 3 * 3].reshape(-1, 3))
        elif t == "polylist":
            vc = next((c for c in prim if _local(c.tag) == "vcount"), None)
            p = next((c for c in prim if _local(c.tag) == "p"), None)
            if vc is None or p is None or not p.text:
                continue
            counts = np.array(vc.text.split(), dtype=np.int64)
            idx = np.array(p.text.split(), dtype=np.int64).reshape(-1, stride)[:, off]
            pos = 0
            for n in counts:
                face = idx[pos:pos + n]
                pos += n
                for k in range(1, n - 1):
                    out.append(face[[0, k, k + 1]][None, :])
    return np.vstack(out) if out else None


def _node_matrix(node) -> np.ndarray:
    m = np.eye(4)
    for c in node:
        if _local(c.tag) == "matrix":
            v = _floats(c)
            if len(v) == 16:
                m = m @ v.reshape(4, 4)
    return m


def read_dae_points(raw: bytes, limit: int = 600) -> np.ndarray | None:
    """(N, 3) points of the visible mesh, at most `limit` of them (evenly spread); None if nothing readable."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    geoms = {g.get("id"): g for g in root.iter() if _local(g.tag) == "geometry"}
    up = next((u.text.strip() for u in root.iter() if _local(u.tag) == "up_axis" and u.text), "Z_UP")
    found = []        # (node name, points in the file's frame)

    def walk(node, parent):
        m = parent @ _node_matrix(node)
        for c in node:
            t = _local(c.tag)
            if t == "node":
                walk(c, m)
            elif t == "instance_geometry":
                g = geoms.get((c.get("url") or "").lstrip("#"))
                pts = _geometry_points(g) if g is not None else None
                if pts is not None and len(pts):
                    h = np.c_[pts, np.ones(len(pts))] @ m.T
                    found.append((node.get("name") or node.get("id") or "", h[:, :3]))

    scene = next((n for n in root.iter() if _local(n.tag) == "visual_scene"), None)
    if scene is not None:
        for n in scene:
            if _local(n.tag) == "node":
                walk(n, np.eye(4))
    if not found:
        for g in geoms.values():
            pts = _geometry_points(g)
            if pts is not None and len(pts):
                found.append((g.get("name") or "", pts))
    if not found:
        return None
    visible = [f for f in found if not _SKIP.match(f[0])] or found
    sized = [(int(_DETAIL.search(n).group(1)) if _DETAIL.search(n) else -1, p) for n, p in visible]
    best = max(s for s, _ in sized)
    pts = np.vstack([p for s, p in sized if s == best])
    if up.upper() == "Y_UP":
        pts = np.c_[pts[:, 0], -pts[:, 2], pts[:, 1]]
    if len(pts) > limit:
        pts = pts[np.linspace(0, len(pts) - 1, limit).astype(int)]
    return pts


def read_dae_mesh(raw: bytes, max_tris: int = 20000):
    """(vertices (N, 3), triangles (M, 3)) of the visible mesh, Z up; None if nothing readable.
    Same node choice as `read_dae_points`; triangles beyond `max_tris` are thinned evenly."""
    try:
        root = ET.fromstring(raw)
    except ET.ParseError:
        return None
    geoms = {g.get("id"): g for g in root.iter() if _local(g.tag) == "geometry"}
    up = next((u.text.strip() for u in root.iter() if _local(u.tag) == "up_axis" and u.text), "Z_UP")
    found = []        # (node name, vertices in the file's frame, triangles)

    def add(name, g, m):
        pts, tri = _geometry_points(g), _geometry_triangles(g, None)
        if pts is None or tri is None or not len(tri):
            return
        h = np.c_[pts, np.ones(len(pts))] @ m.T
        found.append((name, h[:, :3], tri))

    def walk(node, parent):
        m = parent @ _node_matrix(node)
        for c in node:
            t = _local(c.tag)
            if t == "node":
                walk(c, m)
            elif t == "instance_geometry":
                g = geoms.get((c.get("url") or "").lstrip("#"))
                if g is not None:
                    add(node.get("name") or node.get("id") or "", g, m)

    scene = next((n for n in root.iter() if _local(n.tag) == "visual_scene"), None)
    if scene is not None:
        for n in scene:
            if _local(n.tag) == "node":
                walk(n, np.eye(4))
    if not found:
        for g in geoms.values():
            add(g.get("name") or "", g, np.eye(4))
    if not found:
        return None
    visible = [f for f in found if not _SKIP.match(f[0])] or found
    sized = [(int(_DETAIL.search(n).group(1)) if _DETAIL.search(n) else -1, v, t) for n, v, t in visible]
    best = max(z[0] for z in sized)
    verts, tris, base = [], [], 0
    for sz, v, t in sized:
        if sz == best:
            verts.append(v)
            tris.append(t + base)
            base += len(v)
    verts, tris = np.vstack(verts), np.vstack(tris)
    if up.upper() == "Y_UP":
        verts = np.c_[verts[:, 0], -verts[:, 2], verts[:, 1]]
    if len(tris) > max_tris:
        tris = tris[np.linspace(0, len(tris) - 1, max_tris).astype(int)]
    return verts, tris
