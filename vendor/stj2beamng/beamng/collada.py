"""Minimal COLLADA 1.4.1 writer for BeamNG static shapes.

Blender 5.x no longer ships a Collada exporter, and BeamNG's TSStatic loads .dae, so the
converter writes Collada itself: geometry with per-material <triangles>, materials whose
names are the BeamNG material `mapTo` names, and a node tree the caller lays out (LOD and
collision naming conventions live in shapes.py, not here).

Frame: Z_UP, metres. That is STJ's world frame and BeamNG's, so no axis conversion happens.
"""

from __future__ import annotations

import datetime as _dt
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

NS = "http://www.collada.org/2005/11/COLLADASchema"


def _fmt(arr) -> str:
    a = np.asarray(arr, dtype=float).ravel()
    return " ".join(f"{v:.6g}" for v in a)


def _ifmt(arr) -> str:
    return " ".join(str(int(v)) for v in np.asarray(arr).ravel())


@dataclass
class DaeGroup:
    material: str           # material symbol == BeamNG Material mapTo name
    tri_pos: np.ndarray     # (T, 3) indices into positions
    tri_nrm: np.ndarray | None = None  # (T, 3) indices into normals
    tri_uv: np.ndarray | None = None   # (T, 3) indices into uvs
    tri_uv2: np.ndarray | None = None  # (T, 3) indices into uvs2
    tri_col: np.ndarray | None = None  # (T, 3) indices into colors


@dataclass
class DaeGeometry:
    id: str
    positions: np.ndarray                 # (P, 3)
    normals: np.ndarray | None = None     # (N, 3)
    uvs: np.ndarray | None = None         # (U, 2)
    uvs2: np.ndarray | None = None        # (U2, 2) second UV set (TEXCOORD set 1)
    colors: np.ndarray | None = None      # (C, 3) vertex colours (RGB 0..1; a material with vertColor multiplies them in)
    groups: list = field(default_factory=list)


@dataclass
class DaeNode:
    name: str
    geometry: str | None = None           # geometry id
    matrix: np.ndarray | None = None      # 4x4 column-vector transform, None = identity
    children: list = field(default_factory=list)

    def add(self, child: "DaeNode") -> "DaeNode":
        self.children.append(child)
        return child


class ColladaWriter:
    def __init__(self):
        self.geometries: dict[str, DaeGeometry] = {}
        self.materials: dict[str, tuple] = {}   # name -> rgba
        self.roots: list[DaeNode] = []

    def add_material(self, name: str, rgba=(0.8, 0.8, 0.8, 1.0)):
        self.materials.setdefault(name, tuple(rgba))

    def add_geometry(self, geom: DaeGeometry):
        for g in geom.groups:
            self.add_material(g.material)
        self.geometries[geom.id] = geom
        return geom

    def add_root(self, node: DaeNode) -> DaeNode:
        self.roots.append(node)
        return node

    # ── XML ──
    def _asset(self, root):
        asset = ET.SubElement(root, "asset")
        contrib = ET.SubElement(asset, "contributor")
        ET.SubElement(contrib, "authoring_tool").text = "stj2beamng"
        now = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()
        ET.SubElement(asset, "created").text = now
        ET.SubElement(asset, "modified").text = now
        ET.SubElement(asset, "unit", name="meter", meter="1")
        ET.SubElement(asset, "up_axis").text = "Z_UP"

    def _source(self, parent, sid, data, params):
        data = np.asarray(data, dtype=float)
        src = ET.SubElement(parent, "source", id=sid)
        fa = ET.SubElement(src, "float_array", id=f"{sid}-array", count=str(data.size))
        fa.text = _fmt(data)
        tc = ET.SubElement(src, "technique_common")
        acc = ET.SubElement(tc, "accessor", source=f"#{sid}-array", count=str(len(data)), stride=str(len(params)))
        for p in params:
            ET.SubElement(acc, "param", name=p, type="float")

    def _geometry(self, lib, g: DaeGeometry):
        geo = ET.SubElement(lib, "geometry", id=f"{g.id}-mesh", name=g.id)
        mesh = ET.SubElement(geo, "mesh")
        self._source(mesh, f"{g.id}-pos", g.positions, "XYZ")
        if g.normals is not None:
            self._source(mesh, f"{g.id}-nrm", g.normals, "XYZ")
        if g.uvs is not None:
            self._source(mesh, f"{g.id}-uv", g.uvs, "ST")
        if g.uvs2 is not None:
            self._source(mesh, f"{g.id}-uv2", g.uvs2, "ST")
        if g.colors is not None:
            self._source(mesh, f"{g.id}-col", g.colors, "RGB")
        verts = ET.SubElement(mesh, "vertices", id=f"{g.id}-vtx")
        ET.SubElement(verts, "input", semantic="POSITION", source=f"#{g.id}-pos")
        for grp in g.groups:
            n = len(grp.tri_pos)
            if n == 0:
                continue
            tris = ET.SubElement(mesh, "triangles", material=f"{grp.material}-material", count=str(n))
            streams = [grp.tri_pos]
            ET.SubElement(tris, "input", semantic="VERTEX", source=f"#{g.id}-vtx", offset="0")
            off = 1
            if g.normals is not None and grp.tri_nrm is not None:
                ET.SubElement(tris, "input", semantic="NORMAL", source=f"#{g.id}-nrm", offset=str(off))
                streams.append(grp.tri_nrm)
                off += 1
            if g.uvs is not None and grp.tri_uv is not None:
                ET.SubElement(tris, "input", semantic="TEXCOORD", source=f"#{g.id}-uv", offset=str(off), set="0")
                streams.append(grp.tri_uv)
                off += 1
            if g.uvs2 is not None and grp.tri_uv2 is not None:
                ET.SubElement(tris, "input", semantic="TEXCOORD", source=f"#{g.id}-uv2", offset=str(off), set="1")
                streams.append(grp.tri_uv2)
                off += 1
            if g.colors is not None and grp.tri_col is not None:
                ET.SubElement(tris, "input", semantic="COLOR", source=f"#{g.id}-col", offset=str(off), set="0")
                streams.append(grp.tri_col)
                off += 1
            interleaved = np.stack([np.asarray(s, dtype=np.int64).reshape(-1) for s in streams], axis=1)
            ET.SubElement(tris, "p").text = _ifmt(interleaved)

    def _node(self, parent, node: DaeNode):
        el = ET.SubElement(parent, "node", id=node.name, name=node.name, type="NODE")
        m = np.eye(4) if node.matrix is None else np.asarray(node.matrix, dtype=float)
        ET.SubElement(el, "matrix", sid="transform").text = _fmt(m)  # row-major, column-vector convention
        if node.geometry:
            g = self.geometries[node.geometry]
            ig = ET.SubElement(el, "instance_geometry", url=f"#{g.id}-mesh", name=node.name)
            bm = ET.SubElement(ig, "bind_material")
            tc = ET.SubElement(bm, "technique_common")
            for mat in dict.fromkeys(grp.material for grp in g.groups):
                im = ET.SubElement(tc, "instance_material", symbol=f"{mat}-material", target=f"#{mat}-material")
                if g.uvs is not None:
                    ET.SubElement(im, "bind_vertex_input", semantic="UVMap", input_semantic="TEXCOORD", input_set="0")
                if g.uvs2 is not None:
                    ET.SubElement(im, "bind_vertex_input", semantic="UVMap_2", input_semantic="TEXCOORD", input_set="1")
        for c in node.children:
            self._node(el, c)

    def to_xml(self) -> ET.ElementTree:
        root = ET.Element("COLLADA", xmlns=NS, version="1.4.1")
        self._asset(root)
        lib_fx = ET.SubElement(root, "library_effects")
        lib_mat = ET.SubElement(root, "library_materials")
        for name, rgba in self.materials.items():
            fx = ET.SubElement(lib_fx, "effect", id=f"{name}-effect")
            prof = ET.SubElement(fx, "profile_COMMON")
            tech = ET.SubElement(prof, "technique", sid="common")
            lam = ET.SubElement(tech, "lambert")
            diff = ET.SubElement(lam, "diffuse")
            ET.SubElement(diff, "color", sid="diffuse").text = _fmt(rgba)
            m = ET.SubElement(lib_mat, "material", id=f"{name}-material", name=name)
            ET.SubElement(m, "instance_effect", url=f"#{name}-effect")
        lib_geo = ET.SubElement(root, "library_geometries")
        for g in self.geometries.values():
            self._geometry(lib_geo, g)
        lib_vs = ET.SubElement(root, "library_visual_scenes")
        vs = ET.SubElement(lib_vs, "visual_scene", id="Scene", name="Scene")
        for n in self.roots:
            self._node(vs, n)
        scene = ET.SubElement(root, "scene")
        ET.SubElement(scene, "instance_visual_scene", url="#Scene")
        return ET.ElementTree(root)

    def write(self, path):
        tree = self.to_xml()
        ET.indent(tree, space=" ")
        tree.write(str(path), encoding="utf-8", xml_declaration=True)
