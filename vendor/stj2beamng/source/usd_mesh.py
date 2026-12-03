"""Read OpenUSD meshes and their materials into engine-neutral, world-space triangle data.

Output is always STJ world frame (Z up, metres), which is also BeamNG's frame, so the BeamNG
writers never deal with axes. Attributes keep their own index streams (positions per point,
normals / UVs per corner), which is exactly how Collada <triangles> stores them, so nothing
is duplicated on the way through.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class TexRef:
    path: Path              # resolved file on disk
    channel: str = "rgb"    # which output of the texture is wired in (r, g, b, a, rgb)
    uv_set: str | None = None  # primvar the texture is sampled with (UsdPrimvarReader varname), None = default
    uv_xform: tuple = ()       # UsdTransform2d hops from the primvar to the texture, reader first: ((sx, sy, rot_deg, tx, ty), ...)


@dataclass
class MaterialInfo:
    name: str                       # UsdShade material prim name (what STJ bindings name)
    prim_path: str
    base_color: tuple = (0.8, 0.8, 0.8, 1.0)
    roughness: float = 0.5
    metallic: float = 0.0
    opacity: float = 1.0
    opacity_threshold: float = 0.0
    textures: dict = field(default_factory=dict)  # slot -> TexRef: base_color, normal, roughness, metallic, occlusion, opacity


@dataclass
class TriGroup:
    material: str            # material name ("" = none bound)
    material_path: str
    tri: np.ndarray          # (T, 3) point indices
    tri_corner: np.ndarray   # (T, 3) corner indices into the corner streams
    face_ids: np.ndarray     # (T,) source face index (for per-face primvars)


@dataclass
class MeshData:
    name: str
    prim_path: str
    points: np.ndarray                 # (P, 3) float64, world frame
    normals: np.ndarray | None = None  # (C, 3) per corner, world frame
    uvs: dict = field(default_factory=dict)  # uv name -> (C, 2) per corner
    groups: list = field(default_factory=list)  # [TriGroup]
    face_primvars: dict = field(default_factory=dict)  # name -> (F, k) uniform primvars (stj_surf_layers_* ...)
    corner_primvars: dict = field(default_factory=dict)  # name -> (C, k) faceVarying / vertex primvars expanded per corner
    double_sided: bool | None = None   # USD doubleSided as authored (STJ spec 7.2: for collision, both sides solid); None = not authored

    @property
    def triangle_count(self) -> int:
        return int(sum(len(g.tri) for g in self.groups))


def _pxr():
    try:
        from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf  # noqa: F401
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("reading USD meshes needs the pxr module (pip install usd-core, or run inside Blender)") from e
    return Usd, UsdGeom, UsdShade, Gf, Sdf


def open_stage(path, variant_selections=None):
    Usd, UsdGeom, *_ = _pxr()
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise RuntimeError(f"cannot open USD stage {path}")
    for set_name, choice in (variant_selections or {}).items():
        for prim in stage.Traverse():
            vs = prim.GetVariantSets()
            if vs.HasVariantSet(set_name):
                vs.GetVariantSet(set_name).SetVariantSelection(choice)
    return stage


def _stage_to_stj(stage):
    """4x4 (column-vector) matrix that takes stage coordinates to STJ metres, Z up."""
    _, UsdGeom, *_ = _pxr()
    m = np.eye(4)
    mpu = UsdGeom.GetStageMetersPerUnit(stage) or 1.0
    m[:3, :3] *= mpu
    if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.y:
        # (x, y, z)_STJ = (x, -z, y)_Yup  (spec §4.5)
        r = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
        m[:3, :3] = r @ m[:3, :3]
    return m


def _gf_to_np(gfm):
    # Gf matrices are row-vector (p' = p · M); return the column-vector equivalent
    return np.array([[gfm[i][j] for j in range(4)] for i in range(4)], dtype=float).T


def _corner_stream(primvar, interp, n_points, face_counts, corner_points):
    """Expand a primvar to one value per face corner."""
    vals = primvar.ComputeFlattened()
    if vals is None:
        return None
    arr = np.asarray(vals, dtype=float)
    if arr.ndim == 1:
        arr = arr[:, None]
    if interp == "faceVarying":
        return arr if len(arr) == len(corner_points) else None
    if interp in ("vertex", "varying"):
        return arr[corner_points] if len(arr) == n_points else None
    if interp == "uniform":
        return np.repeat(arr, face_counts, axis=0) if len(arr) == len(face_counts) else None
    if interp == "constant":
        return np.repeat(arr[:1], len(corner_points), axis=0)
    return None


def _triangulate(face_counts):
    """Fan triangulation: (T, 3) corner indices and (T,) face index."""
    starts = np.concatenate([[0], np.cumsum(face_counts)[:-1]])
    tris, fids = [], []
    for f, (c0, n) in enumerate(zip(starts, face_counts)):
        for k in range(1, n - 1):
            tris.append((c0, c0 + k, c0 + k + 1))
            fids.append(f)
    if not tris:
        return np.zeros((0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.asarray(tris, dtype=np.int64), np.asarray(fids, dtype=np.int64)


def _material_of(prim):
    _, _, UsdShade, *_ = _pxr()
    mat, _rel = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat:
        return mat.GetPrim().GetName(), str(mat.GetPath())
    return "", ""


def _is_closed(points, tp) -> bool:
    """True when (nearly) every edge is shared by exactly two triangles, vertices welded by position. Only a
    closed solid has a meaningful signed volume; an open ground patch must never be flipped by it."""
    ids = np.unique(np.round(points, 4), axis=0, return_inverse=True)[1].reshape(-1)
    t = ids[tp]
    e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = e[e[:, 0] != e[:, 1]]
    if len(e) == 0:
        return False
    _, counts = np.unique(e, axis=0, return_counts=True)
    return bool(np.mean(counts == 2) > 0.85)


def read_mesh(stage, prim, xf_extra=None) -> MeshData | None:
    Usd, UsdGeom, *_ = _pxr()
    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get(Usd.TimeCode.Default())
    counts = mesh.GetFaceVertexCountsAttr().Get()
    idx = mesh.GetFaceVertexIndicesAttr().Get()
    if not pts or not counts or not idx:
        return None
    points = np.asarray(pts, dtype=float)
    face_counts = np.asarray(counts, dtype=np.int64)
    corner_points = np.asarray(idx, dtype=np.int64)

    # world transform → STJ frame
    m = _stage_to_stj(stage) @ _gf_to_np(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    if xf_extra is not None:
        m = xf_extra @ m
    points = points @ m[:3, :3].T + m[:3, 3]
    nmat = np.linalg.inv(m[:3, :3]).T
    mirrored = np.linalg.det(m[:3, :3]) < 0

    tri_c, face_of_tri = _triangulate(face_counts)
    left = mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded
    if left != mirrored:  # flip winding to CCW-front in the output frame
        tri_c = tri_c[:, [0, 2, 1]]
    # A closed solid must have positive signed volume with CCW-front faces. Some exporters (RBR objects) write
    # the opposite winding while declaring rightHanded; those render inside out (culled outside, flipped normals).
    if len(tri_c) >= 30 and _is_closed(points, corner_points[tri_c]):
        tp = corner_points[tri_c]
        q = points - points.mean(axis=0)
        vol = float(np.einsum("ij,ij->i", q[tp[:, 0]], np.cross(q[tp[:, 1]], q[tp[:, 2]])).sum() / 6.0)
        box = float(np.prod(np.maximum(np.ptp(points, axis=0), 1e-6)))
        fn = np.cross(q[tp[:, 1]] - q[tp[:, 0]], q[tp[:, 2]] - q[tp[:, 0]])
        fl = np.linalg.norm(fn, axis=1)
        upish = float(np.sum(np.abs(fn[:, 2])) / max(float(fl.sum()), 1e-12)) > 0.6   # ground / decals: never a solid
        if vol < -0.02 * box and not upish:
            tri_c = tri_c[:, [0, 2, 1]]

    md = MeshData(name=prim.GetName(), prim_path=str(prim.GetPath()), points=points)
    ds_attr = UsdGeom.Mesh(prim).GetDoubleSidedAttr()
    if ds_attr and ds_attr.HasAuthoredValue():
        md.double_sided = bool(ds_attr.Get())

    # normals (attribute or primvar), per corner
    pv_api = UsdGeom.PrimvarsAPI(prim)
    nrm = None
    npv = pv_api.GetPrimvar("normals")
    if npv and npv.HasValue():
        nrm = _corner_stream(npv, npv.GetInterpolation(), len(points), face_counts, corner_points)
    elif mesh.GetNormalsAttr().HasValue():
        raw = np.asarray(mesh.GetNormalsAttr().Get(), dtype=float)
        interp = mesh.GetNormalsInterpolation()
        if interp == "faceVarying" and len(raw) == len(corner_points):
            nrm = raw
        elif len(raw) == len(points):
            nrm = raw[corner_points]
        elif interp == "uniform" and len(raw) == len(face_counts):
            nrm = np.repeat(raw, face_counts, axis=0)
    if nrm is not None:
        nrm = nrm @ nmat.T
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        md.normals = nrm

    # UVs and other primvars
    for pv in pv_api.GetPrimvars():
        name = pv.GetPrimvarName()
        if name in ("normals", "displayColor", "displayOpacity") or not pv.HasValue():
            continue
        interp = pv.GetInterpolation()
        tname = str(pv.GetTypeName())
        if tname.startswith(("texCoord2", "float2")) and interp != "uniform":
            s = _corner_stream(pv, interp, len(points), face_counts, corner_points)
            if s is not None and s.shape[1] == 2:
                is_uv = tname.startswith("texCoord2") or name in ("st", "uv", "UVMap") or name.startswith(("st_", "uv_", "UV"))
                if is_uv and not name.startswith("stj_"):
                    md.uvs[name] = s
                else:
                    md.corner_primvars[name] = s
        elif interp == "uniform":
            vals = pv.ComputeFlattened()
            if vals is not None and len(vals) == len(face_counts):
                a = np.asarray(vals)
                md.face_primvars[name] = a if a.ndim > 1 else a[:, None]
        elif interp in ("vertex", "faceVarying", "varying"):
            s = _corner_stream(pv, interp, len(points), face_counts, corner_points)
            if s is not None:
                md.corner_primvars[name] = s

    # material groups: GeomSubsets of the materialBind family, the rest takes the mesh's material
    tri_pts = corner_points[tri_c]
    assigned = np.full(len(face_counts), -1, dtype=np.int64)
    group_mats = []
    for subset in UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind"):
        faces = np.asarray(subset.GetIndicesAttr().Get() or [], dtype=np.int64)
        if faces.size == 0:
            continue
        group_mats.append(_material_of(subset.GetPrim()))
        assigned[faces] = len(group_mats) - 1
    if (assigned < 0).any():
        group_mats.append(_material_of(prim))
        assigned[assigned < 0] = len(group_mats) - 1
    tri_group = assigned[face_of_tri]
    # merge subsets bound to the same material
    by_mat = {}
    for gi, (mname, mpath) in enumerate(group_mats):
        sel = np.nonzero(tri_group == gi)[0]
        if sel.size == 0:
            continue
        by_mat.setdefault((mname, mpath), []).append(sel)
    for (mname, mpath), sels in by_mat.items():
        sel = np.sort(np.concatenate(sels))
        md.groups.append(TriGroup(material=mname, material_path=mpath, tri=tri_pts[sel],
                                  tri_corner=tri_c[sel], face_ids=face_of_tri[sel]))
    return md


def _prototype_roots(stage) -> tuple:
    """Path prefixes (with trailing '/') of every prim a UsdGeomPointInstancer lists as a prototype."""
    cached = getattr(stage, "_stj_proto_roots", None)
    if cached is not None:
        return cached
    Usd, UsdGeom, *_ = _pxr()
    roots = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.PointInstancer):
            for t in UsdGeom.PointInstancer(prim).GetPrototypesRel().GetTargets():
                roots.add(str(t))
    out = tuple(sorted(roots))
    try:
        stage._stj_proto_roots = out
    except AttributeError:
        pass
    return out


def iter_meshes(stage, root_path: str | None = None):
    """Yield every visible Mesh prim under root_path (default: whole stage), instance proxies included."""
    Usd, UsdGeom, *_ = _pxr()
    root = stage.GetPrimAtPath(root_path) if root_path else stage.GetPseudoRoot()
    if not root:
        return
    # Prototypes of a PointInstancer are only templates: placed by the instancer, not meshes of their own.
    protos = () if root_path else _prototype_roots(stage)
    predicate = Usd.PrimDefaultPredicate
    if root_path and root.IsAbstract():
        # rcx2beamng: a template under a `class` prim (the 2001 object models) is read when asked for by path
        predicate = Usd.PrimIsActive & Usd.PrimIsDefined & Usd.PrimIsLoaded
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies(predicate)):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        if protos:
            sp = str(prim.GetPath())
            if any(sp == r or sp.startswith(r + "/") for r in protos):
                continue
        img = UsdGeom.Imageable(prim)
        if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
            # rcx2beamng: asked for one subtree (a prototype), a hidden library above it does not hide it
            if not root_path or _hidden_within(UsdGeom, prim, root):
                continue
        yield prim


def _hidden_within(UsdGeom, prim, root) -> bool:
    """True when `prim` or a parent up to `root` itself says it is invisible."""
    while prim:
        attr = UsdGeom.Imageable(prim).GetVisibilityAttr()
        if attr and attr.Get() == UsdGeom.Tokens.invisible and prim.GetPath() != root.GetPath().GetParentPath():
            return True
        if prim.GetPath() == root.GetPath():
            return False
        prim = prim.GetParent()
    return False


def read_meshes(path, variant_selections=None, root_path=None) -> list[MeshData]:
    stage = open_stage(path, variant_selections)
    out = []
    for prim in iter_meshes(stage, root_path):
        md = read_mesh(stage, prim)
        if md is not None and md.groups:
            out.append(md)
    return out


# ── materials ──────────────────────────────────────────────────────────────

_SLOTS = {"diffuseColor": "base_color", "normal": "normal", "roughness": "roughness",
          "metallic": "metallic", "occlusion": "occlusion", "opacity": "opacity"}


def _texture_from_input(inp):
    _, _, UsdShade, *_ = _pxr()
    if not inp or not inp.HasConnectedSource():
        return None
    src, out_name, _ = inp.GetConnectedSource()
    shader = UsdShade.Shader(src.GetPrim())
    if not shader or shader.GetIdAttr().Get() != "UsdUVTexture":
        return None
    f = shader.GetInput("file")
    if not f:
        return None
    asset = f.Get()
    if asset is None:
        return None
    resolved = asset.resolvedPath or asset.path
    if not resolved:
        return None
    return TexRef(path=Path(resolved), channel=str(out_name), uv_set=_uv_set_of(shader), uv_xform=_uv_xform_of(shader))


def _uv_set_of(tex_shader):
    """Name of the primvar a UsdUVTexture reads its coordinates from (through Transform2d hops), or None."""
    _, _, UsdShade, *_ = _pxr()
    inp = tex_shader.GetInput("st")
    for _ in range(6):
        if not inp or not inp.HasConnectedSource():
            return None
        src, _, _ = inp.GetConnectedSource()
        sh = UsdShade.Shader(src.GetPrim())
        if not sh:
            return None
        sid = sh.GetIdAttr().Get()
        if sid and "PrimvarReader" in str(sid):
            vn = sh.GetInput("varname")
            if not vn:
                return None
            for _ in range(4):  # varname may be wired to a material interface input
                if not vn.HasConnectedSource():
                    break
                s2, n2, _ = vn.GetConnectedSource()
                nxt = UsdShade.Material(s2.GetPrim()).GetInput(n2) if s2.GetPrim().IsA(UsdShade.Material) else                     UsdShade.Shader(s2.GetPrim()).GetInput(n2)
                if not nxt:
                    break
                vn = nxt
            v = vn.Get()
            return str(v) if v else None
        inp = sh.GetInput("in")
    return None


def _uv_xform_of(tex_shader) -> tuple:
    """The UsdTransform2d hops between the primvar reader and the texture, reader side first. UsdTransform2d is
    out = rotate(in * scale, rotation deg) + translation; hops that are neutral are left out."""
    _, _, UsdShade, *_ = _pxr()
    hops = []
    inp = tex_shader.GetInput("st")
    for _ in range(6):
        if not inp or not inp.HasConnectedSource():
            break
        src, _, _ = inp.GetConnectedSource()
        sh = UsdShade.Shader(src.GetPrim())
        if not sh:
            break
        sid = str(sh.GetIdAttr().Get() or "")
        if "Transform2d" in sid:
            def g(n, d):
                i = sh.GetInput(n)
                v = i.Get() if i else None
                return d if v is None else v
            s, r, t = g("scale", (1.0, 1.0)), float(g("rotation", 0.0)), g("translation", (0.0, 0.0))
            hop = (float(s[0]), float(s[1]), r, float(t[0]), float(t[1]))
            if hop != (1.0, 1.0, 0.0, 0.0, 0.0):
                hops.append(hop)
        elif "PrimvarReader" in sid:
            break
        inp = sh.GetInput("in")
    return tuple(reversed(hops))


def apply_uv_transforms(md, usd_mats) -> int:
    """Bake each material's texture UV transform (scale / rotation / offset) into the mesh UVs of the faces that use it,
    since a Collada material has no UV transform. Returns the number of corners changed."""
    if not md.uvs:
        return 0
    default = next((k for k in ("st", "UVMap", "uv", "road") if k in md.uvs), next(iter(md.uvs)))
    changed, done = 0, {}
    for g in md.groups:
        um = material_for(usd_mats, g)
        tex = um.textures.get("base_color") if um else None
        if tex is None or not tex.uv_xform:
            continue
        key = "st" if "st" in md.uvs else (tex.uv_set if tex.uv_set in md.uvs else default)
        if key not in done:
            md.uvs[key] = np.array(md.uvs[key], dtype=float, copy=True)
            done[key] = True
        c = g.tri_corner.ravel()
        uv = md.uvs[key][c]
        for sx, sy, rot, tx, ty in tex.uv_xform:
            uv = uv * np.array([sx, sy])
            if rot:
                a = np.radians(rot)
                ca, sa = np.cos(a), np.sin(a)
                uv = np.stack([uv[:, 0] * ca - uv[:, 1] * sa, uv[:, 0] * sa + uv[:, 1] * ca], axis=1)
            uv = uv + np.array([tx, ty])
        md.uvs[key][c] = uv
        changed += len(c)
    return changed


def read_materials(stage) -> dict:
    """{material name: MaterialInfo} for every UsdShade material with a UsdPreviewSurface."""
    Usd, _, UsdShade, *_ = _pxr()
    out = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        mat = UsdShade.Material(prim)
        info = MaterialInfo(name=prim.GetName(), prim_path=str(prim.GetPath()))
        surf = mat.ComputeSurfaceSource()[0]
        if surf and surf.GetIdAttr().Get() == "UsdPreviewSurface":
            for inp_name, slot in _SLOTS.items():
                inp = surf.GetInput(inp_name)
                if not inp:
                    continue
                tex = _texture_from_input(inp)
                if tex:
                    info.textures[slot] = tex
                    continue
                val = inp.Get()
                if val is None:
                    continue
                if slot == "base_color":
                    info.base_color = (float(val[0]), float(val[1]), float(val[2]), info.base_color[3])
                elif slot in ("roughness", "metallic", "opacity"):
                    setattr(info, slot, float(val))
            thr = surf.GetInput("opacityThreshold")
            if thr and thr.Get() is not None:
                info.opacity_threshold = float(thr.Get())
        if "opaque" in info.name.lower() and (info.opacity_threshold > 0 or "opacity" in info.textures):
            # RBR "...PlateOpaque" atlases keep unrelated data in alpha; the exporter still wires it as opacity,
            # which would cut holes in the ground. The name says opaque: believe it.
            info.textures.pop("opacity", None)
            info.opacity_threshold = 0.0
        out[info.name] = info          # by name: ambiguous when scopes reuse a name (last wins) ...
        out[info.prim_path] = info     # ... so also by full path, which TriGroup.material_path matches
    return out


def material_for(usd_mats: dict, group):
    """MaterialInfo of a TriGroup: by prim path first (unambiguous), then by name."""
    return usd_mats.get(group.material_path) or usd_mats.get(group.material)
