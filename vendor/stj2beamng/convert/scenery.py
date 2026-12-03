"""scenery (spec §8.1, §8.2, §8.4) → forest items, GroundCover and TSStatic props.

Each prototype's asset comes from the STJ (its own mesh as a .dae) or from vanilla BeamNG (catalog
in beamng/vanilla_shapes.py), per `ctx.opts.use_stj("vegetation" | "objects", has_mesh)`. An
`x_beamng` block on the prototype (engine-native names, spec §8.1) wins over the catalog pick; the
STJ's own mesh is only used when the asset source says so. When neither exists a simple generated
shape stands in and the report says so.

    vegetation (tree, bush, grass, groundcover, flowers, crop, rock) → ForestItemData + forest4 items
                                                                       (GroundCover for terrain-layer scatter)
    everything else                                                   → one TSStatic per instance
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

import numpy as np

from ..beamng import forest as fo
from ..beamng import images, props, shapes, vanilla_shapes as vs
from ..beamng.level import matrix_from_rows, yaw_matrix
from ..beamng.vanilla_install import VanillaInstall
from ..source import usd_mesh
from ..source.usd_mesh import MeshData, TriGroup
from ..vendor import stj_core as core
from .context import G_OBJECTS, G_PROPS, G_VEGETATION, Ctx
from .roads import _merge_uv_sets, _other_uv_set
from .surfaces import default_signal_state

VEGETATION = {"tree", "bush", "grass", "groundcover", "flowers", "crop", "rock"}
GROUNDCOVER_CLASSES = {"grass", "groundcover", "flowers", "crop", "bush"}
PHYSICAL_MODES = {"movable", "breakable", "tethered", "bendable"}
STJ_SHAPE_DIR = "art/shapes/stj/scenery"
GRASS_CLASSES = {"grass", "groundcover", "flowers"}     # what --grass-distance limits
GC_MAX_ELEMENTS = 650_000
GC_MAX_RADIUS = 160.0


def _tilt_matrix(heading: float, pitch: float, roll: float):
    """The textbook rotation Rz(heading) . Ry(pitch) . Rx(roll) of a tilted instance row (STJ spec 7.8)."""
    ch, sh, cp, sp, cr, sr = (math.cos(heading), math.sin(heading), math.cos(pitch), math.sin(pitch),
                              math.cos(roll), math.sin(roll))
    rz = np.array([[ch, -sh, 0], [sh, ch, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


class _RoadNear:
    """Which points lie within `dist` metres of the reference line: a raster of 2 m cells stamped with discs along the line."""

    CELL = 2.0

    def __init__(self, line, dist: float):
        c = self.CELL
        s = np.arange(0.0, float(line.length), c * 0.5)
        pts = np.array([line.point(float(v))[:2] for v in s]) if len(s) else np.zeros((0, 2))
        self.ok = len(pts) > 0
        if not self.ok:
            return
        self.x0, self.y0 = pts.min(axis=0) - dist - 2 * c
        hi = pts.max(axis=0) + dist + 2 * c
        self.nx, self.ny = int((hi[0] - self.x0) / c) + 1, int((hi[1] - self.y0) / c) + 1
        self.mask = np.zeros((self.ny, self.nx), dtype=bool)
        ix = np.rint((pts[:, 0] - self.x0) / c).astype(int)
        iy = np.rint((pts[:, 1] - self.y0) / c).astype(int)
        r = int(math.ceil(dist / c))
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if (dx * c) ** 2 + (dy * c) ** 2 <= dist * dist:
                    self.mask[np.clip(iy + dy, 0, self.ny - 1), np.clip(ix + dx, 0, self.nx - 1)] = True

    def near(self, xs, ys):
        xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
        ix = np.rint((xs - self.x0) / self.CELL).astype(int)
        iy = np.rint((ys - self.y0) / self.CELL).astype(int)
        inside = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        out = np.zeros(len(xs), dtype=bool)
        out[inside] = self.mask[iy[inside], ix[inside]]
        return out


def category(proto: dict) -> str:
    return "vegetation" if (proto.get("class") or "other") in VEGETATION else "objects"


def _safe(s) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", str(s)).strip("_") or "x"


# ── helpers on the STJ mesh of a prototype ───────────────────────────────────

def stj_prim_meshes(ctx: Ctx, proto: dict):
    """(stage, [MeshData in the prim's own frame]) for the prototype's mesh, or None when the STJ has no asset.

    The prim's origin becomes the shape origin: meshes are read in the node's local space (the node's
    world transform is undone), so an instance transform places the shape where the prim's origin was.
    """
    mesh = proto.get("mesh")
    if not isinstance(mesh, dict) or not mesh.get("mesh_ref"):
        return None
    entry = ctx.track.mesh_entry(mesh["mesh_ref"])
    if not entry or not entry.get("uri"):
        return None
    path = ctx.track.uri(entry["uri"])
    if not path.exists() or not core.is_usd(path):
        return None
    try:
        stage = usd_mesh.open_stage(path, ctx.track.usd_variant_selections)
        node = mesh.get("node") or mesh.get("prim")
        prim = None
        if node:
            prim = stage.GetPrimAtPath(node) if str(node).startswith("/") else None
            if prim is None or not prim:
                prim = next((p for p in stage.Traverse() if p.GetName() == node), None)
            if prim is None or not prim:
                return None
        mds = read_local_meshes(stage, prim)
    except RuntimeError:
        return None
    return (stage, mds) if mds else None


def read_local_meshes(stage, prim=None) -> list:
    """Meshes below `prim` (the whole stage when None) in the local space of `prim`, STJ axes and metres."""
    Usd, UsdGeom, *_ = usd_mesh._pxr()
    xf = None
    root = None
    if prim is not None:
        root = str(prim.GetPath())
        s = usd_mesh._stage_to_stj(stage)
        l2w = usd_mesh._gf_to_np(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        # read_mesh applies S @ L2W(mesh); we want S @ inv(L2W(prim)) @ L2W(mesh)
        xf = s @ np.linalg.inv(l2w) @ np.linalg.inv(s)
    out = []
    for p in usd_mesh.iter_meshes(stage, root):
        md = usd_mesh.read_mesh(stage, p, xf_extra=xf)
        if md is not None and md.groups:
            out.append(md)
    return out


# ── generated stand-in shapes ────────────────────────────────────────────────

def _box(sx, sy, h, name) -> MeshData:
    x, y = sx / 2, sy / 2
    pts = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0], [-x, -y, h], [x, -y, h], [x, y, h], [-x, y, h]], float)
    tri = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                    [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.int64)
    return _mesh(name, pts, tri)


def _cylinder(r, h, name, n=12) -> MeshData:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], axis=1)
    pts = np.vstack([np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, h)], [[0, 0, 0], [0, 0, h]]])
    bc, tc = 2 * n, 2 * n + 1
    tri = []
    for i in range(n):
        j = (i + 1) % n
        tri += [[i, j, n + j], [i, n + j, n + i], [tc, n + i, n + j], [bc, j, i]]
    return _mesh(name, pts, np.asarray(tri, dtype=np.int64))


def _mesh(name, pts, tri) -> MeshData:
    return MeshData(name=name, prim_path="", points=pts,
                    groups=[TriGroup("", "", tri, tri.copy(), np.arange(len(tri)))])


_CLASS_COLOR = {"tree": (0.18, 0.4, 0.15), "bush": (0.25, 0.45, 0.18), "grass": (0.4, 0.6, 0.25),
                "rock": (0.5, 0.48, 0.45), "barrier": (0.75, 0.75, 0.72), "tyre_wall": (0.12, 0.12, 0.12),
                "building": (0.7, 0.66, 0.6), "spectators": (0.8, 0.55, 0.3), "prop": (0.95, 0.45, 0.1)}


# ── resolved prototype ───────────────────────────────────────────────────────

def _variant_ranges(layer, rs, smin, smax):
    """Per-prototype (min, max) scale arrays. DR2 scatter layers carry one scale range per variant in x_dr2.variants
    (name 't09_04' belongs to prototype 'grass_t09_04'); layer.scale_range is only the span of all of them, so using it for
    every prototype made 0.2-0.4 tufts as large as the 3.0 ones."""
    var = {}
    for v in ((layer.get("x_dr2") or {}).get("variants") or []):
        a, b = v.get("scale_min"), v.get("scale_max")
        if v.get("name") and a is not None and b is not None:
            var[str(v["name"])] = (min(a, b), max(a, b))
    lo, hi = np.full(len(rs), float(smin)), np.full(len(rs), float(smax))
    for i, (r, _) in enumerate(rs):
        pid = getattr(r, "pid", "") or ""
        for name, (a, b) in var.items():
            if pid.endswith(name):
                lo[i], hi[i] = a, b
                break
    return lo, hi


@dataclass
class Resolved:
    pid: str
    cat: str                       # vegetation | objects
    source: str                    # stj | vanilla | generated
    shape: str                     # virtual path of the .dae
    internal: str = ""             # forest item name (vegetation)
    collides: bool = False
    scale_mul: float = 1.0
    yaw_offset: float = 0.0
    user_yaw: float = 0.0          # radians, from the mapping 'yaw' (degrees): the user's correction, added to the automatic yaw
    user_dz: float = 0.0           # metres, from the mapping 'dz': lifts or sinks the instances
    auto_scale: float = 1.0        # the converter's own scale before the user's
    outline: list | None = None    # sample of the STJ mesh points (only when options.collect_outlines)
    prop: tuple | None = None      # (jbeam, part config): spawned as a BeamNG physical prop instead of a static shape
    stj_yaw: float = 0.0           # extra yaw when the STJ prototype's long axis is Y (instances placed by matrix)
    vanilla: object = None         # VanillaShape when source == vanilla
    forest_over: dict = field(default_factory=dict)  # x_beamng forest_item fields
    proxy: bool = False            # the STJ mesh is an untextured collision proxy (RBR *_COL shapes): no visible mesh


def _collision_mode(proto: dict, cls: str) -> str:
    c = proto.get("collision")
    # rcx2beamng: the RCX reader takes collision from the game data (object_contacts.py), so its "none" stays "none"
    if c == "none" and cls == "tree" and "x_rcx" not in proto:
        return "trunk"       # a car should hit a tree even when the source declares none (RBR/DR2 trees often do)
    if c:
        return c
    if cls == "tree":
        return "trunk"
    if cls in ("rock", "barrier", "tyre_wall", "fence", "building", "pole", "sign", "prop"):
        return "mesh"
    return "none"


def _snow_bank(pid, proto) -> bool:
    """A snow wall / bank (RBR 'Snowwall' surface): BeamNG has no vanilla snow bank, and a concrete barrier is wrong."""
    surf = str(((proto.get("x_rbr") or {}).get("surface")) or "")
    return "snow" in surf.lower() or "snowwall" in pid.lower()


def _declared_box(proto):
    """(min, max) of the prototype's declared source box, or None."""
    box = (((proto.get("x_rbr") or {}).get("shape") or {}).get("box"))
    if isinstance(box, dict) and box.get("min") and box.get("max"):
        return [float(v) for v in box["min"]], [float(v) for v in box["max"]]
    return None


def _long_axis(proto) -> str | None:
    """'x' or 'y' when the STJ prototype's footprint is clearly elongated along that local axis (from its declared
    physics / source box), else None."""
    for shp in ((proto.get("physics") or {}).get("shape") or {},
                ((proto.get("x_rbr") or {}).get("shape") or {})):
        box = shp.get("box") if isinstance(shp.get("box"), dict) else None
        if box:
            ex, ey = (abs(box["max"][i] - box["min"][i]) for i in (0, 1))
        elif shp.get("kind") == "box" and shp.get("size"):
            ex, ey = abs(shp["size"][0]), abs(shp["size"][1])
        else:
            continue
        if ey > 1.5 * ex:
            return "y"
        if ex > 1.5 * ey:
            return "x"
    return None


def orthonormal(m):
    """(9 numbers, row-major) → (nearest pure rotation with det +1 as 9 numbers, mean scale it carried)."""
    a = np.asarray(m, dtype=float).reshape(3, 3)
    u, sv, vt = np.linalg.svd(a)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    r = u @ vt
    return [round(float(x), 6) for x in r.reshape(9)], float(np.mean(sv)) or 1.0


class Scenery:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.forest = fo.ForestWriter()
        self.resolved: dict[str, Resolved] = {}
        self.state = default_signal_state(ctx.doc)
        self.install: VanillaInstall | None = None
        self._warned_install = False
        self._done_shapes: set[str] = set()
        self.budget = ctx.opts.max_scatter_items
        self._stages: dict = {}
        self.n_static = 0
        self.counts: dict[str, int] = {}
        self.n_props = 0
        self.placements: dict[str, list] = {}     # pid -> [x, y, z, heading deg, scale], only when options.collect_outlines
        self._bad_shapes: set = set()
        self.n_gc = 0
        self._physics_noted: set[str] = set()
        self._near = None                         # _RoadNear for --grass-distance (built on first use)
        self._near_built = False
        self.scatter_baked: set[str] = set()      # prototypes grown by a scatter rule that was read (their fallback instances are skipped)
        self._attr_mesh: dict = {}                # (mesh_ref, attribute) -> cached triangle data
        self.grass_skipped = 0
        self._attr_share = None                   # thinning factor shared by all mesh_attribute scatter layers

    # ── --grass-distance ──
    def _road_near(self):
        if not self._near_built:
            self._near_built = True
            d = float(self.ctx.opts.grass_distance)
            line = self.ctx.track.base_ref or self.ctx.track.ref
            if d > 0 and line is not None:
                near = _RoadNear(line, d)
                self._near = near if near.ok else None
            elif d > 0:
                self.ctx.report.warn("--grass-distance needs a reference line and the STJ has none: grass is not limited")
        return self._near

    _AO_BLOB = re.compile(r"fake_forest_ao|_fake_ao|forest_ao", re.I)

    def _is_distant_lod(self, pid) -> bool:
        """DR2 'dist' prototypes: huge far-away canopy blobs from trees.pssg that are only a distant-LOD stand-in for the trees."""
        if self._AO_BLOB.search(str(pid)):
            return True                      # fake ambient-occlusion blobs under the forest: untextured, meant for DiRT's renderer
        p = ((self.ctx.doc.get("scenery") or {}).get("prototypes") or {}).get(pid) or {}
        t = ((p.get("x_dr2") or {}).get("dr2_template") or {})
        if self.ctx.opts.distant_canopy == "keep":
            return False
        # a huge canopy card set from trees.pssg (DR2's 'vista'/'dist' far forest): flat, dark and in another colour than the
        # terrain it stands on once BeamNG lights it
        return "trees.pssg" in str(t.get("source", "")) and float(p.get("radius") or 0) >= 100

    def _is_grass(self, pid) -> bool:
        p = ((self.ctx.doc.get("scenery") or {}).get("prototypes") or {}).get(pid) or {}
        return (p.get("class") or "") in GRASS_CLASSES

    # ── prototype → asset ──
    def resolve(self, pid: str) -> Resolved | None:
        if pid in self.resolved:
            return self.resolved[pid]
        ctx = self.ctx
        proto = ((ctx.doc.get("scenery") or {}).get("prototypes") or {}).get(pid)
        if proto is None:
            ctx.report.warn(f"scenery: prototype '{pid}' is not defined")
            self.resolved[pid] = None
            return None
        r = self._resolve(pid, proto)
        self.resolved[pid] = r
        return r

    def _override(self, pid, cls) -> dict:
        """The user's mapping entry for a prototype (a prototype entry wins over its class entry)."""
        m = self.ctx.opts.mapping or {}
        o = dict((m.get("classes") or {}).get(cls) or {})
        o.update((m.get("prototypes") or {}).get(pid) or {})
        o = {k: v for k, v in o.items() if not str(k).startswith("_")}
        if o.get("source") == "generated":
            o.pop("source")
        return o

    def _x_native(self, pid, proto):
        """(VanillaShape | None, forest-item overrides) from the x_beamng block."""
        x = proto.get("x_beamng")
        if not isinstance(x, dict):
            return None, {}
        shape, over = None, {}
        fi = x.get("forest_item")
        if isinstance(fi, dict):
            over = {k: v for k, v in fi.items() if k != "shapeFile"}
            if fi.get("shapeFile"):
                shape = vs.shape_from_path(fi["shapeFile"])
        elif fi:
            shape = vs.by_name(fi)
            if shape is None:
                self.ctx.report.warn(f"prototype {pid}: x_beamng.forest_item '{fi}' is not a known name; using the catalog")
        sh = x.get("shape")
        if sh:
            if "/" in str(sh) or str(sh).lower().endswith(".dae"):
                shape = vs.shape_from_path(sh)
            else:
                named = vs.by_name(sh)
                if named is None:
                    self.ctx.report.warn(f"prototype {pid}: x_beamng.shape '{sh}' is not a known name; using the catalog")
                shape = named or shape
        return shape, over

    def _resolve(self, pid, proto) -> Resolved | None:
        ctx = self.ctx
        cls = proto.get("class") or "other"
        cat = category(proto)
        ov = self._override(pid, cls)
        if ov.get("source") == "skip":
            ctx.report.drop(f"prototype {pid}", "skipped by the mapping file")
            return None
        forced = ov.get("source")      # "stj" | "vanilla" | None
        stj = stj_prim_meshes(ctx, proto) if proto.get("mesh") else None
        if proto.get("mesh") and stj is None:
            ctx.report.warn(f"prototype {pid}: mesh {proto['mesh']} not found or not a USD mesh")
        collides = _collision_mode(proto, cls) != "none"
        if cls == "bush" and ctx.opts.foliage_collision == "trunk":
            collides = False            # a car drives through bush branches and leaves
        breakable = (proto.get("physics") or {}).get("mode") in PHYSICAL_MODES or bool(proto.get("breakable"))
        if breakable and ctx.opts.breakable_collision == "none":
            collides = False            # it moves or breaks in the source; BeamNG cannot move a level object, so it does not block
        if ctx.opts.knockable_props and breakable and forced is None:
            pm = props.match(pid, proto)
            if pm is not None:
                r = Resolved(pid, "objects", "prop", "", "", False)
                r.prop = pm
                ctx.report.approx(f"prototype {pid}", f"breakable/movable in the source: BeamNG prop '{pm[0]}' ({pm[1].rsplit('/', 1)[-1]}) "
                                                      f"spawned as a physical object (at most {ctx.opts.knockable_props_max} per level)")
                return r
        proxy = False
        if stj is not None and (forced == "stj" or (forced is None and ctx.opts.use_stj(cat, True))):
            um = usd_mesh.read_materials(stj[0])
            proxy = not any("base_color" in (usd_mesh.material_for(um, g).textures if usd_mesh.material_for(um, g) else {})
                            for md in stj[1] for g in md.groups)
        if proxy:
            cat = "objects"   # invisible collider: a TSStatic, not a forest item
            ctx.report.approx(f"prototype {pid}", "its STJ mesh has no texture (a collision proxy): written "
                                                  "collision-only, nothing is drawn")
        phys = (proto.get("physics") or {}).get("mode")
        if phys in PHYSICAL_MODES or proto.get("breakable"):
            ctx.report.approx(f"prototype {pid}", f"physics mode '{phys or 'breakable'}' cannot move in a BeamNG level: "
                              + ("written without collision (the car passes through)" if ctx.opts.breakable_collision == "none"
                                 else "written as a static object"))
        r = Resolved(pid, cat, "generated", "", ctx.name(pid) if cat == "vegetation" else "", collides)
        r.proxy = proxy

        if proxy:
            r.source, r.shape = "stj", self._write_stj_shape(pid, proto, stj[0], stj[1], collides, cat, proxy=True)
        elif stj is not None and (forced == "stj" or (forced is None and ctx.opts.use_stj(cat, True))):
            r.source, r.shape = "stj", self._write_stj_shape(pid, proto, stj[0], stj[1], collides, cat, cls=cls)
        else:
            nat, over = self._x_native(pid, proto)
            if ov.get("shape"):
                nat = vs.by_name(ov["shape"]) or (vs.shape_from_path(ov["shape"])
                                                  if ("/" in str(ov["shape"]) or str(ov["shape"]).lower().endswith(".dae")) else None)
                if nat is None:
                    if ov["shape"] not in self._bad_shapes:
                        self._bad_shapes.add(ov["shape"])
                        ctx.report.warn(f"mapping: shape '{ov['shape']}' (prototype {pid} and any others naming it) is "
                                        "not a catalog name (see --list-vanilla) or a .dae path; using the automatic pick")
                else:
                    ctx.report.approx(f"prototype {pid}", f"shape set by the mapping file: {ov['shape']}")
            v = nat or (None if _snow_bank(pid, proto) else vs.pick(cls, proto.get("species"), proto.get("height"), pid))
            if v is not None and forced is None and ctx.opts.source(cat) == "stj":
                v = None  # stj forced and no mesh: generated, not vanilla
            if v is not None and forced == "stj":
                v = None
            if v is not None:
                r.source, r.shape, r.vanilla, r.yaw_offset = "vanilla", v.shape, v, v.yaw_offset
                if _long_axis(proto) == "y":
                    r.stj_yaw = math.pi / 2
                h, vh = proto.get("height"), v.height
                if h and vh and nat is None:
                    r.scale_mul = float(min(2.0, max(0.5, h / vh)))
                self._vanilla_materials(v)
                r.forest_over = over
                if cls == "tree" and not r.collides and "x_rcx" not in proto:   # rcx2beamng
                    # vanilla trees have a real trunk collider; the STJ's card-style trees had none
                    r.collides = True
                    ctx.report.approx(f"prototype {pid}", "collision 'none' in the STJ, but the BeamNG tree stand-in "
                                                          "gets BeamNG's trunk collision")
            elif stj is not None and forced != "vanilla" and not _snow_bank(pid, proto):
                # no BeamNG stand-in: the STJ's own mesh, not a plain box
                r.source, r.shape = "stj", self._write_stj_shape(pid, proto, stj[0], stj[1], collides, cat, cls=cls)
                ctx.report.approx(f"prototype {pid}", "no BeamNG catalog match: the STJ's own mesh is used")
            elif forced is None and ctx.opts.source(cat) == "stj" and stj is None:
                # the STJ ships no mesh for it (physics-only prop): drawing an invented box would not be the STJ's content
                ctx.report.drop(f"prototype {pid}", "the STJ has no mesh for it and the source is 'stj': nothing is drawn "
                                                    "(--assets beamng or a mapping entry gives it a BeamNG stand-in)")
                return None
            else:
                r.source, r.shape = "generated", self._write_generated(pid, proto, cls)
                why =("the track's source is 'stj' and the prototype has no mesh" if ctx.opts.source(cat) == "stj"
                       else "no vanilla catalog match")
                ctx.report.approx(f"prototype {pid}", f"{why}: a generated {('box' if self._is_box(proto, cls) else 'cylinder')} "
                                                      "of its size stands in")
        r.auto_scale = r.scale_mul
        if ov.get("scale") is not None:
            r.scale_mul *= float(ov["scale"])
        if ov.get("yaw") is not None:
            r.user_yaw = math.radians(float(ov["yaw"]))
        if ov.get("dz") is not None:
            r.user_dz = float(ov["dz"])
        if ctx.opts.collect_outlines and stj is not None:
            pts = [md.points for md in stj[1] if len(md.points)]
            if pts:
                a = np.vstack(pts)
                a = a[np.linspace(0, len(a) - 1, min(len(a), 600)).astype(int)]
                r.outline = np.round(a, 3).tolist()
        if ov.get("collision") is not None:
            r.collides = bool(ov["collision"])
        if cat == "vegetation":
            self._define_item(r, proto, cls)
        ctx.report.map(f"prototype {pid}", f"{r.source} ({cat}) → {r.shape}")
        return r

    # ── forest item definition ──
    def _define_item(self, r: Resolved, proto, cls):
        f = dict(r.vanilla.forest) if r.vanilla is not None else {}
        f.update(r.forest_over)
        wind = f.get("windScale", 0.0 if (cls == "rock" or r.source != "vanilla") else 0.4)
        radius = proto.get("collision_radius") or f.get("radius") or (0.3 if cls != "rock" else
                                                                      max(0.2, (proto.get("radius") or 0.5) * 0.5))
        item = fo.forest_item(
            r.internal, r.shape, radius=radius, collidable=bool(r.collides), wind_scale=0.0 if cls == "rock" else wind,
            mass=f.get("mass", 10.0 if cls != "rock" else 1000.0), rigidity=f.get("rigidity", 10.0),
            tightness=f.get("tightnessCoefficient", 0.0), damping=f.get("dampingCoefficient", 0.0),
            trunk_bend=f.get("trunkBendScale", 0.0), branch_amp=f.get("branchAmp", 0.0),
            detail_amp=f.get("detailAmp", 0.0), detail_freq=f.get("detailFreq", 0.0),
            annotation="ROCK" if cls == "rock" else "NATURE", level_name=self.ctx.level.name)
        self.forest.define(item)

    # ── vanilla materials ──
    def _vanilla_materials(self, v):
        ctx = self.ctx
        if v.shape in self._done_shapes:
            return
        self._done_shapes.add(v.shape)
        if not ctx.opts.beamng_path:
            if not self._warned_install:
                ctx.report.warn("BeamNG shapes will render without materials unless --beamng-path points at a "
                                "BeamNG.drive install (their Material definitions only load with their own level)")
                self._warned_install = True
            return
        if self.install is None:
            self.install = VanillaInstall(ctx.opts.beamng_path)
            if not self.install.valid:
                ctx.report.warn(f"--beamng-path {ctx.opts.beamng_path}: no content/levels folder; "
                                "vanilla materials cannot be copied")
        if not self.install.valid:
            return
        names = self.install.shape_materials(v.shape)
        if names is None:
            ctx.report.warn(f"BeamNG shape {v.shape} not found in the install (paths verified for BeamNG "
                            f"{vs.MAPNG_VERIFIED_VERSION}); its materials were not copied")
            return
        found = self.install.find_materials(v.level, names)
        for k, d in found.items():
            ctx.mats.add_raw(k, d)
        missing = [n for n in names if n not in found and not any(d.get("mapTo") == n for d in found.values())]
        ctx.report.count("vanilla_materials", len(found))
        if missing:
            ctx.report.warn(f"BeamNG shape {v.shape}: no definition found for material(s) {', '.join(missing)}")

    # ── STJ mesh → .dae ──
    def _material(self, src_name, usd_mat, cat, pid):
        """BeamNG material for one source material. USD scopes reuse names ("Trunk", "Foliage"), so the name
        carries a hash of the material's prim path, and is lower-case (BeamNG matches names case-insensitively)."""
        ctx = self.ctx
        key = usd_mat.prim_path if usd_mat is not None else f"{pid}/{src_name}"
        tag = hashlib.md5(key.encode()).hexdigest()[:6]
        name = ctx.name("sc", src_name or pid, tag).lower()
        if name in ctx.mats.defs:
            return name
        if usd_mat is not None:
            color, rough, metal = usd_mat.base_color, usd_mat.roughness, usd_mat.metallic
            alpha = usd_mat.opacity_threshold if usd_mat.opacity_threshold > 0 else None
            maps = {}
            if ctx.opts.use_stj(cat, bool(usd_mat.textures)):
                for slot, tex in usd_mat.textures.items():
                    if _other_uv_set(ctx, usd_mat, slot, tex, src_name):
                        continue
                    vp = ctx.mats.texture_for(tex, slot)
                    if vp:
                        maps[slot] = vp
                    else:
                        ctx.report.warn(f"texture not found: {tex.path}")
        else:
            color, rough, metal, alpha, maps = (0.6, 0.6, 0.6, 1.0), 0.85, 0.0, None, {}
        ctx.mats.add(name, base_color=color, roughness=rough, metallic=metal, maps=maps, alpha_test=alpha,
                     double_sided=cat == "vegetation")
        return name

    # Fake blob shadows, ground-AO quads and billboard LODs: untextured or black cards that only make sense in
    # DiRT's renderer; in BeamNG they show as opaque grey / black polygons.
    _DROP_GROUP = re.compile(r"^(shadow(_\d+)?|lod_?\d*|ground_ao.*|blob.*shadow.*)$", re.I)

    def _write_stj_shape(self, pid, proto, stage, mds, collides, cat, proxy=False, cls="") -> str:
        ctx = self.ctx
        usd_mats = usd_mesh.read_materials(stage)
        dropped = 0
        for md in mds:
            _merge_uv_sets(md, usd_mats)
            usd_mesh.apply_uv_transforms(md, usd_mats)
            keep = []
            for g in md.groups:
                um = usd_mesh.material_for(usd_mats, g)
                if self._DROP_GROUP.match(g.material or "") and (um is None or "base_color" not in um.textures):
                    dropped += len(g.tri)
                    continue
                keep.append(g)
            if keep:
                md.groups = keep
        mds = [md for md in mds if md.groups]
        for md in mds:
            for g in md.groups:
                g.material = self._material(g.material, usd_mesh.material_for(usd_mats, g), cat, pid)
        if dropped:
            ctx.report.count("scenery_shadow_cards_dropped", dropped)
        rel = f"{STJ_SHAPE_DIR}/{_safe(pid)}.dae"
        dae = ctx.level.track(ctx.level.path(rel))
        col = mds if (collides or proxy) else ()
        declared_trunk = "x_rcx" in proto and proto.get("collision") == "trunk"     # rcx2beamng: poles too, not only trees
        if col is mds and not proxy and (cls == "tree" or declared_trunk) and ctx.opts.foliage_collision == "trunk":
            # the whole mesh would catch the car on branches and leaves: collide by a trunk cylinder only
            h = float(proto.get("height") or 6.0)
            trunk = _cylinder(float(proto.get("collision_radius") or 0.3), min(h, 8.0), _safe(pid))
            trunk.groups[0].material = mds[0].groups[0].material
            col = [trunk]
        # rcx2beamng: RCX stores a card once for each side; a double-sided material needs only one (collision keeps both)
        shapes.write_shape(dae, visual=() if proxy else mds, collision=col,
                           one_copy=lambda name: bool(ctx.mats.defs.get(name, {}).get("doubleSided")),
                           one_sided=ctx.mats.one_sided)
        ctx.report.count("scenery_triangles", sum(md.triangle_count for md in mds))
        return ctx.level.vpath(rel)

    def _is_box(self, proto, cls) -> bool:
        kind = ((proto.get("physics") or {}).get("shape") or {}).get("kind")
        if kind in ("cylinder", "sphere", "capsule"):
            return False
        return kind == "box" or cls in ("building", "barrier", "fence", "sign", "other", "tyre_wall") and kind != "cylinder"

    def _write_generated(self, pid, proto, cls) -> str:
        ctx = self.ctx
        shp = (proto.get("physics") or {}).get("shape") or {}
        h = float(shp.get("height") or proto.get("height") or 1.0)
        r = float(shp.get("radius") or proto.get("collision_radius") or
                  (proto.get("radius") * (0.3 if cls in ("tree", "bush") else 1.0) if proto.get("radius") else 0.3))
        snow = _snow_bank(pid, proto)
        db = _declared_box(proto) if snow else None
        if db:
            (x0, y0, z0), (x1, y1, z1) = db
            md = _box(x1 - x0, y1 - y0, z1 - z0, _safe(pid))
            md.points = md.points + np.array([(x0 + x1) / 2, (y0 + y1) / 2, z0])
        elif self._is_box(proto, cls):
            size = shp.get("size") or [2 * r, 2 * r, h]
            md = _box(float(size[0]), float(size[1]), float(size[2]) if len(size) > 2 else h, _safe(pid))
        else:
            md = _cylinder(r, h, _safe(pid))
        name = ctx.name("generic", "snow" if snow else cls)
        if snow:
            # explicit flat maps: an untextured material renders glossy silver-blue in BeamNG
            maps = {"base_color": ctx.mats.write_texture(f"{_safe(pid)}_snow.color.png", images.flat(16, (236, 240, 244))),
                    "roughness": ctx.mats.write_texture(f"{_safe(pid)}_snow.data.png", images.flat(16, (255, 255, 255)))}
            ctx.mats.add(name, base_color=(1, 1, 1, 1), roughness=1.0, metallic=0.0, maps=maps)
        else:
            ctx.mats.add(name, base_color=(*_CLASS_COLOR.get(cls, (0.6, 0.6, 0.6)), 1.0), roughness=0.9)
        md.groups[0].material = name
        rel = f"{STJ_SHAPE_DIR}/{_safe(pid)}.dae"
        dae = ctx.level.track(ctx.level.path(rel))
        shapes.write_shape(dae, visual=[md], collision=[md] if _collision_mode(proto, cls) != "none" else ())
        return ctx.level.vpath(rel)

    # ── placing ──
    def place(self, r: Resolved, pos, heading, scale=1.0, rot=None):
        ctx = self.ctx
        self.counts[r.pid] = self.counts.get(r.pid, 0) + 1
        if ctx.opts.collect_outlines:
            lst = self.placements.setdefault(r.pid, [])
            if len(lst) < 4000:
                h = math.degrees(math.atan2(rot[1], rot[0])) if rot is not None else math.degrees(heading)
                lst.append((round(float(pos[0]), 2), round(float(pos[1]), 2), round(float(pos[2]), 2), round(h, 1), round(float(scale), 3)))
        if r.prop is not None:
            if self.n_props >= ctx.opts.knockable_props_max:
                return
            rot0 = rot if rot is not None else yaw_matrix(heading)
            rot0, _ = orthonormal(rot0)
            ctx.level.add(G_PROPS, {"class": "BeamNGVehicle", "name": f"prop_{_safe(r.pid)}", "dataBlock": "default_vehicle",
                                    "jBeam": r.prop[0], "partConfig": r.prop[1],
                                    "position": [round(float(p), 3) for p in pos], "rotationMatrix": list(rot0),
                                    "autoEnterVehicle": "false"})
            self.n_props += 1
            return
        if r.proxy and not r.collides:
            return
        smul = 1.0
        if rot is not None:
            rot, smul = orthonormal(rot)
            a = ((r.yaw_offset + r.stj_yaw) if r.vanilla is not None else 0.0) + r.user_yaw
            if a:
                # instances placed by matrix: align the vanilla shape's long axis with the STJ prototype's, plus the user's turn
                c, sn = math.cos(a), math.sin(a)
                x, y = np.array(rot[0:3]), np.array(rot[3:6])
                rot = [round(float(v), 6) for v in (*(c * x + sn * y), *(-sn * x + c * y), *rot[6:9])]     # BeamNG rejects (forest) or mis-draws matrices with scale/shear baked in
        if r.user_dz:
            pos = (pos[0], pos[1], pos[2] + r.user_dz)
        rotation = rot if rot is not None else yaw_matrix(heading + r.yaw_offset + r.stj_yaw + r.user_yaw)
        s = float(scale) * r.scale_mul * smul
        if r.cat == "vegetation":
            self.forest.add(r.internal, pos, rotation, s)
            return
        ctype = "Collision Mesh" if r.collides else "None"
        ctx.level.add(G_OBJECTS, {"class": "TSStatic", "shapeName": r.shape,
                                  "position": [round(float(p), 3) for p in pos], "rotationMatrix": rotation,
                                  "scale": [round(s, 4)] * 3, "collisionType": ctype, "decalType": ctype,
                                  "prebuildCollisionData": bool(r.collides)})
        self.n_static += 1

    # ── conditions ──
    def mapping_template(self) -> dict:
        """Every resolved prototype with its current choice, as an editable mapping file."""
        protos = (self.ctx.doc.get("scenery") or {}).get("prototypes") or {}
        out = {}
        for pid, r in sorted(self.resolved.items()):
            p = protos.get(pid) or {}
            e = {"_class": p.get("class"), "_height": p.get("height"), "_instances": self.counts.get(pid, 0),
                 "_has_stj_mesh": bool(p.get("mesh")), "_stj_proxy": bool(r and r.proxy)}
            if r is None:
                e["source"] = "skip"
            else:
                e["source"] = "beamng" if r.source == "vanilla" else r.source
                e["shape"] = r.vanilla.key if r.vanilla is not None else r.shape
                e["collision"] = bool(r.collides)
                e["scale"] = 1.0
                e["yaw"] = 0.0
                e["dz"] = 0.0
                e["_auto_yaw"] = round(math.degrees(r.yaw_offset + r.stj_yaw), 2) if r.vanilla is not None else 0.0
                e["_auto_scale"] = round(r.auto_scale, 4)
                if r.outline:
                    e["_outline"] = r.outline
                pl = self.placements.get(pid)
                if pl:
                    step = max(1, len(pl) // 250)       # at most about 250 evenly spread placements per prototype
                    e["_placements"] = [list(q) for q in pl[::step]]
            out[pid] = e
        return {"_help": "Edit and pass back with --mapping. source: stj | beamng | skip. shape: a BeamNG catalog "
                         "name (python -m stj2beamng --list-vanilla) or a /levels/.../x.dae path. scale: a factor, yaw: degrees "
                         "added to the automatic turn, dz: metres up. Keys starting with "
                         "_ are information. 'classes' entries apply to every prototype of that class.",
                "prototypes": out, "classes": {}}

    def active(self, what: str, obj: dict) -> bool:
        cond = obj.get("when")
        if not cond:
            return True
        ok = core.eval_condition(cond, self.state)
        self.ctx.report.bake(f"{what}.when", "on" if ok else "off (skipped)")
        return ok

    # ── instances ──
    def _usd_transforms(self, inst):
        """[(pos, rotationMatrix9, scale)] of a UsdGeom.PointInstancer named by inst['usd'], in STJ axes and metres."""
        ctx = self.ctx
        ref = inst.get("usd") or {}
        entry = ctx.track.mesh_entry(ref.get("mesh_ref"))
        if not entry or not entry.get("uri"):
            return None
        path = ctx.track.uri(entry["uri"])
        if not path.exists() or not core.is_usd(path):
            return None
        Usd, UsdGeom, *_ = usd_mesh._pxr()
        key = str(path)
        stage = self._stages.get(key)
        if stage is None:
            stage = self._stages[key] = usd_mesh.open_stage(path, ctx.track.usd_variant_selections)
        node = ref.get("prim")
        prim = stage.GetPrimAtPath(node) if node and str(node).startswith("/") else None
        if prim is None or not prim:
            return None
        # rcx2beamng: a plain parent whose children are native instances is an instance set too
        natives = [c for c in prim.GetChildren() if c.IsInstance()]
        if natives:
            mats = [usd_mesh._stage_to_stj(stage) @ usd_mesh._gf_to_np(
                UsdGeom.Xformable(c).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) for c in natives]
        elif not prim.IsA(UsdGeom.PointInstancer):
            m = usd_mesh._stage_to_stj(stage) @ usd_mesh._gf_to_np(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            mats = [m]
        else:
            pi = UsdGeom.PointInstancer(prim)
            xf = pi.ComputeInstanceTransformsAtTime(Usd.TimeCode.Default(), Usd.TimeCode.Default(),
                                                    UsdGeom.PointInstancer.ExcludeProtoXform)
            base = usd_mesh._stage_to_stj(stage) @ usd_mesh._gf_to_np(
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            mats = [base @ usd_mesh._gf_to_np(g) for g in xf]
        out = []
        for m in mats:
            a = m[:3, :3]
            sc = float(np.mean(np.linalg.norm(a, axis=0))) or 1.0
            rot = a / sc
            out.append(((m[0, 3], m[1, 3], m[2, 3]), [round(float(v), 7) for v in rot.T.flatten()], sc))
        return out

    def instances(self, sc):
        ctx = self.ctx
        protos = sc.get("prototypes") or {}
        total = 0
        for i, inst in enumerate(sc.get("instances") or []):
            pid = inst.get("prototype")
            label = f"instances[{i}] {pid}"
            if inst.get("gltf"):
                ctx.report.drop(label, "EXT_mesh_gpu_instancing sets (gltf form) are not read yet")
                continue
            if not self.active(label, inst):
                continue
            if self._is_distant_lod(pid):
                ctx.report.bake(label, "left out: DR2 distant-forest impostor tile (untextured blob; the real trees are placed)")
                continue
            if (inst.get("x_dr2") or {}).get("fallback_for_scatter") and pid in self.scatter_baked:
                ctx.report.bake(label, "left out: the same grass is grown from its scatter rule (x_dr2.fallback_for_scatter)")
                continue
            r = self.resolve(pid) if pid in protos else None
            if r is None:
                if pid not in protos:
                    ctx.report.warn(f"scenery: instance set {i} names unknown prototype '{pid}'")
                continue
            snapped, max_shift = 0, 0.0
            if inst.get("usd") and not inst.get("transforms"):
                try:
                    tfs = self._usd_transforms(inst)
                except RuntimeError as e:
                    tfs = None
                    ctx.report.warn(f"{label}: cannot read USD instances ({e})")
                if tfs is None:
                    ctx.report.drop(label, f"USD instance source {inst['usd'].get('prim')} not found")
                    continue
                if self._is_grass(pid) and self._road_near() is not None and tfs:
                    xy = np.array([[p[0][0], p[0][1]] for p in tfs])
                    keep = self._road_near().near(xy[:, 0], xy[:, 1])
                    self.grass_skipped += int((~keep).sum())
                    tfs = [t for t, k in zip(tfs, keep) if k]
                for pos, rot9, s in tfs:
                    z = pos[2]
                    if r.cat == "vegetation" and ctx.terrain_grid is not None and ctx.terrain_from_stj:   # a generated terrain is not the ground: the instance keeps its absolute z
                        zt = self.height_at(pos[0], pos[1])
                        if zt is not None and abs(zt - z) > 0.05:
                            z = zt
                    self.place(r, (pos[0], pos[1], z), 0.0, s, rot=rot9)
                    total += 1
                continue
            tlist = inst.get("transforms") or []
            if self._is_grass(pid) and self._road_near() is not None and tlist:
                xy = np.array([[float(t[0]), float(t[1])] for t in tlist])
                keep = self._road_near().near(xy[:, 0], xy[:, 1])
                self.grass_skipped += int((~keep).sum())
                tlist = [t for t, k in zip(tlist, keep) if k]
            for t in tlist:
                x, y, z, h = (float(v) for v in t[:4])
                s = float(t[4]) if len(t) > 4 else 1.0
                # vegetation stands on the BeamNG terrain: a given z off the ground (often the road
                # height) would leave a tree floating or buried. Props keep their z.
                if r.cat == "vegetation" and ctx.terrain_grid is not None and ctx.terrain_from_stj:   # a generated terrain is not the ground: the instance keeps its absolute z
                    zt = self.height_at(x, y)
                    if zt is not None and abs(zt - z) > 0.05:
                        snapped += 1
                        max_shift = max(max_shift, abs(zt - z))
                        z = zt
                if len(t) > 6 and (float(t[5]) or float(t[6])):
                    # spec 7.8: Rz(heading) . Ry(pitch) . Rx(roll)
                    R = _tilt_matrix(h, float(t[5]), float(t[6]))
                    self.place(r, (x, y, z), h, s, rot=matrix_from_rows(R))
                else:
                    self.place(r, (x, y, z), h, s)
                total += 1
            if snapped:
                ctx.report.approx(label, f"{snapped} vegetation instances moved onto the terrain "
                                         f"(up to {max_shift:.2f} m from the STJ z)")
        if self.grass_skipped:
            ctx.report.approx("scenery.instances", f"{self.grass_skipped} grass instances beyond {ctx.opts.grass_distance:g} m of the "
                                                   "reference line left out (--grass-distance)")
        if total:
            ctx.report.map("scenery.instances", f"{total} placed")
        ctx.report.count("scenery_instances", total)

    # ── scatter ──
    def scatter(self, sc):
        ctx = self.ctx
        for i, layer in enumerate(sc.get("scatter") or []):
            sid = layer.get("id") or f"scatter_{i}"
            label = f"scatter {sid}"
            if ctx.opts.scatter_mode == "none":
                ctx.report.drop(label, "--scatter none")
                continue
            if not self.active(label, layer):
                continue
            entries = [(e.get("prototype"), float(e.get("weight", 1.0))) for e in layer.get("prototypes") or []]
            entries = [(p, w) for p, w in entries if p and w > 0]
            rs = [(self.resolve(p), w) for p, w in entries]
            rs = [(r, w) for r, w in rs if r is not None]
            if not rs:
                ctx.report.drop(label, "no usable prototypes")
                continue
            density = float(layer.get("density", 0.0))
            if layer.get("density_by"):
                mult = self._binding(layer["density_by"])
                ctx.report.bake(f"{label}.density_by", f"× {mult:.3g} (default signal state)")
                density *= mult
            if density <= 0:
                ctx.report.drop(label, "density is 0 under the default signal state")
                continue
            area = layer.get("area") or {}
            x = layer.get("x_beamng") if isinstance(layer.get("x_beamng"), dict) else {}
            if ctx.opts.scatter_mode == "groundcover" and not area.get("mesh_attribute") and \
                    self._try_groundcover(sid, layer, rs, density, area, x):
                continue
            if area.get("mesh_attribute") and self._attr_share is None:
                # the grass tiers share the budget: one factor thins them all alike (else the first tiers eat it)
                total = 0.0
                for l2 in sc.get("scatter") or []:
                    a2 = l2.get("area") or {}
                    if a2.get("mesh_attribute") and float(l2.get("density", 0.0)) > 0:
                        self._cur_layer = l2
                        total += self._attr_expected(l2, a2, float(l2["density"]))
                self._attr_share = min(1.0, self.budget / total) if total > 0 else 1.0
            done = self._forest_scatter(sid, layer, rs, density, area)
            if done and area.get("mesh_attribute"):
                self.scatter_baked |= {r.pid for r, _ in rs}

    def _binding(self, b) -> float:
        v = self.state.get(b.get("signal"))
        if b.get("curve") and isinstance(v, (int, float)):
            return float(core.eval_curve(b["curve"], v))
        if b.get("map") is not None and v is not None:
            return float(b["map"].get(str(v), 1.0))
        return 1.0

    # GroundCover ------------------------------------------------------------
    def _try_groundcover(self, sid, layer, rs, density, area, x) -> bool:
        ctx = self.ctx
        g = ctx.terrain_grid
        forced = isinstance(x.get("groundcover"), dict)
        only_surfaces = set(area) <= {"surfaces"} and bool(area.get("surfaces")) and not layer.get("exclude_surfaces")
        if g is None or not (only_surfaces or forced and area.get("surfaces")):
            return False
        light = all(r.cat == "vegetation" and (ctx.doc["scenery"]["prototypes"][r.pid].get("class") in GROUNDCOVER_CLASSES)
                    and not r.collides for r, _ in rs)
        if not (light or forced):
            return False
        surfaces = set(area["surfaces"])
        idx = [k for k, s in enumerate(ctx.terrain_layer_surfaces) if s in surfaces and k < len(ctx.terrain_layer_names)]
        if not idx:
            return False
        mat_name, mat_def, uvs = vs.grass_profile(ctx.opts.vanilla_level)
        radius = min(GC_MAX_RADIUS, float(layer.get("cull_distance") or 80.0))
        smin, smax = (layer.get("scale_range") or [1.0, 1.0])[:2]
        lo, hi = _variant_ranges(layer, rs, smin, smax)
        wmax = max(w for _, w in rs)
        types, billboard = [], False
        n = 0
        for k in idx:
            lname = ctx.terrain_layer_names[k]
            for ri, (r, w) in enumerate(rs):
                smin, smax = float(lo[ri]), float(hi[ri])
                proto = ctx.doc["scenery"]["prototypes"][r.pid]
                h = float(proto.get("height") or 0.4)
                if r.source == "vanilla" and r.vanilla.kind == "fern" and                         proto.get("class") in ("grass", "groundcover", "flowers", "crop"):
                    types.append(fo.grass_type(uvs[n % len(uvs)], lname, w / wmax, h * smin, h * smax,
                                               clump_radius=1.0 if h < 0.6 else None))
                    billboard = True
                    n += 1
                else:
                    base = r.scale_mul if r.source == "vanilla" else 1.0
                    types.append(fo.shape_type(r.shape, lname, w / wmax, smin * base, smax * base))
        if not types:
            return False
        cells = int(np.isin(g.layer_index, idx).sum())
        area_m2 = cells * g.square_size ** 2
        want = density * min(area_m2, math.pi * radius ** 2)
        maxel = int(min(GC_MAX_ELEMENTS, max(1000, want)))
        if want > GC_MAX_ELEMENTS:
            ctx.report.approx(f"scatter {sid}", f"GroundCover capped to {GC_MAX_ELEMENTS} elements (density wants {int(want)})")
        gx = g.origin[0] + g.size * g.square_size / 2
        gy = g.origin[1] + g.size * g.square_size / 2
        gz = self.height_at(gx, gy) or 0.0
        name_hint = x["groundcover"] if isinstance(x.get("groundcover"), str) else None
        base_name = ctx.name(name_hint or f"gc_{sid}")
        objs = []
        for c in range(0, len(types), fo.MAX_TYPES):
            o = fo.groundcover(base_name if c == 0 else f"{base_name}_{c // fo.MAX_TYPES + 1}", mat_name,
                               types[c:c + fo.MAX_TYPES], (gx, gy, gz), radius, maxel,
                               int(layer.get("seed") or ctx.opts.seed), shapes=any("shapeFilename" in t for t in types))
            objs.append(o)
        if forced:
            ov = {k: v for k, v in x["groundcover"].items() if not k.startswith("_")}
            for o in objs:
                if "Types" in ov:
                    ov = {**ov, "Types": fo.pad_types(ov["Types"])}
                o.update(ov)
        if billboard and mat_name not in ctx.mats.defs:
            d = dict(mat_def)
            d["persistentId"] = ctx.mats.pid(mat_name)
            ctx.mats.add_raw(mat_name, d)
        for o in objs:
            ctx.level.add(G_VEGETATION, o)
        self.n_gc += len(objs)
        names = ", ".join(ctx.terrain_layer_names[k] for k in idx)
        ctx.report.map(f"scatter {sid}", f"GroundCover on terrain layer(s) {names}: {len(types)} types, "
                                         f"radius {radius:g} m, maxElements {maxel}")
        ctx.report.approx(f"scatter {sid}", "GroundCover density is an estimate (maxElements from density × area within "
                                            "the view radius); min_spacing and per-plant placement are the engine's")
        return True

    # Forest scatter ----------------------------------------------------------
    def height_at(self, x, y):
        g = self.ctx.terrain_grid
        if g is None or self.ctx.terrain_is_floor or self.ctx.far_terrain:
            return None
        fx, fy = (x - g.origin[0]) / g.square_size, (y - g.origin[1]) / g.square_size
        if not (0 <= fx <= g.size - 1 and 0 <= fy <= g.size - 1):
            return None
        i0, j0 = min(int(fx), g.size - 2), min(int(fy), g.size - 2)
        u, v = fx - i0, fy - j0
        h = g.heights
        return float(h[j0, i0] * (1 - u) * (1 - v) + h[j0, i0 + 1] * u * (1 - v)
                     + h[j0 + 1, i0] * (1 - u) * v + h[j0 + 1, i0 + 1] * u * v)

    def normal_at(self, x, y):
        g = self.ctx.terrain_grid
        d = g.square_size
        hx0, hx1 = self.height_at(x - d, y), self.height_at(x + d, y)
        hy0, hy1 = self.height_at(x, y - d), self.height_at(x, y + d)
        if None in (hx0, hx1, hy0, hy1):
            return None
        n = np.array([-(hx1 - hx0) / (2 * d), -(hy1 - hy0) / (2 * d), 1.0])
        return n / np.linalg.norm(n)

    def _layer_at(self, xs, ys):
        """Terrain layer index per point (-1 outside the grid)."""
        g = self.ctx.terrain_grid
        col = np.rint((xs - g.origin[0]) / g.square_size).astype(int)
        row = np.rint((ys - g.origin[1]) / g.square_size).astype(int)
        ok = (col >= 0) & (col < g.size) & (row >= 0) & (row < g.size)
        out = np.full(len(xs), -1, dtype=int)
        out[ok] = g.layer_index[row[ok], col[ok]]
        return out

    def _load_mask(self, m):
        ctx = self.ctx
        uri = m.get("uri") or m.get("image")
        ext = m.get("extent")
        if not uri or not ext or len(ext) != 4:
            ctx.report.warn("scatter mask without uri / extent ignored")
            return None
        path = ctx.track.uri(uri)
        try:
            from PIL import Image
            img = Image.open(path)
            arr = np.asarray(img).astype(float)
            maxval = 65535.0 if arr.dtype == np.uint16 or img.mode.startswith("I;16") else 255.0
            if img.mode == "I":
                maxval = 65535.0
        except Exception as e:  # noqa: BLE001 - any image failure is a report line
            ctx.report.warn(f"scatter mask {uri}: {e}")
            return None
        if arr.ndim == 3:
            ch = m.get("channel", "gray")
            c = 0 if ch == "gray" else "rgba".index(ch) if ch in "rgba" else 0
            arr = arr[:, :, min(c, arr.shape[2] - 1)]
        return arr / maxval, [float(v) for v in ext]

    def _mask_values(self, mask, xs, ys):
        arr, (x0, y0, x1, y1) = mask
        h, w = arr.shape
        col = np.rint((xs - x0) / (x1 - x0) * (w - 1)).astype(int)
        row = np.rint((y1 - ys) / (y1 - y0) * (h - 1)).astype(int)   # row 0 = north
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        out = np.zeros(len(xs))
        out[ok] = arr[row[ok], col[ok]]
        return out

    def _attr_triangles(self, ma):
        """Triangles of the USD mesh(es) that carry the density primvar `ma['attribute']`, in STJ axes:
        (A, B, C corners (T, 3) each, per-triangle mean of the primvar (T,)). Cached per attribute. None if not found."""
        ctx = self.ctx
        key = (ma.get("mesh_ref"), ma.get("attribute"))
        if key in self._attr_mesh:
            return self._attr_mesh[key]
        out = None
        try:
            entry = ctx.track.mesh_entry(ma.get("mesh_ref"))
            path = ctx.track.uri(entry["uri"]) if entry and entry.get("uri") else None
            if path is not None and path.exists() and core.is_usd(path):
                Usd, UsdGeom, *_ = usd_mesh._pxr()
                stage = self._stages.get(str(path))
                if stage is None:
                    stage = self._stages[str(path)] = usd_mesh.open_stage(path, ctx.track.usd_variant_selections)
                parts = []
                for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
                    if not prim.IsA(UsdGeom.Mesh):
                        continue
                    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(ma["attribute"])
                    if not pv or not pv.HasValue():
                        continue
                    mesh = UsdGeom.Mesh(prim)
                    pts = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
                    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
                    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
                    m = usd_mesh._stage_to_stj(stage) @ usd_mesh._gf_to_np(
                        UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
                    pts = pts @ m[:3, :3].T + m[:3, 3]
                    vals = np.asarray(pv.ComputeFlattened(), dtype=float).reshape(len(pts), -1)[:, 0] \
                        if pv.GetInterpolation() == "vertex" else None
                    if vals is None:
                        corner = np.asarray(pv.ComputeFlattened(), dtype=float).reshape(len(idx), -1)[:, 0]
                    if (counts == 3).all():
                        tri_c = np.arange(len(idx), dtype=np.int64).reshape(-1, 3)
                    else:
                        tri_c, _ = usd_mesh._triangulate(counts)
                    tri_p = idx[tri_c]
                    w = vals[tri_p].mean(axis=1) if vals is not None else corner[tri_c].mean(axis=1)
                    parts.append((pts[tri_p[:, 0]], pts[tri_p[:, 1]], pts[tri_p[:, 2]], w))
                if parts:
                    out = tuple(np.concatenate([p[i] for p in parts]) for i in range(4))
        except Exception as e:  # noqa: BLE001 - any USD failure is a report line
            ctx.report.warn(f"scatter mesh attribute {key}: {e}")
        self._attr_mesh[key] = out
        return out

    def _near_for(self, layer):
        """The road-distance test for a layer of grass prototypes (None = not limited)."""
        if not all(self._is_grass(e.get("prototype")) for e in layer.get("prototypes") or []):
            return None
        return self._road_near()

    def _attr_expected(self, layer, area, density):
        tri = self._attr_triangles(area["mesh_attribute"])
        if tri is None:
            return 0.0
        a, b, c, w = tri
        sel = w > 0
        near = self._near_for(layer)
        if near is not None:
            cen = (a + b + c) / 3.0
            sel &= near.near(cen[:, 0], cen[:, 1])
        area_t = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        return float(density * (area_t[sel] * w[sel]).sum())

    def _attr_candidates(self, sid, layer, area, density, rng, f):
        """(xs, ys, zs): points grown over the triangles that carry the density primvar, within --grass-distance of the road."""
        tri = self._attr_triangles(area["mesh_attribute"])
        if tri is None:
            self.ctx.report.drop(f"scatter {sid}", f"mesh attribute {area['mesh_attribute'].get('attribute')} not found on "
                                                   f"mesh '{area['mesh_attribute'].get('mesh_ref')}'")
            return None
        a, b, c, w = tri
        near = self._near_for(layer)
        sel = w > 0
        if near is not None:
            cen = (a + b + c) / 3.0
            sel &= near.near(cen[:, 0], cen[:, 1])
        a, b, c, w = a[sel], b[sel], c[sel], w[sel]
        area_t = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
        k = rng.poisson(density * area_t * w * f)
        tri_i = np.repeat(np.arange(len(k)), k)
        u, v = rng.random(len(tri_i)), rng.random(len(tri_i))
        flip = u + v > 1.0
        u, v = np.where(flip, 1.0 - u, u), np.where(flip, 1.0 - v, v)
        p = a[tri_i] + u[:, None] * (b[tri_i] - a[tri_i]) + v[:, None] * (c[tri_i] - a[tri_i])
        if near is not None:
            ok = near.near(p[:, 0], p[:, 1])
            p = p[ok]
        return p[:, 0], p[:, 1], p[:, 2]

    def _candidates(self, sid, area, density, rng, f):
        """(xs, ys, zs) candidate points of the primary area key (bands > surfaces > mask > whole terrain)."""
        ctx = self.ctx
        g = ctx.terrain_grid
        if area.get("mesh_attribute"):
            return self._attr_candidates(sid, self._cur_layer, area, density, rng, f)
        bands = area.get("bands") or ([area["band"]] if area.get("band") else [])
        if bands:
            ref = ctx.track.base_ref
            if ref is None:
                ctx.report.drop(f"scatter {sid}", "bands need a reference line and the STJ has none")
                return None
            xs, ys, zs = [], [], []
            for b in bands:
                s0, s1 = float(b.get("s_start", 0.0)), float(b.get("s_end", ref.length))
                t0, t1 = sorted((float(b.get("t_min", -10.0)), float(b.get("t_max", 10.0))))
                span = s1 - s0 + (ref.length if (s1 < s0 and ref.closed) else 0.0)
                n = int(rng.poisson(max(0.0, density * span * (t1 - t0) * f)))
                ss, ts = s0 + rng.random(n) * span, t0 + rng.random(n) * (t1 - t0)
                for s, t in zip(ss, ts):
                    x, y, z = ref.point(s % ref.length if ref.closed else s, t)
                    xs.append(x); ys.append(y); zs.append(z)
            return np.array(xs), np.array(ys), np.array(zs)
        if area.get("surfaces"):
            if g is None:
                ctx.report.drop(f"scatter {sid}", "area.surfaces needs a terrain and the STJ has none")
                return None
            idx = [k for k, s in enumerate(ctx.terrain_layer_surfaces) if s in set(area["surfaces"])]
            rows, cols = np.nonzero(np.isin(g.layer_index, idx))
            if not len(rows):
                ctx.report.drop(f"scatter {sid}", f"surfaces {area['surfaces']} are not terrain layers")
                return None
            n = int(rng.poisson(density * len(rows) * g.square_size ** 2 * f))
            pick = rng.integers(0, len(rows), n)
            xs = g.origin[0] + (cols[pick] + rng.random(n) - 0.5) * g.square_size
            ys = g.origin[1] + (rows[pick] + rng.random(n) - 0.5) * g.square_size
            return xs, ys, np.full(n, np.nan)
        if area.get("mask"):
            mask = self._load_mask(area["mask"])
            if mask is None:
                ctx.report.drop(f"scatter {sid}", "area.mask could not be read")
                return None
            x0, y0, x1, y1 = mask[1]
            n = int(rng.poisson(density * abs((x1 - x0) * (y1 - y0)) * f))
            xs, ys = x0 + rng.random(n) * (x1 - x0), y0 + rng.random(n) * (y1 - y0)
            keep = rng.random(n) < self._mask_values(mask, xs, ys)
            return xs[keep], ys[keep], np.full(int(keep.sum()), np.nan)
        if g is None:
            ctx.report.drop(f"scatter {sid}", "no area key and no terrain to fill")
            return None
        span = g.size * g.square_size
        n = int(rng.poisson(density * span * span * f))
        return (g.origin[0] + rng.random(n) * span, g.origin[1] + rng.random(n) * span, np.full(n, np.nan))

    def _area_estimate(self, area, density):
        """Expected number of points before thinning, to apply the budget."""
        ctx, g = self.ctx, self.ctx.terrain_grid
        if area.get("mesh_attribute"):
            return self._attr_expected(self._cur_layer, area, density)
        bands = area.get("bands") or ([area["band"]] if area.get("band") else [])
        if bands:
            ref = ctx.track.base_ref
            L = ref.length if ref else 0.0
            return density * sum(max(0.0, (float(b.get("s_end", L)) - float(b.get("s_start", 0.0)) +
                                           (L if ref and ref.closed and b.get("s_end", L) < b.get("s_start", 0.0) else 0.0)))
                                 * abs(float(b.get("t_max", 10.0)) - float(b.get("t_min", -10.0))) for b in bands)
        if area.get("surfaces") and g is not None:
            idx = [k for k, s in enumerate(ctx.terrain_layer_surfaces) if s in set(area["surfaces"])]
            return density * int(np.isin(g.layer_index, idx).sum()) * g.square_size ** 2
        if area.get("mask") and area["mask"].get("extent"):
            x0, y0, x1, y1 = area["mask"]["extent"]
            return density * abs((x1 - x0) * (y1 - y0))
        return density * (g.size * g.square_size) ** 2 if g is not None else 0.0

    def _forest_scatter(self, sid, layer, rs, density, area):
        ctx = self.ctx
        g = ctx.terrain_grid
        label = f"scatter {sid}"
        self._cur_layer = layer
        rng = np.random.default_rng(layer.get("seed") or ctx.opts.seed)
        if self.budget <= 0:
            ctx.report.drop(label, f"max_scatter_items ({ctx.opts.max_scatter_items}) already reached")
            return False
        expected = self._area_estimate(area, density)
        f = min(1.0, self.budget / expected) if expected > 0 else 1.0
        if area.get("mesh_attribute") and self._attr_share is not None:
            f = min(f, self._attr_share)
        cand = self._candidates(sid, area, density, rng, f)
        if cand is None:
            return False
        xs, ys, zs = cand
        n0 = len(xs)
        keep = np.ones(n0, dtype=bool)
        if g is not None:
            lay = self._layer_at(xs, ys)
            keep &= (lay >= 0) & (lay != 255)
            if area.get("surfaces") and (area.get("bands") or area.get("band")):
                idx = [k for k, s in enumerate(ctx.terrain_layer_surfaces) if s in set(area["surfaces"])]
                keep &= np.isin(lay, idx)
            exc = set(layer.get("exclude_surfaces") or [])
            if exc:
                bad = [k for k, s in enumerate(ctx.terrain_layer_surfaces) if s in exc]
                keep &= ~np.isin(lay, bad)
        elif layer.get("exclude_surfaces") or area.get("surfaces"):
            ctx.report.warn(f"{label}: exclude_surfaces / surfaces cannot be evaluated without a terrain")
        if area.get("mask") and (area.get("bands") or area.get("band") or area.get("surfaces")):
            mask = self._load_mask(area["mask"])
            if mask is not None:
                keep &= rng.random(n0) < self._mask_values(mask, xs, ys)
        xs, ys, zs = xs[keep], ys[keep], zs[keep]
        order = rng.permutation(len(xs))
        xs, ys, zs = xs[order], ys[order], zs[order]
        spacing = float(layer.get("min_spacing") or 0.0)
        smin, smax = (layer.get("scale_range") or [1.0, 1.0])[:2]
        w = np.array([w for _, w in rs], dtype=float)
        picks = rng.choice(len(rs), size=len(xs), p=w / w.sum())
        lo, hi = _variant_ranges(layer, rs, smin, smax)
        scales = rng.uniform(lo[picks], hi[picks])
        flat = np.array([float((ctx.doc["scenery"]["prototypes"].get(r.pid) or {}).get("height") or 1.0) < 0.05 for r, _ in rs])
        if ctx.opts.patch_scale != 1.0 and flat.any():
            scales = np.where(flat[picks], scales * ctx.opts.patch_scale, scales)
            ctx.report.approx(f"scatter {sid}", f"flat ground patches (<5 cm thick) scaled x{ctx.opts.patch_scale:g} (--patch-scale)")
        heads = rng.random(len(xs)) * 2 * math.pi
        cells: dict = {}
        placed = outside = 0
        for k in range(len(xs)):
            if placed >= self.budget:
                break
            x, y = float(xs[k]), float(ys[k])
            if spacing > 0:
                cx, cy = int(x // spacing), int(y // spacing)
                if any((ox, oy) in cells and any((x - px) ** 2 + (y - py) ** 2 < spacing ** 2 for px, py in cells[(ox, oy)])
                       for ox in (cx - 1, cx, cx + 1) for oy in (cy - 1, cy, cy + 1)):
                    continue
            if area.get("mesh_attribute") and not np.isnan(zs[k]):
                z = float(zs[k])                    # grown on a mesh: its own height, even where the terrain is a floor
            else:
                z = self.height_at(x, y) if g is not None else None
            if z is None:
                if g is not None:
                    outside += 1
                    continue
                if not np.isnan(zs[k]):
                    z = float(zs[k])
                else:
                    ref = ctx.track.base_ref
                    z = ref.point(ref.project(x, y)[0])[2] if ref else 0.0
            if spacing > 0:
                cells.setdefault((cx, cy), []).append((x, y))
            r = rs[int(picks[k])][0]
            rot = None
            if layer.get("align_to_normal") and g is not None:
                n = self.normal_at(x, y)
                if n is not None and n[2] < 0.9999:
                    rot = _tilted(heads[k] + r.yaw_offset + r.stj_yaw + r.user_yaw, n)
            self.place(r, (x, y, z), float(heads[k]), float(scales[k]), rot)
            placed += 1
        self.budget -= placed
        ctx.report.count("scatter_items", placed)
        ctx.report.map(label, f"{placed} baked {'forest items' if any(r.cat == 'vegetation' for r, _ in rs) else 'objects'} "
                              f"(seed {layer.get('seed') or ctx.opts.seed})")
        if f < 1.0 or self.budget <= 0:
            ctx.report.approx(label, f"capped at max_scatter_items ({ctx.opts.max_scatter_items}); density was "
                                     f"{density:g}/m² over ~{int(expected)} wanted items")
        if outside:
            ctx.report.approx(label, f"{outside} points fell outside the terrain and were skipped")
        if area.get("mesh_attribute") and ctx.opts.grass_distance > 0 and self._near_for(layer) is not None:
            ctx.report.approx(label, f"grown on the triangles carrying {area['mesh_attribute'].get('attribute')}, only within "
                                     f"{ctx.opts.grass_distance:g} m of the reference line (--grass-distance)")
        elif ctx.opts.scatter_mode == "groundcover":
            ctx.report.approx(label, "baked as forest items: its area is not only terrain-layer surfaces "
                                     "(or it holds colliding / non-grass prototypes)")
        return placed > 0


def _tilted(yaw, n, max_tilt=math.radians(35)):
    """rotationMatrix of a yaw about Z followed by the smallest rotation taking Z to the normal n."""
    c, s = math.cos(yaw), math.sin(yaw)
    rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    ang = min(math.acos(max(-1.0, min(1.0, n[2]))), max_tilt)
    axis = np.cross([0, 0, 1.0], n)
    ln = np.linalg.norm(axis)
    if ln < 1e-9:
        return matrix_from_rows(rz)
    axis /= ln
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rot = np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * (k @ k)
    return matrix_from_rows(rot @ rz)


def build(ctx: Ctx):
    sc = ctx.doc.get("scenery")
    if not sc:
        return
    if ctx.opts.no_scenery:
        ctx.report.drop("scenery", "--no-scenery: every prototype, instance and scatter layer is left out")
        return
    S = Scenery(ctx)
    S.scatter(sc)          # first: the instance sets it makes redundant (x_dr2.fallback_for_scatter) are then skipped
    S.instances(sc)
    for c in sc.get("crowds") or []:
        ctx.report.drop(f"crowd {c.get('id', '')}".strip(), "BeamNG has no crowd system in levels")
    if S.resolved:
        ctx.mapping_doc = S.mapping_template()
        ctx.level.write_json("stj_mapping.json", ctx.mapping_doc)
    n = S.forest.write(ctx.level)
    if n or S.forest.items:
        ctx.level.add(G_VEGETATION, fo.forest_object())
        if not ctx.level.find("ForestWindEmitter"):
            ctx.level.add(G_VEGETATION, fo.wind_emitter())
    if n:
        ctx.report.count("forest_items", n)
        ctx.report.map("forest", f"{n} items of {len(S.forest.placed)} types → forest/*.forest4.json")
    if S.n_static:
        ctx.report.count("scenery_objects", S.n_static)
        ctx.report.map("objects", f"{S.n_static} TSStatic props")
    if S.n_props:
        ctx.report.count("physical_props", S.n_props)
        ctx.report.map("physical props", f"{S.n_props} BeamNG prop vehicles (--knockable-props)")
    if S.n_gc:
        ctx.report.count("groundcovers", S.n_gc)
    if S.install is not None:
        S.install.close()
