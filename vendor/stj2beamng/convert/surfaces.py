"""STJ surfaces (spec §6.3) → BeamNG ground types and visual materials."""

from __future__ import annotations

import re

import numpy as np

from ..beamng import groundmodels as gm
from ..beamng import images, vanilla
from ..vendor import stj_core as core

_SURF_NAME = re.compile(r"^STJ(?:::|__)surface(?:::|__)([a-z0-9_]+)$")

CLASS_COLORS = {"asphalt": (0.34, 0.34, 0.36), "concrete": (0.6, 0.6, 0.58), "kerb": (0.8, 0.27, 0.23),
                "painted_line": (0.9, 0.9, 0.9), "grass": (0.36, 0.6, 0.24), "gravel": (0.75, 0.61, 0.39),
                "dirt": (0.6, 0.46, 0.32), "sand": (0.88, 0.8, 0.57), "snow": (0.93, 0.95, 0.96),
                "ice": (0.8, 0.88, 0.95), "rock": (0.52, 0.49, 0.45), "mud": (0.4, 0.32, 0.24)}


def default_signal_state(doc) -> dict:
    """The state a converter without a runtime bakes (spec §11.1 defaults)."""
    weather = (doc.get("environment") or {}).get("default_weather") or {}
    season = (doc.get("environment") or {}).get("season") or {}
    return {"session": "race", "session_phase": "running", "flag": "none", "wear": 0.5,
            "wetness": 1.0 if (weather.get("water_depth") or 0) > 0 else 0.0,
            "water_depth": weather.get("water_depth", 0.0), "precipitation": weather.get("precipitation", 0.0),
            "wind_speed": weather.get("wind_speed", 0.0), "snow_cover": season.get("snow_cover", 0.0),
            "leaf_fraction": season.get("leaf_fraction", 1.0), "start_lights_lit": 0}


def layer_weight(md, group, weights, index: int):
    """Per-triangle weight (0..1) of palette layer `index` for a `vertex_top3` weight block, or None when the mesh lacks the
    primvars: the mean over the triangle's corners of the weight the three slots give to that layer."""
    idx_names = weights.get("indices") or ["stj_surf_layers_0", "stj_surf_layers_1", "stj_surf_layers_2"]
    wname = weights.get("weights") or "stj_surf_weights"
    if isinstance(idx_names, str):
        idx_names = [idx_names]
    if not (all(n in md.face_primvars for n in idx_names) and wname in md.corner_primvars):
        return None
    if len(idx_names) == 1:
        lay = md.face_primvars[idx_names[0]][group.face_ids][:, :3]
    else:
        lay = np.stack([md.face_primvars[n][group.face_ids][:, 0] for n in idx_names], axis=1)
    wc = md.corner_primvars[wname][group.tri_corner]
    wa, wb = wc[..., 0].mean(axis=1), wc[..., 1].mean(axis=1)
    ws = np.stack([wa, wb, 1.0 - wa - wb], axis=1)
    return (ws * (lay.astype(int) == index)).sum(axis=1)


def dominant_layers(md, group, weights):
    """Palette index of the strongest layer of each triangle of `group` for a `vertex_top3` weight block, or None when the
    mesh lacks the primvars. Same rule the surface map split uses."""
    idx_names = weights.get("indices") or ["stj_surf_layers_0", "stj_surf_layers_1", "stj_surf_layers_2"]
    wname = weights.get("weights") or "stj_surf_weights"
    if isinstance(idx_names, str):
        idx_names = [idx_names]
    if not (all(n in md.face_primvars for n in idx_names) and wname in md.corner_primvars):
        return None
    if len(idx_names) == 1:
        lay = md.face_primvars[idx_names[0]][group.face_ids][:, :3]
    else:
        lay = np.stack([md.face_primvars[n][group.face_ids][:, 0] for n in idx_names], axis=1)
    wc = md.corner_primvars[wname][group.tri_corner]
    wa, wb = wc[..., 0].mean(axis=1), wc[..., 1].mean(axis=1)
    ws = np.stack([wa, wb, 1.0 - wa - wb], axis=1)
    return lay.astype(int)[np.arange(len(lay)), np.argmax(ws, axis=1)]


class SurfaceResolver:
    def __init__(self, track, options, report, level_prefix: str):
        self.track, self.opts, self.report = track, options, report
        s = track.doc.get("surfaces") or {}
        self.library = s.get("library") or {}
        self.default = s.get("default")
        self.bindings = s.get("bindings") or []
        self.maps = s.get("maps") or []
        self.subs = s.get("substitutions") or {}
        self.prefix = level_prefix
        self.state = default_signal_state(track.doc)
        self.custom_models: dict[str, dict] = {}
        self._gm_cache: dict[str, str] = {}
        self._vanilla: dict | None = None
        self.choices: dict[str, dict] = {}     # surface id -> what it became (written to stj_mapping.json as a template)
        self.user = (getattr(options, "mapping", None) or {}).get("surfaces") or {}

    # ── which surface ──
    def substitute(self, sid):
        return self.subs.get(sid, sid) if sid else sid

    def for_material(self, mesh_id: str | None, material: str, prim_path: str = "") -> str | None:
        for b in self.bindings:
            if mesh_id is not None and b.get("mesh_ref") not in (None, mesh_id):
                continue
            if b.get("material") == material or (b.get("prim") and prim_path.startswith(b["prim"])) \
                    or (b.get("node") and b["node"] in prim_path.split("/")):
                return self.substitute(b["surface"])
        m = _SURF_NAME.match(material or "")
        if m and m.group(1) in self.library:
            return self.substitute(m.group(1))
        return self.substitute(self.default)

    def surface_map_for(self, mesh_id, material):
        """The surface map that applies to a material under the baked signal state, or None."""
        for smap in self.maps:
            if smap.get("material") != material or smap.get("mesh_ref") not in (None, mesh_id):
                continue
            if smap.get("when") and not core.eval_condition(smap["when"], self.state):
                continue
            return smap
        return None

    def split_by_map(self, md, group, smap):
        """Split a TriGroup by the dominant surface of its surface map (spec §14.20). Returns [(sid, sel)]."""
        palette = smap.get("palette") or []
        w = smap.get("weights") or {}
        enc = w.get("encoding")
        if enc == "vertex_top3":
            idx_names = w.get("indices") or ["stj_surf_layers_0", "stj_surf_layers_1", "stj_surf_layers_2"]
            wname = w.get("weights") or "stj_surf_weights"
            if isinstance(idx_names, str):
                idx_names = [idx_names]
            if all(n in md.face_primvars for n in idx_names) and wname in md.corner_primvars:
                if len(idx_names) == 1:
                    lay = md.face_primvars[idx_names[0]][group.face_ids][:, :3]
                else:
                    lay = np.stack([md.face_primvars[n][group.face_ids][:, 0] for n in idx_names], axis=1)
                wc = md.corner_primvars[wname][group.tri_corner]          # (T, 3 corners, 2)
                wa, wb = wc[..., 0].mean(axis=1), wc[..., 1].mean(axis=1)
                ws = np.stack([wa, wb, 1.0 - wa - wb], axis=1)
                dom = lay.astype(int)[np.arange(len(lay)), np.argmax(ws, axis=1)]
                out = []
                for pi in np.unique(dom):
                    sid = palette[pi] if 0 <= pi < len(palette) else self.default
                    out.append((self.substitute(sid), np.nonzero(dom == pi)[0]))
                self.report.approx(f"surface map on {material_label(group)}",
                                   "blended surfaces reduced to the dominant one per triangle (spec §14.20)")
                return out
        self.report.approx(f"surface map on {material_label(group)}",
                           f"encoding '{enc}' not read yet; first palette surface used")
        return [(self.substitute(palette[0] if palette else self.default), np.arange(len(group.tri)))]

    # ── BeamNG side ──
    def surface_class(self, sid):
        return (self.library.get(sid) or {}).get("class") if sid else None

    def groundmodel(self, sid) -> str:
        if sid in self._gm_cache:
            return self._gm_cache[sid]
        base = gm.groundmodel_for_surface(self.library.get(sid), sid or "", self.opts.soft_snow)
        want = self.user.get(sid) or {}
        if want.get("groundmodel"):        # the user's choice of BeamNG ground type for this STJ surface
            base = str(want["groundmodel"]).upper()
        name = base
        self.choices[sid] = {"groundmodel": base, "friction": "stj" if want.get("friction") is None else want["friction"],
                             "class": (self.library.get(sid) or {}).get("class"),
                             "stj_friction_factor": gm.stj_friction_factor(self.library.get(sid) or {})}
        if want.get("friction") is not None and sid in self.library:
            # explicit factor over the vanilla asphalt, or "vanilla" to keep the chosen model's own values
            if str(want["friction"]).lower() != "vanilla":
                self._vanilla = self._vanilla or gm.load_vanilla(self.opts.beamng_path) or {}
                cm = gm.custom_groundmodel(sid, {"mf_scaling": {"LMUX": float(want["friction"]), "LMUY": float(want["friction"])}},
                                           base, self._vanilla)
                if cm:
                    name, d, _k = cm
                    self.custom_models[name] = d
            self._gm_cache[sid] = name
            return name
        if (self.opts.surface_physics == "stj" or self.opts.custom_groundmodels) and sid in self.library                 and str(want.get("friction", "stj")).lower() != "vanilla":
            if self._vanilla is None:
                self._vanilla = gm.load_vanilla(self.opts.beamng_path) or {}
                if not self._vanilla:
                    self.report.approx("surface physics", "BeamNG groundmodels.json not readable (no --beamng-path): "
                                       "mirrored vanilla values used as the base")
            cm = gm.custom_groundmodel(sid, self.library[sid], base, self._vanilla)
            if cm:
                name, d, k = cm
                self.custom_models[name] = d
                v = (self._vanilla or {}).get(base) or {}
                self.report.approx(
                    f"surface {sid}", f"STJ physics: ground model {name} static {d['staticFrictionCoefficient']} "
                    f"(x{k:.2f} of vanilla ASPHALT) vs BeamNG {base} {v.get('staticFrictionCoefficient', '?')} (estimate)")
            else:
                self.report.approx(f"surface {sid}", f"STJ physics: no friction factor in the STJ, BeamNG {base} used")
        self._gm_cache[sid] = name
        return name

    def class_color(self, sid):
        c = CLASS_COLORS.get(self.surface_class(sid) or "", (0.6, 0.6, 0.6))
        return (*c, 1.0)


def material_label(group):
    return group.material or "(unbound)"


def vanilla_material_maps(surface_class):
    return vanilla.object_textures(surface_class)


def flat_texture(lib, name, rgb):
    return lib.write_texture(name, images.flat(4, rgb))
