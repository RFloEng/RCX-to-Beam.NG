"""STJ timing (spec §9) → a classic BeamNG scenario with BeamNGWaypoint checkpoints.

The scenario ships inside the level (levels/<level>/scenarios/<id>/). The waypoints live only in
the scenario prefab, never in the level's own items.level.json.
"""

from __future__ import annotations

import math
import re

from ..beamng import scenario as sc
from ..beamng.level import heading_to_vehicle_yaw, yaw_matrix
from ..vendor import stj_core as core
from . import race
from .context import Ctx

CIRCUIT_SPACING = 250.0     # m between checkpoints on a lap without sectors
CIRCUIT_MAX_GAP = 500.0     # a sector longer than this gets extra checkpoints
P2P_SPACING = 300.0         # m between intermediate checkpoints on a point to point stage
DEFAULT_LAPS = 3
DEFAULT_HALF_WIDTH = 6.0
START_BACK = 0.0     # the stage start is where the car starts: moving it back put the car on objects at the start (RCX)
VEHICLE_LIFT = 0.5


def _half_widths(ctx: Ctx, s: float):
    hw = core.half_widths(ctx.doc, s)
    if hw is None:
        if not getattr(ctx, "_timing_width_warned", False):
            ctx.report.approx("timing checkpoint width",
                              f"no road width in the STJ, assumed {DEFAULT_HALF_WIDTH:g} m each side")
            ctx._timing_width_warned = True
        return DEFAULT_HALF_WIDTH, DEFAULT_HALF_WIDTH
    return hw


def _wrap(line, s: float) -> float:
    return s % line.length if line.closed else min(max(s, 0.0), line.length)


def _at_s(ctx: Ctx, s: float, t_min=None, t_max=None):
    """(position, radius) of a gate across the road at s, spanning [t_min, t_max] (default the road)."""
    line = ctx.track.ref
    s = _wrap(line, s)
    left, right = _half_widths(ctx, s)
    lo = -right if t_min is None else float(t_min)
    hi = left if t_max is None else float(t_max)
    if lo > hi:
        lo, hi = hi, lo
    t = (lo + hi) / 2.0
    return line.point(s, t), (hi - lo) / 2.0 + 1.0


def _entry(ctx: Ctx, e: dict):
    """(position, radius, s or None) of an STJ timing line {s, t_min?, t_max?} or gate {points}."""
    pts = e.get("points")
    if pts and len(pts) >= 2:
        a, b = pts[0], pts[-1]
        mid = [(a[i] + b[i]) / 2.0 for i in range(3)]
        return mid, max(math.dist(a, b) / 2.0, 1.0), None
    if "s" not in e:
        return None
    pos, r = _at_s(ctx, float(e["s"]), e.get("t_min"), e.get("t_max"))
    return pos, r, float(e["s"])


def _laps(ctx: Ctx):
    for lay in ctx.track.full_doc.get("layouts") or []:
        if lay.get("id") == ctx.track.layout_id and lay.get("default_laps"):
            return int(lay["default_laps"]), True
    if ctx.doc.get("default_laps"):
        return int(ctx.doc["default_laps"]), True
    return DEFAULT_LAPS, False


def _infill(a: float, b: float, spacing: float):
    """Distances strictly between a and b spaced about `spacing` apart."""
    n = max(1, round((b - a) / spacing))
    return [a + (b - a) * k / n for k in range(1, n)]


def _start_pose(ctx: Ctx, s_start: float):
    """(position, heading) of the player vehicle: first SpawnSphere pose, else the start."""
    r = ctx.doc.get("race") or {}
    poses = [sp.get("pose") or {} for sp in r.get("spawns") or []]
    poses += [g.get("pose") or {} for g in sorted(r.get("grid") or [], key=lambda g: g.get("position", 0))]
    poses += [pb.get("pose") or {} for pb in r.get("pit_boxes") or []]
    if ctx.spawn_names and poses:
        w = race.pose_world(ctx, poses[0])
        if w:
            return (w[0], w[1], w[2]), w[3]
    line = ctx.track.ref
    back = s_start - START_BACK
    back = back % line.length if line.closed else max(0.0, back)
    x, y, z, h = line.frame(back)
    return (x, y, z), h


def _report_dropped(ctx: Ctx, tm: dict):
    rep = ctx.report
    if tm.get("stop"):
        rep.drop("timing.stop", "a scenario has no stop line (no BeamNG equivalent)")
    if tm.get("controls"):
        rep.drop(f"timing.controls ({len(tm['controls'])})",
                 "time controls and service points are not scenario checkpoints")
    if tm.get("side_roads"):
        rep.drop(f"timing.side_roads ({len(tm['side_roads'])})",
                 "cut penalties and blocked side roads are not enforced by a scenario")
    if tm.get("drs_zones"):
        rep.drop("timing.drs_zones", "BeamNG has no DRS")
    if tm.get("pit_lane"):
        rep.drop("timing.pit_lane", "no pit lane logic or speed limit in a scenario")
    if tm.get("track_limits"):
        rep.drop("timing.track_limits", "no track-limit penalties in a scenario")
    if (ctx.doc.get("race") or {}).get("pacenotes") and (not getattr(ctx.opts, "rally_mission", True) or ctx.track.ref is None
                                                          or ctx.track.ref.closed):
        rep.drop("race.pacenotes", "BeamNG rally pacenotes need a rally stage mission (point-to-point stage with a "
                                   "reference line, rally_mission on)")


def plan(ctx: Ctx, tm: dict):
    """(kind, [(role, position, radius)], s_start) in driving order; None when nothing can be built."""
    line = ctx.track.ref
    sf = tm.get("start_finish")
    pts = []
    if isinstance(sf, dict) and line.closed:
        e = _entry(ctx, sf)
        if e is None:
            return None
        pos_f, r_f, s0 = e
        s0 = 0.0 if s0 is None else s0
        L = line.length
        bounds = []
        for sec in tm.get("sectors") or []:
            if "s_end" in sec:
                d = line.lap_distance(float(sec["s_end"]), s0)
                if d > 5.0 and L - d > 5.0:
                    bounds.append(round(d, 3))
        bounds = sorted(set(bounds))
        if not bounds:
            n = max(2, round(L / CIRCUIT_SPACING))
            bounds = [L * k / n for k in range(1, n)]
        full = [0.0] + bounds + [L]
        for a, b in zip(full, full[1:]):
            if b - a > CIRCUIT_MAX_GAP:
                for d in _infill(a, b, CIRCUIT_SPACING):
                    pos, r = _at_s(ctx, s0 + d)
                    pts.append(("intermediate", pos, r))
            if b < L:
                pos, r = _at_s(ctx, s0 + b)
                pts.append(("sector", pos, r))
        pts.append(("start_finish", pos_f, r_f))
        return "circuit", pts, s0
    if isinstance(sf, dict):
        ctx.report.warn("timing.start_finish on an open reference line: no scenario written")
        return None
    start, finish = tm.get("start"), tm.get("finish")
    if not isinstance(start, dict) and isinstance(finish, dict):
        start = {"s": 0.0}                     # a stage without a start gate starts at the line's start
        ctx.report.approx("timing.start", "missing: the stage starts at s = 0 of the reference line")
    if not (isinstance(start, dict) and isinstance(finish, dict)):
        ctx.report.warn("timing has neither start_finish nor start+finish: no scenario written")
        return None
    keys = [("start", start)]
    splits = [s for s in tm.get("split_points") or [] if isinstance(s, dict)]
    splits.sort(key=lambda s: s.get("s", math.inf))
    keys += [("split", s) for s in splits] + [("finish", finish)]
    ents = []
    for role, e in keys:
        v = _entry(ctx, e)
        if v is None:
            ctx.report.warn(f"timing.{role}: no s or points, skipped")
            continue
        ents.append((role, *v))
    if len(ents) < 2:
        return None
    for (r0, p0, rad0, s_a), (_r1, _p1, _rad1, s_b) in zip(ents, ents[1:]):
        pts.append((r0, p0, rad0))
        if s_a is not None and s_b is not None and s_b - s_a > 1.5 * P2P_SPACING:
            for s in _infill(s_a, s_b, P2P_SPACING):
                pos, r = _at_s(ctx, s)
                pts.append(("intermediate", pos, r))
    pts.append((ents[-1][0], ents[-1][1], ents[-1][2]))
    return "p2p", pts, ents[0][3] if ents[0][3] is not None else 0.0


def build(ctx: Ctx):
    if not ctx.opts.write_race or ctx.track.ref is None:
        return
    tm = ctx.doc.get("timing") or {}
    if not tm:
        return
    _report_dropped(ctx, tm)
    res = plan(ctx, tm)
    if res is None:
        return
    kind, pts, s_start = res

    layout = ctx.track.layout_id or "main"
    sid = re.sub(r"[^A-Za-z0-9_]+", "_", f"stj_{layout}")
    wps = [sc.waypoint(ctx.level, sid, f"wp{i}", pos, r, yaw_matrix(0.0)) for i, (_role, pos, r) in enumerate(pts)]
    names = [w["name"] for w in wps]
    vpos, vh = _start_pose(ctx, s_start)
    veh = sc.vehicle(ctx.level, sid, "scenario_player0", (vpos[0], vpos[1], vpos[2] + VEHICLE_LIFT),
                     yaw_matrix(heading_to_vehicle_yaw(vh)))
    laps = None
    if kind == "circuit":
        laps, from_doc = _laps(ctx)
        if not from_doc:
            ctx.report.approx("lap count", f"no default_laps in the STJ, {DEFAULT_LAPS} used (lapCount key unverified)")
    info = ctx.level.info
    sc.write_scenario(ctx.level, sid, info.get("title") or ctx.level.name,
                      info.get("description", ""), info.get("authors", "") or "stj2beamng",
                      wps, veh, names, lap_count=laps)
    ctx.report.map("timing", f"scenario '{sid}': {len(wps)} BeamNGWaypoints ({kind}"
                   + (f", {laps} laps" if laps else "") + ")")
    if kind == "circuit":
        ctx.report.approx("lap timing", "scenario checkpoints only; sectors become plain checkpoints, no sector times")
