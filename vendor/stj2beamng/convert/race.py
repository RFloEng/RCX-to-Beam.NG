"""Poses (spec §4.6, §10) → SpawnSpheres and info.json spawn points.

Timing → checkpoints / scenario lives in convert/timing.py.
"""

from __future__ import annotations

import math

from ..beamng.level import yaw_matrix
from .context import G_SPAWNS, Ctx

# Vehicles face local -Y, so a spawn needs yaw = heading + 90 deg (same as beamng.level.heading_to_vehicle_yaw).
# The earlier -90 deg (mapng convention) put the car 180 deg backwards in BeamNG 0.40 (in-game test 2026-11-05).
SPAWN_YAW_OFFSET = math.pi / 2   # confirmed in game: vehicle forward is local -Y, so yaw = heading + 90 deg


def pose_world(ctx: Ctx, pose: dict):
    """(x, y, z, heading) of an STJ pose, world or track form."""
    if "position" in pose:
        x, y, z = pose["position"][:3]
        return x, y, z, float(pose.get("heading", 0.0))
    line = ctx.track.ref
    if line is None:
        return None
    s, t = float(pose.get("s", 0.0)), float(pose.get("t", 0.0))
    x, y, z = line.point(s, t)
    heading = line.frame(s)[3] + float(pose.get("heading_offset", 0.0))
    return x, y, z, heading


def spawn_sphere(ctx: Ctx, name: str, x, y, z, heading, lift=0.5) -> dict:
    return {"class": "SpawnSphere", "name": name, "position": [round(x, 3), round(y, 3), round(z + lift, 3)],
            "rotationMatrix": yaw_matrix(heading + SPAWN_YAW_OFFSET), "scale": [1, 1, 1],
            "dataBlock": "SpawnSphereMarker"}


def _heading_from_route(ctx: Ctx, key, w, world_form: bool):
    """A spawn within 30 m of the reference line that points more than 20 degrees off the route takes the route's
    heading there: the converted RBR start poses are sometimes turned (about 180 degrees, or mirrored) against the stage."""
    line = ctx.track.ref
    if line is None or not world_form:
        return w
    x, y, z, h = w
    try:
        s, t, *_ = line.project(x, y)
        rh = line.frame(s)[3]
    except Exception:
        return w
    if key == "start" and not line.closed and abs(t) < 30.0:
        # the RBR start pose can stand inside scenery collision (a tent canopy 2 m over a Bareyo II start: the car landed on it,
        # nose up): the free-roam spawn goes onto the road centre 6 m before it, facing along the stage
        s2 = max(0.0, s - 6.0)
        x2, y2, z2 = line.point(s2)
        ctx.report.approx(f"spawn {key}", "placed on the road centre 6 m before the STJ start pose, facing along the stage "
                                          "(the pose can sit inside scenery collision)")
        return x2, y2, z2, line.frame(s2)[3]
    diff = abs((h - rh + math.pi) % (2 * math.pi) - math.pi)
    if abs(t) < 30.0 and diff > math.radians(20.0):
        ctx.report.approx(f"spawn {key}", f"its heading is {math.degrees(diff):.0f} degrees off the route there; the "
                                          "route's heading is used so the car faces the stage")
        return x, y, z, rh
    return w


def _start_s(ctx: Ctx):
    tm = ctx.doc.get("timing") or {}
    for k in ("start", "start_finish"):
        if isinstance(tm.get(k), dict) and "s" in tm[k]:
            return float(tm[k]["s"])
    return 0.0


def build(ctx: Ctx):
    race = ctx.doc.get("race") or {}
    poses = []
    for sp in race.get("spawns") or []:
        poses.append((sp.get("id", "spawn"), sp.get("pose") or {}, sp.get("id", "Spawn")))
    for g in sorted(race.get("grid") or [], key=lambda g: g.get("position", 0)):
        poses.append((f"grid_{g.get('position')}", g.get("pose") or {}, f"Grid {g.get('position')}"))
    for pb in race.get("pit_boxes") or []:
        poses.append((f"pit_{pb.get('id')}", pb.get("pose") or {}, f"Pit {pb.get('id')}"))
    if not poses and ctx.track.ref is not None:
        s0 = _start_s(ctx)
        line = ctx.track.ref
        back = s0                    # on the start line: moving it back put the car on objects at the start
        if not line.closed:
            back = max(0.0, back)
        poses.append(("start", {"s": back, "t": 0.0}, "Start"))
        ctx.report.approx("spawn", "no spawns in the STJ; one placed on the start line")
    spawn_points = []
    for key, pose, title in poses:
        w = pose_world(ctx, pose)
        if w is None:
            ctx.report.warn(f"pose {key}: track pose without a reference line")
            continue
        w = _heading_from_route(ctx, key, w, "position" in pose)
        obj = ctx.level.add(G_SPAWNS, spawn_sphere(ctx, ctx.name("spawn", key), *w))
        ctx.spawn_names.append(obj["name"])
        spawn_points.append({"translationId": title, "objectname": obj["name"]})
    if spawn_points:
        ctx.level.info["spawnPoints"] = spawn_points
        ctx.level.info["defaultSpawnPointName"] = spawn_points[0]["objectname"]
    ctx.report.map("race poses", f"{len(spawn_points)} SpawnSpheres")
