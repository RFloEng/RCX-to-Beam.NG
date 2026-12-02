"""STJ timing + race.pacenotes → a BeamNG rally stage mission with a structured co-driver notebook.

Written to <out>/gameplay/missions/<level>/rallyStage/<level>/ (inside the mod zip, next to levels/):

    info.json                       mission (missionType rallyStage, start trigger, medal times)
    race.race.json                  start / stop positions, a checkpoint path from start to finish
    rally/drivelineSpline.json      the road line (rally driveline)
    rally/notebooks/structured.notebook.json    pacenotes as BeamNG "structured" notes

BeamNG's co-driver speaks a structured note by composing words from a voicepack (the game ships several
under lua/ge/extensions/gameplay/rally/compositors/voicepacks), so no audio is written here. A corner's
direction and number are *measured by the game* from the two corner waypoints (cornerStart, cornerEnd):
the angle between them is mapped to a 1-6 call. The STJ severity is therefore reproduced by choosing where
the waypoints sit on the road so that the heading change between them falls in the matching band.

Format learnt from the stages shipped with BeamNG 0.40 (gameplay/missions/utah/rallyStage/*) and from
lua/ge/extensions/gameplay/rally/notebook/structured.lua; it has not been verified by loading it in game.
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path

import numpy as np

from .context import G_SPAWNS, Ctx
from .race import spawn_sphere

# STJ severity (ascending_1_6: 1 = hardest, 6 = easiest) -> mid angle of BeamNG's "1(hard) to 6(easy)" band
# (bands in lua/ge/extensions/gameplay/rally/corner_angles.json: 6 = 3-20, 5 = 20-40, 4 = 40-60, ...)
SEVERITY_ANGLE = {6: 11.0, 5: 30.0, 4: 50.0, 3: 70.0, 2: 90.0, 1: 115.0}
HAIRPIN_ANGLE = 165.0
SQUARE_ANGLE = 90.0
DEFAULT_TURN_ANGLE = 25.0
NOTE_STEP = 2.0            # m between line samples
MAX_CORNER = 300.0         # m: a corner never spans more than this
SPEED_GUESS = 22.0         # m/s average stage speed, used only for the medal times

CORNER_KINDS = {"turn", "hairpin", "square", "acute"}
ACUTE_ANGLE = 130.0       # between severity 1 (115) and a hairpin (165)
# non-corner kinds -> structured modifier type (placed in the pre-corner slot "2")
KIND_MODIFIER = {"crest": "overCrest", "jump": "jump", "twisty": "twisty"}
# STJ note modifiers -> structured modifier type (post-corner slot "5")
MOD_POST = {"cut": "cut", "dont_cut": "dontCut", "narrows": "narrows"}


def _quat_z(yaw: float):
    """[x, y, z, w] of a rotation about +Z (the layout BeamNG stores in race/info files)."""
    return [0.0, 0.0, round(math.sin(yaw / 2), 9), round(math.cos(yaw / 2), 9)]


def _sample_line(line, s0, s1, step=NOTE_STEP):
    n = max(2, int((s1 - s0) / step) + 1)
    S = np.linspace(s0, s1, n)
    P = np.zeros((n, 3))
    H = np.zeros(n)
    for i, s in enumerate(S):
        x, y, z, h = line.frame(float(s))
        P[i] = (x, y, z)
        H[i] = h
    return S, P, np.unwrap(H)


def _smooth(a, k=5):
    if len(a) < k:
        return a
    pad = k // 2
    ap = np.pad(a, pad, mode="edge")
    return np.convolve(ap, np.ones(k) / k, mode="valid")


class _Road:
    """The reference line sampled once: positions, unwrapped headings and curvature."""

    def __init__(self, line):
        self.line = line
        self.S, self.P, self.H = _sample_line(line, 0.0, line.length)
        self.K = _smooth(np.gradient(self.H, self.S), 5)   # signed curvature, rad/m (left positive)

    def idx(self, s):
        return int(min(max(round(s / NOTE_STEP), 0), len(self.S) - 1))

    def corner(self, s_from, s_to, target_deg, min_idx=0):
        """(i0, i1): indices of a corner span inside [s_from, s_to] whose heading change is ~target_deg."""
        n = len(self.S)
        a, b = min(max(self.idx(s_from), min_idx), max(n - 2, 0)), self.idx(s_to)     # a note near the end of the road, or past the previous one
        if b <= a:
            b = min(a + 2, n - 1)
        k = np.abs(self.K[a:b + 1])
        peak = a + int(np.argmax(k))
        if k.size and k.max() > 0:
            # the note is called BEFORE its feature: the first strong bend after the call, not a sharper one further on
            peak = a + int(np.argmax(k >= 0.6 * k.max()))
        kpk = float(self.K[peak]) if k.size else 0.0
        i0 = i1 = peak
        tgt = math.radians(target_deg)
        lim = int(MAX_CORNER / NOTE_STEP)
        n = len(self.S)
        while abs(self.H[i1] - self.H[i0]) < tgt and (i1 - i0) < lim:
            left = abs(self.K[i0 - 1]) if i0 > min_idx else -1.0      # never reach back into the previous note
            right = abs(self.K[i1 + 1]) if i1 < n - 1 else -1.0
            if max(left, right) < 0.1 * abs(kpk) and (i1 - i0) >= 4:
                break
            if left < 0 and right < 0:
                break
            if left >= right:
                i0 -= 1
            else:
                i1 += 1
        if i1 - i0 < 4:                       # at least ~8 m so the waypoints do not coincide
            i0 = max(min_idx, i0 - 2)
            i1 = min(n - 1, max(i1 + 2, i0 + 4))
        return i0, i1

    def placed_corner(self, s, length, target_deg, direction, min_idx=0):
        """(i0, i1) for a note whose `s` is where the corner starts and whose length is known: from `s`, end where
        the heading change towards `direction` reaches target_deg, never past the end of the corner."""
        n = len(self.S)
        i0 = min(max(self.idx(s), min_idx), n - 3)
        end = min(max(self.idx(s + length), i0 + 2), n - 1)
        turn = self.H[i0:end + 1] - self.H[i0]
        if direction == "right":
            turn = -turn
        elif direction != "left":
            turn = np.abs(turn)
        hit = np.nonzero(turn >= math.radians(target_deg))[0]
        i1 = i0 + (int(hit[0]) if hit.size else int(np.argmax(turn)))
        return i0, min(max(i1, i0 + 2), n - 1)

    def tangent(self, i):
        h = self.H[i]
        return [round(math.cos(h), 6), round(math.sin(h), 6), 0.0]


def _pk(*parts) -> str:
    return hashlib.md5("|".join(str(p) for p in parts).encode()).hexdigest()[:8]


def _note_items(note: dict):
    """(structured items dict, is_corner, target angle or None) for one STJ pacenote; None items = skip."""
    kind = note.get("kind")
    mods = list(note.get("modifiers") or [])
    items = {str(i): {} for i in range(1, 7)}
    if "caution" in mods:
        items["1"] = {"type": "caution", "level": 1}
    if kind == "caution":
        items["1"] = {"type": "caution", "level": 2}
    elif kind == "water":
        items["1"] = {"type": "caution", "level": 1}
    if kind in CORNER_KINDS:
        sev = note.get("severity")
        corner = {"type": "corner"}
        if kind == "hairpin":
            corner["descriptor"] = "hairpin"
            ang = HAIRPIN_ANGLE
        elif kind == "square":
            corner["descriptor"] = "square"
            ang = SQUARE_ANGLE
        elif kind == "acute":
            ang = ACUTE_ANGLE
        else:
            ang = SEVERITY_ANGLE.get(int(sev), DEFAULT_TURN_ANGLE) if sev else DEFAULT_TURN_ANGLE
            if "flat" in mods:
                corner["descriptor"] = "flat"
        if "tightens" in mods or "tightens_bad" in mods:
            corner["shape"] = "tightens"
            if "tightens_bad" in mods:
                corner["riskIntensity"] = 1
        elif "widens" in mods:
            corner["shape"] = "opens"
        if "long" in mods:
            corner["lengthMode"] = "longer"
        items["4"] = corner
        post = [MOD_POST[m] for m in mods if m in MOD_POST]
        if post:
            items["5"] = {"type": post[0]}
        if len(post) > 1:
            items["6"] = {"type": post[1]}
        return items, True, ang
    if kind in KIND_MODIFIER:
        items["2"] = {"type": KIND_MODIFIER[kind]}
        return items, False, None
    if kind == "other":
        call = (note.get("call") or "").lower()
        if call in ("keep left", "keep right"):
            items["2"] = {"type": "keepLeft" if call.endswith("left") else "keepRight"}
            return items, False, None
        return None, False, None
    if kind in ("caution", "water"):
        return items, False, None
    return None, False, None            # straight, bridge, finish, ...


def _waypoint(name, wtype, pos, normal, oid):
    return {"name": name, "normal": normal, "oldId": oid,
            "pos": [round(float(v), 4) for v in pos], "radius": 8, "waypointType": wtype}


def dedupe_notes(notes):
    """Alternate takes of one call are separate notes at the same position (WRCG: IT_SSS_PN16 / PN24 / PN05, all feature 0;
    DR2 repeats a call as sub-calls). Keep one per (position within 3 m, kind, direction, severity, modifiers, feature)."""
    seen, out, dropped = [], [], 0
    for n in sorted(notes, key=lambda x: x.get("s", 0.0)):
        feat = ((n.get("x_wrcg") or {}).get("feature"))
        key = (n.get("kind"), n.get("direction"), n.get("severity"), tuple(sorted(n.get("modifiers") or [])), feat)
        s = float(n.get("s", 0.0))
        if any(k == key and abs(s - s0) <= 3.0 for k, s0 in seen[-12:]):
            dropped += 1
            continue
        seen.append((key, s))
        out.append(n)
    return out, dropped


def build_notebook(ctx: Ctx, road: _Road, notes, s_start: float):
    pacenotes, skipped = [], {}
    oid = 1
    last_end = road.idx(max(0.0, s_start - 30.0))
    last_start = last_end
    notes, n_dupes = dedupe_notes(notes)
    if n_dupes:
        skipped["alternate takes of the same call"] = n_dupes
    for n, note in enumerate(notes):
        items, is_corner, ang = _note_items(note)
        if items is None:
            skipped[note.get("kind")] = skipped.get(note.get("kind"), 0) + 1
            continue
        s = float(note.get("s", 0.0))
        length = ((note.get("x_rcx") or {}).get("computed_corner") or {}).get("length_m")
        placed = is_corner and bool(length)       # `s` is the corner itself, not the point where it is called
        if not placed and last_end + 1 >= len(road.S) - 1:       # no road left after the previous note
            skipped["past the end of the road"] = skipped.get("past the end of the road", 0) + 1
            continue
        if placed:
            # may overlap the previous corner (joined calls); only the order of the starts is kept
            i0, i1 = road.placed_corner(s, float(length), ang, note.get("direction"), min_idx=last_start + 1)
        elif is_corner:
            i0, i1 = road.corner(s + 10.0, s + 170.0, ang, min_idx=last_end + 1)
        else:
            i0 = max(road.idx(s), last_end + 1)
            i1 = min(i0 + 5, len(road.S) - 1)
        last_start = i0
        last_end = max(last_end, i1)
        oid += 1
        nid = oid
        wps = []
        for name, wtype, i in (("corner start", "cornerStart", i0), ("corner end", "cornerEnd", i1)):
            oid += 1
            wps.append(_waypoint(name, wtype, road.P[i], road.tangent(i), oid))
        pacenotes.append({
            "audioMode": 1, "distanceBeforeModifier": False, "ignoreDistanceCalls": False, "includeLinkWord": True,
            "isolate": False, "metadata": {}, "name": f"Pacenote {len(pacenotes) + 1}", "oldId": nid,
            "pacenoteWaypoints": wps, "pk": _pk(ctx.level.name, n, s, note.get("call")), "slowCorner": False,
            "slowCornerReleaseType": 30, "structured": {"items": items, "schemaVersion": 3}, "todo": False,
            "triggerType": 1})
    now = int(time.time())
    return {"audioMode": 4, "authors": "stj2beamng", "created_at": now, "description": "from STJ race.pacenotes",
            "metadata": {}, "name": "Primary", "pacenotes": pacenotes, "updated_at": now, "version": "4"}, skipped


def build_race(ctx: Ctx, road: _Road, s_start, s_finish, s_stop, splits):
    line = road.line
    oid = 1

    def nid():
        nonlocal oid
        oid += 1
        return oid

    def start_pos(name, s):
        x, y, z, h = line.frame(s)
        return {"group": "start", "name": name, "oldId": nid(), "pos": [round(x, 4), round(y, 4), round(z + 0.6, 4)],
                # measured in game: the mission applies this quaternion mirrored (facing = 90° - yaw), so the yaw
                # that makes the car face the stage heading h is 90° - h (SpawnSpheres use heading + 90°)
                "rot": _quat_z(math.pi / 2 - h)}

    sp_start = start_pos("SS_start_line", s_start)
    sp_stop = start_pos("SS_stop_control", s_stop)
    stops = sorted({round(s_start, 3)} | {round(float(s), 3) for s in splits if s_start < s < s_finish}
                   | {round(s_finish, 3)})
    # intermediate checkpoints so recovery and progress tracking work along a long stage
    dense = [stops[0]]
    for s in stops[1:]:
        while s - dense[-1] > 350.0:
            dense.append(dense[-1] + 300.0)
        dense.append(s)
    split_set = set(stops[1:])
    nodes = []
    for k, s in enumerate(dense):
        x, y, z, h = line.frame(float(s))
        half = 8.0
        try:
            wp = ctx.doc.get("reference", {}).get("width_profile")
            if wp:
                half = max(5.0, min(14.0, 0.5 * (wp[0][1] + wp[0][2])))
        except Exception:
            pass
        nodes.append({"customFields": {"names": {}, "tags": {}, "types": {}, "values": {}}, "mode": "manual",
                      "name": f"Pathnode {k + 1}", "navRadiusScale": 1,
                      "normal": [round(math.cos(h), 6), round(math.sin(h), 6), 0.0], "oldId": nid(),
                      "pos": [round(x, 4), round(y, 4), round(z, 4)], "radius": round(half, 3),
                      "recovery": -1, "reverseRecovery": -1, "sidePadding": [1, 3],
                      "useAsSplit": bool(s in split_set), "visible": True})
    segs = []
    for a, b in zip(nodes, nodes[1:]):
        segs.append({"capsules": {}, "from": a["oldId"], "mode": "waypoint",
                     "name": f"Segment {a['name'][9:]}->{b['name'][9:]}", "oldId": nid(), "to": b["oldId"]})
    return {"authors": "stj2beamng", "classification": {"allowRollingStart": False, "branching": False, "closed": False,
                                                          "reversible": False},
            "date": int(time.time()), "defaultLaps": 1, "defaultStartPosition": sp_start["oldId"], "description": "",
            "difficulty": 0, "endNode": nodes[-1]["oldId"], "forwardPrefabs": {}, "hideMission": False, "name": "",
            "pacenotes": {}, "pathnodes": nodes, "prefabs": {}, "reversePrefabs": {}, "reverseStartPosition": -1,
            "rollingReverseStartPosition": -1, "rollingStartPosition": -1, "segments": segs, "simplifyAiPath": False,
            "startNode": nodes[0]["oldId"], "startPositions": [sp_start, sp_stop]}, sp_start


def build_info(ctx: Ctx, title: str, start_pos: dict, length: float, mid: str):
    base = round(length / SPEED_GUESS, 1)
    lvl = ctx.level.name
    return {
        "additionalAttributes": {}, "author": "stj2beamng",
        "careerSetup": {"defaultStarKeys": ["bronzeTime", "silverTime", "goldTime"], "showInFreeroam": True,
                        "skill": "(none)", "starOutroTexts": {}, "starRewards": {},
                        "starsActive": {"bronzeTime": True, "goldTime": True, "silverTime": True}},
        "customAdditionalAttributes": {}, "date": int(time.time()), "description": f"{title}: STJ rally stage",
        "devMission": False, "grouping": {"id": "", "label": ""},
        "layers": [{"dir": f"/gameplay/missions/{lvl}/rallyStage/{mid}/", "fixed": True, "isMissionFolderDir": True,
                    "isMissionTypeDir": False},
                   {"dir": "/gameplay/missionTypes/rallyStage/", "fixed": True, "isMissionFolderDir": False,
                    "isMissionTypeDir": True}],
        "missionType": "rallyStage",
        "missionTypeData": {"baselineTime": base, "bronzeTime": round(base * 1.67, 1), "bronzeTimePenalty": 20,
                            "bronzeTimeTotal": 180, "endScreenText": "", "goldTime": round(base * 1.03, 1),
                            "goldTimePenalty": 0, "goldTimeTotal": 60, "justFinishPenalty": 30,
                            "outroTitleText": "missions.missions.rally.endScreen.stageTitle",
                            "silverTime": round(base * 1.31, 1), "silverTimePenalty": 10, "silverTimeTotal": 120,
                            "startScreenText": ""},
        "name": title, "retryBehaviour": "infiniteRetries",
        "setupModules": {"environment": {"enabled": False}, "traffic": {"enabled": False},
                         "vehicles": {"enabled": True, "includePlayerVehicle": True, "playerVehicleDiffs": {},
                                      "prioritizePlayerVehicle": False,
                                      "vehicles": [{"config": "rally_am_gravel", "configPath": "vehicles/sunburst2/rally_am_gravel.pc",
                                                    "model": "sunburst2", "useCustomConfig": False}]}},
        "startCondition": {"type": "always"},
        "startTrigger": {"level": lvl, "pos": start_pos["pos"], "radius": 3, "rot": start_pos["rot"],
                         "type": "coordinates"},
        "visibleCondition": {"type": "always"},
    }


def add_map_points(ctx: Ctx, line, s_start, s_finish, splits, extra_cp):
    """Bigmap / minimap markers: BeamNG lists every level.info spawnPoint (with its SpawnSphere object) on the map
    and offers it for quick travel. One for the stage start, each timing checkpoint / split, and the finish."""
    pts = [("Stage start", s_start, "stage_start")]
    cps = sorted({round(float(x), 3) for x in list(splits) + list(extra_cp) if s_start < float(x) < s_finish})
    for i, s in enumerate(cps, 1):
        pts.append((f"Checkpoint {i}", s, f"checkpoint_{i}"))
    pts.append(("Finish", s_finish, "finish"))
    sps = ctx.level.info.setdefault("spawnPoints", [])
    for title, s, key in pts:
        x, y, z, h = line.frame(float(s))
        obj = ctx.level.add(G_SPAWNS, spawn_sphere(ctx, ctx.name("map", key), x, y, z, h))
        sps.append({"translationId": title, "objectname": obj["name"]})
    return len(pts)


def build(ctx: Ctx):
    if not getattr(ctx.opts, "rally_mission", True):
        return
    line = ctx.track.ref
    tm = ctx.doc.get("timing") or {}
    notes = ((ctx.doc.get("race") or {}).get("pacenotes") or {}).get("notes") or []
    if line is None or line.closed or not notes:
        return                                # only point-to-point stages with pacenotes become a rally mission
    s_start = float((tm.get("start") or {}).get("s", 0.0))
    s_finish = float((tm.get("finish") or {}).get("s", line.length))
    s_stop = float((tm.get("stop") or {}).get("s", min(line.length, s_finish + 50.0)))
    splits = [float(p["s"]) for p in (tm.get("split_points") or []) if "s" in p]
    cps = [float(p["s"]) for p in (tm.get("checkpoints") or []) if isinstance(p, dict) and "s" in p]
    road = _Road(line)
    out = Path(ctx.level.out_dir) / "gameplay" / "missions" / ctx.level.name / "rallyStage" / ctx.level.name
    title = ctx.level.info.get("title") or ctx.level.name

    race, sp_start = build_race(ctx, road, s_start, s_finish, s_stop, splits)
    notebook, skipped = build_notebook(ctx, road, notes, s_start)

    def write(rel, data, indent=1):
        import json
        p = out / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=indent), encoding="utf-8", newline="\n")
        ctx.level.track(p)

    write("info.json", build_info(ctx, title, sp_start, s_finish - s_start, ctx.level.name))
    write("race.race.json", race)
    i0, i1 = road.idx(max(0.0, s_start - 30.0)), road.idx(min(line.length, s_stop + 20.0))
    nodes = [[round(float(x), 4), round(float(y), 4), round(float(z), 4)] for x, y, z in road.P[i0:i1 + 1:5]]
    write("rally/drivelineSpline.json", {"name": "Rally Driveline", "version": 1, "isLoop": False, "nodes": nodes})
    write("rally/notebooks/structured.notebook.json", notebook)

    rep = ctx.report
    n_pts = add_map_points(ctx, line, s_start, s_finish, splits, cps)
    rep.map("map markers", f"{n_pts} spawn-point markers (stage start, {n_pts - 2} checkpoint(s), finish) listed on the "
            "BeamNG map; each is also a quick-travel spot")
    rep.map("rally mission", f"gameplay/missions/{ctx.level.name}/rallyStage/{ctx.level.name}: {len(race['pathnodes'])} "
            f"checkpoints, {len(notebook['pacenotes'])} structured pacenotes spoken by BeamNG's own voicepacks")
    rep.count("rally_pacenotes", len(notebook["pacenotes"]))
    rep.approx("rally pacenotes", "corner numbers are measured by BeamNG from the road between the two corner "
               "waypoints; they were placed so the heading change matches each STJ severity (the call can still differ "
               "by one step); medal times are a guess from the stage length")
    for kind, n in sorted(skipped.items(), key=lambda kv: str(kv[0])):
        rep.drop(f"pacenotes of kind '{kind}'", f"{n} notes have no structured equivalent")
