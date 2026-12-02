"""Classic BeamNG scenario files: scenarios/<id>/<id>.json and <id>.prefab.json.

Keys and their sources:
- <id>.json is a JSON array with one object (BeamNGpy scenario.py `_get_info_dict`, lines ~183-215, and
  the beamng-mcp example cannon_car_wash): name, description, difficulty, authors, lapConfig,
  forceNoCountDown (BeamNGpy writes True), vehicles {id: {playerUsable, startFocus}}, prefabs [path].
  `prefabs` is "levels/<level>/scenarios/<id>/<id>.prefab.json" with no leading slash (BeamNGpy line 212).
- `levelName`: BeamNGpy only READS it (scenario.py line ~83); whether the game needs it in a scenario
  file shipped inside the level folder is UNVERIFIED, so it is written only on request.
- `lapCount`: UNVERIFIED, not in BeamNGpy; the game's lap-based scenarios are believed to read it.
- prefab (BeamNGpy templates/prefab.json, scenario.py `add_checkpoints` ~line 560): NDJSON, one object
  per line; children carry "__parent": "<id>_group"; the SimGroup comes last. BeamNGWaypoint fields:
  directionalWaypoint "0", drawDebug "0", mode "Ignore" (+ canSave/canSaveDynamicFields "1"), scale, position.
  The template uses rot_quat for waypoints; the task asked for rotationMatrix, which every SceneObject
  accepts (UNVERIFIED for waypoints, harmless: the sphere is symmetric).
- BeamNGVehicle: name, class, persistentId, __parent, position, dataBlock "default_vehicle", jBeam,
  rotationMatrix, autoEnterVehicle "false", spawnAutoplace (template) - all from templates/prefab.json.
- the SimGroup line: groupPosition "0.000000 0.000000 0.000000", noAutoReload true (template).
"""

from __future__ import annotations

import json
import uuid

from ..beamng.level import Level


def scenario_group(sid: str) -> str:
    return f"{sid}_group"


def _pid(level: Level, sid: str, key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"stj2beamng/{level.name}/scenario/{sid}/{key}"))


def waypoint(level: Level, sid: str, name: str, position, radius: float, rot_matrix) -> dict:
    return {"name": name, "class": "BeamNGWaypoint", "persistentId": _pid(level, sid, name),
            "__parent": scenario_group(sid),
            "position": [round(float(v), 3) for v in position],
            "scale": [round(radius, 3)] * 3, "rotationMatrix": list(rot_matrix),
            "directionalWaypoint": "0", "drawDebug": "0", "mode": "Ignore",
            "canSave": "1", "canSaveDynamicFields": "1"}


def vehicle(level: Level, sid: str, vid: str, position, rot_matrix, model="pickup") -> dict:
    return {"name": vid, "class": "BeamNGVehicle", "persistentId": _pid(level, sid, vid),
            "__parent": scenario_group(sid),
            "position": [round(float(v), 3) for v in position],
            "dataBlock": "default_vehicle", "jBeam": model, "rotationMatrix": list(rot_matrix),
            "autoEnterVehicle": "false", "spawnAutoplace": "false"}


def write_scenario(level: Level, sid: str, name: str, description: str, authors: str, waypoints: list,
                   vehicle_obj: dict, lap_names: list, lap_count: int | None = None,
                   difficulty: int = 0, level_name_key: bool = False):
    """Write both files and track them. `waypoints` and `vehicle_obj` are dicts from the helpers above."""
    base = f"scenarios/{sid}/{sid}"
    info = {"name": name, "description": description, "difficulty": difficulty, "authors": authors,
            "lapConfig": list(lap_names), "forceNoCountDown": True,
            "vehicles": {vehicle_obj["name"]: {"playerUsable": True, "startFocus": True}},
            "prefabs": [f"levels/{level.name}/{base}.prefab.json"]}
    if lap_count:
        info["lapCount"] = int(lap_count)        # UNVERIFIED key
    if level_name_key:
        info["levelName"] = level.name           # UNVERIFIED for scenario files
    level.write_json(f"{base}.json", [info])

    group = {"name": scenario_group(sid), "class": "SimGroup", "persistentId": _pid(level, sid, "group"),
             "groupPosition": "0.000000 0.000000 0.000000", "noAutoReload": True}
    lines = [vehicle_obj, *waypoints, group]
    p = level.path(f"{base}.prefab.json")
    p.write_text("\n".join(json.dumps(o, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                           for o in lines) + "\n", encoding="utf-8", newline="\n")
    level.track(p)
    return info
