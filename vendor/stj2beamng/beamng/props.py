"""BeamNG's own physical props (vehicles/<name>/*.pc) as stand-ins for objects the source lets move or break.

A level object (TSStatic) cannot move, so a prototype the STJ marks breakable or movable (a cone, a hay bale, a bin) is,
with --knockable-props, spawned as a BeamNGVehicle of the matching prop. The jbeam names and part configs are the ones
shipped in the game's content/vehicles/*.zip; matching is by prototype name only (a short curated table)."""

from __future__ import annotations

import re

# (regex on the lowercase prototype name, jbeam, part config)
PROP_TABLE = [
    (r"cone", "cones", "vehicles/cones/small_orange_white_single.pc"),
    (r"barrel|drum", "barrels", "vehicles/barrels/empty.pc"),
    (r"round.*hay|hay.*round|hayball|hay_ball", "haybale", "vehicles/haybale/round.pc"),
    (r"hay|bale", "haybale", "vehicles/haybale/square.pc"),
    (r"tyre|tire", "tirestacks", "vehicles/tirestacks/4tires.pc"),
    (r"bin\b|_bin|bin_|trash|recycl|skip_?bin", "trashbin", "vehicles/trashbin/default.pc"),
    (r"portaloo|porta_?potty|toilet", "porta_potty", "vehicles/porta_potty/default.pc"),
    (r"crate", "woodcrate", "vehicles/woodcrate/large.pc"),
    (r"sawhorse|saw_horse", "sawhorse", "vehicles/sawhorse/closed.pc"),
    (r"plastic.*barr|barr.*plastic|water.*barr", "barrier_plastic", "vehicles/barrier_plastic/white.pc"),
]
_RX = [(re.compile(p), j, c) for p, j, c in PROP_TABLE]


def match(pid: str, proto: dict | None = None):
    """(jbeam, part config) for a prototype, or None."""
    name = (pid or "").lower()
    for rx, jbeam, cfg in _RX:
        if rx.search(name):
            return jbeam, cfg
    return None
