"""Check an STJ's co-driver notes against its road, before any conversion.

    python -m stj2beamng.check_notes <track.usda|.stj.json> [--csv notes.csv] [--window 250]

For every corner note it finds the bends of the reference line after the note's position `s` and prints:
  - the bend the note belongs to (notes are read in order, a chained call takes successive bends): metres after `s`,
    turning angle and the severity that angle would be called;
  - a verdict: OK, or what looks wrong (no bend in that direction, angle far from the severity, bends skipped,
    bend far from the call position).
Nothing is written to the STJ and no BeamNG file is produced; use it to see whether a "wrong" note is in the
STJ itself or in the conversion.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys

import numpy as np

from .convert.rally import (ACUTE_ANGLE, CORNER_KINDS, dedupe_notes, HAIRPIN_ANGLE, NOTE_STEP, SEVERITY_ANGLE, SQUARE_ANGLE, _Road)

MIN_CURV = 0.004          # rad/m: radius under 250 m counts as a bend
MERGE_GAP = 12.0          # m between two same-direction runs that still belong to one bend
GAP_TOL = 60.0           # m: call spacing vs bend spacing beyond this is flagged as drift
MIN_ANGLE = 8.0           # degrees: smaller bends are not called


def bends(road: _Road):
    """[(s_start, s_end, signed angle in degrees)] along the whole line (left positive)."""
    K = road.K
    runs, i, n = [], 0, len(K)
    while i < n:
        if abs(K[i]) >= MIN_CURV:
            sg, j = math.copysign(1, K[i]), i
            while j + 1 < n and abs(K[j + 1]) >= MIN_CURV and math.copysign(1, K[j + 1]) == sg:
                j += 1
            runs.append([i, j, sg])
            i = j + 1
        else:
            i += 1
    merged = []
    for r in runs:
        if merged and merged[-1][2] == r[2] and (r[0] - merged[-1][1]) * NOTE_STEP <= MERGE_GAP:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    out = []
    for a, b, sg in merged:
        ang = math.degrees(road.H[min(b + 1, n - 1)] - road.H[a])
        if abs(ang) >= MIN_ANGLE:
            out.append((float(road.S[a]), float(road.S[min(b + 1, n - 1)]), ang))
    return out


def _target(note):
    kind = note.get("kind")
    if kind == "hairpin":
        return HAIRPIN_ANGLE
    if kind == "square":
        return SQUARE_ANGLE
    if kind == "acute":
        return ACUTE_ANGLE
    sev = note.get("severity")
    return SEVERITY_ANGLE.get(int(sev)) if sev else None


def _severity(angle):
    return min(SEVERITY_ANGLE, key=lambda k: abs(SEVERITY_ANGLE[k] - angle))


def _call(note):
    if note.get("call"):
        return note["call"]
    tk = (note.get("x_wrcg") or {}).get("tokens")
    return " ".join(t for t in tk if not t.startswith("_")) if tk else f"{note.get('kind')} {note.get('direction') or ''}".strip()


def check(track, window=300.0):
    """One row per corner note. Notes are taken in order and each is assigned the NEXT bend after the previous note's bend
    that has its direction (and an angle near its severity), the way a co-driver reads a chained call ("left 4, left square")."""
    from .source.track import load_track
    t = load_track(track) if not hasattr(track, "doc") else track
    line = t.base_ref or t.ref
    road = _Road(line)
    notes = ((t.doc.get("race") or {}).get("pacenotes") or {}).get("notes") or []
    allb = bends(road)
    notes, n_dupes = dedupe_notes(notes)
    rows, cur = [], -1.0
    for n, note in enumerate(notes):
        if note.get("kind") not in CORNER_KINDS:
            continue
        s = float(note.get("s", 0.0))
        want = {"left": 1, "right": -1}.get((note.get("direction") or "").lower(), 0)
        tgt = _target(note)
        cand = [b for b in allb if b[0] > cur and s - 5.0 <= b[0] <= s + window]
        pick = None
        for b in cand:                                   # direction and angle fit
            if (not want or math.copysign(1, b[2]) == want) and (not tgt or abs(abs(b[2]) - tgt) <= 30):
                pick = b
                break
        if pick is None:                                 # direction only
            for b in cand:
                if not want or math.copysign(1, b[2]) == want:
                    pick = b
                    break
        issues = []
        if pick is None:
            issues.append(f"no bend {'to the ' + note.get('direction') if want else ''} within {window:g} m after the note "
                          f"(after the previous note's bend)".replace("  ", " "))
        else:
            skipped = [b for b in cand if b[0] < pick[0] and abs(b[2]) >= 25]
            if skipped:
                issues.append(f"skips {len(skipped)} bend(s) of {', '.join(f'{b[2]:+.0f}' for b in skipped)} deg before it")
            if tgt and abs(abs(pick[2]) - tgt) > 30:
                issues.append(f"bend is {abs(pick[2]):.0f} deg, the call ({_call(note)}) means ~{tgt:.0f}")
            if pick[0] - s > 170:
                issues.append(f"bend is {pick[0] - s:.0f} m after the note (DR2 calls 50-150 m ahead)")
            cur = pick[0]
        rows.append({
            "n": n, "s": round(s, 1), "kind": note.get("kind"), "call": _call(note),
            "note_dir": note.get("direction") or "", "note_sev": note.get("severity") or "",
            "bend_s": round(pick[0], 1) if pick else "",
            "bend_m_after_note": round(pick[0] - s) if pick else "", "bend_deg": round(pick[2]) if pick else "",
            "measured_sev": _severity(abs(pick[2])) if pick else "",
            "verdict": "OK" if not issues else "; ".join(issues)})
    for a, b in zip(rows, rows[1:]):                      # drift: gap between two calls vs gap between their bends
        a["gap_calls_m"] = round(b["s"] - a["s"])
        a["gap_bends_m"] = round(b["bend_s"] - a["bend_s"]) if a["bend_s"] != "" and b["bend_s"] != "" else ""
        if a["gap_bends_m"] != "" and abs(a["gap_bends_m"] - a["gap_calls_m"]) > GAP_TOL and a["verdict"] == "OK":
            a["verdict"] = f"calls are {a['gap_calls_m']} m apart but their bends {a['gap_bends_m']} m: drift"
    if rows:
        rows[-1]["gap_calls_m"] = rows[-1]["gap_bends_m"] = ""
    check.dupes = n_dupes
    return rows, len(allb), float(line.length)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="stj2beamng.check_notes", description=__doc__.split("\n\n")[0])
    ap.add_argument("track")
    ap.add_argument("--csv", help="also write the table to this CSV file")
    ap.add_argument("--window", type=float, default=300.0, help="metres after a note in which its bend is looked for")
    a = ap.parse_args(argv)
    rows, nb, length = check(a.track, a.window)
    ok = sum(1 for r in rows if r["verdict"] == "OK")
    print(f"line {length:.0f} m, {nb} bends, {getattr(check, 'dupes', 0)} alternate takes ignored, {len(rows)} corner notes, {ok} look consistent, {len(rows) - ok} to review\n")
    print(f"{'#':>3} {'s':>7} {'call':<28} {'its bend':>14} {'angle→call':>10}  verdict")
    for r in rows:
        bb = f"+{r['bend_m_after_note']}m {r['bend_deg']}°" if r["bend_m_after_note"] != "" else "-"
        print(f"{r['n']:>3} {r['s']:>7} {str(r['call'])[:28]:<28} {bb:>14} {('sev ' + str(r['measured_sev'])) if r['measured_sev'] != '' else '-':>10}  {r['verdict']}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["n"])
            w.writeheader()
            w.writerows(rows)
        print(f"\nwritten {a.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
