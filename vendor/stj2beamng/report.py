"""Conversion report: what was mapped, approximated, baked or dropped.

STJ asks every converter to say what it lost (spec §5.2 provenance.lost, §14). The report is
written next to the level as stj_conversion_report.json and printed by the CLI / shown in Blender.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class Report:
    mapped: list = field(default_factory=list)       # what became native BeamNG data
    approximated: list = field(default_factory=list)  # mapped with a documented loss (spec §14)
    baked: list = field(default_factory=list)         # runtime signal / condition reduced to one state (§14.10)
    dropped: list = field(default_factory=list)       # not representable in BeamNG
    warnings: list = field(default_factory=list)
    stats: dict = field(default_factory=dict)

    def map(self, what, detail=""):
        self.mapped.append(f"{what}: {detail}" if detail else what)

    def approx(self, what, why):
        self.approximated.append(f"{what}: {why}")

    def bake(self, what, state):
        self.baked.append(f"{what}: baked as {state}")

    def drop(self, what, why=""):
        self.dropped.append(f"{what}: {why}" if why else what)

    def warn(self, msg):
        self.warnings.append(msg)

    def count(self, key, n=1):
        self.stats[key] = self.stats.get(key, 0) + n

    def lost_list(self):
        """Short strings for _metadata.provenance.converted_from[].lost."""
        return [d.split(":")[0] for d in self.dropped] + [a.split(":")[0] for a in self.approximated]

    def to_dict(self):
        from ._version import LABEL
        return {"converter": f"stj2beamng {LABEL}", "mapped": self.mapped, "approximated": self.approximated, "baked": self.baked,
                "dropped": self.dropped, "warnings": self.warnings, "stats": self.stats}

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    def summary(self) -> str:
        lines = [f"mapped {len(self.mapped)}, approximated {len(self.approximated)}, baked {len(self.baked)}, "
                 f"dropped {len(self.dropped)}, warnings {len(self.warnings)}"]
        for title, items in (("WARN", self.warnings), ("DROPPED", self.dropped), ("APPROX", self.approximated),
                             ("BAKED", self.baked)):
            lines += [f"  {title}: {i}" for i in items]
        if self.stats:
            lines.append("  stats: " + ", ".join(f"{k}={v}" for k, v in sorted(self.stats.items())))
        return "\n".join(lines)
