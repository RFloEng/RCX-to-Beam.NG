"""Load an STJ track (JSON, USD layer or .usdz) into one resolved document.

Everything engine-neutral happens here: $ref expansion, overrides, variant patches, layout
selection (spec §3.3–§3.6). The BeamNG side only ever sees a plain, single-layout document: with no
layout chosen that is the default layout, without the `layout_only` meshes and what depends on them.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path

from ..vendor import stj_core as core


@dataclass
class Track:
    path: Path                      # the file the user opened
    base_dir: Path                  # relative URIs in the document resolve against this folder
    doc: dict                       # resolved, single-layout document
    ref: core.ReferenceLine | None  # the layout's reference line (timing, race, AI), or None
    base_ref: core.ReferenceLine | None = None  # the base line: surface bands and CRG stay on it (spec §3.5 rule 4)
    base_doc: dict | None = None    # the default layout: what the base line and its ground data belong to
    full_doc: dict | None = None    # before layout selection, every layout's meshes in it: only for layouts[] and
                                    # for facts about a mesh file that hold in every layout; never build from it
    layout_id: str | None = None
    variant_id: str | None = None
    usd_variant_selections: dict = field(default_factory=dict)  # {variant set: variant} for mesh reads
    usd_root: Path | None = None    # root USD layer when the document lives inside USD

    # ── convenience accessors ──
    def section(self, key, default=None):
        v = self.doc.get(key)
        return default if v is None else v

    @property
    def name(self) -> str:
        return (self.doc.get("track_info") or {}).get("name") or self.path.stem.split(".")[0]

    @property
    def closed(self) -> bool:
        return bool(self.ref and self.ref.closed)

    def uri(self, rel: str) -> Path:
        return (self.base_dir / rel).resolve()

    def mesh_entry(self, mesh_id: str) -> dict | None:
        for m in (self.doc.get("geometry") or {}).get("meshes") or []:
            if m.get("id") == mesh_id:
                return m
        return None


def _open_raw(path: Path):
    """(document, base_dir, usd_root) for any STJ container."""
    if core.is_usd(path):
        root = core.usdz_extract(path) if path.suffix.lower() == ".usdz" else path
        doc = core.usd_document(root)
        doc = core.expand_refs(doc, Path(root).parent)
        return doc, Path(root).parent, Path(root)
    doc, _chain = core.resolve(path)
    return doc, path.parent, None


def _apply_variant(doc: dict, base_dir: Path, variant_id: str):
    """Apply a listed variant (spec §3.6). Returns (doc, usd_variant_selections)."""
    for v in doc.get("variants") or []:
        if v.get("id") != variant_id:
            continue
        patched = doc
        if v.get("override"):
            ov_path = (base_dir / v["override"]).resolve()
            ov = core.load_document(ov_path)
            patched = core.merge_patch(copy.deepcopy(doc), ov.get("patch") or {})
        return patched, dict(v.get("usd_variants") or {})
    known = [v.get("id") for v in doc.get("variants") or []]
    raise core.StjLoadError(f"variant '{variant_id}' not listed in variants[] (known: {known})")


def load_track(path, layout: str | None = None, variant: str | None = None) -> Track:
    path = Path(path).resolve()
    doc, base_dir, usd_root = _open_raw(path)
    usd_sel = {}
    if variant:
        doc, usd_sel = _apply_variant(doc, base_dir, variant)
    full_doc = doc
    base_doc = core.default_document(full_doc)
    if layout:
        lay = next((l for l in doc.get("layouts") or [] if l.get("id") == layout), None)
        if lay is None:
            known = [l.get("id") for l in doc.get("layouts") or []]
            raise core.StjLoadError(f"layout '{layout}' not found (known: {known})")
        doc = core.layout_document(full_doc, lay)
    else:
        doc = base_doc
    return Track(path=path, base_dir=base_dir, doc=doc, ref=core.reference_line(doc),
                 base_ref=core.reference_line(base_doc), base_doc=base_doc, full_doc=full_doc, layout_id=layout, variant_id=variant, usd_variant_selections=usd_sel, usd_root=usd_root)
