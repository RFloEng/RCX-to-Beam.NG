"""Vanilla shape catalog: STJ prototype class / species / height -> BeamNG shape + forest item parameters.

Sources (all MIT): the "mapng" project, services/beamngTreeLibrary.js, beamngBiomeCatalog.js,
beamngPropLibrary.js and exportBeamNGLevel.js. mapng generated the tree table from a BeamNG install and
verified the shape paths and measured heights against BeamNG.drive 0.40.3.0 (its TREE_LIBRARY_VERSION);
wind and physics values come from the owning vanilla level's own managedItemData. Rock, prop and barrier
paths are from the same project (biome catalog, prop library, NATIVE_BARRIER_ASSETS); the nominal rock and
prop heights below are our estimates, not measurements. Paths are referenced, never copied.

A shape under /levels/<lvl>/ only gets its materials if that level's Material definitions are present
in our level: see vanilla_install.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAPNG_VERIFIED_VERSION = "0.40.3.0"


@dataclass(frozen=True)
class VanillaShape:
    key: str
    shape: str                     # virtual path, /levels/<lvl>/...dae
    height: float | None = None    # measured (trees) or nominal (rocks, props) metres
    forest: dict = field(default_factory=dict)  # TSForestItemData overrides
    yaw_offset: float = 0.0        # rotate so the shape's long axis follows the STJ heading
    kind: str = "tree"             # tree | bush | fern | rock | prop

    @property
    def level(self) -> str | None:
        m = re.match(r"^/levels/([^/]+)/", self.shape)
        return m.group(1) if m else None


# key, level, path below the level, height, radius, windScale, mass, rigidity, trunkBend, damping,
# detailAmp, detailFreq, branchAmp, tightness      (mapng beamngTreeLibrary.js, BeamNG 0.40.3.0)
_TREE_ROWS = [
    ('Juniper_ancient_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_ancient_01.dae', 7.5, None, 0.4, 30.0, 50.0, None, None, 0.1, 1.0, 0.05, None),
    ('Juniper_bush_large_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_large_01.dae', 2.6, 0.5, 0.4, 4.0, 20.0, 0.004, 0.004, 0.1, 1.0, None, None),
    ('Juniper_bush_large_dry_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_large_dry_01.dae', 2.6, None, 0.4, 2.0, 20.0, 0.004, None, 0.1, 1.0, None, None),
    ('Juniper_bush_large_dry_02', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_large_dry_02.dae', 2.9, None, 0.4, 10.0, 30.0, None, None, 0.05, 1.0, None, None),
    ('Juniper_bush_medium_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_medium_01.dae', 2.4, 0.5, 0.4, 2.0, 20.0, 0.004, 0.004, 0.1, 1.0, None, None),
    ('Juniper_bush_small_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_small_01.dae', 1.2, 0.2, 0.4, 3.0, 20.0, 0.005, 0.005, 0.1, 1.0, None, None),
    ('Juniper_bush_small_02', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_small_02.dae', 2.1, 0.5, 0.4, 3.0, 20.0, 0.004, 0.004, 0.1, 1.0, None, None),
    ('Juniper_bush_small_dry_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_small_dry_01.dae', 2.0, 0.3, 0.4, 1.0, None, 0.004, None, 0.1, 1.0, None, None),
    ('Juniper_bush_small_dry_02', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_small_dry_02.dae', 2.2, 0.5, 0.4, 2.0, 30.0, 0.004, 0.004, 0.1, 1.0, None, None),
    ('Juniper_bush_small_dry_03', 'Utah', 'art/shapes/trees/Juniper/Juniper_bush_small_dry_03.dae', 2.9, None, 0.4, None, None, None, None, 0.05, 2.0, 0.01, None),
    ('Juniper_tree_01', 'Utah', 'art/shapes/trees/Juniper/Juniper_tree_01.dae', 6.3, None, 0.4, 20.0, None, 0.004, None, 0.1, 1.0, 0.05, None),
    ('Juniper_tree_02', 'Utah', 'art/shapes/trees/Juniper/Juniper_tree_02.dae', 7.4, None, 0.4, 20.0, None, 0.004, None, 0.1, 1.0, 0.05, None),
    ('Juniper_tree_03', 'Utah', 'art/shapes/trees/Juniper/Juniper_tree_03.dae', 5.2, None, 0.4, 18.0, None, 0.004, None, 0.1, 1.0, 0.05, None),
    ('Juniper_tree_04', 'Utah', 'art/shapes/trees/Juniper/Juniper_tree_04.dae', 4.5, None, 0.4, 20.0, 30.0, 0.004, None, 0.1, 1.0, 0.01, None),
    ('cork_oak_bush_medium', 'small_island', 'art/shapes/trees/trees_italy/cork_oak_bush_medium.dae', 3.0, None, 0.5, 10.0, None, 0.05, None, 0.2, 0.5, 0.1, 1.0),
    ('deserttree_bush_medium', 'johnson_valley', 'art/shapes/trees/deserttrees/deserttree_bush_medium.dae', 2.9, 0.5, 0.5, 1.0, None, 0.002, None, 0.02, 0.7, 0.005, None),
    ('deserttree_bush_medium_dead', 'johnson_valley', 'art/shapes/trees/deserttrees/deserttree_bush_medium_dead.dae', 2.5, 0.5, 0.5, 1.0, 12.0, 0.002, None, 0.02, 0.7, 0.005, None),
    ('eucalyptus_double', 'west_coast_usa', 'art/shapes/trees/trees_eucalyptus/eucalyptus_double.dae', 14.7, None, 0.7, 2.0, None, 0.01, None, 0.15, 1.0, 0.15, None),
    ('eucalyptus_tall', 'west_coast_usa', 'art/shapes/trees/trees_eucalyptus/eucalyptus_tall.dae', 22.5, None, 0.7, 10.0, None, 0.005, None, 0.15, 1.0, 0.15, None),
    ('fanpalm_full', 'west_coast_usa', 'art/shapes/trees/trees_palm/fanpalm_full.dae', 13.8, None, 0.5, 4.0, 5.0, 0.02, 0.5, 1.0, 0.7, 0.2, 1.0),
    ('fanpalm_short', 'west_coast_usa', 'art/shapes/trees/trees_palm/fanpalm_short.dae', 10.6, None, 0.5, 4.0, 6.0, 0.02, 0.5, 1.0, 0.7, 0.2, 1.0),
    ('fanpalm_skirt', 'west_coast_usa', 'art/shapes/trees/trees_palm/fanpalm_skirt.dae', 11.7, None, 0.5, 4.0, 5.5, 0.02, None, 1.0, 0.7, 0.2, 1.0),
    ('fanpalm_slim', 'west_coast_usa', 'art/shapes/trees/trees_palm/fanpalm_slim.dae', 20.8, None, 0.5, 2.0, 1.0, 0.02, None, 1.0, 0.7, 0.2, 1.0),
    ('fanpalm_tall', 'west_coast_usa', 'art/shapes/trees/trees_palm/fanpalm_tall.dae', 18.5, None, 0.5, 2.0, 3.0, 0.02, 0.5, 1.0, 0.7, 0.2, 1.0),
    ('fluffy_bush', 'small_island', 'art/shapes/trees/trees_italy/fluffy_bush.dae', 2.8, 0.5, 0.5, None, None, 0.05, 3.0, 5.0, 0.07, 0.1, 1.0),
    ('generibush', 'east_coast_usa', 'art/shapes/trees/ECA_coast_bush/generibush.dae', 1.8, None, None, None, None, None, None, None, None, None, None),
    ('generibush_small', 'east_coast_usa', 'art/shapes/trees/ECA_coast_bush/generibush_small.dae', 2.1, 0.5, None, None, None, None, None, None, None, None, None),
    ('lush_ferns_01_a', 'east_coast_usa', 'art/shapes/groundcover/lush_ferns_01_a.dae', 1.0, 0.3, 0.4, None, None, 0.1, None, 0.04, 1.0, 0.1, 4.0),
    ('lush_ferns_01_b', 'driver_training', 'art/shapes/groundcover/lush_ferns_01_b.dae', 1.5, 0.3, 0.4, 1.0, 4.0, 0.5, None, None, 20.0, 0.05, 4.0),
    ('lush_ferns_02_a', 'driver_training', 'art/shapes/groundcover/lush_ferns_02_a.dae', 1.1, 0.3, 0.4, None, None, 0.02, None, 0.3, 0.5, 0.05, None),
    ('lush_ferns_02_b', 'driver_training', 'art/shapes/groundcover/lush_ferns_02_b.dae', 1.5, 0.2, 0.4, 1.0, 5.0, 0.5, None, None, 30.0, 0.03, 4.0),
    ('maritime_pine_bush', 'small_island', 'art/shapes/trees/trees_italy/maritime_pine_bush.dae', 5.1, None, 0.5, 10.0, None, 0.07, 3.0, 0.12, 1.5, 0.1, 1.0),
    ('oak_a', 'west_coast_usa', 'art/shapes/trees/trees_oak/oak_a.dae', 9.6, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('oak_b', 'west_coast_usa', 'art/shapes/trees/trees_oak/oak_b.dae', 8.2, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('oak_c', 'west_coast_usa', 'art/shapes/trees/trees_oak/oak_c.dae', 8.4, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('oak_d', 'west_coast_usa', 'art/shapes/trees/trees_oak/oak_d.dae', 7.1, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('palm_medium', 'jungle_rock_island', 'art/shapes/trees/trees_palm/palm_medium.dae', 18.0, 0.5, 0.5, None, None, 0.05, None, 1.5, 0.2, 0.1, None),
    ('palm_small', 'jungle_rock_island', 'art/shapes/trees/trees_palm/palm_small.dae', 8.9, 0.5, 0.5, None, None, 0.05, None, 1.5, 0.2, 0.1, None),
    ('palm_tall', 'jungle_rock_island', 'art/shapes/trees/trees_palm/palm_tall.dae', 25.3, 0.5, 0.5, None, None, 0.05, None, 1.5, 0.2, 0.1, None),
    ('pine_radiata_forest', 'west_coast_usa', 'art/shapes/trees/trees_conifer/pine_radiata_forest.dae', 13.3, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('pine_radiata_large', 'west_coast_usa', 'art/shapes/trees/trees_conifer/pine_radiata_large.dae', 13.2, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('pine_radiata_small', 'west_coast_usa', 'art/shapes/trees/trees_conifer/pine_radiata_small.dae', 8.6, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('pine_radiata_weathered', 'west_coast_usa', 'art/shapes/trees/trees_conifer/pine_radiata_weathered.dae', 13.2, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('redwood_broad', 'west_coast_usa', 'art/shapes/trees/trees_conifer/redwood_broad.dae', 38.5, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('redwood_split', 'west_coast_usa', 'art/shapes/trees/trees_conifer/redwood_split.dae', 38.1, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('redwood_tall', 'west_coast_usa', 'art/shapes/trees/trees_conifer/redwood_tall.dae', 38.5, None, 0.5, None, 5.0, 0.04, None, 0.5, 0.5, 0.1, 1.0),
    ('s_gc_jv_dry_bush_01', 'johnson_valley', 'art/shapes/groundcover/s_gc_jv_dry_bush_01.dae', 0.7, 0.3, 0.4, None, None, 0.02, None, 0.3, 0.5, 0.05, None),
    ('s_gc_jv_dry_bush_03', 'johnson_valley', 'art/shapes/groundcover/s_gc_jv_dry_bush_03.dae', 1.0, 0.3, 0.4, None, None, 0.02, None, 0.3, 0.5, 0.05, None),
    ('s_gc_utah_grey_bush_01', 'Utah', 'art/shapes/groundcover/s_gc_utah_grey_bush_01.dae', 0.7, 0.3, 0.4, None, None, 0.02, None, 0.3, 0.5, 0.05, None),
    ('s_gc_utah_grey_bush_03', 'Utah', 'art/shapes/groundcover/s_gc_utah_grey_bush_03.dae', 1.0, 0.3, 0.4, None, None, 0.02, None, 0.3, 0.5, 0.05, None),
    ('scots_pine', 'italy', 'art/shapes/trees/trees_italy/scots_pine.dae', 18.9, 2.0, 0.5, 10.0, None, 0.07, 3.0, 0.5, 0.5, 0.1, 1.0),
    ('scraggly_bush', 'small_island', 'art/shapes/trees/trees_italy/scraggly_bush.dae', 3.8, None, 0.5, None, None, 0.05, 3.0, 50.0, 0.03, 0.1, 1.0),
    ('shrub_a', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_a.dae', 3.6, None, 0.5, 1.0, None, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('shrub_b', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_b.dae', 4.2, None, 0.5, 1.0, None, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('shrub_c', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_c.dae', 4.0, None, 0.5, 1.0, 11.0, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('shrub_d', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_d.dae', 3.8, None, 0.5, 1.0, 9.0, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('shrub_e', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_e.dae', 3.2, None, 0.5, 1.0, 8.0, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('shrub_f', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_f.dae', 3.2, None, 0.5, 1.0, 11.0, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('shrub_g', 'west_coast_usa', 'art/shapes/trees/trees_shrub/shrub_g.dae', 5.0, None, 0.5, 1.0, None, 0.02, 1.0, 0.5, 4.0, 0.01, 1.0),
    ('tree_aspen_bush_a', 'east_coast_usa', 'art/shapes/trees/trees_aspen/tree_aspen_bush_a.dae', 2.2, 0.3, 0.4, 1.0, 3.0, 0.2, 0.5, 0.1, 7.0, None, 4.0),
    ('tree_aspen_bush_b', 'east_coast_usa', 'art/shapes/trees/trees_aspen/tree_aspen_bush_b.dae', 2.5, 0.5, 0.4, 3.0, 6.0, 0.1, None, 0.15, 6.0, None, 4.0),
    ('tree_aspen_bush_c', 'east_coast_usa', 'art/shapes/trees/trees_aspen/tree_aspen_bush_c.dae', 3.3, None, 0.4, None, None, 0.15, None, 0.15, 6.0, None, 4.0),
    ('tree_aspen_forest_b', 'east_coast_usa', 'art/shapes/trees/trees_aspen/tree_aspen_forest_b.dae', 18.5, None, 0.4, 45.0, 22.0, 0.05, None, 0.15, 4.0, 0.05, 4.0),
    ('tree_aspen_small_a', 'east_coast_usa', 'art/shapes/trees/trees_aspen/tree_aspen_small_a.dae', 8.3, None, 0.4, 20.0, 17.0, 0.1, None, 0.2, 4.0, 0.03, None),
    ('tree_aspen_small_c', 'east_coast_usa', 'art/shapes/trees/trees_aspen/tree_aspen_small_c.dae', 9.7, None, 0.4, 20.0, 17.0, 0.1, None, 0.2, 4.0, 0.03, None),
    ('tree_beech_bush_a', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_bush_a.dae', 1.2, 0.5, 0.4, 1.0, 11.0, 0.05, 0.4, 0.3, 4.0, 0.02, 4.0),
    ('tree_beech_bush_b', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_bush_b.dae', 3.3, 0.5, 0.4, 2.0, 6.0, 0.1, 0.4, 0.3, 4.0, 0.08, 4.0),
    ('tree_beech_bush_c', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_bush_c.dae', 3.9, 0.5, 0.4, 3.0, 12.0, 0.05, 0.5, 0.2, 4.0, 0.07, 4.0),
    ('tree_beech_forest_a', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_forest_a.dae', 20.2, None, 0.4, 20.0, 30.0, 0.05, 0.4, 0.2, 4.0, 0.1, 4.0),
    ('tree_beech_large_b', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_large_b.dae', 21.1, None, 0.5, 80.0, 70.0, 0.05, 0.1, 0.2, 4.0, 0.1, 4.0),
    ('tree_beech_large_c', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_large_c.dae', 17.4, 0.5, 0.4, 40.0, 25.0, 0.04, 0.2, 0.1, 4.0, 0.07, 4.0),
    ('tree_beech_small_c', 'east_coast_usa', 'art/shapes/trees/trees_beech/tree_beech_small_c.dae', 9.9, None, 0.4, 7.0, 7.0, 0.06, 0.4, 0.3, 4.0, 0.07, 2.0),
    ('tree_douglasfir_bush_a', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_bush_a.dae', 2.7, 0.2, 0.5, 1.0, 5.0, 0.1, None, 0.2, 1.5, 0.01, 1.0),
    ('tree_douglasfir_bush_b', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_bush_b.dae', 2.1, 0.2, 0.4, 1.0, 5.0, 0.1, None, 0.1, 3.0, 0.01, 1.0),
    ('tree_douglasfir_large_a', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_large_a.dae', 19.6, None, 0.4, 70.0, 150.0, 0.03, None, 0.2, 5.0, 0.02, 1.0),
    ('tree_douglasfir_large_b', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_large_b.dae', 21.4, 0.5, 0.4, 40.0, 100.0, 0.04, None, 0.2, 5.0, 0.02, 1.0),
    ('tree_douglasfir_large_c', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_large_c.dae', 18.9, 0.5, 0.4, 55.0, 130.0, 0.04, None, 0.2, 5.0, 0.06, 1.0),
    ('tree_douglasfir_large_d', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_large_d.dae', 21.7, None, 0.4, 60.0, 130.0, 0.04, None, 0.2, 5.0, 0.07, 1.0),
    ('tree_douglasfir_small_a', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_small_a.dae', 13.4, None, 0.4, None, 20.0, 0.05, None, 0.2, 5.0, 0.03, 1.0),
    ('tree_douglasfir_small_b', 'east_coast_usa', 'art/shapes/trees/trees_douglasfir/tree_douglasfir_small_b.dae', 11.2, None, 0.4, 10.0, 22.0, 0.05, None, 0.2, 4.0, 0.03, 1.0),
    ('tree_oak_bush_a', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_bush_a.dae', 1.3, None, 0.4, 2.0, 15.0, 0.07, None, 0.15, 4.0, 0.1, 4.0),
    ('tree_oak_bush_b', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_bush_b.dae', 4.1, None, 0.3, 2.0, 25.0, 0.05, None, 0.4, 5.0, 0.2, 4.0),
    ('tree_oak_bush_c', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_bush_c.dae', 3.1, None, 0.4, 2.0, 30.0, 0.05, None, 0.4, 4.0, 0.3, 4.0),
    ('tree_oak_forest_a', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_forest_a.dae', 15.9, None, 0.4, 100.0, 55.0, 0.04, None, 0.4, 4.0, 0.4, None),
    ('tree_oak_forest_b', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_forest_b.dae', 16.0, None, 0.4, 75.0, 55.0, 0.04, None, 0.3, 5.0, 0.2, None),
    ('tree_oak_large_a', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_large_a.dae', 13.2, None, 0.4, 100.0, 80.0, 0.01, 0.3, 0.2, 4.0, 0.15, 4.0),
    ('tree_oak_large_b', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_large_b.dae', 15.9, None, 0.4, 200.0, 100.0, 0.01, 0.2, 0.4, 5.0, 0.4, 4.0),
    ('tree_oak_large_c', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_large_c.dae', 15.5, None, 0.4, 100.0, 60.0, 0.01, 0.3, 0.2, 4.0, 0.2, 4.0),
    ('tree_oak_sml_a', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_sml_a.dae', 8.6, 0.5, 0.5, 1.0, 10.0, 0.01, 0.7, 0.2, 0.5, 0.05, 0.4),
    ('tree_oak_sml_b', 'east_coast_usa', 'art/shapes/trees/trees_oak/tree_oak_sml_b.dae', 9.5, None, 0.4, 20.0, 30.0, 0.07, 0.3, 0.3, 5.0, 0.3, 4.0),
    ('tro_bush_2_small', 'jungle_rock_island', 'art/shapes/trees/bush_tropical_2/tro_bush_2_small.dae', 6.1, 0.5, 0.4, None, None, 0.05, 4.0, 0.2, 0.5, 0.2, None),
    ('tro_bush_2_tiny', 'jungle_rock_island', 'art/shapes/trees/bush_tropical_2/tro_bush_2_tiny.dae', 5.2, 0.5, 0.4, None, None, 0.05, 4.0, 0.2, 0.5, 0.2, None),
    ('tro_bush_huge', 'jungle_rock_island', 'art/shapes/trees/bush_tropical_1/tro_bush_huge.dae', 5.5, 0.5, 0.8, None, None, None, 0.0, 0.05, 1.0, 0.02, None),
    ('tro_bush_small', 'jungle_rock_island', 'art/shapes/trees/bush_tropical_1/tro_bush_small.dae', 3.9, 0.5, 0.8, None, None, None, 0.0, 0.05, 1.0, 0.02, None),
    ('tro_tree_1_filler', 'jungle_rock_island', 'art/shapes/trees/trees_tropical_1/tro_tree_1_filler.dae', 33.0, None, 0.6, 18.0, 12.0, 0.02, 0.1, 0.1, 1.0, 0.05, 4.0),
    ('tro_tree_1_huge', 'jungle_rock_island', 'art/shapes/trees/trees_tropical_1/tro_tree_1_huge.dae', 20.6, None, 0.6, 100.0, 60.0, 0.005, 0.5, 0.1, 1.0, 0.05, 4.0),
    ('tro_tree_2_filler', 'jungle_rock_island', 'art/shapes/trees/trees_tropical_2/tro_tree_2_filler.dae', 20.2, None, 0.6, 17.0, 14.0, 0.02, 0.1, 0.1, 1.0, 0.05, 4.0),
    ('tropical_plant_01_a', 'jungle_rock_island', 'art/shapes/trees/tropical_wide_leaves/tropical_plant_01_a.dae', 6.0, 0.5, 0.5, 2.0, 3.0, 0.02, None, 0.5, 1.0, 0.05, 4.0),
    ('tropical_plant_01_b', 'jungle_rock_island', 'art/shapes/trees/tropical_wide_leaves/tropical_plant_01_b.dae', 3.6, 0.5, 0.4, 1.0, 2.0, 0.02, None, 0.5, 1.0, 0.05, 4.0),
    ('tropical_plant_02_a', 'jungle_rock_island', 'art/shapes/trees/tropical_wide_leaves/tropical_plant_02_a.dae', 2.8, 0.5, 0.4, 1.0, 3.0, 0.03, None, 0.5, 1.0, 0.05, 4.0),
    ('tropical_plant_03_a', 'jungle_rock_island', 'art/shapes/trees/tropical_wide_leaves/tropical_plant_03_a.dae', 3.3, None, 0.4, 4.0, 4.0, 0.01, None, 0.7, 1.0, 0.03, 4.0),
    ('tropical_plant_03_c', 'jungle_rock_island', 'art/shapes/trees/tropical_wide_leaves/tropical_plant_03_c.dae', 6.2, None, 0.4, None, 5.0, 0.02, None, 0.5, 1.0, 0.05, 4.0),
]


def _tree(row) -> VanillaShape:
    (key, lvl, rel, h, radius, wind, mass, rig, trunk, damp, d_amp, freq, branch, tight) = row
    f = {"radius": radius, "windScale": wind, "mass": mass, "rigidity": rig, "trunkBendScale": trunk,
         "dampingCoefficient": damp, "detailAmp": d_amp, "detailFreq": freq, "branchAmp": branch,
         "tightnessCoefficient": tight}
    f = {k: v for k, v in f.items() if v is not None}
    if "fern" in key or key.startswith("s_gc_"):
        kind = "fern"
    elif "bush" in key or key.startswith(("shrub", "generibush", "scraggly", "fluffy", "tropical_plant")):
        kind = "bush"
    else:
        kind = "tree"
    return VanillaShape(key, f"/levels/{lvl}/{rel}", h, f, 0.0, kind)


TREES: dict[str, VanillaShape] = {r[0]: _tree(r) for r in _TREE_ROWS}

# Rocks: mapng biome catalog (verified paths); the heights are nominal estimates.
_ROCK = {"collidable": True, "windScale": 0.0}
ROCKS: dict[str, VanillaShape] = {k: VanillaShape(k, p, h, {**_ROCK, "radius": r}, 0.0, "rock") for k, p, h, r in [
    ("eca_rock_small", "/levels/east_coast_usa/art/shapes/rocks/eca_rock_small.dae", 0.6, 0.1),
    ("eca_rock_medium_1", "/levels/east_coast_usa/art/shapes/rocks/eca_rock_medium_1.dae", 1.6, 0.5),
    ("eca_rock_big_narrow", "/levels/east_coast_usa/art/shapes/rocks/eca_rock_big_narrow.dae", 4.0, 0.5),
    ("utah_rock_flat_a", "/levels/Utah/art/shapes/rocks/utah_rock_flat_a.dae", 0.8, 0.3),
    ("italy_rockface_boulder_1", "/levels/italy/art/shapes/rocks/italy_rockface_boulder_1.dae", 2.5, 0.5),
    ("italy_rockface_boulder_2", "/levels/italy/art/shapes/rocks/italy_rockface_boulder_2.dae", 2.5, 0.5),
    ("pac_rock_small_1", "/levels/jungle_rock_island/art/shapes/rocks/pac_rock_small_1.dae", 0.7, 0.3),
]}


def _prop(key, path, h=None, yaw=0.0):
    return VanillaShape(key, path, h, {}, yaw, "prop")


# Props and barriers (TSStatic). Paths verified by mapng (prop library, NATIVE_BARRIER_ASSETS).
PROPS: dict[str, VanillaShape] = {s.key: s for s in [
    _prop("guardrail", "/levels/west_coast_usa/art/shapes/objects/guardrail1.dae", 0.8),
    _prop("jersey_barrier", "/levels/west_coast_usa/art/shapes/objects/jerseybarrier_3m.dae", 0.8, 1.5707963),
    _prop("tirewall", "/levels/automation_test_track/art/shapes/objects/tirewall.dae", 1.0),
    _prop("concrete_wall", "/levels/automation_test_track/art/shapes/objects/barrierfence_concrete.dae", 1.2),
    _prop("wood_fence", "/levels/east_coast_usa/art/shapes/buildings/eca_bld_wood_fence_a.DAE", 1.2),
    _prop("chainlink_fence", "/levels/hirochi_raceway/art/shapes/objects/fence_pedestrian.dae", 1.0, 1.5707963),
    _prop("brick_wall", "/levels/west_coast_usa/art/shapes/objects/wall_brick1.dae", 3.1),
    _prop("hydrant", "/levels/west_coast_usa/art/shapes/objects/hydrant1.dae", 0.8),
    _prop("bin", "/levels/west_coast_usa/art/shapes/objects/garbage_bin_a.dae", 1.0),
    _prop("pole_wood", "/levels/west_coast_usa/art/shapes/objects/powerpole4.dae", 11.0),
    _prop("pole_light", "/levels/west_coast_usa/art/shapes/objects/pole_light_single.dae", 7.0),
    _prop("sign_post", "/levels/west_coast_usa/art/shapes/objects/pole_fence2.dae", 2.4),
    _prop("sign_speed", "/levels/west_coast_usa/art/shapes/objects/sign_speed25.dae", 2.4),
    _prop("bollard", "/art/shapes/objects/bollard_yellow.dae", 1.0),
    _prop("lamp", "/art/shapes/objects/lamp1.dae", 5.0),
    _prop("speed_bump", "/levels/driver_training/art/shapes/objects/speedbump1.dae", 0.1),
]}

# Species (botanical genus, lower case) -> TREES key prefixes of the family.
GENUS_FAMILY = {
    "pinus": ("scots_pine", "pine_radiata"), "picea": ("tree_douglasfir",), "abies": ("tree_douglasfir",),
    "pseudotsuga": ("tree_douglasfir",), "larix": ("tree_douglasfir",), "tsuga": ("tree_douglasfir",),
    "cedrus": ("tree_douglasfir",), "betula": ("tree_aspen",), "populus": ("tree_aspen",),
    "salix": ("tree_aspen",), "alnus": ("tree_aspen",), "quercus": ("tree_oak", "oak_"),
    "castanea": ("tree_oak",), "olea": ("oak_",), "fagus": ("tree_beech",), "carpinus": ("tree_beech",),
    "acer": ("tree_beech",), "tilia": ("tree_beech",), "fraxinus": ("tree_beech",), "ulmus": ("tree_beech",),
    "eucalyptus": ("eucalyptus",), "phoenix": ("palm", "fanpalm"), "cocos": ("palm", "fanpalm"),
    "washingtonia": ("fanpalm",), "sequoia": ("redwood",), "sequoiadendron": ("redwood",),
    "juniperus": ("Juniper_tree",), "cupressus": ("Juniper_tree",), "ficus": ("tro_tree",),
}
COMMON_FAMILY = (  # words in the species / prototype id when no genus matches
    ("pine", ("scots_pine", "pine_radiata")), ("spruce", ("tree_douglasfir",)), ("fir", ("tree_douglasfir",)),
    ("birch", ("tree_aspen",)), ("aspen", ("tree_aspen",)), ("oak", ("tree_oak",)), ("beech", ("tree_beech",)),
    ("palm", ("palm", "fanpalm")), ("redwood", ("redwood",)), ("eucalypt", ("eucalyptus",)),
    ("juniper", ("Juniper_tree",)), ("cypress", ("Juniper_tree",)),
)
_DEFAULT_TREE = ("tree_beech_large", "tree_oak_large")
_DEFAULT_BUSH = ("shrub_", "tree_oak_bush", "tree_beech_bush", "generibush")


def _by_height(cands, height):
    cands = list(cands)
    if not cands:
        return None
    if height is None:
        return sorted(cands, key=lambda s: s.key)[len(cands) // 2]
    return min(cands, key=lambda s: (abs((s.height or height) - height), s.key))


def _family(kinds, prefixes):
    return [s for s in TREES.values() if s.kind in kinds and any(s.key.startswith(p) for p in prefixes)]


def _words(*parts):
    return " ".join(str(p or "") for p in parts).lower()


def pick_tree(cls: str, species: str | None, height: float | None, pid: str = "") -> VanillaShape | None:
    """Vanilla tree / bush / fern for an STJ prototype: class, then species (genus), then height."""
    sp = (species or "").strip().lower()
    genus = sp.split()[0] if sp else ""
    prefixes = GENUS_FAMILY.get(genus)
    if prefixes is None:
        w = _words(sp, pid)
        prefixes = next((p for word, p in COMMON_FAMILY if word in w), None)
    if sp == "pinus sylvestris":
        prefixes = ("scots_pine",)
    if cls == "tree":
        c = _family(("tree",), prefixes) if prefixes else []
        return _by_height(c or _family(("tree",), _DEFAULT_TREE), height)
    if cls == "bush":
        c = _family(("bush",), prefixes) if prefixes else []
        return _by_height(c or _family(("bush",), _DEFAULT_BUSH), height)
    if cls in ("grass", "groundcover", "flowers", "crop"):
        return _by_height([s for s in TREES.values() if s.kind == "fern"], height)
    return None


def pick_rock(height: float | None) -> VanillaShape:
    return _by_height([ROCKS["eca_rock_small"], ROCKS["eca_rock_medium_1"], ROCKS["eca_rock_big_narrow"]], height)


_PROP_WORDS = (
    ("guard", "guardrail"), ("jersey", "jersey_barrier"), ("tyre", "tirewall"), ("tire", "tirewall"),
    ("chain", "chainlink_fence"), ("brick", "brick_wall"), ("hydrant", "hydrant"), ("bin", "bin"),
    ("bollard", "bollard"), ("lamp", "lamp"), ("light", "pole_light"), ("speed", "sign_speed"),
    ("bump", "speed_bump"), ("concrete", "concrete_wall"), ("wall", "concrete_wall"),
)
_CLASS_PROP = {"barrier": "jersey_barrier", "tyre_wall": "tirewall", "fence": "wood_fence", "pole": "pole_wood",
               "sign": "sign_speed"}
_NO_VANILLA = ("hay", "bale", "cone", "water", "spectator")  # nothing verified: a generated stand-in is used


def pick_prop(cls: str, pid: str, species: str | None = None) -> VanillaShape | None:
    w = _words(pid, species)
    if any(x in w for x in _NO_VANILLA) or cls == "spectators":
        return None
    for word, key in _PROP_WORDS:
        if word in w:
            return PROPS[key]
    key = _CLASS_PROP.get(cls)
    return PROPS[key] if key else None


def pick(cls: str, species: str | None, height: float | None, pid: str = "") -> VanillaShape | None:
    """Catalog lookup by class, then species, then height. None when nothing fits."""
    if cls in ("tree", "bush", "grass", "groundcover", "flowers", "crop"):
        return pick_tree(cls, species, height, pid)
    if cls == "rock":
        return pick_rock(height)
    return pick_prop(cls, pid, species)


def by_name(name: str) -> VanillaShape | None:
    """An engine-native name from an x_beamng block: a catalog key, optionally with the mapng_ prefix."""
    n = re.sub(r"^mapng_(tree|prop)_", "", str(name).strip())
    for table in (TREES, ROCKS, PROPS):
        if n in table:
            return table[n]
    return None


def shape_from_path(path: str) -> VanillaShape:
    """A shape path carried verbatim from x_beamng.shape."""
    p = str(path).strip().replace("\\", "/")
    if not p.startswith("/"):
        p = "/" + p
    return VanillaShape(re.sub(r"\W+", "_", p.rsplit("/", 1)[-1].rsplit(".", 1)[0]), p)


# GroundCover grass (mapng exportBeamNGLevel.js buildGrassTypes + beamngBiomeCatalog.js profiles)

def _grass_mat(name, folder, atlas, alpha_ref=60):
    base = f"/assets/materials/foliage/grass/{folder}/{atlas}"
    st = {"ambientOcclusionMap": f"{base}_ao.data.png", "baseColorMap": f"{base}_b.color.png",
          "normalMap": f"{base}_nm.normal.png", "opacityMap": f"{base}_o.data.png",
          "roughnessMap": f"{base}_r.data.png", "useAnisotropic": True}
    return {"name": name, "mapTo": name, "class": "Material", "Stages": [st, {}, {}, {}], "alphaRef": alpha_ref,
            "alphaTest": True, "annotation": "NATURE", "doubleSided": True, "groundType": "GRASS",
            "materialTag0": "beamng", "materialTag1": "vegetation", "translucentBlendOp": "None", "version": 1.5}


def _west_coast_mat():
    d = _grass_mat("wca_grass_dry", "t_grass_green_long_01", "t_grass_green_long_01", 16)
    st = d["Stages"][0]
    st["baseColorMap"] = "/assets/materials/foliage/grass/t_grass_dry_long_01/t_grass_dry_long_01_b.color.png"
    st["baseColorFactor"] = [0.980755985, 0.980755985, 0.980755985, 1]
    st["pixelSpecular"] = True
    st.pop("useAnisotropic")
    d.update({"subSurface": True, "subSurfaceIntensity": 1, "translucentZWrite": True})
    return d


# profile -> (material name, definition, bottom-anchored billboard UV rects [u, v, w, h])
GRASS_PROFILES = {
    "east_coast_usa": ("BNGGrass", _grass_mat("BNGGrass", "t_wcusa_grasses", "t_grass_01"),
                       [[0.496093988, 0, 0.503906012, 0.47656101], [0, 0, 0.507812023, 0.488281012],
                        [0, 0.50781101, 0.5, 0.49218899]]),
    "italy": ("GrassMiddle", _grass_mat("GrassMiddle", "t_grass_green_short_01", "t_grass_green_short_01", 95),
              [[0, 0.0078125, 0.543657303, 0.464843988], [0, 0.505124986, 0.637241721, 0.472656012],
               [0, 0.0117188003, 0.527343988, 0.484376013], [0, 0.507812977, 0.5, 0.390625]]),
    "utah": ("dry_grass", _grass_mat("dry_grass", "t_utah_dry_grass", "t_utah_dry_grass"),
             [[0.674354613, 0.333418489, 0.325645387, 0.246889025],
              [0.671264112, 0.675679326, 0.328736931, 0.247079358], [0, 0.542968988, 0.753906012, 0.457031012]]),
    "west_coast_usa": ("wca_grass_dry", _west_coast_mat(),
                       [[0, 0, 0.5, 0.490999997], [0.5, 0, 0.5, 0.491121948], [0, 0.5, 0.5, 0.5],
                        [0.5, 0.5, 0.5, 0.5]]),
}
GRASS_ALIASES = {"hirochi_raceway": "east_coast_usa", "industrial": "east_coast_usa", "johnson_valley": "utah",
                 "small_island": "italy"}


def grass_profile(vanilla_level: str):
    """(material name, material definition, billboard UVs) for the vanilla level whose art is referenced."""
    key = GRASS_ALIASES.get(vanilla_level, vanilla_level)
    return GRASS_PROFILES.get(key) or GRASS_PROFILES["east_coast_usa"]
