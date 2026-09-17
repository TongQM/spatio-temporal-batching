#!/usr/bin/env python3
"""Every method records its search grid, and every design is persisted.

Two gaps this closes.

The candidate grid.  Only the partition wrapper recorded the designs it
searched, so the corner modes -- OD, VCC, Multi-FR -- appeared in the aggregate
panel and were absent from the per-rider one, and no budget-constrained
frontier could be traced for them at all.  Each of the four selection loops
built its own record (or none), so they could drift apart silently.

The design itself.  Artifacts held scalar costs only.  That makes the partition
diagnosis -- do joint partitions balance time-adjusted burden rather than demand
mass? -- impossible to run without re-solving every cell.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.baselines.base import (ServiceDesign, EvaluationResult,
                                candidate_record, serialize_design)


def _result(provider=40.0, user=0.35, fleet=3, T=0.5):
    return EvaluationResult(
        name="X", avg_wait_time=0.25, avg_invehicle_time=0.1, avg_walk_time=0.0,
        total_user_time=user, linehaul_cost=0.0, in_district_cost=28.0,
        total_travel_cost=28.0, fleet_size=2.4, raw_fleet_size=fleet,
        avg_dispatch_interval=T, odd_cost=0.0, provider_cost=provider,
        user_cost=wr_times(user), total_cost=provider + wr_times(user),
    )


def wr_times(u, wr=1.0):
    return wr * u


class CandidateRecordTests(unittest.TestCase):
    def test_it_carries_both_selection_rules(self):
        """A panel scoring per-rider must not have to re-derive the aggregate."""
        rec = candidate_record(_result(), Lambda=25.0, wr=3.0,
                               controls={"fleet_size": 5})
        self.assertAlmostEqual(rec["provider_cost"], 40.0)
        self.assertAlmostEqual(rec["user_time_h"], 0.35)
        self.assertAlmostEqual(rec["aggregate_cost"], 40.0 + 3.0 * 0.35 * 25.0)
        self.assertAlmostEqual(rec["per_rider_cost"], 40.0 + 3.0 * 0.35)

    def test_method_specific_controls_are_kept(self):
        """The frontier needs to know WHICH knob produced each point."""
        rec = candidate_record(_result(), 25.0, 1.0,
                               controls={"fleet_size": 5, "max_walk_km": 0.3})
        self.assertEqual(rec["controls"], {"fleet_size": 5, "max_walk_km": 0.3})

    def test_feasibility_defaults_to_true_but_is_recordable(self):
        self.assertTrue(candidate_record(_result(), 25.0, 1.0, {})["capacity_feasible"])
        rec = candidate_record(_result(), 25.0, 1.0, {}, capacity_feasible=False)
        self.assertFalse(rec["capacity_feasible"])

    def test_it_is_json_safe(self):
        import json
        rec = candidate_record(_result(), 25.0, 1.0, {"fleet_size": np.int64(5)})
        json.dumps(rec)   # must not raise on numpy scalars


class SerializeDesignTests(unittest.TestCase):
    def _design(self):
        # 4 blocks, 2 districts: blocks 0,1 -> B0 and blocks 2,3 -> B2
        a = np.zeros((4, 4))
        a[0, 0] = a[1, 0] = 1
        a[2, 2] = a[3, 2] = 1
        return ServiceDesign(
            name="Joint-Nom", assignment=a, depot_id="B0",
            district_roots=["B0", "B2"],
            dispatch_intervals={"B0": 0.4, "B2": 0.7},
            vehicles_by_district={"B0": 2, "B2": 1},
        )

    def test_blocks_are_mapped_to_their_district(self):
        """The partition itself, not an NxN matrix nobody can read back."""
        s = serialize_design(self._design(), ["B0", "B1", "B2", "B3"])
        self.assertEqual(s["block_to_root"],
                         {"B0": "B0", "B1": "B0", "B2": "B2", "B3": "B2"})

    def test_per_district_interval_and_fleet_survive(self):
        s = serialize_design(self._design(), ["B0", "B1", "B2", "B3"])
        self.assertEqual(s["dispatch_intervals"], {"B0": 0.4, "B2": 0.7})
        self.assertEqual(s["vehicles_by_district"], {"B0": 2, "B2": 1})
        self.assertEqual(s["district_roots"], ["B0", "B2"])
        self.assertEqual(s["depot_id"], "B0")

    def test_heterogeneous_intervals_are_visible_as_such(self):
        """The 2x2 needs to tell a common interval from district-specific ones."""
        s = serialize_design(self._design(), ["B0", "B1", "B2", "B3"])
        self.assertFalse(s["common_interval"])
        d = self._design()
        d.dispatch_intervals = {"B0": 0.5, "B2": 0.5}
        self.assertTrue(serialize_design(d, ["B0", "B1", "B2", "B3"])["common_interval"])

    def test_a_non_partition_design_serializes_without_an_assignment(self):
        """OD and VCC have no districts; they must not crash or invent them."""
        d = ServiceDesign(name="OD", depot_id="B0", service_mode="fully_od",
                          service_metadata={"fleet_size": 5})
        s = serialize_design(d, ["B0", "B1"])
        self.assertIsNone(s["block_to_root"])
        self.assertEqual(s["service_mode"], "fully_od")

    def test_it_is_json_safe(self):
        import json
        json.dumps(serialize_design(self._design(), ["B0", "B1", "B2", "B3"]))

    def test_a_mismatched_block_list_yields_no_partition_rather_than_a_wrong_one(self):
        """The joint methods solve on a REFINED grid.

        Matching a refined assignment against the original block list used to
        return an empty partition silently -- the same class of mismatch that
        made the capacity screen index a 100x100 matrix with 25 ids. The caller
        must pass the geodata the design was solved on; if it does not, the
        result has to be an absent partition, never a plausible wrong one.
        """
        s = serialize_design(self._design(), ["B0", "B1"])   # 2 ids, 4x4 matrix
        self.assertIsNone(s["block_to_root"])

    def test_the_refined_block_list_recovers_the_partition(self):
        a = np.zeros((6, 6))
        for j in (0, 1, 2):
            a[j, 0] = 1
        for j in (3, 4, 5):
            a[j, 3] = 1
        d = ServiceDesign(name="Joint-Nom", assignment=a, depot_id="R0",
                          district_roots=["R0", "R3"],
                          dispatch_intervals={"R0": 0.3, "R3": 0.6})
        s = serialize_design(d, [f"R{i}" for i in range(6)])
        self.assertEqual(s["block_to_root"],
                         {"R0": "R0", "R1": "R0", "R2": "R0",
                          "R3": "R3", "R4": "R3", "R5": "R3"})


if __name__ == "__main__":
    unittest.main()
