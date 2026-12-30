#!/usr/bin/env python3
"""Workload-Balanced Regions runs one vehicle per district, as Carlsson et al. do.

In their model the number of districts IS the number of vehicles: each vehicle is
dedicated to one region and the partition is chosen so that vehicle stays on
time.  The shared evaluator instead sized every district's fleet from its
realised tours, so on the four-city sweep 17 of 36 Carlsson cells ran more
vehicles than districts, up to 10 vehicles across 4 districts.  That is not his
service.

With one vehicle per district, a district whose round trip outlasts its interval
builds a queue.  The model-faithful remedy is more, smaller districts, not more
vehicles, so the number of districts is swept and a (districts, interval) pair is
kept only if every district's single vehicle gets back in time on 1 - eps of
dispatches -- the same reliability standard the joint method's fleet is sized to.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))


def _instance(T, K=3, Lambda=100.0):
    from baseline_comparison import make_toy_geodata
    from lib.baselines.carlsson import CarlssonPartition
    geo = make_toy_geodata(5)
    blocks = geo.short_geoid_list
    prob = {b: 1.0 / len(blocks) for b in blocks}
    J = lambda *a, **k: 0.0
    d = CarlssonPartition(T_fixed=T).design(geo, prob, {}, J, K,
                                            Lambda=Lambda, wr=1.0, wv=1.0)
    return geo, prob, J, d, Lambda


def _sim(d, geo, prob, J, Lambda, **kw):
    from lib.baselines.base import simulate_design
    return simulate_design(d, geo, prob, {}, J, Lambda, 1.0, 1.0,
                           fleet_cost_rate=4.0, queueing=True, horizon_h=2.0,
                           n_scenarios=40, **kw)


class OneVehiclePerDistrictTests(unittest.TestCase):
    def test_the_fleet_is_exactly_one_vehicle_per_district(self):
        geo, prob, J, d, L = _instance(T=0.5)
        r = _sim(d, geo, prob, J, L, vehicles_per_district=1)
        self.assertEqual(r.raw_fleet_size, len(d.district_roots))
        for v in d.vehicles_by_district.values():
            self.assertEqual(v, 1)

    def test_a_short_interval_is_flagged_because_one_vehicle_cannot_return(self):
        """At a six-minute interval a single vehicle cannot finish its tour."""
        geo, prob, J, d, L = _instance(T=0.1)
        r = _sim(d, geo, prob, J, L, vehicles_per_district=1)
        self.assertIs(r.fleet_requirement_met, False)

    def test_a_long_enough_interval_is_feasible_with_one_vehicle(self):
        geo, prob, J, d, L = _instance(T=3.0, Lambda=10.0)
        r = _sim(d, geo, prob, J, L, vehicles_per_district=1)
        self.assertIs(r.fleet_requirement_met, True)

    def test_an_overloaded_single_vehicle_makes_users_wait_longer(self):
        """The cost of one vehicle shows up as queueing, not as a free pass."""
        geo, prob, J, d, L = _instance(T=0.1)
        free = _sim(d, geo, prob, J, L)
        one = _sim(d, geo, prob, J, L, vehicles_per_district=1)
        self.assertGreater(one.avg_wait_time, free.avg_wait_time)
        self.assertLess(one.raw_fleet_size, free.raw_fleet_size)

    def test_without_the_option_the_designs_fleet_runs(self):
        """No fleet is resized after optimization (2026-10-01): without the option
        the design's own fleet runs, and whether it keeps up is reported, not repaired."""
        geo, prob, J, d, L = _instance(T=0.5)
        r = _sim(d, geo, prob, J, L)
        self.assertEqual(r.raw_fleet_size, r.model_raw_fleet_size)
        self.assertIsInstance(r.fleet_requirement_met, bool)

    def test_it_requires_the_queueing_evaluator(self):
        """Return time can only be checked against realised tours."""
        from lib.baselines.base import simulate_design
        geo, prob, J, d, L = _instance(T=0.5)
        with self.assertRaises(ValueError):
            simulate_design(d, geo, prob, {}, J, L, 1.0, 1.0,
                            queueing=False, vehicles_per_district=1)


class SweepScreenTests(unittest.TestCase):
    """The sweep keeps only pairs where every single vehicle returns in time."""

    def _sweep(self, T_grid, Lambda, k_grid=(2, 3)):
        from baseline_comparison import make_toy_geodata
        from baseline_cloud_sweep import _PartitionKSweep
        from lib.baselines.carlsson import CarlssonPartition
        geo = make_toy_geodata(5)
        blocks = geo.short_geoid_list
        prob = {b: 1.0 / len(blocks) for b in blocks}
        J = lambda *a, **k: 0.0
        w = _PartitionKSweep(
            CarlssonPartition, k_grid=list(k_grid),
            ctor_grid={"T_fixed": list(T_grid)},
            regime_insensitive=True,
            sim_kwargs=dict(queueing=True, horizon_h=2.0, crn_seed=11,
                            vehicles_per_district=1),
        )
        d = w.design(geo, prob, {}, J, 2, Lambda=Lambda, wr=1.0, wv=1.0)
        return w.custom_simulate(d, geo, prob, {}, J, Lambda, 1.0, 1.0,
                                 fleet_cost_rate=4.0)

    def test_infeasible_pairs_are_recorded_and_excluded(self):
        r = self._sweep(T_grid=(0.1, 3.0), Lambda=10.0)
        ret = [c for c in r.selection_candidates
               if c.get("return_time_feasible") is False]
        self.assertTrue(ret, "the six-minute interval should fail the screen")
        for c in ret:
            self.assertFalse(c["capacity_feasible"],
                             "a return-time failure must also exclude the "
                             "candidate from every downstream panel")
        self.assertFalse(r.capacity_infeasible)
        self.assertIsNone(r.infeasible_reason)

    def test_a_cell_with_no_feasible_pair_is_flagged_not_scored(self):
        r = self._sweep(T_grid=(0.1,), Lambda=100.0)
        self.assertTrue(r.capacity_infeasible)
        self.assertEqual(r.infeasible_reason, "return_time")

    def test_the_reason_names_what_would_have_to_give(self):
        """Tested on the rule itself, not on an instance that may not separate it.

        An instance-based version skipped on the toy grid, which does not split
        the two constraints, so it verified nothing while reading as green.
        """
        from baseline_cloud_sweep import _infeasible_reason
        c = lambda seats, ret: {"seats_feasible": seats, "return_time_feasible": ret}
        # Pittsburgh at Lambda=100: short intervals fail return, long fail seats.
        self.assertEqual(_infeasible_reason([c(True, False), c(False, True)]),
                         "capacity_and_return_time")
        self.assertEqual(_infeasible_reason([c(False, False), c(False, False)]),
                         "capacity_and_return_time")
        self.assertEqual(_infeasible_reason([c(False, True), c(False, False)]),
                         "capacity")
        self.assertEqual(_infeasible_reason([c(True, False), c(False, False)]),
                         "return_time")

    def test_the_realised_number_of_districts_is_recorded(self):
        """Carlsson silently drops regions containing no block centroid."""
        r = self._sweep(T_grid=(3.0,), Lambda=10.0)
        for c in r.selection_candidates:
            self.assertIn("n_districts", c)
            self.assertLessEqual(c["n_districts"], c["controls"]["K"])


if __name__ == "__main__":
    unittest.main()
