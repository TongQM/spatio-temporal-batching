#!/usr/bin/env python3
"""Carlsson's partition carrying our per-district interval rule.

His model gives every vehicle the same deadline, and the partition is what
makes one deadline workable everywhere.  The obvious objection to our
feasibility result is that he could give each district its own interval, so we
run exactly that arm rather than argue about it.  It must differ from his own
method in the SCHEDULE alone: same cuts, same one vehicle per district.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from lib.baselines.carlsson import CarlssonPartition


def _toy(n=5):
    from baseline_comparison import make_toy_geodata
    g = make_toy_geodata(n)
    ids = g.short_geoid_list
    # Demand piled into one corner, so the districts are genuinely unalike.
    w = {b: (9.0 if i < n else 1.0) for i, b in enumerate(ids)}
    tot = sum(w.values())
    return g, {b: v / tot for b, v in w.items()}


def _design(geo, prob, K=4, Lambda=100.0, **kw):
    return CarlssonPartition(**kw).design(geo, prob, {}, lambda o: 0.0, K,
                                          Lambda=Lambda, wr=1.0, wv=1.0)


def _roots_of(design):
    return {b: r for b, r in zip(design.district_roots, design.district_roots)}


class PerDistrictIntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo, cls.prob = _toy()
        cls.fixed = _design(cls.geo, cls.prob, T_fixed=0.5)
        cls.per = _design(cls.geo, cls.prob, T_fixed=None)

    def test_districts_get_different_intervals(self):
        vals = list(self.per.dispatch_intervals.values())
        self.assertGreater(max(vals) - min(vals), 1e-6,
                           "every district got the same interval, so this arm "
                           "is not exercising the temporal lever")

    def test_the_partition_is_the_same_one(self):
        """Only the schedule may differ, or the arm answers a different question."""
        np.testing.assert_allclose(self.fixed.assignment, self.per.assignment)
        self.assertEqual(self.fixed.depot_id, self.per.depot_id)

    def test_a_smaller_vehicle_forces_shorter_intervals(self):
        """The capacity clip must read the size it was given, not the default."""
        small = _design(self.geo, self.prob, T_fixed=None, vehicle_capacity=4.0,
                        chance_eps=0.05)
        big = _design(self.geo, self.prob, T_fixed=None, vehicle_capacity=40.0,
                      chance_eps=0.05)
        for r in small.dispatch_intervals:
            self.assertLessEqual(small.dispatch_intervals[r],
                                 big.dispatch_intervals[r] + 1e-9)
        self.assertLess(min(small.dispatch_intervals.values()),
                        min(big.dispatch_intervals.values()))

    def test_the_busiest_district_gets_the_shortest_interval(self):
        """With one vehicle each, seats bind first where demand is heaviest."""
        ids = list(self.geo.short_geoid_list)
        mass = {}
        for j, b in enumerate(ids):
            i = int(np.argmax(self.per.assignment[j]))
            if self.per.assignment[j, i] > 0:
                mass[ids[i]] = mass.get(ids[i], 0.0) + self.prob[b]
        busiest = max(mass, key=mass.get)
        self.assertEqual(min(self.per.dispatch_intervals,
                             key=self.per.dispatch_intervals.get), busiest)


class SweepArmTests(unittest.TestCase):
    def test_the_sweep_arm_runs_one_vehicle_per_district(self):
        from baseline_cloud_sweep import _PartitionKSweep
        geo, prob = _toy()
        w = _PartitionKSweep(
            CarlssonPartition, k_grid=[2, 3],
            ctor_grid={"T_fixed": [None]},
            chance_eps=0.05, vehicle_capacity=12.0,
            sim_kwargs=dict(queueing=True, horizon_h=2.0, crn_seed=11,
                            vehicles_per_district=1),
        )
        d = w.design(geo, prob, {}, lambda o: 0.0, 2, Lambda=25.0, wr=1.0, wv=1.0)
        r = w.custom_simulate(d, geo, prob, {}, lambda o: 0.0, 25.0, 1.0, 1.0,
                              fleet_cost_rate=4.0)
        self.assertTrue(r.selection_candidates)
        for c in r.selection_candidates:
            self.assertIn("n_districts", c)
        self.assertLessEqual(r.raw_fleet_size, max(c["n_districts"]
                                                   for c in r.selection_candidates))


if __name__ == "__main__":
    unittest.main()


class DepotOverrideTests(unittest.TestCase):
    """An internal ablation has to hold the depot fixed across partition rules."""

    def test_the_pinned_depot_is_used_and_the_cuts_follow_it(self):
        geo, prob = _toy()
        ids = list(geo.short_geoid_list)
        own = _design(geo, prob, T_fixed=0.5)
        pinned = _design(geo, prob, T_fixed=0.5, depot_id=ids[-1])
        self.assertEqual(pinned.depot_id, ids[-1])
        self.assertNotEqual(own.depot_id, ids[-1],
                            "this instance cannot separate the two depots")
        self.assertFalse(np.allclose(own.assignment, pinned.assignment),
                         "the cuts ignored the depot, so mu_2 is not using it")

    def test_pinning_the_depot_it_would_have_chosen_changes_nothing(self):
        geo, prob = _toy()
        own = _design(geo, prob, T_fixed=0.5)
        same = _design(geo, prob, T_fixed=0.5, depot_id=own.depot_id)
        np.testing.assert_allclose(own.assignment, same.assignment)
