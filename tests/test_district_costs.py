#!/usr/bin/env python3
"""Per-district cost must add back up to the totals it was split out of.

The model minimises the worst district's cost and the comparison reports
region-wide totals, so the two have to come from ONE simulation of ONE design.
A separately derived per-district number would let the two columns disagree for
reasons that have nothing to do with the design.
"""

from __future__ import annotations

import copy
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from lib.baselines.base import simulate_design, worst_district_cost

_SIM = dict(fleet_cost_rate=4.0, queueing=True, horizon_h=3.0, n_scenarios=6,
            crn_seed=17, chance_eps=0.05, vehicle_capacity=12.0)
_WR = 3.0


def _toy():
    from baseline_comparison import make_toy_geodata
    g = make_toy_geodata(4)
    ids = g.short_geoid_list
    w = {b: (5.0 if i < 4 else 1.0) for i, b in enumerate(ids)}
    tot = sum(w.values())
    return g, {b: v / tot for b, v in w.items()}


class DistrictCostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lib.baselines.spatio_temporal import JointNom
        cls.geo, cls.prob = _toy()
        np.random.seed(5)
        cls.design = JointNom(max_iters=3, synthetic_refine_factor=1).design(
            geodata=cls.geo, prob_dict=cls.prob, Omega_dict={},
            J_function=lambda o: 0.0, num_districts=3, Lambda=40.0, wr=_WR, wv=1.0)
        cls.r = simulate_design(copy.copy(cls.design), cls.geo, cls.prob, {},
                                lambda o: 0.0, 40.0, _WR, 1.0, **_SIM)

    def test_one_entry_per_district(self):
        self.assertEqual(set(self.r.district_costs),
                         {str(x) for x in self.design.district_roots})

    def test_provider_cost_splits_exactly(self):
        got = sum(d["provider_cost"] for d in self.r.district_costs.values())
        self.assertAlmostEqual(got, self.r.provider_cost, places=6)

    def test_fleet_splits_exactly(self):
        self.assertEqual(sum(d["fleet"] for d in self.r.district_costs.values()),
                         self.r.raw_fleet_size)

    def test_user_time_averages_back_to_the_pooled_mean(self):
        """Each district's mean, weighted by the users it actually served."""
        n = sum(d["n_users"] for d in self.r.district_costs.values())
        self.assertGreater(n, 0, "no users were served")
        got = sum(d["user_time_h"] * d["n_users"]
                  for d in self.r.district_costs.values()) / n
        self.assertAlmostEqual(got, self.r.avg_wait_time + self.r.avg_invehicle_time,
                               places=6)

    def test_the_worst_district_costs_at_least_the_average_one(self):
        vals = [d["provider_cost"] + _WR * d["user_time_h"]
                for d in self.r.district_costs.values()]
        self.assertAlmostEqual(worst_district_cost(self.r, _WR), max(vals), places=9)
        self.assertGreaterEqual(worst_district_cost(self.r, _WR),
                                sum(vals) / len(vals))

    def test_the_unlucky_user_waits_at_least_as_long_as_the_average_one(self):
        for d in self.r.district_costs.values():
            self.assertGreaterEqual(d["user_time_p90_h"], d["user_time_h"] - 1e-9)
        self.assertGreaterEqual(worst_district_cost(self.r, _WR, "user_time_p90_h"),
                                worst_district_cost(self.r, _WR))

    def test_the_closed_form_evaluator_records_nothing(self):
        """Only the queueing run measures users district by district."""
        r = simulate_design(copy.copy(self.design), self.geo, self.prob, {},
                            lambda o: 0.0, 40.0, _WR, 1.0,
                            **{**_SIM, "queueing": False})
        self.assertIsNone(r.district_costs)
        self.assertIsNone(worst_district_cost(r, _WR))


if __name__ == "__main__":
    unittest.main()


class WaitTailTests(unittest.TestCase):
    """The tail is recorded, because a timetable's claim is about the tail."""

    def test_the_wait_tail_is_ordered_and_bounded_by_the_interval(self):
        r = DistrictCostTests.r
        for root, d in r.district_costs.items():
            self.assertLessEqual(d["wait_h"], d["wait_p90_h"] + 1e-9)
            self.assertLessEqual(d["wait_p90_h"], d["wait_max_h"] + 1e-9)
            # A clock-triggered district dispatches every C hours, so nobody
            # waits more than C unless a vehicle failed to return.
            self.assertLessEqual(d["wait_h"], d["dispatch_interval_h"] + 1e-9)
