#!/usr/bin/env python3
"""The ladder from design objective to simulated cost must start and end on the real numbers.

Its rungs in between are rebuilt by hand from the model's terms.  If the rebuild
drifts from the CQCP, or the last rung from the simulator, the rung that "flips
the sign" is an artifact of the rebuild and names the wrong cause.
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

from spatial_gap_diagnosis import model_ledger, score_design

_SIM = dict(fleet_cost_rate=4.0, queueing=True, horizon_h=2.0, n_scenarios=6,
            crn_seed=11, chance_eps=0.05, vehicle_capacity=12.0)


def _toy():
    from baseline_comparison import make_toy_geodata
    g = make_toy_geodata(4)
    ids = g.short_geoid_list
    w = {b: (5.0 if i < 4 else 1.0) for i, b in enumerate(ids)}
    tot = sum(w.values())
    return g, {b: v / tot for b, v in w.items()}


class LadderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lib.algorithm import Partition
        from lib.baselines.spatio_temporal import JointNom
        cls.geo, cls.prob = _toy()
        np.random.seed(3)
        cls.design = JointNom(max_iters=3, synthetic_refine_factor=1).design(
            geodata=cls.geo, prob_dict=cls.prob, Omega_dict={},
            J_function=lambda o: 0.0, num_districts=2, Lambda=25.0, wr=3.0, wv=1.0)
        cls.part = Partition(cls.geo, 2, cls.prob, epsilon=0.0,
                             chance_eps=0.05, vehicle_capacity=12.0)
        cls.scored = score_design(cls.design, cls.part, cls.geo, cls.prob,
                                  25.0, 3.0, _SIM)

    def test_rebuilt_district_cost_matches_the_cqcp(self):
        for T in (None, 0.4):
            _, rows = model_ledger(self.part, self.design, self.prob, 25.0, 3.0,
                                   T_override=T)
            for d in rows:
                self.assertAlmostEqual(d["g"], d["district_cost"], places=9)

    def test_first_rung_is_the_design_objective(self):
        obj, _ = self.part.evaluate_partition_objective(
            self.design.assignment, self.design.depot_id, self.prob, 25.0, 3.0,
            1.0, 0.7120, {}, lambda o: 0.0)
        self.assertAlmostEqual(self.scored["rungs"]["R0"], obj, places=9)

    def test_last_rung_is_the_simulated_per_user_cost(self):
        from lib.baselines.base import per_rider_selection_cost, simulate_design
        r = simulate_design(copy.copy(self.design), self.geo, self.prob, {},
                            lambda o: 0.0, 25.0, 3.0, 1.0, **_SIM)
        self.assertAlmostEqual(self.scored["rungs"]["R6"],
                               per_rider_selection_cost(r, 3.0), places=9)

    def test_with_one_district_every_district_is_the_worst_one(self):
        """R0 -> R1 only changes how districts are combined, so one district leaves it unchanged."""
        from lib.baselines.base import ServiceDesign
        ids = list(self.geo.short_geoid_list)
        root = self.design.depot_id
        a = np.zeros((len(ids), len(ids)))
        a[:, ids.index(root)] = 1.0
        one = ServiceDesign(name="one", assignment=a, depot_id=root,
                            district_roots=[root], dispatch_intervals={root: 0.5},
                            service_mode="partition")
        s = score_design(one, self.part, self.geo, self.prob, 25.0, 3.0, _SIM,
                         T_override=0.5)
        self.assertAlmostEqual(s["rungs"]["R1"], s["rungs"]["R0"], places=9)

    def test_the_average_user_never_costs_more_than_the_worst_user(self):
        self.assertLessEqual(self.scored["rungs"]["R2"], self.scored["rungs"]["R1"])

    def test_the_no_queue_run_really_has_no_queue(self):
        """Nobody waits longer than one interval when a vehicle is always free."""
        longest = max(self.design.dispatch_intervals.values())
        self.assertLessEqual(self.scored["wait_noqueue_h"], longest + 1e-9)
        self.assertLessEqual(self.scored["wait_noqueue_h"], self.scored["wait_h"] + 1e-9)


if __name__ == "__main__":
    unittest.main()
