#!/usr/bin/env python3
"""The common-interval policy has to be INSIDE the search, not applied after it.

The spatial lever asks what optimizing the partition is worth when the operator
runs one uniform headway.  Answering it by optimizing the partition against
per-district intervals and only then forcing a single headway measures something
else: a partition designed for differentiated timing being run on uniform
timing.  That is a mis-specification penalty, and it inflates the interaction
term of the 2x2 by charging the joint arm for a policy it never optimized under.

These tests pin the fix: when a shared-interval grid is supplied, every
candidate partition is scored under a single interval that is itself optimized
for that partition.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))


def _toy(n_side=4):
    from baseline_comparison import make_toy_geodata
    g = make_toy_geodata(n_side)
    ids = g.short_geoid_list
    w = {}
    for b in ids:
        r, c = g.block_to_coord[ids.index(b)]
        w[b] = 10.0 if (r < n_side // 2 and c < n_side // 2) else 1.0
    tot = sum(w.values())
    return g, {b: v / tot for b, v in w.items()}


class CommonIntervalSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from lib.algorithm import Partition
        cls.geo, cls.prob = _toy(4)
        cls.part = Partition(cls.geo, 2, cls.prob, epsilon=0.0)
        cls.grid = [0.25, 0.5, 1.0, 2.0]
        cls.kw = dict(prob_dict=cls.prob, Lambda=25.0, wr=1.0, wv=1.0,
                      Omega_dict={}, J_function=lambda o: 0.0)

    def test_a_common_interval_design_gives_every_district_the_same_C(self):
        np.random.seed(5)
        _, roots, _, _, info = self.part.random_search(
            max_iters=2, common_interval_grid=self.grid, **self.kw)
        Ts = [i[4] for i in info]
        self.assertGreater(len(Ts), 1, "need >1 district to test uniformity")
        self.assertAlmostEqual(max(Ts), min(Ts), places=9,
                               msg=f"intervals differ across districts: {Ts}")

    def test_the_shared_interval_comes_from_the_grid(self):
        np.random.seed(5)
        _, _, _, _, info = self.part.random_search(
            max_iters=2, common_interval_grid=self.grid, **self.kw)
        T = info[0][4]
        self.assertTrue(any(abs(T - g) < 1e-6 for g in self.grid),
                        f"shared interval {T} is not one of {self.grid}")

    def test_without_the_grid_districts_may_differ(self):
        """The default path must be unchanged: per-district C_i as before."""
        np.random.seed(5)
        _, _, _, _, info = self.part.random_search(max_iters=2, **self.kw)
        self.assertGreater(len(info), 1)
        # Not asserting they DO differ -- a symmetric instance may tie -- only
        # that nothing pinned them to a single grid value.
        self.assertTrue(all(i[4] > 0 for i in info))

    def test_restricting_the_interval_cannot_beat_leaving_it_free(self):
        """The sanity check the first construction failed.

        A common interval is a RESTRICTION of per-district intervals on the same
        partition, so once both are optimized properly the restricted objective
        can never be lower. The earlier version compared a multiplicative grid
        against an absolute one, the two spanned different headways, and the
        restriction 'won' -- which is how the defect announced itself.
        """
        from lib.algorithm import Partition
        np.random.seed(5)
        _, _, assignment, _, _ = self.part.random_search(max_iters=2, **self.kw)
        depot = self.part.optimize_depot_location(
            assignment, [r for r in self.part.short_geoid_list
                         if assignment[self.part.short_geoid_list.index(r)].any()][:2],
            self.prob)
        free, _ = self.part.evaluate_partition_objective(
            assignment, depot, self.prob, 25.0, 1.0, 1.0, 0.7120, {}, lambda o: 0.0)
        # A dense grid so the restriction is not penalised for coarseness.
        fine = [0.05 * k for k in range(1, 60)]
        restricted, _, _ = self.part._best_common_interval(
            assignment, depot, self.prob, 25.0, 1.0, 1.0, 0.7120, {},
            lambda o: 0.0, fine)
        self.assertGreaterEqual(restricted, free - 1e-6,
                                f"a common interval ({restricted:.4f}) beat "
                                f"per-district intervals ({free:.4f}) on the "
                                f"same partition -- impossible if both are "
                                f"optimized over comparable ranges")


if __name__ == "__main__":
    unittest.main()
