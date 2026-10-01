#!/usr/bin/env python3
"""Connected partitions and the budgeted search, against exhaustive enumeration."""
from __future__ import annotations

import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.campaign.instance import synthetic_grid
from lib.campaign.model import MModel, Params
from lib.campaign.partition import (canonical, districts, enumerate_connected_partitions,
                                    is_connected, neighbor_partitions,
                                    random_connected_partition, valid_partition)
from lib.campaign.reference import WorkloadObjective
from lib.campaign.search import budgeted_search


class PartitionTests(unittest.TestCase):
    def setUp(self):
        self.inst = synthetic_grid(3, "uniform")
        self.nb = self.inst.neighbors

    def test_grid_adjacency_is_shared_edges(self):
        g5 = synthetic_grid(5)
        self.assertEqual(sum(len(x) for x in g5.neighbors) // 2, 40)
        self.assertEqual(self.nb[4], [1, 3, 5, 7])
        d = np.linalg.norm(g5.pos_km[0] - g5.pos_km[1])
        self.assertAlmostEqual(d, 1.0)
        self.assertEqual(g5.area_km2.tolist(), [1.0] * 25)
        np.testing.assert_allclose(g5.depot_km, [0.5, 0.5])

    def test_enumeration_against_independent_subset_count(self):
        # bipartitions: connected S containing block 0 whose complement is connected
        n = 9
        cnt = 0
        for r in range(1, n):
            for S in itertools.combinations(range(n), r):
                if 0 not in S:
                    continue
                rest = [b for b in range(n) if b not in S]
                if is_connected(S, self.nb) and is_connected(rest, self.nb):
                    cnt += 1
        self.assertEqual(len(enumerate_connected_partitions(9, self.nb, 2)), cnt)
        self.assertEqual(len(enumerate_connected_partitions(9, self.nb, 1)), 1)
        for lab in enumerate_connected_partitions(9, self.nb, 3):
            self.assertTrue(valid_partition(lab, self.nb, 3))
            self.assertEqual(lab, canonical(lab))

    def test_random_partitions_and_moves_stay_connected_with_k_districts(self):
        g = synthetic_grid(5)
        rng = np.random.default_rng(0)
        for k in (1, 2, 3, 4, 6):
            for _ in range(20):
                lab = random_connected_partition(25, g.neighbors, k, rng)
                self.assertTrue(valid_partition(lab, g.neighbors, k))
                for nxt in itertools.islice(neighbor_partitions(lab, g.neighbors, rng), 30):
                    self.assertTrue(valid_partition(nxt, g.neighbors, k))

    def test_label_permutations_are_one_design(self):
        self.assertEqual(canonical([2, 2, 0, 1]), canonical([0, 0, 1, 2]))
        self.assertEqual(districts([1, 0, 1]), [(0, 2), (1,)])


class SearchAgainstEnumeration(unittest.TestCase):
    """On 3x3 the search with its full budget must reach the enumerated optimum."""

    def _exact(self, obj, parts):
        vals = [(obj(p), p) for p in parts]
        vals = [v for v in vals if np.isfinite(v[0])]
        return min(vals)[0] if vals else np.inf

    def test_track_m_and_reference_optima(self):
        for prof in ("uniform", "far"):
            inst = synthetic_grid(3, prof)
            for L, wr in ((25, 1.0), (100, 10.0)):
                m = MModel(inst, Params(Lambda=L, wr=wr))
                W = WorkloadObjective(inst, L)
                for k in (2, 3):
                    parts = enumerate_connected_partitions(9, inst.neighbors, k)
                    for name, f in (("C", lambda p: m.schedule(districts(p), "C").J),
                                    ("D", lambda p: m.schedule(districts(p), "D").J),
                                    ("W", lambda p: W(districts(p)))):
                        best = self._exact(f, parts)
                        res = budgeted_search(lambda p: (f(p), None), 9, inst.neighbors, k,
                                              np.random.default_rng(11), max_restarts=100,
                                              time_cap=60)
                        if np.isfinite(best):
                            self.assertAlmostEqual(res.best.score, best, places=9,
                                                   msg=f"{prof} L={L} wr={wr} k={k} {name}")
                        else:
                            self.assertIsNone(res.best)

    def test_warm_start_is_retained(self):
        inst = synthetic_grid(3, "far")
        m = MModel(inst, Params(Lambda=100, wr=10.0))
        f = lambda p: (m.schedule(districts(p), "D").J, None)
        parts = enumerate_connected_partitions(9, inst.neighbors, 3)
        opt = min(parts, key=lambda p: f(p)[0])
        res = budgeted_search(f, 9, inst.neighbors, 3, np.random.default_rng(1),
                              warm_starts=[opt], max_restarts=1, time_cap=60)
        self.assertAlmostEqual(res.best.score, f(opt)[0])
        self.assertEqual(res.history[0]["kind"], "warm")

    def test_time_cap_is_respected_and_reported(self):
        inst = synthetic_grid(5, "far")
        m = MModel(inst, Params(Lambda=100, wr=10.0))
        res = budgeted_search(lambda p: (m.schedule(districts(p), "D").J, None), 25,
                              inst.neighbors, 4, np.random.default_rng(2),
                              max_restarts=10 ** 6, time_cap=0.5)
        self.assertEqual(res.status, "time_cap")
        self.assertLess(res.runtime_s, 1.5)


if __name__ == "__main__":
    unittest.main()
