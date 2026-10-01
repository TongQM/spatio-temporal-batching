#!/usr/bin/env python3
"""Bootstrap reconstruction, weighted quantiles, projection bounds, verdicts."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.campaign.stats import (boot_arm, interval, multiplicities, project_contrast,
                                projection, verdict, weighted_quantile)


def fake_arm(rng, k=3, S=20, scale=1.0):
    n = rng.poisson(30, (k, S)).astype(float)
    return {"cost": rng.uniform(5, 10, (k, S)) * scale, "n": n,
            "tot": n * rng.uniform(0.3, 0.6, (k, S)), "wait": n * 0.2,
            "ride": n * 0.1, "vdelay": n * 0.0}


class BootstrapTests(unittest.TestCase):
    def test_multiplicities_sum_to_S(self):
        W = multiplicities(17, 50, seed=1)
        self.assertTrue((W.sum(axis=1) == 17).all())

    def test_replicate_equals_direct_recomputation_on_the_resampled_set(self):
        rng = np.random.default_rng(0)
        arr = fake_arm(rng)
        W = multiplicities(20, 5, seed=2)
        b = boot_arm(arr, fleet=4, ell=4.0, wr=3.0, H=6.0, W=W)
        for r in range(5):
            idx = np.repeat(np.arange(20), W[r])
            sub = {k: v[:, idx] for k, v in arr.items()}
            rate = sub["cost"].sum(axis=1) / (20 * 6.0)
            t = sub["tot"].sum(axis=1) / sub["n"].sum(axis=1)
            self.assertAlmostEqual(b["J_hat"][r], 16.0 + np.max(rate + 3.0 * t), places=9)

    def test_weighted_quantile_matches_expansion(self):
        rng = np.random.default_rng(1)
        vals = rng.exponential(1.0, 400)
        scen = rng.integers(0, 10, 400)
        W = multiplicities(10, 20, seed=3)
        got = weighted_quantile(vals, scen, W, 0.9)
        for r in range(20):
            expanded = np.concatenate([vals[scen == s].repeat(W[r, s]) for s in range(10)])
            expanded.sort()
            j = int(np.ceil(0.9 * expanded.size)) - 1
            self.assertAlmostEqual(got[r], expanded[j], places=12)


class ProjectionTests(unittest.TestCase):
    def test_bounds_bracket_points_and_contrast_signs(self):
        rng = np.random.default_rng(4)
        arms = {"a": {"arr": fake_arm(rng), "fleet": 3},
                "b": {"arr": fake_arm(rng, scale=1.2), "fleet": 4}}
        W = multiplicities(20, 400, seed=5)
        pr = projection(arms, W, H=6.0, wr=3.0, ell=4.0)
        for a in ("a", "b"):
            self.assertLessEqual(pr["arms"][a]["L"], pr["arms"][a]["J"])
            self.assertGreaterEqual(pr["arms"][a]["U"], pr["arms"][a]["J"])
        pt, lo, hi = project_contrast(pr, {"a": 1.0, "b": -1.0})
        self.assertAlmostEqual(lo, pr["arms"]["a"]["L"] - pr["arms"]["b"]["U"])
        self.assertAlmostEqual(hi, pr["arms"]["a"]["U"] - pr["arms"]["b"]["L"])
        self.assertTrue(lo <= pt <= hi)

    def test_verdicts(self):
        self.assertEqual(verdict(0.5, 1.0, 0.2), "meaningful improvement")
        self.assertEqual(verdict(-1.0, -0.5, 0.2), "meaningful deterioration")
        self.assertEqual(verdict(-0.1, 0.1, 0.2), "practically equivalent")
        self.assertEqual(verdict(-0.1, 0.5, 0.2), "inconclusive")
        self.assertEqual(interval(np.array([1.0, np.nan]))[2], 1)


if __name__ == "__main__":
    unittest.main()
