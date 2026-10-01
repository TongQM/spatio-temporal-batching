#!/usr/bin/env python3
"""Regression tests for defects found in the independent review of the campaign code."""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.campaign.stats import multiplicities, projection, verdict, weighted_quantile


class StatsGuards(unittest.TestCase):
    def test_chunked_quantile_equals_expansion_and_handles_empty(self):
        rng = np.random.default_rng(0)
        v = rng.exponential(size=300)
        s = rng.integers(0, 7, 300)
        W = multiplicities(7, 70, seed=1)
        a = weighted_quantile(v, s, W, 0.95, chunk=5)
        b = weighted_quantile(v, s, W, 0.95, chunk=1000)
        np.testing.assert_array_equal(a, b)
        r = weighted_quantile(np.zeros(0), np.zeros(0, int), W, 0.95)
        self.assertTrue(np.isnan(r).all())

    def test_point_percentile_uses_the_bootstrap_estimator(self):
        rng = np.random.default_rng(1)
        v = rng.exponential(size=101)
        W = np.ones((1, 1), dtype=np.int64)
        self.assertEqual(weighted_quantile(v, np.zeros(101, int), W, 0.95)[0],
                         np.quantile(v, 0.95, method="inverted_cdf"))

    def test_verdict_rejects_bad_margins(self):
        self.assertEqual(verdict(-0.05, 0.05, float("nan")), "undefined")
        with self.assertRaises(ValueError):
            verdict(-0.05, 0.05, -0.1)

    def test_projection_is_unavailable_with_undefined_replicates(self):
        S = 50
        n = np.full((2, S), 20.0)
        n[1] = 0.0
        n[1, 3] = 1.0
        arr = {"cost": np.ones((2, S)), "n": n, "tot": n * 0.5, "wait": n * 0.2,
               "ride": n * 0.3, "vdelay": n * 0}
        pr = projection({"a": {"arr": arr, "fleet": 2}}, multiplicities(S, 200, 3), 6.0, 3.0, 4.0)
        self.assertGreater(pr["undefined_replicates"], 0)
        self.assertTrue(np.isnan(pr["q"]))


class CacheFingerprint(unittest.TestCase):
    def test_a_cell_built_on_other_scenarios_is_not_reused(self):
        from lib.campaign.cells import Config, FingerprintMismatch, run_unit
        from lib.campaign.instance import synthetic_grid
        out = tempfile.mkdtemp(prefix="tp_fp_")
        try:
            inst = synthetic_grid(3, "far")
            small = dict(cal_ns="pilot", val_ns="pilot-validation", test_ns="pilot-eval",
                         n_design=3, n_val=3, n_test=3, n_cal=3, max_restarts=3, time_cap=5.0,
                         menu_min=tuple(float(x) for x in range(5, 121, 5)))
            run_unit(inst, 50.0, 1, [3.0], Config(design_ns="pilot-design", **small), out,
                     log=lambda m: None)
            with self.assertRaises(FingerprintMismatch):
                run_unit(inst, 50.0, 1, [3.0], Config(design_ns="design", **small), out,
                         log=lambda m: None)
        finally:
            shutil.rmtree(out, ignore_errors=True)


class ConformalProjection(unittest.TestCase):
    def test_pittsburgh_distances_match_geodesics(self):
        try:
            from pyproj import Geod, Transformer
            from lib.campaign.instance import pittsburgh
            inst = pittsburgh()
        except Exception as e:  # pragma: no cover
            self.skipTest(str(e))
        crs = inst.meta["crs"]
        tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(inst.pos_km[:, 0] * 1000, inst.pos_km[:, 1] * 1000)
        g = Geod(ellps="WGS84")
        worst = 0.0
        for i in range(inst.n):
            for j in range(i + 1, inst.n):
                _, _, d = g.inv(lon[i], lat[i], lon[j], lat[j])
                e = np.linalg.norm(inst.pos_km[i] - inst.pos_km[j]) * 1000
                worst = max(worst, abs(e / d - 1))
        self.assertLess(worst, 0.002)


if __name__ == "__main__":
    unittest.main()
