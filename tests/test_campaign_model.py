#!/usr/bin/env python3
"""Track M: closed forms against the repo's own solver, schedulers against enumeration."""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "scripts", "experiments"))

from lib.campaign.instance import synthetic_grid
from lib.campaign.model import (DistrictCurves, MModel, Moments, Params, brute_force,
                                district_moments, fleet_curve, h_curve,
                                schedule_common, schedule_diff)


class ClosedFormAgainstCQCP(unittest.TestCase):
    """At radius 0 the CQCP's g_bar must equal h_i(c) (Gurobi required)."""

    def test_h_matches_cqcp_at_radius_zero(self):
        try:
            import gurobipy  # noqa: F401
            from lib.algorithm import Partition
            from baseline_comparison import make_toy_geodata
        except Exception as e:  # pragma: no cover
            self.skipTest(f"gurobi/toy grid unavailable: {e}")
        inst = synthetic_grid(4, "far")
        geo = make_toy_geodata(4)
        # toy block BLKxyz sits at (col, row); ours at (col+.5, row+.5): same distances
        prob = {geo.short_geoid_list[i]: float(inst.prob[i]) for i in range(16)}
        part = Partition(geo, 2, prob, epsilon=0.0, chance_eps=None,
                         vehicle_capacity=None, speed_kmh=30.0)
        members = [1, 2, 5, 6, 9]
        blocks = [geo.short_geoid_list[j] for j in members]
        P = Params(Lambda=50.0, wr=3.0)
        mom = district_moments(inst, members)
        K = 2.0 * min(geo.get_dist(geo.short_geoid_list[0], b) for b in blocks)
        self.assertAlmostEqual(K, mom.K, places=12)
        for c in (0.1, 0.35, 1.2):
            g = part._CQCP_benders(blocks, blocks[0], prob, 0.0, K_i=K, F_i=0.0,
                                   beta=0.712, Lambda=50.0, T_override=c, wr=3.0, wv=1.0)[0]
            self.assertAlmostEqual(g, float(h_curve(mom, P, [c])[0]), places=4)


class FleetCurveTests(unittest.TestCase):
    def test_matches_optimal_fleet_from_moments(self):
        from lib.fleet_sizing import optimal_fleet_from_moments
        rng = np.random.default_rng(3)
        for _ in range(60):
            mom = Moments(mass=float(rng.uniform(0.05, 0.6)),
                          sqrt_int=float(rng.uniform(0.2, 2.0)),
                          K=float(rng.uniform(0.0, 9.0)), F=0.0)
            P = Params(Lambda=float(rng.choice([25, 50, 100])), wr=1.0)
            cs = P.menu_h[::7]
            v = fleet_curve(mom, P, cs)
            for c, vv in zip(cs, v):
                V, _, info = optimal_fleet_from_moments(
                    c, mom.K, mom.mass, mom.sqrt_int, P.Lambda, P.beta, P.speed,
                    P.eps, Q=P.Q, V_max=P.vmax)
                cap_ok = not info["capacity_binding"]
                expect = V if (V > 0 and cap_ok) else np.inf
                self.assertEqual(vv, expect, msg=f"c={c} mom={mom}")

    def test_bisection_matches_full_scan(self):
        """fleet_curve bisects over V; the first feasible V of the full matrix must agree."""
        from lib.campaign.model import feasibility_matrix
        rng = np.random.default_rng(7)
        for Lam in (2.0, 20.0, 100.0, 400.0):
            for vmax in (12, 200):
                P = Params(Lambda=Lam, wr=28.7, ell=79.3, fleet_cap=10 ** 4, vmax=vmax)
                for _ in range(80):
                    mom = Moments(mass=float(rng.choice([rng.uniform(0, 1), rng.uniform(0, 0.01), 0.0])),
                                  sqrt_int=float(rng.choice([rng.uniform(0, 3), rng.uniform(0, 0.05), 0.0])),
                                  K=float(rng.choice([rng.uniform(0, 30), 0.0])), F=0.0)
                    F = feasibility_matrix(mom, P)
                    full = np.where(F.any(axis=1), (np.argmax(F, axis=1) + 1).astype(float), np.inf)
                    np.testing.assert_array_equal(fleet_curve(mom, P), full, err_msg=f"{mom} {P}")

    def test_capacity_filters_rather_than_clips(self):
        mom = Moments(mass=0.5, sqrt_int=0.7, K=2.0, F=0.0)
        P = Params(Lambda=100.0, wr=1.0)
        v = fleet_curve(mom, P)
        from lib.fleet_sizing import lambda_bar as lb
        bound_h = lb(12, 0.05) / (100.0 * 0.5)
        self.assertTrue(np.all(np.isinf(v[P.menu_h > bound_h + 1e-12])))


class SchedulerTests(unittest.TestCase):
    def _random_curves(self, rng, k, M):
        out = []
        for i in range(k):
            h = rng.uniform(1, 10, M)
            v = rng.integers(1, 5, M).astype(float)
            v[rng.uniform(size=M) < 0.2] = np.inf
            out.append(DistrictCurves((i,), Moments(0, 0, 0, 0), h, v))
        return out

    def test_threshold_scan_equals_enumeration(self):
        rng = np.random.default_rng(7)
        for trial in range(150):
            k = int(rng.integers(1, 4))
            M = int(rng.integers(2, 7))
            cv = self._random_curves(rng, k, M)
            P = Params(Lambda=1.0, wr=1.0, fleet_cap=int(rng.integers(k, 3 * k + 2)))
            for pol, fn in (("D", schedule_diff), ("C", schedule_common)):
                a, b = fn(cv, P), brute_force(cv, P, pol)
                self.assertEqual(a.feasible, b.feasible)
                if a.feasible:
                    self.assertAlmostEqual(a.J, b.J, places=9, msg=f"{pol} trial {trial}")
                    self.assertLessEqual(a.fleet, P.fleet_cap)

    def test_common_and_differentiated_coincide_for_one_district(self):
        inst = synthetic_grid(5, "near")
        for L in (25, 100):
            m = MModel(inst, Params(Lambda=L, wr=3.0))
            one = [tuple(range(25))]
            a, b = m.schedule(one, "C"), m.schedule(one, "D")
            self.assertAlmostEqual(a.J, b.J, places=9)

    def test_differentiated_never_worse_than_common(self):
        inst = synthetic_grid(5, "far")
        m = MModel(inst, Params(Lambda=100, wr=10.0))
        parts = [[tuple(range(0, 10)), tuple(range(10, 25))],
                 [tuple(range(0, 5)), tuple(range(5, 15)), tuple(range(15, 25))]]
        for p in parts:
            c, d = m.schedule(p, "C"), m.schedule(p, "D")
            if c.feasible:
                self.assertLessEqual(d.J, c.J + 1e-9)


if __name__ == "__main__":
    unittest.main()
