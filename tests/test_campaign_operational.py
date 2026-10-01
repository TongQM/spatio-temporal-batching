#!/usr/bin/env python3
"""Track E option tables, exact fixed-partition solvers, and locked evaluation."""
from __future__ import annotations

import itertools
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.instance import synthetic_grid
from lib.campaign.model import MModel, Params
from lib.campaign.operational import EModel
from lib.campaign.partition import districts
from lib.campaign.scenarios import make_scenarios
from lib.campaign.stats import boot_arm, point_arm


def small_params(L, wr, cap=12):
    return Params(Lambda=L, wr=wr, menu_min=tuple(float(x) for x in (5, 10, 20, 30, 45, 60)),
                  fleet_cap=cap)


class ExactSolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst = synthetic_grid(3, "far")
        cls.ss = make_scenarios(cls.inst, "pilot", 50.0, 6.0, 4)

    def _brute(self, em, dists, policy, cap):
        tabs = [em.table(d, policy) for d in dists]
        best = np.inf
        for combo in itertools.product(*[range(len(t)) for t in tabs]):
            if policy == "C" and len({tabs[i].c_idx[j] for i, j in enumerate(combo)}) > 1:
                continue
            V = sum(int(tabs[i].V[j]) for i, j in enumerate(combo))
            if V > cap:
                continue
            J = em.P.ell * V + max(tabs[i].score(em.P.wr)[j] for i, j in enumerate(combo))
            best = min(best, J)
        return best

    def test_threshold_scan_equals_brute_force(self):
        lab = (0, 0, 1, 0, 1, 1, 2, 2, 2)
        dists = districts(lab)
        for wr in (1.0, 10.0):
            for cap in (4, 12):
                P = small_params(50.0, wr, cap)
                em = EModel(self.inst, self.ss, P)
                for pol in ("Q", "C", "D"):
                    d, _ = em.solve(lab, dists, pol)
                    b = self._brute(em, dists, pol, cap)
                    if np.isfinite(b):
                        self.assertAlmostEqual(d.J_hat, b, places=9, msg=f"{pol} wr={wr} cap={cap}")
                        self.assertLessEqual(d.fleet, cap)
                    else:
                        self.assertFalse(d.feasible)

    def test_recurring_options_keep_the_planning_fleet(self):
        P = small_params(50.0, 3.0)
        em = EModel(self.inst, self.ss, P)
        m = MModel(self.inst, P)
        d = tuple(range(9))
        tb = em.table(d, "D")
        vmin = m.curves(d).v
        for ci, V in zip(tb.c_idx, tb.V):
            self.assertGreaterEqual(V, vmin[ci])
        q = em.table(d, "Q")
        self.assertTrue((q.c_idx == -1).all())
        self.assertEqual(q.V[0], 1)

    def test_one_district_common_equals_differentiated(self):
        P = small_params(50.0, 3.0)
        em = EModel(self.inst, self.ss, P)
        lab = (0,) * 9
        c, _ = em.solve(lab, districts(lab), "C")
        d, _ = em.solve(lab, districts(lab), "D")
        self.assertAlmostEqual(c.J_hat, d.J_hat, places=12)


class LockedEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inst = synthetic_grid(4, "near")
        cls.P = Params(Lambda=60.0, wr=3.0)
        cls.ss = make_scenarios(cls.inst, "pilot", 60.0, 6.0, 5)
        cls.lab = tuple(0 if (i % 4) < 2 else (1 if i < 8 else 2) for i in range(16))
        em = EModel(cls.inst, cls.ss, cls.P)
        cls.designs = {}
        for pol in ("Q", "C", "D"):
            d, _ = em.solve(cls.lab, districts(cls.lab), pol)
            c = [None if ci < 0 else float(cls.P.menu_h[ci]) for ci in d.c_idx]
            cls.designs[pol] = (d, LockedDesign(pol, "E", pol, cls.lab, c, d.V))
        cls.em = em

    def test_full_evaluation_reproduces_the_option_table_score(self):
        for pol, (d, ld) in self.designs.items():
            m = evaluate_locked(self.inst, self.ss, ld, self.P).metrics()
            self.assertAlmostEqual(m["J_hat"], d.J_hat, places=9, msg=pol)
            self.assertAlmostEqual(self.em.score_design(d, districts(self.lab)), d.J_hat, places=9)

    def test_every_passenger_boards_once_and_no_departure_is_overloaded(self):
        for pol, (d, ld) in self.designs.items():
            ev = evaluate_locked(self.inst, self.ss, ld, self.P)
            pax = ev.passenger_records()
            self.assertEqual(pax["scen"].size, self.ss.n_pax)
            key = set(zip(pax["scen"].tolist(), pax["pid"].tolist()))
            self.assertEqual(len(key), self.ss.n_pax)
            dsp = ev.dispatch_records()
            self.assertTrue((dsp["n"] <= self.P.Q).all())
            self.assertEqual(int(dsp["n"].sum()), self.ss.n_pax)
            self.assertTrue((pax["board"] >= pax["arrival"] - 1e-12).all())
            # frozen fleet: no vehicle id beyond the design's fleet
            for i, V in enumerate(ld.V):
                self.assertTrue((dsp["vehicle"][dsp["district"] == i] < V).all())

    def test_system_score_is_invariant_to_regrouping_records(self):
        """Regroup the same passengers by original block: S_sys and means unchanged."""
        _, ld = self.designs["D"]
        ev = evaluate_locked(self.inst, self.ss, ld, self.P)
        m = ev.metrics()
        pax = ev.passenger_records()
        dsp = ev.dispatch_records()
        S, H = self.ss.n_scen, self.ss.horizon_h
        blk = self.ss.blk[np.concatenate([dd.idx for dd in ev.data])]
        by_block = np.bincount(blk, weights=pax["total"], minlength=16)
        s_sys = self.P.ell * ld.fleet + dsp["km"].sum() / (S * H) + self.P.wr * by_block.sum() / (S * H)
        self.assertAlmostEqual(s_sys, m["S_sys"], places=9)
        self.assertAlmostEqual(by_block.sum() / pax["total"].size, m["mean_total_h"], places=12)

    def test_bootstrap_identity_reproduces_point_metrics(self):
        _, ld = self.designs["Q"]
        ev = evaluate_locked(self.inst, self.ss, ld, self.P)
        m = ev.metrics()
        pt = point_arm(ev.scenario_arrays(), ld.fleet, self.P.ell, self.P.wr, self.ss.horizon_h)
        for key in ("J_hat", "S_sys", "mean_total_h", "provider_total_rate"):
            self.assertAlmostEqual(pt[key], m[key], places=9, msg=key)

    def test_identical_arrivals_across_arms(self):
        evs = [evaluate_locked(self.inst, self.ss, ld, self.P) for _, ld in self.designs.values()]
        arr = [np.sort(ev.passenger_records()["arrival"]) for ev in evs]
        for a in arr[1:]:
            np.testing.assert_array_equal(a, arr[0])


if __name__ == "__main__":
    unittest.main()


class SystemScoreSolverTests(unittest.TestCase):
    """Track S: DP over the fleet budget equals brute force; score agrees with evaluation."""

    @classmethod
    def setUpClass(cls):
        cls.inst = synthetic_grid(3, "far")
        cls.ss = make_scenarios(cls.inst, "pilot", 50.0, 6.0, 4)

    def test_dp_equals_brute_force(self):
        lab = (0, 0, 1, 0, 1, 1, 2, 2, 2)
        dists = districts(lab)
        for wr in (1.0, 10.0):
            for cap in (3, 5, 12):
                em = EModel(self.inst, self.ss, small_params(50.0, wr, cap))
                for pol in ("Q", "C", "D"):
                    d = em.solve_sys(lab, dists, pol)
                    tabs = [em.table(x, pol) for x in dists]
                    best = np.inf
                    for combo in itertools.product(*[range(len(t)) for t in tabs]):
                        if pol == "C" and len({tabs[i].c_idx[j] for i, j in enumerate(combo)}) > 1:
                            continue
                        if sum(int(tabs[i].V[j]) for i, j in enumerate(combo)) > cap:
                            continue
                        best = min(best, sum(em._sys_terms(tabs[i])[j] for i, j in enumerate(combo)))
                    if np.isfinite(best):
                        self.assertAlmostEqual(d.S_sys, best, places=9, msg=f"{pol} {wr} {cap}")
                        self.assertAlmostEqual(em.score_design_sys(d, dists), best, places=9)
                    else:
                        self.assertFalse(d.feasible)

    def test_sys_score_matches_locked_evaluation(self):
        lab = (0, 0, 1, 0, 1, 1, 2, 2, 2)
        P = Params(Lambda=50.0, wr=3.0)
        em = EModel(self.inst, self.ss, P)
        d = em.solve_sys(lab, districts(lab), "D")
        ld = LockedDesign("S", "E", "D", lab, [float(P.menu_h[c]) for c in d.c_idx], d.V)
        m = evaluate_locked(self.inst, self.ss, ld, P).metrics()
        self.assertAlmostEqual(m["S_sys"], d.S_sys, places=9)


class FixedFleetTimingTests(unittest.TestCase):
    def test_fixed_fleet_timing_matches_direct_scoring(self):
        from lib.campaign.operational import solve_sys_fixed_fleet
        inst = synthetic_grid(3, "far")
        ss = make_scenarios(inst, "pilot", 50.0, 6.0, 4)
        P = small_params(50.0, 3.0)
        em = EModel(inst, ss, P)
        lab = (0, 0, 1, 0, 1, 1, 2, 2, 2)
        dists = districts(lab)
        for pol in ("Q", "C", "D"):
            for V in ([1, 1, 1], [2, 1, 3], [4, 4, 4]):
                d = solve_sys_fixed_fleet(em, lab, dists, V, pol)
                if not d.feasible:
                    continue
                self.assertEqual(d.V, V)
                self.assertAlmostEqual(em.score_design_sys(d, dists), d.S_sys, places=9)
                # no other headway choice at this fleet does better
                if pol == "D":
                    for i, dd in enumerate(dists):
                        tb = em.table(dd, pol)
                        for ci in set(tb.c_idx.tolist()):
                            alt = list(d.c_idx); alt[i] = ci
                            import copy
                            e2 = copy.copy(d); e2.c_idx = alt
                            if all(tb2.V[tb2.c_idx == c].min() <= v for tb2, c, v in
                                   zip([em.table(x, pol) for x in dists], alt, V)):
                                self.assertGreaterEqual(em.score_design_sys(e2, dists) + 1e-9, d.S_sys)
