"""Cost minimization with empirical district service limits."""
from __future__ import annotations

from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.instance import synthetic_grid
from lib.campaign.model import Params, feasibility_matrix, district_moments
from lib.campaign.partition import districts
from lib.campaign.scenarios import ScenarioSet, make_scenarios

from lib.campaign import protected


def hand_scenarios(inst, minutes, blocks=None):
    n = len(minutes)
    blocks = np.zeros(n, dtype=np.int64) if blocks is None else np.asarray(blocks)
    xy = inst.pos_km[blocks]
    return ScenarioSet("test", 17, 6.0, 1.0, 1, np.asarray(minutes) / 60,
                       xy[:, 0], xy[:, 1], blocks, np.zeros(n, dtype=np.int64),
                       np.arange(n), np.array([0, n]), "hand-fixture")


class ProtectedTests(unittest.TestCase):
    def test_service_limits_reject_nonpositive_and_nonfinite_values(self):
        for value in (0, -1, np.inf, np.nan):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    protected.ServiceLimits(value, 10)
                with self.assertRaises(ValueError):
                    protected.ServiceLimits(10, value)

    def test_hand_checked_count_and_recurring_service(self):
        inst = synthetic_grid(1, "uniform")
        ss = hand_scenarios(inst, [0, 1, 2, 3])
        p = Params(6, 1, Q=2, menu_min=(2,), vmax=2, fleet_cap=2)
        model = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(1, 1))
        q = model.solve((0,), [(0,)], "Q")
        self.assertTrue(q.feasible)
        self.assertEqual(q.V, [1])
        self.assertEqual(q.provider_cost, 4)
        met = model.design_metrics(q, [(0,)])
        self.assertAlmostEqual(met["district_mean_total_h"][0] * 60, .5)
        self.assertAlmostEqual(met["district_p95_wait_h"][0] * 60, 1)
        self.assertFalse(model.solve((0,), [(0,)], "C").feasible)
        relaxed = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(1.5, 2))
        c = relaxed.solve((0,), [(0,)], "C")
        self.assertTrue(c.feasible)
        self.assertEqual(c.c_idx, [0])
        self.assertAlmostEqual(relaxed.design_metrics(c, [(0,)])["district_mean_total_h"][0] * 60, 1.5)

    def test_wait_percentile_is_inverted_cdf_not_interpolation(self):
        inst = synthetic_grid(1, "uniform")
        ss = hand_scenarios(inst, list(range(20)))
        p = Params(20, 1, Q=20, vmax=2, fleet_cap=2)
        model = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(30, 18))
        d = model.solve((0,), [(0,)], "Q")
        self.assertTrue(d.feasible)
        self.assertAlmostEqual(model.design_metrics(d, [(0,)])["district_p95_wait_h"][0] * 60, 18)
        tight = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(30, 17.9))
        self.assertFalse(tight.solve((0,), [(0,)], "Q").feasible)
        self.assertEqual(tight.score_design(d, [(0,)]), np.inf)

    def test_limits_apply_to_each_district_not_the_population_average(self):
        inst = synthetic_grid(2, "uniform")
        ss = hand_scenarios(inst, list(range(20)), [0] * 19 + [3])
        p = Params(6, 1, Q=1, speed=2, vmax=2, fleet_cap=3)
        labels = (0, 0, 1, 1)
        model = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(10, 10))
        self.assertFalse(model.solve(labels, districts(labels), "Q").feasible)

    def test_empty_district_has_no_service_certificate(self):
        inst = synthetic_grid(2, "uniform")
        ss = hand_scenarios(inst, [0, 1])
        model = protected.ProtectedModel(inst, ss, Params(6, 1), protected.ServiceLimits(100, 100))
        d = model.solve((0, 0, 1, 1), [(0, 1), (2, 3)], "Q")
        self.assertFalse(d.feasible)
        self.assertIn("empty", d.reason)

    def test_invalid_policy_and_batch_are_rejected(self):
        inst = synthetic_grid(1, "uniform")
        ss = hand_scenarios(inst, [0, 1])
        p = Params(6, 1)
        lim = protected.ServiceLimits(100, 100)
        model = protected.ProtectedModel(inst, ss, p, lim)
        with self.assertRaises(ValueError):
            model.solve((0,), [(0,)], "bad")
        for batch in (0, -1, 13, 1.5):
            with self.assertRaises(ValueError):
                protected.ProtectedModel(inst, ss, p, lim, batch=batch)

    def test_shared_cache_reuses_metrics_but_rejects_wrong_provenance(self):
        inst = synthetic_grid(1, "uniform")
        ss = hand_scenarios(inst, [0, 1, 2, 3])
        p = Params(6, 1, Q=2, menu_min=(2,), vmax=2, fleet_cap=2)
        store = protected.ProtectedStore()
        a = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(1, 1), store=store)
        tab = a.table((0,), "Q")
        b = protected.ProtectedModel(inst, ss, replace(p, wr=100, ell=9),
                                    protected.ServiceLimits(2, 2), store=store)
        self.assertIs(tab, b.table((0,), "Q"))
        self.assertEqual(b.solve((0,), [(0,)], "Q").provider_cost, 9)
        for other_p, other_s in ((replace(p, speed=15), ss),
                                  (replace(p, menu_min=(1, 2)), ss),
                                  (p, hand_scenarios(inst, [0, 2, 4, 6]))):
            with self.assertRaises(ValueError):
                protected.ProtectedModel(inst, other_s, other_p,
                                         protected.ServiceLimits(100, 100), store=store)

    def test_capacity_planning_constraint_keeps_five_minute_slot_infeasible(self):
        inst = synthetic_grid(1, "uniform")
        ss = hand_scenarios(inst, [0, 1, 2, 3])
        p = Params(100, 1, menu_min=(4, 5), vmax=12, fleet_cap=12)
        model = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(100, 100))
        tb = model.table((0,), "C")
        self.assertIn(0, tb.c_idx)
        self.assertNotIn(1, tb.c_idx)

    def test_solver_matches_bruteforce_and_locked_evaluator(self):
        inst = synthetic_grid(2, "uniform")
        ss = make_scenarios(inst, "pilot-design", 12, .75, 3)
        p = Params(12, 1, menu_min=(4, 8, 12), vmax=3, fleet_cap=4)
        labels = (0, 0, 1, 1)
        ds = districts(labels)
        limits = protected.ServiceLimits(30, 20)
        model = protected.ProtectedModel(inst, ss, p, limits)
        for policy in ("Q", "C", "D"):
            with self.subTest(policy=policy):
                options = []
                for district in ds:
                    feasible = feasibility_matrix(district_moments(inst, district), p)
                    options.append([(ci, v) for ci in ([-1] if policy == "Q" else range(3))
                                    for v in range(1, 4)
                                    if ci == -1 or feasible[ci, v - 1]])
                scored = []
                for pair in product(*options):
                    cs, vs = zip(*pair)
                    if sum(vs) > 4 or (policy == "C" and len(set(cs)) > 1):
                        continue
                    locked = LockedDesign("check", "P", policy, labels,
                                          [None if c < 0 else p.menu_h[c] for c in cs], list(vs))
                    ev = evaluate_locked(inst, ss, locked, p)
                    ok = all(np.mean(r.p_total) * 60 <= 30 + 1e-9 and
                             np.quantile(r.p_wait, .95, method="inverted_cdf") * 60 <= 20 + 1e-9
                             for r in ev.runs)
                    if ok:
                        scored.append((ev.metrics()["provider_total_rate"], sum(vs), tuple(cs), tuple(vs)))
                d = model.solve(labels, ds, policy)
                self.assertEqual(d.feasible, bool(scored))
                if not scored:
                    continue
                expected = min(scored)
                self.assertAlmostEqual(d.provider_cost, expected[0], places=9)
                self.assertEqual(d.fleet, expected[1])
                self.assertEqual(tuple(d.c_idx), expected[2])
                self.assertEqual(tuple(d.V), expected[3])
                self.assertAlmostEqual(model.score_design(d, ds), expected[0], places=9)
                met = model.design_metrics(d, ds)
                locked = LockedDesign("check", "P", policy, labels,
                                      [None if c < 0 else p.menu_h[c] for c in d.c_idx], d.V)
                ev = evaluate_locked(inst, ss, locked, p)
                for i, run in enumerate(ev.runs):
                    self.assertAlmostEqual(met["district_mean_total_h"][i], np.mean(run.p_total))
                    self.assertAlmostEqual(met["district_p95_wait_h"][i],
                                           np.quantile(run.p_wait, .95, method="inverted_cdf"))

    def test_fixed_design_rescoring_does_not_resize_or_change_headway(self):
        inst = synthetic_grid(1, "uniform")
        ss = hand_scenarios(inst, [0, 1])
        p = Params(6, 1, Q=2, menu_min=(2,), vmax=3, fleet_cap=3)
        model = protected.ProtectedModel(inst, ss, p, protected.ServiceLimits(10, 10))
        d = model.solve((0,), [(0,)], "Q")
        extra = replace(d, V=[3])
        self.assertEqual(model.score_design(extra, [(0,)]), 12)
        self.assertEqual(extra.V, [3])
        self.assertEqual(model.score_design(replace(d, V=[4]), [(0,)]), np.inf)


if __name__ == "__main__":
    unittest.main()
