"""Plan v4 (cost with service protection): solver, library and selection rules."""
from __future__ import annotations

import itertools
import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np

from lib.campaign.csp import (PENALTY, CSPModel, ServiceLimits, allowed, csp_arrays,
                              csp_metrics, passes, _eligibility_waits)
from lib.campaign.csp_library import (Cand, Library, _map_locked, build_historical_index,
                                      historical_for, select, u_library)
from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.instance import synthetic_grid
from lib.campaign.model import Params, feasibility_matrix, district_moments
from lib.campaign.partition import districts, enumerate_connected_partitions
from lib.campaign.protected import ProtectedModel, ProtectedStore
from lib.campaign.scenarios import (INSPECTED_NAMESPACES, NAMESPACES, demand_key,
                                    make_scenarios, scenario_seed)
from lib.campaign.search import budgeted_search


def _w(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh)


def small(Lambda=12.0, n_scen=3, H=0.75, menu=(4.0, 8.0, 12.0), vmax=3, cap=4, n=2):
    inst = synthetic_grid(n, "uniform")
    ss = make_scenarios(inst, "csp-v4-dev", Lambda, H, n_scen)
    P = Params(Lambda, 1.0, menu_min=menu, vmax=vmax, fleet_cap=cap)
    return inst, ss, P


def brute(inst, ss, P, labels, policy, limits, batch=None):
    """Independent enumeration through the locked-design evaluator."""
    ds = districts(labels)
    opts = []
    for d in ds:
        feas = feasibility_matrix(district_moments(inst, d), P)
        cs = [-1] if policy == "Q" else range(len(P.menu_min))
        opts.append([(ci, v) for ci in cs for v in range(1, P.vmax + 1)
                     if ci == -1 or feas[ci, v - 1]])
    out = []
    for pair in itertools.product(*opts):
        cs, vs = zip(*pair)
        if sum(vs) > P.fleet_cap or (policy == "C" and len(set(cs)) > 1):
            continue
        ld = LockedDesign("b", "t", policy, tuple(labels),
                          [None if c < 0 else P.menu_h[c] for c in cs], list(vs), batch=batch)
        ev = evaluate_locked(inst, ss, ld, P)
        ok = all(r.p_total.size and np.mean(r.p_total) * 60 <= limits.mean_total_min + 1e-9 and
                 np.quantile(r.p_wait, .95, method="inverted_cdf") * 60 <= limits.p95_wait_min + 1e-9
                 for r in ev.runs)
        if ok:
            out.append((ev.metrics()["provider_total_rate"], sum(vs), tuple(cs), tuple(vs)))
    return sorted(out)


class SolverTests(unittest.TestCase):
    def test_top_designs_match_bruteforce_for_every_policy(self):
        inst, ss, P = small()
        m = CSPModel(inst, ss, P)
        labels = (0, 0, 1, 1)
        for policy in ("Q", "C", "D"):
            for lim in (ServiceLimits(30, 20), ServiceLimits(20, 10), ServiceLimits(60, 60)):
                with self.subTest(policy=policy, lim=lim):
                    ref = brute(inst, ss, P, labels, policy, lim)
                    got, fail = m.solve_top(labels, policy, lim, 5)
                    self.assertEqual(bool(got), bool(ref))
                    if not ref:
                        self.assertIsNotNone(fail)
                        continue
                    # same five lowest costs, and the first is the declared tie winner
                    self.assertEqual(len(got), min(5, len(ref)))
                    for g, r in zip(got, ref[:5]):
                        self.assertAlmostEqual(g.cost, r[0], places=9)
                    self.assertEqual((got[0].fleet, tuple(got[0].c_idx), tuple(got[0].V)), ref[0][1:])

    def test_best_design_equals_the_pilot_solver(self):
        inst = synthetic_grid(3, "far")
        ss = make_scenarios(inst, "csp-v4-dev", 40.0, 2.0, 4)
        P = Params(40.0, 1.0, menu_min=tuple(float(x) for x in range(2, 31, 2)), vmax=6, fleet_cap=9)
        m = CSPModel(inst, ss, P)
        rng = np.random.default_rng(3)
        parts = enumerate_connected_partitions(9, inst.neighbors, 2)
        for lab in [parts[i] for i in rng.choice(len(parts), 6, replace=False)]:
            for pol in ("Q", "C", "D"):
                for lim in (ServiceLimits(20, 10), ServiceLimits(30, 15)):
                    pm = ProtectedModel(inst, ss, P, lim)
                    old = pm.solve(lab, districts(lab), pol)
                    new, _ = m.solve_top(lab, pol, lim, 1)
                    self.assertEqual(old.feasible, bool(new))
                    if new:
                        self.assertAlmostEqual(old.provider_cost, new[0].cost, places=9)
                        self.assertEqual(tuple(old.V), tuple(new[0].V))
                        self.assertEqual(tuple(old.c_idx), tuple(new[0].c_idx))

    def test_eligibility_wait_bounds_every_simulated_wait(self):
        inst, ss, P = small(Lambda=30.0, n_scen=4, H=2.0, menu=(3.0, 7.0, 13.0), vmax=4)
        m = CSPModel(inst, ss, P)
        dd = m.data(tuple(range(4)))
        for ci, c in enumerate(P.menu_h):
            tr = dd.recurring(float(c))
            e = _eligibility_waits(dd.t, float(c))
            for v in range(1, 5):
                run = dd.run(tr, v)
                self.assertTrue(np.all(run.p_wait >= e - 1e-12))

    def test_pruned_tables_give_identical_solutions_up_to_the_bound(self):
        inst = synthetic_grid(3, "uniform")
        ss = make_scenarios(inst, "csp-v4-dev", 25.0, 3.0, 4)
        P = Params(25.0, 1.0, menu_min=tuple(float(x) for x in range(1, 61)), vmax=8, fleet_cap=12)
        full = CSPModel(inst, ss, P)
        pruned = CSPModel(inst, ss, P, prune_wait_min=15.0)
        for lab in enumerate_connected_partitions(9, inst.neighbors, 2)[:12]:
            for pol in ("C", "D"):
                for lim in (ServiceLimits(15, 5), ServiceLimits(20, 10), ServiceLimits(30, 15),
                            ServiceLimits(27, 13.5)):
                    a, _ = full.solve_top(lab, pol, lim, 5)
                    b, _ = pruned.solve_top(lab, pol, lim, 5)
                    self.assertEqual([(d.cost, d.c_idx, d.V) for d in a],
                                     [(d.cost, d.c_idx, d.V) for d in b])
        tb = pruned.table(tuple(range(9)), "D")
        self.assertGreater(tb.n_pruned, 0)
        self.assertTrue(np.all(np.asarray(P.menu_min)[tb.c_idx] <= 30))

    def test_search_score_orders_feasible_below_every_infeasible_partition(self):
        inst = synthetic_grid(3, "uniform")
        ss = make_scenarios(inst, "csp-v4-dev", 60.0, 2.0, 3)
        P = Params(60.0, 1.0, menu_min=tuple(float(x) for x in range(1, 31)), vmax=6, fleet_cap=8)
        m = CSPModel(inst, ss, P, prune_wait_min=15.0)
        lim = ServiceLimits(15, 5)
        feas, infeas = [], []
        for lab in enumerate_connected_partitions(9, inst.neighbors, 3):
            s, (d, _, fail) = m.search_score(lab, "D", lim)
            (feas if d is not None else infeas).append(s)
            if d is None:
                self.assertGreaterEqual(s, PENALTY)
                self.assertIsNotNone(fail.reason)
        if feas and infeas:
            self.assertLess(max(feas), min(infeas))

    def test_fixed_fleet_timing_matches_enumeration(self):
        inst, ss, P = small(Lambda=20.0, n_scen=3, H=1.0, menu=(3.0, 6.0, 9.0, 12.0), vmax=4, cap=8)
        m = CSPModel(inst, ss, P)
        labels = (0, 0, 1, 1)
        lim = ServiceLimits(30, 15)
        for pol in ("C", "D", "Q"):
            for V in ((1, 1), (2, 3), (4, 4)):
                d, fail = m.solve_fixed_fleet(labels, pol, V, lim)
                ref = [r for r in brute(inst, ss, P, labels, pol, lim) if r[3] == V]
                with self.subTest(pol=pol, V=V):
                    self.assertEqual(d is not None, bool(ref))
                    if ref:
                        self.assertAlmostEqual(d.cost, min(ref)[0], places=9)

    def test_rescoring_matches_the_locked_evaluator_and_checks_the_domain(self):
        inst, ss, P = small(Lambda=20.0, n_scen=3, H=1.0, menu=(3.0, 6.0, 9.0), vmax=4, cap=6)
        m = CSPModel(inst, ss, P)
        designs = [((0, 0, 1, 1), "D", (1, 2), (2, 2)), ((0, 0, 0, 0), "Q", (-1,), (3,)),
                   ((0, 1, 0, 1), "C", (0, 0), (3, 3))]
        scores = m.score_designs(designs)
        for (lab, pol, cs, V), s in zip(designs, scores):
            if s["domain"]:
                continue
            ld = LockedDesign("x", "t", pol, lab, [None if c < 0 else P.menu_h[c] for c in cs], list(V))
            ev = evaluate_locked(inst, ss, ld, P)
            self.assertAlmostEqual(s["cost"], ev.metrics()["provider_total_rate"], places=9)
            for i, r in enumerate(ev.runs):
                self.assertAlmostEqual(s["mean_total_h"][i], float(np.mean(r.p_total)))
                self.assertAlmostEqual(s["p95_wait_h"][i],
                                       float(np.quantile(r.p_wait, .95, method="inverted_cdf")))
        bad = m.score_designs([((0, 0, 1, 1), "D", (0, 0), (4, 4)),     # above the cap
                               ((0, 0, 1, 1), "C", (0, 1), (1, 1)),     # unequal C
                               ((0, 0, 1, 1), "D", (5, 0), (1, 1)),     # off the menu
                               ((0, 1, 1, 0), "D", (0, 0), (1, 1))])    # disconnected
        self.assertTrue(all(b["domain"] for b in bad))

    def test_exceedance_share_is_equivalent_to_the_p95_screen(self):
        rng = np.random.default_rng(1)
        for _ in range(200):
            w = np.round(rng.gamma(2.0, 4.0, size=rng.integers(1, 60)), 1)
            for tau in (5.0, 10.0, 15.0):
                p95 = float(np.quantile(w, .95, method="inverted_cdf"))
                share = float(np.mean(w > tau + 1e-9))
                self.assertEqual(p95 <= tau + 1e-9, share <= 0.05)


class MetricsTests(unittest.TestCase):
    def test_v4_metrics_blocks_records_and_tour_cycle(self):
        inst, ss, P = small(Lambda=30.0, n_scen=3, H=1.0, menu=(5.0, 10.0), vmax=3, cap=6)
        inst = inst.with_odd(np.array([0, 1, 0, 0]), 0.5, "t")
        ld = LockedDesign("x", "t", "D", (0, 0, 1, 1), [5 / 60, 10 / 60], [1, 2])
        ev = evaluate_locked(inst, ss, ld, P)
        met = csp_metrics(ev)
        self.assertEqual(sum(b["n"] for b in met["blocks"]), met["n_pax"])
        for i, (r, d) in enumerate(zip(ev.runs, met["districts"])):
            cyc = ld.c_h[i] * ld.V[i]
            self.assertAlmostEqual(d["tour_cycle_exceed_frac"], float(np.mean(r.trips.b_hours > cyc + 1e-12)))
            self.assertEqual(d["p95_wait_min"] <= 10 + 1e-9, d["exceed"]["10"] <= 0.05)
        self.assertAlmostEqual(met["provider_total_rate"],
                               met["fleet_cost_rate"] + met["route"]["distance_cost_rate"] +
                               met["route"]["odd_cost_rate"], places=9)
        pr = ev.passenger_records()
        self.assertTrue(np.array_equal(np.sort(pr["block"]), np.sort(ss.blk)))
        dr = ev.dispatch_records()
        F = np.array(ev.F)[dr["district"]]
        self.assertTrue(np.allclose(dr["cost"], dr["km"] + F))
        arr = csp_arrays(ev)
        self.assertEqual(arr["exc10"].shape, (2, ss.n_scen))
        tot = sum(np.sum(r.p_wait * 60 > 10 + 1e-9) for r in ev.runs)
        self.assertEqual(arr["exc10"].sum(), tot)


class LibraryTests(unittest.TestCase):
    def _lib(self):
        lib = Library()
        lib.add("R", (0, 0, 1, 1), (10.0, 10.0), (2, 2), "search:C:s11:20/10:ordinary:pass1")
        lib.add("R", (0, 0, 1, 1), (8.0, 12.0), (2, 2), "search:D:s11:20/10:ordinary:pass1")
        lib.add("R", (0, 1, 0, 1), (9.0, 9.0), (2, 3), "search:D:s29:20/10:ordinary:pass1")
        lib.add("R", (0, 0, 0, 0), (6.0,), (4,), "U")
        lib.add("R", (0, 1, 1, 1), (7.0, 7.0), (2, 2), "historical:x@L25")
        lib.add("Q", (0, 0, 0, 0), (None,), (6,), "U")
        lib.add("Q", (0, 0, 0, 0), (None,), (7,), "historical:pilot@L100")
        return lib

    def test_views_implement_the_declared_transfers(self):
        lib = self._lib()
        C = lib.view("R", [2], equal_c=True)
        D = lib.view("R", [2])
        self.assertTrue({c.key for c in C} <= {c.key for c in D})
        # a D-search design with equal intervals is a C candidate (plan 6.2.5)
        self.assertIn((("R"), (0, 1, 0, 1), (9.0, 9.0), (2, 3)), {c.key for c in C})
        both = lib.view("R", [1, 2])
        self.assertEqual(len(both), len(D) + 1)
        nohist = lib.view("R", [2], exclude_historical_only=True)
        self.assertNotIn((0, 1, 1, 1), {c.labels for c in nohist})
        seed = lib.view("R", [2], require_tags=["search:C:s11:", "search:D:s11:"])
        self.assertEqual({c.labels for c in seed}, {(0, 0, 1, 1)})

    def test_selection_rule_and_ties(self):
        lib = self._lib()
        L = ServiceLimits(20, 10)
        ok = {"domain": "", "insufficient": False, "mean_total_h": [0.2, 0.2],
              "p95_wait_h": [0.1, 0.1], "n": [5, 5]}
        cands = lib.view("R", [2])
        scores = {c.key: dict(ok, cost=100.0) for c in cands}
        scores[cands[0].key]["cost"] = 100.0 + 5e-10          # tied within 1e-9
        res = select(cands, scores, L)
        self.assertEqual(res["status"], "selected")
        self.assertEqual(res["winner"].fleet, 4)                # smaller fleet wins the tie
        # a district above the p95 limit, or an empty district, is inadmissible
        scores = {c.key: dict(ok, cost=1.0 + i) for i, c in enumerate(cands)}
        scores[cands[0].key]["p95_wait_h"] = [0.1, 10.5 / 60]
        scores[cands[1].key]["insufficient"] = True
        res = select(cands, scores, L)
        self.assertEqual(res["winner"].key, cands[2].key)
        self.assertEqual(res["rejected"], {"domain": 0, "insufficient": 1, "service": 1})
        # equality with the limit is admissible
        scores[cands[2].key]["p95_wait_h"] = [10 / 60, 10 / 60]
        self.assertEqual(select(cands, scores, L)["winner"].key, cands[2].key)

    def test_design_gate_at_one_pair_does_not_veto_validation_at_another(self):
        """The pilot's six-vehicle count case: generated at a looser pair only."""
        lib = Library()
        six = lib.add("Q", (0,) * 4, (None,), (6,), "search:Q:s11:20/15:ordinary:pass1")
        seven = lib.add("Q", (0,) * 4, (None,), (7,), "search:Q:s11:20/10:ordinary:pass1")
        base = {"domain": "", "insufficient": False, "mean_total_h": [0.3], "n": [100]}
        scores = {six.key: dict(base, cost=175.7, p95_wait_h=[9.16 / 60]),
                  seven.key: dict(base, cost=179.7, p95_wait_h=[7.8 / 60])}
        res = select(lib.view("Q", [1]), scores, ServiceLimits(20, 10))
        self.assertEqual(res["winner"].V, (6,))

    def test_u_library_is_exhaustive(self):
        inst, ss, P = small(Lambda=20.0, menu=tuple(float(x) for x in range(1, 41)), vmax=6, cap=5)
        m = CSPModel(inst, ss, P)
        rows = u_library(m, "R")
        vmin = m.m.curves(tuple(range(4))).v
        want = {(float(P.menu_min[ci]), v) for ci in range(len(P.menu_min)) if np.isfinite(vmin[ci])
                for v in range(int(vmin[ci]), 6)}
        self.assertEqual({(c[0], V[0]) for _, c, V in rows}, want)
        self.assertEqual([V for _, _, V in u_library(m, "Q")], [(v,) for v in range(1, 6)])

    def test_every_a_design_is_in_its_own_b_library(self):
        lib = self._lib()
        for c in lib.view("R", [2], equal_c=True):
            self.assertIn(c.key, {x.key for x in lib.view("R", [2], partition=c.labels)})

    def test_nesting_of_validation_costs(self):
        rng = np.random.default_rng(0)
        lib = Library()
        for i in range(60):
            k = int(rng.integers(1, 4))
            lab = tuple(sorted(rng.integers(0, k, size=6).tolist()))
            lab = tuple(range(k)) + lab[k:] if len(set(lab)) < k else lab
            from lib.campaign.partition import canonical
            lab = canonical(lab)
            k = max(lab) + 1
            c = rng.choice([5.0, 10.0, 15.0], size=k)
            if rng.random() < .4:
                c[:] = c[0]
            lib.add("R", lab, tuple(c), tuple(rng.integers(1, 4, size=k)), f"t{i}")
        L = ServiceLimits(20, 10)
        scores = {c.key: {"domain": "", "insufficient": False, "cost": float(rng.uniform(50, 100)),
                          "mean_total_h": [0.1] * c.k,
                          "p95_wait_h": [float(rng.uniform(5, 12)) / 60] * c.k} for c in lib.all()}
        cost = lambda r: scores[r["winner"].key]["cost"] if r.get("winner") else np.inf
        for k in (2, 3):
            A = select(lib.view("R", [k], equal_c=True), scores, L)
            D = select(lib.view("R", [k]), scores, L)
            self.assertLessEqual(cost(D), cost(A))
            if A.get("winner"):
                B = select(lib.view("R", [k], partition=A["winner"].labels), scores, L)
                self.assertLessEqual(cost(B), cost(A))
                self.assertLessEqual(cost(D), cost(B))
        best = select(lib.view("R", [1, 2, 3]), scores, L)
        for k in (1, 2, 3):
            self.assertLessEqual(cost(best), cost(select(lib.view("R", [k]), scores, L)))

    def test_library_roundtrip_and_digest(self):
        lib = self._lib()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "lib.json.gz")
            lib.save(p)
            back = Library.load(p)
        self.assertEqual(back.digest(), lib.digest())
        self.assertEqual({c.key: c.tags for c in back.all()}, {c.key: c.tags for c in lib.all()})


class HistoricalTests(unittest.TestCase):
    def test_historical_index_maps_designs_and_filters_geometry(self):
        with tempfile.TemporaryDirectory() as root:
            v32 = os.path.join(root, "results", "three_points", "v32")
            cell = os.path.join(v32, "cells", "g__L25__wr1__k2")
            for track, arm, d in (("M", "A", {"policy": "C", "labels": [0, 0, 1, 1],
                                               "c_h": [0.25, 0.25], "V": [2, 2]}),
                                  ("E", "OQ", {"policy": "Q", "labels": [0, 0, 1, 1],
                                               "c_h": [None, None], "V": [1, 1], "batch": 12}),
                                  ("E", "odd", {"policy": "Q", "labels": [0, 0, 1, 1],
                                                "c_h": [None, None], "V": [1, 1], "batch": 5})):
                p = os.path.join(cell, track, "locked", arm)
                os.makedirs(p)
                _w(os.path.join(p, "design.json"), d)
            _w(os.path.join(cell, "cell.json"),
               {"instance": {"geometry_hash": "abc", "name": "g"}, "Lambda": 25.0})
            _w(os.path.join(v32, "manifest.json"), {})
            pilot = os.path.join(root, "results", "csp", "pilot", "g_L25")
            os.makedirs(os.path.join(pilot, "cells", "c1"))
            _w(os.path.join(pilot, "manifest.json"),
               {"instance": {"geometry_hash": "abc", "name": "g"}, "Lambda": 25.0})
            _w(os.path.join(pilot, "cells", "c1", "candidates.json"),
               [{"design": {"policy": "D", "labels": [0, 1, 1, 1], "c_h": [0.1, 0.2],
                            "V": [1, 2], "arm": "x"}}])
            idx = build_historical_index(root, ["results/three_points/v32", "results/csp/pilot"])
        fams = sorted((d["family"], tuple(d["V"])) for d in idx["designs"])
        self.assertEqual(fams, [("Q", (1, 1)), ("R", (1, 2)), ("R", (2, 2))])
        self.assertEqual(len(idx["skipped"]), 1)
        self.assertEqual(len(idx["files"]), 4)
        rows = historical_for(idx, "abc", 4, 25.0)
        self.assertEqual(len(rows), 3)
        self.assertEqual(historical_for(idx, "zzz", 4), [])
        c = [d for d in rows if d["track"] == "M"][0]
        self.assertEqual(c["c_min"], [15.0, 15.0])


class ScenarioTests(unittest.TestCase):
    def test_v4_streams_are_disjoint_from_every_inspected_stream(self):
        for inst in (synthetic_grid(5, "uniform"), synthetic_grid(5, "far")):
            dk = demand_key(inst)
            for L in (25.0, 50.0, 100.0):
                for H in (6.0, 24.0):
                    new = {scenario_seed(ns, dk, L, H) for ns in NAMESPACES
                           if ns.startswith("csp-v4")}
                    old = {scenario_seed(ns, dk, L, H) for ns in INSPECTED_NAMESPACES}
                    self.assertEqual(len(new), 5)
                    self.assertFalse(new & old)
        self.assertNotEqual(scenario_seed("csp-v4-inference", "d", 25, 6, "1"),
                            scenario_seed("csp-v4-inference", "d", 25, 6, "2"))

    def test_seed_key_couples_counts_and_times_of_two_demand_maps(self):
        a = synthetic_grid(3, "uniform")
        b = synthetic_grid(3, "far")
        sa = make_scenarios(a, "csp-v4-dev", 30.0, 2.0, 5)
        sb = make_scenarios(b, "csp-v4-dev", 30.0, 2.0, 5, seed_key=demand_key(a))
        sc = make_scenarios(b, "csp-v4-dev", 30.0, 2.0, 5)
        self.assertTrue(np.array_equal(sa.offsets, sb.offsets))
        self.assertTrue(np.array_equal(sa.t, sb.t))
        self.assertFalse(np.array_equal(sa.blk, sb.blk))
        self.assertNotEqual(sb.seed, sc.seed)

    def test_depot_change_keeps_the_same_passengers(self):
        a = synthetic_grid(5, "uniform", "sw")
        b = synthetic_grid(5, "uniform", "center")
        sa = make_scenarios(a, "csp-v4-dev", 25.0, 1.0, 3)
        sb = make_scenarios(b, "csp-v4-dev", 25.0, 1.0, 3)
        self.assertEqual(sa.digest, sb.digest)


class SearchTests(unittest.TestCase):
    def test_penalty_scores_guide_descent_but_never_become_incumbents(self):
        inst = synthetic_grid(3, "uniform")
        target = (0, 0, 0, 1, 1, 1, 2, 2, 2)

        def f(lab):
            miss = sum(a != b for a, b in zip(lab, target))
            return (float(miss) if miss <= 2 else PENALTY + miss), None
        res = budgeted_search(f, 9, inst.neighbors, 3, np.random.default_rng(0),
                              max_restarts=20, time_cap=30, feasible_below=PENALTY)
        self.assertIsNotNone(res.best)
        self.assertLess(res.best.score, PENALTY)
        self.assertTrue(all(c.score < PENALTY for c in res.top))
        res = budgeted_search(lambda lab: (PENALTY + 1, None), 9, inst.neighbors, 3,
                              np.random.default_rng(0), max_restarts=3, time_cap=30,
                              feasible_below=PENALTY)
        self.assertEqual((res.status, res.detail), ("no_incumbent", "no_feasible_partition"))
        res = budgeted_search(lambda lab: (1.0, None), 9, inst.neighbors, 3,
                              np.random.default_rng(0), max_restarts=3, time_cap=0.0)
        self.assertEqual(res.detail, "no_evaluated_partition")


if __name__ == "__main__":
    unittest.main()
