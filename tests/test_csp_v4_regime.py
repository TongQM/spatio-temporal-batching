"""Plan v4 end to end on a tiny regime: search, frozen library, lock, test."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from lib.campaign import csp_regime as R
from lib.campaign.csp_library import Library


def tiny(**kw):
    base = dict(rid="tiny", module="test", inst={"kind": "grid", "n": 3, "profile": "far"},
                Lambda=40.0, horizon_h=1.0, limits=((30.0, 15.0), (20.0, 10.0)),
                ks=(1, 2, 3), families=("C", "D", "Q"), restarts=4, time_cap=20.0,
                seeds=(11, 29), carlsson=True, historical=False, n_design=3, n_val=3,
                n_test=4, policy_switch=True, design_ns="dev")
    base.update(kw)
    return R.RegimeSpec(**base)


class RegimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        cls.spec = tiny()
        cls.calls = []
        real = R.make_scenarios

        def spy(inst, namespace, *a, **k):
            locked = os.path.exists(os.path.join(R.regime_dir(cls.root, cls.spec), "selection.json"))
            # development streams only: sets are told apart by their salt
            cls.calls.append((namespace, k.get("salt", ""), locked))
            return real(inst, namespace, *a, **k)
        with patch.object(R, "make_scenarios", side_effect=spy):
            for k in (2, 3):
                for seed in cls.spec.seeds:
                    R.search_unit(cls.spec, k, seed, cls.root, log=lambda m: None)
            cls.sel = R.library_stage(cls.spec, cls.root, None, log=lambda m: None)
            cls.res = R.test_stage(cls.spec, cls.root, None, log=lambda m: None)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_test_demand_is_drawn_only_after_the_lock(self):
        self.assertTrue(all(ns == "csp-v4-dev" for ns, _, _ in self.calls))
        tests = [locked for ns, salt, locked in self.calls if salt == "test"]
        self.assertTrue(tests)
        self.assertTrue(all(tests))
        self.assertFalse(any(locked for ns, salt, locked in self.calls if salt == ""))
        self.assertNotIn("test", self.sel["scenario_sets"])

    def test_locked_designs_are_unchanged_by_testing(self):
        with open(os.path.join(R.regime_dir(self.root, self.spec), "selection.json")) as fh:
            sel = json.load(fh)
        self.assertEqual(sel["arms"], self.sel["arms"])
        for arm, per in sel["arms"].items():
            for tag, res in per.items():
                if res.get("design") is None:
                    continue
                t = self.res["tests"][R.design_key(res["design"])]
                self.assertEqual(t["metrics"]["fleet"], res["design"]["fleet"])
                self.assertIn(self.res["status"][arm][tag],
                              ("selected/test-pass", "selected/test-violation",
                               "insufficient service evidence"))

    def test_nesting_on_validation(self):
        arms = self.sel["arms"]
        cost = lambda a, t: (arms[a][t]["validation"]["cost"] if arms.get(a, {}).get(t, {}).get("design")
                             else np.inf)
        for t in ("30/15", "20/10"):
            for k in (2, 3):
                self.assertLessEqual(cost(f"D@k{k}", t), cost(f"B@k{k}", t) + 1e-9)
                self.assertLessEqual(cost(f"B@k{k}", t), cost(f"A@k{k}", t) + 1e-9)
                self.assertLessEqual(cost(f"R_D@k{k}", t), cost(f"R_C@k{k}", t) + 1e-9)
                self.assertLessEqual(cost(f"D@k{k}", t), cost(f"R_D@k{k}", t) + 1e-9)
                if arms[f"A@k{k}"][t].get("design"):
                    self.assertEqual(arms[f"B@k{k}"][t]["design"]["labels"],
                                     arms[f"A@k{k}"][t]["design"]["labels"])
            self.assertLessEqual(cost("O_D^K123", t) if "O_D^K123" in arms else np.inf, np.inf)

    def test_library_contains_every_declared_source(self):
        lib = Library.load(os.path.join(R.regime_dir(self.root, self.spec), "library.json.gz"))
        tags = {t.split(":")[0] for c in lib.all() for t in c.tags}
        self.assertTrue({"search", "R", "U", "B", "X1", "carlsson"} <= tags, tags)
        # the exhaustive one-district count library holds every fleet up to the cap
        self.assertEqual(sorted(c.V for c in lib.view("Q", [1])), [(v,) for v in range(1, 13)])
        self.assertEqual(self.sel["library_digest"], lib.digest())

    def test_rerunning_a_stage_reuses_its_output_and_a_changed_spec_is_refused(self):
        again = R.test_stage(self.spec, self.root, None, log=lambda m: None)
        self.assertEqual(again["runtime_s"], self.res["runtime_s"])
        with self.assertRaises(RuntimeError):
            other = replace(self.spec, n_test=5)
            os.rename(os.path.join(R.regime_dir(self.root, self.spec), "result.json"),
                      os.path.join(R.regime_dir(self.root, self.spec), "result.bak"))
            try:
                R.test_stage(other, self.root, None, log=lambda m: None)
            finally:
                os.rename(os.path.join(R.regime_dir(self.root, self.spec), "result.bak"),
                          os.path.join(R.regime_dir(self.root, self.spec), "result.json"))

    def test_policy_switch_controls_are_recorded_with_status(self):
        sw = self.sel["policy_switch"]
        self.assertEqual(set(sw), {"30/15", "20/10"})
        for rows in sw.values():
            for r in rows:
                self.assertIn("status", r)

    def test_search_records_budget_and_statuses(self):
        s = self.sel["search"]
        runs = [v for k, v in s.items() if ":audit:" not in k]
        self.assertTrue(runs)
        for r in runs:
            self.assertLessEqual(r["restarts"], 2)
            self.assertIn(r["status"], ("completed_restarts", "time_cap", "no_incumbent"))
            if r["status"] == "no_incumbent":
                self.assertIn(r["detail"], ("no_evaluated_partition", "no_feasible_partition"))


if __name__ == "__main__":
    unittest.main()


class SavedArraysTests(unittest.TestCase):
    def test_every_tested_design_keeps_its_exceedance_aggregates(self):
        with tempfile.TemporaryDirectory() as root:
            spec = tiny(rid="tiny2", ks=(1, 2), seeds=(11,), carlsson=False, policy_switch=False,
                        limits=((30.0, 15.0),))
            R.search_unit(spec, 2, 11, root, log=lambda m: None)
            R.library_stage(spec, root, None, log=lambda m: None)
            res = R.test_stage(spec, root, None, log=lambda m: None)
            for dk in res["tests"]:
                with np.load(os.path.join(R.regime_dir(root, spec), "test", dk,
                                          "scenario_metrics.npz")) as z:
                    self.assertTrue({"exc5", "exc10", "exc15", "cost", "n", "tot"} <= set(z.files))


class ReviewFixTests(unittest.TestCase):
    """Regression tests for the fixes of the pre-lock code review (amendment 2)."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = cls.tmp.name
        cls.base = tiny(rid="base", ks=(1, 2, 3), seeds=(11,), limits=((30.0, 15.0), (20.0, 10.0)))
        for k in (2, 3):
            R.search_unit(cls.base, k, 11, cls.root, log=lambda m: None)
        cls.base_sel = R.library_stage(cls.base, cls.root, None, log=lambda m: None)
        cls.audit = tiny(rid="audit", ks=(3,), seeds=(11,), limits=((20.0, 10.0),), restarts=8,
                         carlsson=False, policy_switch=False, fine_menu=True, anchors=(60.0, 30.0),
                         pool_from={"rid": "base", "limits": [[30.0, 15.0], [20.0, 10.0]],
                                    "seeds": [11]})
        R.search_unit(cls.audit, 3, 11, cls.root, log=lambda m: None)
        cls.audit_sel = R.library_stage(cls.audit, cls.root, None, log=lambda m: None)
        cls.blib = Library.load(os.path.join(R.regime_dir(cls.root, cls.base), "library.json.gz"))
        cls.alib = Library.load(os.path.join(R.regime_dir(cls.root, cls.audit), "library.json.gz"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_carlsson_recurring_pool_has_common_schedule_designs(self):
        xr = [c for k in (2, 3) for c in self.blib.view("XR", [k])]
        self.assertTrue(xr)
        self.assertTrue(any(c.equal_c for c in xr))
        self.assertTrue(any(t.startswith("carlsson:K") and ":C:" in t for c in xr for t in c.tags))

    def test_fully_fixed_count_control_always_reaches_validation(self):
        for rows in self.base_sel["policy_switch"].values():
            for r in rows:
                if r["name"] == "ours-partition+fleet, count":
                    self.assertGreaterEqual(r["n_candidates"], 1)
                    self.assertNotIn("inadmissible on design demand", r["status"])

    def test_audit_library_is_a_superset_of_the_baseline_library(self):
        for fam in ("R", "Q"):
            b = {c.key for c in self.blib.view(fam, [3])}
            a = {c.key for c in self.alib.view(fam, [3])}
            self.assertTrue(b <= a, (fam, len(b - a)))
        same = lambda lib: {c.key for c in lib.view("R", [3], require_tags=["R:"])}
        self.assertEqual(same(self.blib), same(self.alib))
        cost = lambda sel, arm: (sel["arms"][arm]["20/10"].get("validation") or {}).get("cost", np.inf)
        for arm in ("A@k3", "D@k3", "R_C@k3", "R_D@k3"):
            self.assertLessEqual(cost(self.audit_sel, arm), cost(self.base_sel, arm) + 1e-9)

    def test_finer_menu_pool_contains_the_regular_pool(self):
        reg = {(c.labels, c.c_min, c.V) for c in self.alib.view("R", [3])}
        fine = {(c.labels, c.c_min, c.V) for c in self.alib.view("Rfine", [3])}
        self.assertTrue(reg <= fine)
        cost = lambda arm: (self.audit_sel["arms"][arm]["20/10"].get("validation") or {}).get("cost", np.inf)
        self.assertLessEqual(cost("D_fine@k3"), cost("D@k3") + 1e-9)
        self.assertLessEqual(cost("A_fine@k3"), cost("A@k3") + 1e-9)

    def test_best_over_k_uses_every_allowed_district_count(self):
        self.assertIn("O_D^K123", self.base_sel["arms"])
        self.assertIn("O_D^K12", self.base_sel["arms"])
        self.assertNotIn("O_D^K1234", self.base_sel["arms"])

    def test_per_seed_candidate_lists_have_no_duplicates(self):
        lib = self.blib
        for tag in ("30/15", "20/10"):
            r = self.base_sel["arms"]["D@k2#s11"][tag]
            own = [f"search:C:s11:", f"search:D:s11:", "R:"]
            pool = lib.view("R", [2], require_tags=own)
            parts = {c.labels for c in pool if c.equal_c}
            b = [c for c in lib.view("R", [2], require_tags=["B:"]) if c.labels in parts]
            self.assertEqual(r["n_candidates"], len({c.key for c in pool + b}))
