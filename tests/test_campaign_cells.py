#!/usr/bin/env python3
"""A whole work unit on the 3x3 grid: arms, nesting, selection data, saved layout."""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.campaign.cells import Config, run_unit
from lib.campaign.instance import synthetic_grid

TOL = 1e-9


def _load(path):
    with open(path) as fh:
        return json.load(fh)


class WorkUnitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = tempfile.mkdtemp(prefix="tp_unit_")
        cls.cfg = Config(design_ns="pilot-design", cal_ns="pilot", val_ns="pilot-validation",
                         test_ns="pilot-eval", n_design=4, n_val=4, n_test=4, n_cal=4,
                         time_cap=10.0, max_restarts=20,
                         menu_min=tuple(float(x) for x in range(2, 121, 2)))
        cls.inst = synthetic_grid(3, "far")
        for k in (1, 2):
            run_unit(cls.inst, 60.0, k, [1.0, 10.0], cls.cfg, cls.out, log=lambda m: None)
        cls.cell = lambda self, wr, k: _load(os.path.join(
            self.out, "cells", f"{self.inst.name}__L60__wr{wr:g}__k{k}", "cell.json"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def test_every_arm_is_locked_and_tested(self):
        c = self.cell(10.0, 2)
        for arm in ("A", "B", "D", "RC_M", "RD_M", "A+cal", "OQ", "OC_E", "OD_E", "RQ",
                    "RC_E", "RD_E", "OQ_S", "OC_S", "OD_S", "RQ_S", "RC_S", "RD_S"):
            self.assertIn(arm, c["test"], arm)
        c1 = self.cell(10.0, 1)
        for arm in ("UQ", "UC_E", "UQ_S", "UC_S", "A", "D"):
            self.assertIn(arm, c1["test"], arm)

    def test_track_m_nesting_and_exactness(self):
        for wr in (1.0, 10.0):
            M = self.cell(wr, 2)["M"]
            self.assertGreaterEqual(M["A"]["J"], M["B"]["J"] - TOL)
            self.assertGreaterEqual(M["B"]["J"], M["D"]["J"] - TOL)
            self.assertAlmostEqual(M["A"]["J"], M["exact"]["A"]["J"], places=9)
            self.assertAlmostEqual(M["D"]["J"], M["exact"]["D"]["J"], places=9)
            self.assertLessEqual(M["D"]["J"], M["RD_M"]["J"] + TOL)
            self.assertLessEqual(M["A"]["J"], M["RC_M"]["J"] + TOL)

    def test_optimized_arms_never_lose_to_restricted_ones_on_the_design_score(self):
        E = self.cell(10.0, 2)["E"]
        best = lambda arm: min(r["design_J_hat"] for r in E[arm]["shortlist"])
        self.assertLessEqual(best("OD_E"), best("OC_E") + TOL)
        self.assertLessEqual(best("OD_E"), best("RD_E") + TOL)
        self.assertLessEqual(best("OQ"), best("RQ") + TOL)

    def test_validation_winners_respect_nesting(self):
        """Restricted designs are in the richer arm's validation list, so the
        richer arm never scores worse on validation than a restricted one."""
        for wr in (1.0, 10.0):
            c = self.cell(wr, 2)
            for tr, pairs in (("E", (("OD_E", "OC_E"), ("OD_E", "RD_E"), ("OC_E", "RC_E"), ("OQ", "RQ"))),
                              ("S", (("OD_S", "OC_S"), ("OD_S", "RD_S"), ("OC_S", "RC_S"), ("OQ_S", "RQ_S")))):
                T = c[tr]
                for rich, poor in pairs:
                    if "val_J_hat" in T.get(rich, {}) and "val_J_hat" in T.get(poor, {}):
                        self.assertLessEqual(T[rich]["val_J_hat"], T[poor]["val_J_hat"] + TOL,
                                             f"{tr} w{wr}: {rich} vs {poor}")

    def test_one_district_common_and_differentiated_coincide(self):
        c1 = self.cell(1.0, 1)
        self.assertAlmostEqual(c1["M"]["A"]["J"], c1["M"]["D"]["J"], places=9)

    def test_selection_never_reads_test_scenarios(self):
        c = self.cell(10.0, 2)
        sets = c["scenario_sets"]
        self.assertEqual(len({sets[n]["seed"] for n in sets}), 4)
        self.assertEqual(sets["test"]["namespace"], "pilot-eval")
        for arm in ("OQ", "OD_E"):
            d = _load(os.path.join(self.out, "cells", c["cell_id"], "E", "locked",
                                   arm, "design.json"))
            self.assertIn("validation", d["meta"]["selection"])

    def test_saved_layout(self):
        c = self.cell(10.0, 2)
        base = os.path.join(self.out, "cells", c["cell_id"])
        for f in ("status.json", "cell.json", "M/11/A/search_history.jsonl",
                  "E/29/OQ/search_history.jsonl", "E/locked/OD_E/passengers.npz",
                  "E/locked/OD_E/dispatches.npz", "E/locked/OD_E/scenario_metrics.npz",
                  "S/locked/OD_S/test_metrics.json"):
            self.assertTrue(os.path.exists(os.path.join(base, f)), f)
        pax = np.load(os.path.join(base, "E/locked/OD_E/passengers.npz"))
        # "block" (the rider's original block) was added for plan v4 section 9.2
        self.assertEqual(set(pax.files), {"scen", "pid", "block", "district", "arrival", "board",
                                          "complete", "wait", "ride", "walk", "total",
                                          "vehicle_delay", "deferred"})

    def test_two_phase_run_equals_one_phase(self):
        out2 = tempfile.mkdtemp(prefix="tp_unit2_")
        try:
            for seed in self.cfg.seeds:
                run_unit(self.inst, 60.0, 2, [10.0], self.cfg, out2, log=lambda m: None,
                         seeds=[seed], phase="search")
            self.assertFalse(os.path.exists(os.path.join(
                out2, "cells", f"{self.inst.name}__L60__wr10__k2", "status.json")))
            run_unit(self.inst, 60.0, 2, [10.0], self.cfg, out2, log=lambda m: None)
            a = self.cell(10.0, 2)
            b = _load(os.path.join(out2, "cells", f"{self.inst.name}__L60__wr10__k2", "cell.json"))
            self.assertAlmostEqual(a["M"]["D"]["J"], b["M"]["D"]["J"], places=12)
            self.assertEqual(sorted(a["test"]), sorted(b["test"]))
        finally:
            shutil.rmtree(out2, ignore_errors=True)

    def test_rerun_skips_finished_cells(self):
        msgs = []
        run_unit(self.inst, 60.0, 2, [1.0], self.cfg, self.out, log=msgs.append)
        self.assertTrue(any(m.startswith("skip") for m in msgs))


if __name__ == "__main__":
    unittest.main()
