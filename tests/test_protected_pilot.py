"""Protection must be district-specific, and selection must precede testing."""
import json
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import numpy as np

from lib.campaign.instance import synthetic_grid
from lib.campaign.scenarios import make_scenarios


class ProtectedPilotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.tmp_path = Path(self.tmp.name)

    def test_protected_scenarios_are_disjoint_from_original_campaign(self):
        inst = synthetic_grid(2)
        names = ("design", "validation", "test", "protected-design",
                 "protected-validation", "protected-test")
        sets = [make_scenarios(inst, n, 25, 1, 2) for n in names]
        assert len({s.seed for s in sets}) == 6
        assert len({s.digest for s in sets}) == 6


    def test_protection_rejects_one_bad_district_and_missing_evidence(self):
        from lib.campaign.protected import ServiceLimits
        from lib.campaign.protected_pilot import assess_protection

        lim = ServiceLimits(20, 10)
        assert assess_protection([10, 20], [5, 10], lim)["passed"]
        assert not assess_protection([10, 21], [5, 9], lim)["passed"]
        assert not assess_protection([10, 15], [5, 11], lim)["passed"]
        assert not assess_protection([10, np.nan], [5, 9], lim)["passed"]
        assert not assess_protection([], [], lim)["passed"]


    def test_small_pilot_locks_designs_and_reports_test_failures_without_reselection(self):
        tmp_path = self.tmp_path
        from lib.campaign.protected import ServiceLimits
        from lib.campaign.protected_pilot import PilotConfig, run_pilot

        cfg = PilotConfig(ks=(1,), n_design=3, n_validation=3, n_test=4,
                          horizon_h=1, menu_min=(2., 4., 8., 12.), seeds=(11,),
                          max_restarts=1, time_cap=1)
        result = run_pilot(synthetic_grid(2), 25, [ServiceLimits(60, 60)],
                           cfg, tmp_path, log=lambda _: None)
        assert result["status"] == "complete"
        assert len({s["seed"] for s in result["scenario_sets"].values()}) == 3
        cells = {c["policy"]: c for c in result["cells"]}
        assert set(cells) == {"C", "D", "Q"}
        assert cells["C"]["selected"]["V"] == cells["D"]["selected"]["V"]
        assert cells["C"]["selected"]["c_h"] == cells["D"]["selected"]["c_h"]
        for cell in cells.values():
            assert cell["validation"]["protection"]["passed"]
            assert "protection" in cell["test"]
            assert cell["test"]["metrics"]["fleet"] == sum(cell["selected"]["V"])
            assert cell["selected"]["meta"]["selection"] == "validation provider cost among service-feasible candidates"
        locked = json.loads((tmp_path / "selection.json").read_text())
        assert all("test" not in c for c in locked["cells"])
        assert (tmp_path / "result.json").exists()


    def test_infeasible_pilot_retains_explicit_no_candidate_result(self):
        tmp_path = self.tmp_path
        from lib.campaign.protected import ServiceLimits
        from lib.campaign.protected_pilot import PilotConfig, run_pilot

        cfg = PilotConfig(ks=(1,), n_design=2, n_validation=2, n_test=2,
                          horizon_h=1, menu_min=(4.,), seeds=(11,),
                          max_restarts=1, time_cap=1)
        result = run_pilot(synthetic_grid(2), 25, [ServiceLimits(.001, .001)],
                           cfg, tmp_path, log=lambda _: None)
        assert len(result["cells"]) == 3
        for c in result["cells"]:
            assert c["selected"] is None
            assert c["status"] == "no_validated_candidate"
            assert c["test"] is None

    def test_empty_test_demand_is_insufficient_without_altering_locked_fleet(self):
        from lib.campaign.protected import ServiceLimits
        from lib.campaign.protected_pilot import PilotConfig, run_pilot

        def sampled(inst, namespace, Lambda, horizon_h, n_scen):
            s = make_scenarios(inst, namespace, Lambda, horizon_h, n_scen)
            if namespace != "protected-test":
                return s
            return replace(s, t=s.t[:0], x=s.x[:0], y=s.y[:0], blk=s.blk[:0],
                           scen=s.scen[:0], pid=s.pid[:0],
                           offsets=np.zeros(n_scen + 1, dtype=np.int64), digest="empty-test")
        cfg = PilotConfig(ks=(1,), n_design=3, n_validation=3, n_test=3,
                          horizon_h=1, menu_min=(4., 8.), seeds=(11,))
        with patch("lib.campaign.protected_pilot.make_scenarios", side_effect=sampled):
            r = run_pilot(synthetic_grid(2), 25, [ServiceLimits(60, 60)],
                          cfg, self.tmp_path, log=lambda _: None)
        locked = json.loads((self.tmp_path / "selection.json").read_text())
        for before, after in zip(locked["cells"], r["cells"]):
            assert before["selected"] == after["selected"]
            assert after["status"] == "test_insufficient_evidence"
        assert "Insufficient evidence" in (self.tmp_path / "report.md").read_text()
        assert "nan" not in (self.tmp_path / "report.md").read_text()

    def test_test_service_violation_does_not_trigger_fleet_repair(self):
        from lib.campaign.protected import ServiceLimits
        from lib.campaign.protected_pilot import PilotConfig, run_pilot

        def sampled(inst, namespace, Lambda, horizon_h, n_scen):
            s = make_scenarios(inst, namespace, Lambda, horizon_h, n_scen)
            if namespace != "protected-test":
                return s
            # Controlled shifted-demand fixture creates long tours. The
            # contract under test is failure reporting, not demand realism.
            return replace(s, x=np.full_like(s.x, 1000.), y=np.full_like(s.y, 1000.),
                           digest="shifted-test")
        cfg = PilotConfig(ks=(1,), n_design=3, n_validation=3, n_test=3,
                          horizon_h=1, menu_min=(4., 8.), seeds=(11,))
        with patch("lib.campaign.protected_pilot.make_scenarios", side_effect=sampled):
            r = run_pilot(synthetic_grid(2), 25, [ServiceLimits(60, 60)],
                          cfg, self.tmp_path, log=lambda _: None)
        locked = json.loads((self.tmp_path / "selection.json").read_text())
        for before, after in zip(locked["cells"], r["cells"]):
            assert before["selected"] == after["selected"]
            assert after["status"] == "test_service_violation"
            assert not after["test"]["protection"]["passed"]
