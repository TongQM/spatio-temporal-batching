#!/usr/bin/env python3
"""Carlsson's own dispatching rule: leave when the vehicle's worth of orders is in.

His paper has no headway. Inside a region the driver runs Bertsimas and Van
Ryzin's MTP policy, collecting a batch of orders and routing a TSP tour through
it, and the time between dispatches is whatever that produces. Evaluating his
partition on OUR timetable measures his regions under our service, which is a
different claim, so the rule itself is implemented in the shared evaluator.

The batch is the vehicle, not a swept parameter: both methods get the same
seats, and his rule fills them.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from lib.baselines.base import simulate_design
from lib.baselines.carlsson import CarlssonPartition

_Q = 12.0
_SIM = dict(fleet_cost_rate=4.0, queueing=True, horizon_h=3.0, n_scenarios=4,
            crn_seed=13, chance_eps=0.05, vehicle_capacity=_Q)


def _toy(n=5):
    from baseline_comparison import make_toy_geodata
    g = make_toy_geodata(n)
    ids = g.short_geoid_list
    w = {b: (6.0 if i < n else 1.0) for i, b in enumerate(ids)}
    tot = sum(w.values())
    return g, {b: v / tot for b, v in w.items()}


def _design(geo, prob, K=4, Lambda=100.0, **kw):
    return CarlssonPartition(vehicle_capacity=_Q, chance_eps=0.05, **kw).design(
        geo, prob, {}, lambda o: 0.0, K, Lambda=Lambda, wr=1.0, wv=1.0)


class CountTriggeredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo, cls.prob = _toy()
        cls.d = _design(cls.geo, cls.prob, count_triggered=True)
        cls.r = simulate_design(cls.d, cls.geo, cls.prob, {}, lambda o: 0.0,
                                100.0, 1.0, 1.0, vehicles_per_district=1, **_SIM)

    def test_the_batch_is_the_vehicle(self):
        self.assertEqual(set(self.d.dispatch_batch_sizes.values()), {int(_Q)})

    def test_no_tour_can_overflow_the_vehicle(self):
        """The seat constraint holds by construction, which is the point."""
        for row in self.r.district_costs.values():
            n, k = row["n_users"], row["dispatches"]
            self.assertLessEqual(n / max(k, 1), _Q + 1e-9)

    def test_the_headway_is_an_output_and_the_thin_district_waits_longer(self):
        """b / lambda_i: nothing chooses it, and it responds to demand alone."""
        ids = list(self.geo.short_geoid_list)
        mass = {}
        for j, b in enumerate(ids):
            i = int(np.argmax(self.d.assignment[j]))
            if self.d.assignment[j, i] > 0:
                mass[ids[i]] = mass.get(ids[i], 0.0) + self.prob[b]
        busiest = max(mass, key=mass.get)
        thinnest = min(mass, key=mass.get)
        self.assertLess(self.d.dispatch_intervals[busiest],
                        self.d.dispatch_intervals[thinnest])
        for r, C in self.d.dispatch_intervals.items():
            self.assertAlmostEqual(C, _Q / (100.0 * mass[r]), places=6)

    def test_stability_is_reported_instead_of_a_return_time(self):
        """There is no schedule to be late for, so the check is busy time."""
        self.assertIsNotNone(self.r.fleet_requirement_met)
        for row in self.r.district_costs.values():
            self.assertIsNotNone(row["utilization"])
            self.assertGreater(row["utilization"], 0.0)
        met = all(row["utilization"] < 1.0
                  for row in self.r.district_costs.values())
        self.assertIs(self.r.fleet_requirement_met, met)

    def test_an_overloaded_district_is_flagged_unstable(self):
        d = _design(self.geo, self.prob, K=2, Lambda=400.0, count_triggered=True)
        r = simulate_design(d, self.geo, self.prob, {}, lambda o: 0.0,
                            400.0, 1.0, 1.0, vehicles_per_district=1, **_SIM)
        self.assertIs(r.fleet_requirement_met, False)
        self.assertGreater(r.avg_wait_time, self.r.avg_wait_time)

    def test_everyone_who_arrives_is_served(self):
        """Both rules are scored on the same population, including the last
        partial batch, or their costs are not comparable."""
        from lib.crn import sample_demand_scenarios
        scen = sample_demand_scenarios(self.geo, self.prob, Lambda=100.0,
                                       horizon_h=_SIM["horizon_h"],
                                       n_scenarios=_SIM["n_scenarios"],
                                       seed=_SIM["crn_seed"])
        drawn = sum(len(x) for x in scen.scenarios)
        served = sum(row["n_users"] for row in self.r.district_costs.values())
        self.assertEqual(served, drawn)

    def test_it_refuses_the_closed_form_evaluator_and_a_sized_fleet(self):
        for kw in ({"queueing": False}, {}):
            with self.assertRaises(ValueError):
                simulate_design(self.d, self.geo, self.prob, {}, lambda o: 0.0,
                                100.0, 1.0, 1.0,
                                **{**_SIM, **kw,
                                   **({"vehicles_per_district": 1}
                                      if "queueing" in kw else {})})

    def test_the_partition_is_the_one_his_cuts_produce(self):
        """Only the dispatching rule changes, never the regions."""
        clock = _design(self.geo, self.prob, T_fixed=0.5)
        np.testing.assert_allclose(clock.assignment, self.d.assignment)
        self.assertFalse(clock.dispatch_batch_sizes)


class SweepArmTests(unittest.TestCase):
    def test_the_sweep_arm_screens_stability_and_not_seats(self):
        from baseline_cloud_sweep import _PartitionKSweep
        geo, prob = _toy()
        w = _PartitionKSweep(
            CarlssonPartition, k_grid=[2, 3],
            ctor_grid={"count_triggered": [True]},
            chance_eps=0.05, vehicle_capacity=_Q, screen_capacity=None,
            sim_kwargs=dict(queueing=True, horizon_h=2.0, crn_seed=11,
                            vehicles_per_district=1),
        )
        d = w.design(geo, prob, {}, lambda o: 0.0, 2, Lambda=200.0, wr=1.0, wv=1.0)
        r = w.custom_simulate(d, geo, prob, {}, lambda o: 0.0, 200.0, 1.0, 1.0,
                              fleet_cost_rate=4.0)
        self.assertTrue(r.selection_candidates)
        for c in r.selection_candidates:
            self.assertTrue(c["seats_feasible"],
                            "a batch of q riders cannot overflow a q-seat vehicle")
            self.assertIn("return_time_feasible", c)


if __name__ == "__main__":
    unittest.main()


class WaitSplitTests(unittest.TestCase):
    """A rider's wait is time until the dispatch leaves plus time it is late.

    The timetable bounds the first at one interval and the fleet rule enforces
    the second at 1 - eps.  A count rule bounds neither, and the paper's claim
    is about exactly that, so the two parts are measured rather than argued.
    """

    @classmethod
    def setUpClass(cls):
        cls.geo, cls.prob = _toy()

    def _run(self, design, Lambda, vehicles):
        return simulate_design(design, self.geo, self.prob, {}, lambda o: 0.0,
                               Lambda, 1.0, 1.0,
                               vehicles_per_district=vehicles, **_SIM)

    def test_with_vehicles_to_spare_nobody_waits_on_a_vehicle(self):
        for d in (_design(self.geo, self.prob, count_triggered=True),
                  _design(self.geo, self.prob, T_fixed=0.5)):
            r = self._run(d, 100.0, 50)
            for row in r.district_costs.values():
                self.assertAlmostEqual(row["wait_vehicle_h"], 0.0, places=9)
                self.assertAlmostEqual(row["wait_vehicle_max_h"], 0.0, places=9)

    def test_one_vehicle_makes_riders_wait_on_it(self):
        d = _design(self.geo, self.prob, count_triggered=True, Lambda=200.0)
        r = self._run(d, 200.0, 1)
        self.assertGreater(max(row["wait_vehicle_h"]
                               for row in r.district_costs.values()), 0.0)

    def test_the_vehicle_part_never_exceeds_the_whole_wait(self):
        d = _design(self.geo, self.prob, count_triggered=True)
        r = self._run(d, 100.0, 1)
        for row in r.district_costs.values():
            self.assertLessEqual(row["wait_vehicle_h"], row["wait_h"] + 1e-9)
            self.assertLessEqual(row["wait_vehicle_max_h"], row["wait_max_h"] + 1e-9)

    def test_a_timetable_that_is_kept_bounds_the_wait_at_one_interval(self):
        """With the vehicle always back, the clock rule's promise is exact."""
        d = _design(self.geo, self.prob, T_fixed=0.5)
        r = self._run(d, 100.0, 50)
        for row in r.district_costs.values():
            self.assertLessEqual(row["wait_max_h"], 0.5 + 1e-9)


class NamingTests(unittest.TestCase):
    """Only the faithful arm may carry his name.

    The four-city numbers we have quoted were produced by an arm that sized its
    fleet from realised tours (up to 10 vehicles across 4 districts) and
    dispatched on OUR clock.  Neither is his method, and both were reported
    under his name, so the name is now pinned to the arm that runs his rule.
    """

    def _args(self, services=None):
        import baseline_cloud_sweep as m
        import sys as _sys
        argv = _sys.argv
        try:
            _sys.argv = ["baseline_cloud_sweep.py"] + (
                ["--services", *services] if services else [])
            return m._parse_args()
        finally:
            _sys.argv = argv

    def _specs(self, services=("sp_lit_per", "sp_lit_count")):
        import baseline_cloud_sweep as m
        args = self._args(list(services))
        return m._build_regime_specs(args), args

    def test_his_name_belongs_to_his_dispatching_rule(self):
        specs, _ = self._specs()
        named = [k for k, v in specs.items()
                 if v["display_name"] == "Spatial-only (Carlsson)"]
        self.assertEqual(named, ["sp_lit_count"],
                         "his name must sit on exactly the count-triggered arm")

    def test_that_arm_runs_one_vehicle_and_his_trigger(self):
        specs, args = self._specs()
        w = specs["sp_lit_count"]["make_method"](specs["sp_lit_count"]["settings"][0])
        self.assertEqual(w.sim_kwargs.get("vehicles_per_district"), 1)
        self.assertEqual(w.ctor_grid.get("count_triggered"), [True])
        self.assertIsNone(w.screen_capacity,
                          "a batch of q riders cannot overflow a q-seat vehicle")

    def test_the_surviving_control_is_labelled_as_one(self):
        """One control earns its place: his partition with our schedule, which
        is what separates his regions from his dispatching rule.  The
        shared-timetable arm had no job left once the feasibility result it
        produced turned out to be an artifact of that timetable."""
        specs, _ = self._specs()
        self.assertIn("our", specs["sp_lit_per"]["display_name"].lower())
        with self.assertRaises(SystemExit):
            self._specs(services=("sp_lit",))

    def test_the_default_run_compares_against_his_method(self):
        import baseline_cloud_sweep as m
        specs = m._build_regime_specs(self._args())
        self.assertIn("sp_lit_count", specs,
                      "a default run must include the faithful arm")
        self.assertNotIn("sp_lit", specs,
                         "the clock control should be opt-in, not the default "
                         "comparator")
