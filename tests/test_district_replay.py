"""district_replay must reproduce simulate_batched rider by rider."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from lib.district_replay import combine, fleet_without_delay, replay, run_district  # noqa: E402
from lib.sim_metrics import simulate_batched  # noqa: E402


class _Scen:
    def __init__(self, rng, n_days, n_blocks, rate, H):
        self.horizon_h = H
        self.scenarios, self.block_of, self.times = [], [], []
        for _ in range(n_days):
            n = rng.poisson(rate * H)
            self.times.append(np.sort(rng.uniform(0, H, n)))
            self.block_of.append(rng.integers(0, n_blocks, n))
            self.scenarios.append(rng.uniform(-3, 3, (n, 2)))

    def __len__(self):
        return len(self.scenarios)


class TestReplay(unittest.TestCase):
    def test_matches_simulate_batched(self):
        rng = np.random.default_rng(7)
        scen = _Scen(rng, n_days=4, n_blocks=6, rate=40.0, H=3.0)
        district_of_block = np.array([0, 0, 1, 1, 2, 2])
        C, V, speed = [0.15, 0.25, 0.1], [1, 2, 3], 30.0
        u, p = simulate_batched(scen, np.zeros(2), district_of_block, C, speed, 3,
                                fleet_by_district=V, per_district=True)
        parts = [replay(run_district(scen, district_of_block == d, np.zeros(2), C[d], speed), V[d])
                 for d in range(3)]
        tot = combine(parts, len(u), len(scen), scen.horizon_h, sum(V), 50.0, 79.0, 28.0)
        self.assertAlmostEqual(tot["wait_h"], float(np.mean(u.wait_h)), places=12)
        self.assertAlmostEqual(tot["ride_h"], float(np.mean(u.invehicle_h)), places=12)
        self.assertAlmostEqual(tot["km_per_h"], float(p.rate_kmph().mean), places=10)
        trip = np.asarray(u.wait_h) + np.asarray(u.invehicle_h)
        sc = np.asarray(u.scenario)
        m = np.full(len(scen), -np.inf)
        np.maximum.at(m, sc, trip)
        self.assertAlmostEqual(tot["day_worst_trip_h"], float(m[np.isfinite(m)].mean()), places=12)
        for d in range(3):
            self.assertAlmostEqual(parts[d]["km"], p.km_by_district[d], places=10)

    def test_more_vehicles_never_hurt_and_saturate(self):
        rng = np.random.default_rng(3)
        scen = _Scen(rng, n_days=3, n_blocks=2, rate=60.0, H=2.0)
        run = run_district(scen, np.array([True, True]), np.zeros(2), 0.1, 30.0)
        waits = [replay(run, v)["sum_wait_h"] for v in range(1, 6)]
        self.assertTrue(all(a >= b - 1e-12 for a, b in zip(waits, waits[1:])))
        v0 = fleet_without_delay(run)
        self.assertFalse(replay(run, v0)["delayed"])
        self.assertAlmostEqual(replay(run, v0)["sum_wait_h"], replay(run, v0 + 3)["sum_wait_h"], places=12)


class TestOnDemandAndHours(unittest.TestCase):
    def test_requests_match_count_batched_with_batch_one(self):
        from lib.district_replay import run_requests
        from lib.sim_metrics import simulate_count_batched
        rng = np.random.default_rng(11)
        scen = _Scen(rng, n_days=3, n_blocks=4, rate=30.0, H=2.0)
        for V in (1, 2, 5):
            u, p = simulate_count_batched(scen, np.zeros(2), np.zeros(4, int), [1], 30.0, 1,
                                          fleet_by_district=[V])
            r = replay(run_requests(scen, np.zeros(2), 30.0), V)
            self.assertAlmostEqual(r["sum_wait_h"] / r["n"], float(np.mean(u.wait_h)), places=12)
            self.assertAlmostEqual(r["sum_ride_h"] / r["n"], float(np.mean(u.invehicle_h)), places=12)
            self.assertAlmostEqual(r["km"] / (3 * 2.0), float(p.rate_kmph().mean), places=10)

    def test_vehicle_hours_floor_and_overtime(self):
        from lib.district_replay import vehicle_hours
        rng = np.random.default_rng(5)
        light = _Scen(rng, n_days=2, n_blocks=2, rate=2.0, H=4.0)
        run = run_district(light, np.array([True, True]), np.zeros(2), 0.5, 30.0)
        vh = vehicle_hours(run, 3)
        self.assertGreaterEqual(vh["vehicle_hours"], 3 * 4.0 * 2 - 1e-12)
        heavy = _Scen(rng, n_days=2, n_blocks=2, rate=200.0, H=2.0)
        run = run_district(heavy, np.array([True, True]), np.zeros(2), 0.05, 30.0)
        one = vehicle_hours(run, 1)
        # one vehicle works every tour back to back: its hours are at least the tours' total
        self.assertGreaterEqual(one["vehicle_hours"], float(run.win_tour_h.sum()) - 1e-9)
        self.assertTrue(np.all(one["day_end_h"] > 2.0))

    def test_dispatch_detail_adds_up(self):
        from lib.district_replay import dispatch_detail
        rng = np.random.default_rng(8)
        scen = _Scen(rng, n_days=3, n_blocks=3, rate=50.0, H=2.0)
        run = run_district(scen, np.array([True, True, False]), np.zeros(2), 0.2, 30.0)
        d = dispatch_detail(run, 2)
        self.assertEqual(int(d["riders_per_dispatch"].sum()), len(run.rider_arrival))
        self.assertAlmostEqual(float(d["busy_h"].sum()), float(run.win_tour_h.sum()), places=12)
        self.assertAlmostEqual(float(d["km_per_dispatch"].sum()), float(run.win_km.sum()), places=12)
        self.assertTrue(np.all(d["riders_per_dispatch"] >= 1))

    def test_fixed_route_vehicle_hours(self):
        from lib.baselines.simple_fixed_route import budget_fixed_route, simulate_fixed_route
        rng = np.random.default_rng(2)
        pos = rng.uniform(-3, 3, (8, 2))
        prob = np.full(8, 1 / 8)
        area = np.full(8, 0.5)
        d = budget_fixed_route(pos, prob, area, np.zeros(2), 2, 3, 20.0)

        class Sc:
            pass
        sc = Sc()
        sc.horizon_h = 3.0
        sc.scenarios, sc.block_of, sc.times = [], [], []
        for _ in range(2):
            n = rng.poisson(20 * 3)
            sc.times.append(np.sort(rng.uniform(0, 3, n)))
            sc.block_of.append(rng.integers(0, 8, n))
            sc.scenarios.append(pos[sc.block_of[-1]] + rng.normal(0, 0.1, (n, 2)))
        o = simulate_fixed_route(d, sc)
        self.assertGreaterEqual(o["vehicle_hours_per_h"], d.fleet - 1e-12)


if __name__ == "__main__":
    unittest.main()
