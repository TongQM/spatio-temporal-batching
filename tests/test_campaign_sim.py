#!/usr/bin/env python3
"""Slot and count simulators: the semantics plan v3.2 fixes in section 2 and 3.

Hand-built arrivals with speed 1 km/h make every time readable off the
distances: a drop-off 0.75 km from the depot is a 1.5-hour round trip.
"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.campaign.scenarios import ScenarioSet
from lib.campaign.sim import DistrictData, _nn_tour


def sset_from(times, xs=None, ys=None, blks=None, H=10.0, scen=None):
    t = np.asarray(times, float)
    n = t.size
    xs = np.full(n, 0.75) if xs is None else np.asarray(xs, float)
    ys = np.zeros(n) if ys is None else np.asarray(ys, float)
    blks = np.zeros(n, int) if blks is None else np.asarray(blks, int)
    scen = np.zeros(n, int) if scen is None else np.asarray(scen, int)
    S = int(scen.max()) + 1 if n else 1
    order = np.lexsort((t, scen))
    t, xs, ys, blks, scen = t[order], xs[order], ys[order], blks[order], scen[order]
    offs = np.concatenate([[0], np.cumsum(np.bincount(scen, minlength=S))]).astype(np.int64)
    pid = np.concatenate([np.arange(c) for c in np.bincount(scen, minlength=S)]).astype(np.int64)
    return ScenarioSet("test", 0, 1.0, H, S, t, xs, ys, blks, scen, pid, offs, "x")


def district(ss, members=(0,), n_blocks=2, Q=12, speed=1.0):
    return DistrictData(ss, members, n_blocks, np.zeros(2), speed, Q)


class RecurringSlotTests(unittest.TestCase):
    def test_delayed_slot_and_arrival_during_delay(self):
        dd = district(sset_from([0.5, 1.2, 2.2]))
        r = dd.run(dd.recurring(1.0), V=1)
        np.testing.assert_allclose(r.trips.b_nom, [1.0, 2.0, 3.0])
        np.testing.assert_allclose(r.dep, [1.0, 2.5, 4.0])
        np.testing.assert_allclose(r.p_wait, [0.5, 1.3, 1.8])
        np.testing.assert_allclose(r.p_vdelay, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(r.trips.p_ride_h, [0.75] * 3)
        # the 2.2 arrival came after slot 2's NOMINAL time, so it may not board
        # slot 2 even though slot 2 left at 2.5
        self.assertEqual(r.trips.b_n.tolist(), [1, 1, 1])

    def test_fifo_overflow_carries_the_newest_forward(self):
        dd = district(sset_from([0.1, 0.2, 0.3, 1.5], xs=[0.1] * 4), Q=2)
        r = dd.run(dd.recurring(1.0), V=3)
        self.assertEqual(r.trips.b_n.tolist(), [2, 2])
        self.assertEqual(r.trips.p_batch.tolist(), [0, 0, 1, 1])
        self.assertEqual(r.trips.p_deferred.tolist(), [False, False, True, False])
        self.assertTrue((r.trips.b_n <= 2).all())

    def test_arrival_exactly_at_a_slot_belongs_to_the_next_window(self):
        dd = district(sset_from([1.0], xs=[0.1]))
        r = dd.run(dd.recurring(1.0), V=1)
        np.testing.assert_allclose(r.trips.b_nom, [2.0])
        np.testing.assert_allclose(r.p_wait, [1.0])

    def test_simultaneous_returns_serve_pending_slots_by_lowest_vehicle_id(self):
        # slot 1: 4 h tour, slot 2: 3 h tour, both back at 5; slots 3 and 4 pend
        xs = [2.0, 1.5, 0.1, 0.1]
        dd = district(sset_from([0.5, 1.5, 2.5, 3.5], xs=xs))
        r = dd.run(dd.recurring(1.0), V=2)
        np.testing.assert_allclose(r.dep, [1.0, 2.0, 5.0, 5.0])
        self.assertEqual(r.vid.tolist(), [0, 1, 0, 1])

    def test_post_closing_clearance_boards_everyone_and_finishes_returns(self):
        # 5 arrivals just before closing at H=2, capacity 2, one vehicle
        ts = [1.91, 1.92, 1.93, 1.94, 1.95]
        dd = district(sset_from(ts, xs=[0.25] * 5, H=2.0), Q=2)
        r = dd.run(dd.recurring(0.5), V=1)
        self.assertEqual(int(r.trips.b_n.sum()), 5)
        self.assertTrue((r.dep >= 2.0).all())
        self.assertGreater(r.s_post_h[0], 0.0)
        self.assertAlmostEqual(r.s_last_ret[0], r.ret.max())
        self.assertTrue((r.trips.b_n <= 2).all())

    def test_empty_slots_make_no_trip(self):
        dd = district(sset_from([0.1, 5.3], xs=[0.1, 0.1]))
        r = dd.run(dd.recurring(1.0), V=1)
        np.testing.assert_allclose(r.trips.b_nom, [1.0, 6.0])

    def test_more_vehicles_never_increase_any_wait(self):
        rng = np.random.default_rng(0)
        t = np.sort(rng.uniform(0, 6, 400))
        dd = district(sset_from(t, xs=rng.uniform(-3, 3, 400), ys=rng.uniform(-3, 3, 400),
                                H=6.0), speed=30.0)
        tr = dd.recurring(0.25)
        prev = None
        for V in range(1, 6):
            w = dd.run(tr, V).p_wait
            if prev is not None:
                self.assertTrue(np.all(w <= prev + 1e-12))
            prev = w


class CountTriggerTests(unittest.TestCase):
    def test_full_batches_only_before_closing_residual_at_closing(self):
        dd = district(sset_from([0.1, 0.2, 0.3, 0.4, 0.5], xs=[0.1] * 5, H=1.0))
        r = dd.run(dd.count(3), V=1)
        self.assertEqual(r.trips.b_n.tolist(), [3, 2])
        np.testing.assert_allclose(r.trips.b_nom, [0.3, 1.0])
        self.assertEqual(r.trips.b_kind.tolist(), [0, 2])

    def test_ready_batch_waits_for_its_own_vehicle(self):
        # each tour 1.5 h; second full batch ready at 0.6 must wait until 1.8
        dd = district(sset_from([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], H=10.0))
        r = dd.run(dd.count(3), V=1)
        np.testing.assert_allclose(r.dep, [0.3, 1.8])
        np.testing.assert_allclose(r.p_vdelay[3:], [1.2] * 3)

    def test_timeout_variant_closes_early(self):
        dd = district(sset_from([0.1, 0.2, 2.0], xs=[0.1] * 3, H=5.0))
        r = dd.run(dd.count(3, timeout_h=0.25), V=1)
        self.assertEqual(r.trips.b_n.tolist(), [2, 1])
        np.testing.assert_allclose(r.trips.b_nom, [0.35, 2.25])

    def test_batch_cannot_exceed_capacity(self):
        dd = district(sset_from([0.1]), Q=12)
        with self.assertRaises(ValueError):
            dd.count(13)


class IsolationAndGeometryTests(unittest.TestCase):
    def test_a_request_cannot_fill_another_districts_batch(self):
        t = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        blk = [0, 1, 0, 1, 0, 1]
        ss = sset_from(t, xs=[0.1] * 6, blks=blk, H=1.0)
        a = district(ss, members=(0,))
        b = district(ss, members=(1,))
        ra, rb = a.run(a.count(3), 1), b.run(b.count(3), 1)
        np.testing.assert_allclose(ra.trips.b_nom, [0.5])
        np.testing.assert_allclose(rb.trips.b_nom, [0.6])
        self.assertEqual(set(ss.blk[a.idx]), {0})
        self.assertEqual(set(ss.blk[b.idx]), {1})

    def test_nn_tour_matches_the_shared_geometry_module(self):
        from lib.geometry import nn_tour
        rng = np.random.default_rng(1)
        for _ in range(200):
            n = int(rng.integers(1, 13))
            p = rng.uniform(0, 5, (n, 2))
            dep = rng.uniform(0, 5, 2)
            o, c, tot = nn_tour(dep, p)
            o2, c2 = np.empty(n, np.int64), np.empty(n)
            tot2 = _nn_tour(p[:, 0].copy(), p[:, 1].copy(), dep[0], dep[1], o2, c2)
            self.assertEqual(list(o), list(o2))
            np.testing.assert_allclose(c, c2)
            self.assertAlmostEqual(tot, tot2, places=12)


class LegacyAgreementTests(unittest.TestCase):
    """Where capacity cannot bind, the new rules reduce to the old simulators."""

    @classmethod
    def setUpClass(cls):
        from lib.campaign.instance import synthetic_grid
        from lib.crn import sample_demand_scenarios
        from lib.campaign.scenarios import make_scenarios, scenario_seed, demand_key
        cls.inst = synthetic_grid(4, "far")
        cls.ss = make_scenarios(cls.inst, "pilot", 40.0, 3.0, 3)
        cls.ds = sample_demand_scenarios(cls.inst.sampler_geodata(),
                                         dict(zip(cls.inst.block_ids, cls.inst.prob.tolist())),
                                         Lambda=40.0, horizon_h=3.0, n_scenarios=3,
                                         seed=cls.ss.seed, block_ids=cls.inst.block_ids)
        cls.lab = np.array([0 if i % 4 < 2 else 1 for i in range(16)])

    def test_same_draws_as_the_crn_sampler(self):
        np.testing.assert_allclose(np.concatenate(self.ds.times), self.ss.t)

    def test_recurring_matches_simulate_batched_without_capacity(self):
        from lib.sim_metrics import simulate_batched
        users, _ = simulate_batched(self.ds, self.inst.depot_km, self.lab, [0.3, 0.2],
                                    30.0, 2, fleet_by_district=[50, 50], per_district=True)
        for d, c in ((0, 0.3), (1, 0.2)):
            dd = DistrictData(self.ss, np.nonzero(self.lab == d)[0], 16,
                              self.inst.depot_km, 30.0, 10 ** 6)
            r = dd.run(dd.recurring(c), 50)
            old = users.by_district[d]
            self.assertAlmostEqual(np.sum(old.wait_h), r.p_wait.sum(), places=9)
            self.assertAlmostEqual(np.sum(old.invehicle_h), r.trips.p_ride_h.sum(), places=9)

    def test_count_matches_simulate_count_batched(self):
        from lib.sim_metrics import simulate_count_batched
        users, prov = simulate_count_batched(self.ds, self.inst.depot_km, self.lab, [12, 12],
                                             30.0, 2, fleet_by_district=[1, 1], per_district=True)
        for d in (0, 1):
            dd = DistrictData(self.ss, np.nonzero(self.lab == d)[0], 16,
                              self.inst.depot_km, 30.0, 12)
            r = dd.run(dd.count(12), 1)
            old = users.by_district[d]
            self.assertAlmostEqual(np.sum(old.wait_h), r.p_wait.sum(), places=9)
            self.assertAlmostEqual(np.sum(old.invehicle_h), r.trips.p_ride_h.sum(), places=9)
            self.assertEqual(prov.dispatches_by_district[d], r.trips.b_n.size)


if __name__ == "__main__":
    unittest.main()
