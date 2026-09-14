#!/usr/bin/env python3
"""Dispatch Waves is evaluated on the same users as every other service.

Liu and Luo's dispatch waves stay exactly as the paper specifies: fixed
candidate locations (here the block centroids), consecutive waves, carryover of
unserved orders, driver availability, routing over the candidate locations.

What changes is only the evaluation.  Its evaluator used to draw demand from a
private sampler with its own seed, placing every user in a block AT that
block's centroid.  That had two consequences.  It never saw the arrivals the
other services were scored on.  And it never charged the last leg from the
stop to where a user actually lives: every user in a block shared one
destination, one visit served them all, and as demand quadrupled its vehicle
travel grew by 1.1x to 2.0x against 2.8x to 3.9x for services routing to real
positions.

Now users come from the shared draws, alight at their block's candidate
location, and walk from there to their own position.
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def _toy():
    from scripts.experiments.baseline_comparison import make_toy_geodata
    geo = make_toy_geodata(5)
    ids = geo.short_geoid_list
    prob = {b: 1.0 / len(ids) for b in ids}
    geo.chance_eps, geo.vehicle_capacity = 0.05, 12.0
    return geo, prob


def _method(**kw):
    from lib.baselines.temporal_only import TemporalOnly
    base = dict(T_fixed=0.25, capacity=12, max_fleet=6, fleet_size=6,
                n_eval_scenarios=120, eval_periods=12)
    base.update(kw)
    return TemporalOnly(**base)


_LAMBDA = 40.0
_DESIGNS = {}


def _designed(geo, prob, key):
    """Liu's design step is the slow part; solve it once per geodata."""
    if key not in _DESIGNS:
        m = _method()
        d = m.design(geo, prob, {}, lambda w: 0.0, 3, Lambda=_LAMBDA,
                     wr=1.0, wv=1.0)
        _DESIGNS[key] = (m, d)
    return _DESIGNS[key]


def _run(geo, prob, key="plain", **sim):
    m, d = _designed(geo, prob, key)
    return m, d, m.custom_simulate(d, geo, prob, {}, lambda w: 0.0,
                                   _LAMBDA, 1.0, 1.0, **sim)


class DispatchWavesDemandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.geo, cls.prob = _toy()
        cls.sim = dict(horizon_h=3.0, crn_seed=20260830)

    def setUp(self):
        self.geo, self.prob, self.sim = type(self).geo, type(self).prob, type(self).sim

    def test_users_walk_from_their_stop_to_where_they_live(self):
        _, _, r = _run(self.geo, self.prob, **self.sim)
        self.assertGreater(r.avg_walk_time, 0.0,
                           "no walking charged: users are still being placed "
                           "at the candidate location itself")
        self.assertAlmostEqual(r.total_user_time,
                               r.avg_wait_time + r.avg_invehicle_time
                               + r.avg_walk_time, places=9)

    def test_the_walk_is_no_longer_than_the_block_allows(self):
        """A user alights at their own block's centroid and walks inside it.

        On the toy grid each block is a 1 km square, so no walk can exceed the
        half-diagonal. A mean walk above that would mean users are being sent
        to the wrong stop, or distances are mixing coordinate frames.
        """
        _, _, r = _run(self.geo, self.prob, **self.sim)
        half_diag_h = (0.5 * 2 ** 0.5) / 5.04
        self.assertLess(r.avg_walk_time, half_diag_h)

    def test_the_walk_ignores_the_routing_coordinate_frame(self):
        """Routing may use a road-embedded frame; walking must not.

        With a road network attached, candidate positions come from an MDS
        embedding in which Euclidean distance approximates road km. Users are
        drawn in the geodata's own projected frame. Measuring a walk between
        the two would be meaningless, so the walk is taken in the users' frame
        and must not move when the routing frame is shifted.
        """
        _, _, plain = _run(self.geo, self.prob, **self.sim)
        geo2, prob2 = _toy()
        geo2.pos_road_km = {b: (x / 1000.0 + 50.0, y / 1000.0 - 30.0)
                            for b, (x, y) in geo2.pos.items()}
        _, _, shifted = _run(geo2, prob2, key="shifted", **self.sim)
        self.assertAlmostEqual(plain.avg_walk_time, shifted.avg_walk_time,
                               places=9)

    def test_routing_still_visits_only_the_candidate_locations(self):
        """The service logic is untouched: waves route over candidate stops."""
        from lib.baselines import temporal_only as mod
        seen = []
        real = mod._solve_vrp

        def spy(depot_km, active_pos, *a, **k):
            seen.append(np.asarray(active_pos, dtype=float).copy())
            return real(depot_km, active_pos, *a, **k)

        m, d = _designed(self.geo, self.prob, "plain")
        with patch.object(mod, "_solve_vrp", side_effect=spy):
            m.custom_simulate(d, self.geo, self.prob, {}, lambda w: 0.0,
                              _LAMBDA, 1.0, 1.0, **self.sim)
        self.assertTrue(seen, "no wave was routed")
        cands = np.asarray(m._candidate_pos_km, dtype=float)
        for stops in seen:
            for p in stops:
                self.assertTrue(np.any(np.all(np.isclose(cands, p), axis=1)),
                                f"routed to {p}, which is not a candidate location")

    def test_arrivals_are_the_shared_draws(self):
        from lib.baselines import temporal_only as mod
        calls = []
        real = mod.sample_demand_scenarios

        def spy(*a, **k):
            calls.append(k)
            return real(*a, **k)

        with patch.object(mod, "sample_demand_scenarios", side_effect=spy):
            _run(self.geo, self.prob, **self.sim)
        self.assertTrue(calls, "the shared sampler was never used")
        self.assertEqual(calls[0]["seed"], 20260830)
        self.assertAlmostEqual(calls[0]["horizon_h"], 3.0)

    def test_same_seed_reproduces_and_a_new_seed_changes_the_draws(self):
        _, _, a = _run(self.geo, self.prob, **self.sim)
        _, _, b = _run(self.geo, self.prob, **self.sim)
        self.assertEqual(a.total_user_time, b.total_user_time)
        _, _, c = _run(self.geo, self.prob, horizon_h=3.0, crn_seed=7)
        self.assertNotEqual(a.total_user_time, c.total_user_time)

    def test_called_without_shared_settings_it_still_runs(self):
        """Direct callers and the carryover tests pass no horizon or seed."""
        _, _, r = _run(self.geo, self.prob)
        self.assertGreater(r.avg_walk_time, 0.0)
        self.assertGreater(r.total_user_time, 0.0)


if __name__ == "__main__":
    unittest.main()
