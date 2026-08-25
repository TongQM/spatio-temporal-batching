#!/usr/bin/env python3
"""Tests for lib/sim_metrics.py -- per-user metrics from simulation.

The central property: a batched user must never be recorded as riding a SHORTER
distance than a door-to-door user to the same destination. Batching adds a
detour by construction. The closed-form code violated this by 1.5x, which was
enough to decide a headline comparison.

Run:  python tests/test_sim_metrics.py
"""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from lib.crn import sample_demand_scenarios
from lib.sim_metrics import (simulate_batched, simulate_on_demand,
                             simulate_fixed_route, _nn_tour, UserOutcome)

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}"); _fail.append(name)


class _Geo:
    short_geoid_list = ['a', 'b', 'c', 'd']
    _pos = {'a': (0, 0), 'b': (2000, 0), 'c': (0, 2000), 'd': (2000, 2000)}
    def get_position(self, b): return self._pos[b]
    def get_area(self, b): return 0.25


PROB = {'a': 0.25, 'b': 0.25, 'c': 0.25, 'd': 0.25}
SPEED = 30.0
DEPOT = np.array([0.0, 0.0])


def _scen(lam=40.0, h=2.0, n=120, seed=5):
    return sample_demand_scenarios(_Geo(), PROB, Lambda=lam, horizon_h=h,
                                   n_scenarios=n, seed=seed)


def test_cumulative_is_each_users_actual_ride():
    """cumulative[k] must equal the depot-to-kth-point path length."""
    pts = np.array([[1.0, 0.0], [2.0, 0.0], [2.0, 1.0]])
    order, cum, total = _nn_tour(DEPOT, pts)
    # walk the tour by hand
    cur, run = DEPOT.copy(), 0.0
    for k, idx in enumerate(order):
        run += float(np.linalg.norm(pts[idx] - cur))
        assert abs(cum[k] - run) < 1e-12, f"cumulative[{k}]={cum[k]} vs {run}"
        cur = pts[idx]
    run += float(np.linalg.norm(cur - DEPOT))
    assert abs(total - run) < 1e-12, "total must include the return leg"


def test_batched_user_never_rides_less_than_direct():
    """THE property the closed form violated."""
    sc = _scen()
    dist_of_block = np.zeros(4, dtype=int)          # one district
    ub, _ = simulate_batched(sc, DEPOT, dist_of_block, [0.5], SPEED, 1)
    uo, _ = simulate_on_demand(sc, DEPOT, SPEED)
    mb = float(np.mean(ub.invehicle_h)) * SPEED
    mo = float(np.mean(uo.invehicle_h)) * SPEED
    assert mb >= mo - 1e-9, (
        f"batched users ride {mb:.3f} km vs direct {mo:.3f} km. Batching adds a "
        f"detour, so this must be >= . The closed form had this backwards by 1.5x.")


def test_single_user_batch_equals_direct():
    """With one user per dispatch, batching IS door-to-door.

    The demand rate must be low enough that a window almost never holds two
    users, or the batched mean is legitimately pulled up by genuine co-riders.
    At Lambda*C = 0.5, Poisson gives ~23% of served users a co-rider, which is a
    real effect and not a discrepancy to test against.  Lambda*C = 0.02 leaves
    about 1%.
    """
    sc = sample_demand_scenarios(_Geo(), PROB, Lambda=0.02, horizon_h=1.0,
                                 n_scenarios=20000, seed=9)
    ub, _ = simulate_batched(sc, DEPOT, np.zeros(4, dtype=int), [1.0], SPEED, 1)
    uo, _ = simulate_on_demand(sc, DEPOT, SPEED)
    assert len(ub) > 200 and len(uo) > 200, f"too few users sampled: {len(ub)}, {len(uo)}"
    mb = float(np.mean(ub.invehicle_h)); mo = float(np.mean(uo.invehicle_h))
    assert abs(mb - mo) < 0.03 * mo, (
        f"near-singleton batches should match direct service: {mb:.6f} vs {mo:.6f}")


def test_batched_wait_bounded_by_interval():
    C = 0.4
    sc = _scen()
    ub, _ = simulate_batched(sc, DEPOT, np.zeros(4, dtype=int), [C], SPEED, 1)
    w = np.array(ub.wait_h)
    assert w.min() >= -1e-12, "negative wait"
    assert w.max() <= C + 1e-9, f"wait {w.max():.4f} exceeds the interval {C}"
    assert abs(w.mean() - C / 2.0) < 0.05 * C, f"mean wait {w.mean():.4f} vs C/2={C/2:.4f}"


def test_longer_interval_trades_wait_for_consolidation():
    """The core tradeoff must be visible: longer C means more wait, fewer km."""
    sc = _scen()
    short_u, short_p = simulate_batched(sc, DEPOT, np.zeros(4, dtype=int), [0.2], SPEED, 1)
    long_u, long_p = simulate_batched(sc, DEPOT, np.zeros(4, dtype=int), [1.0], SPEED, 1)
    assert np.mean(long_u.wait_h) > np.mean(short_u.wait_h), "longer C must raise wait"
    assert long_p.rate_kmph().mean < short_p.rate_kmph().mean, (
        "longer C must lower provider km/h through consolidation")


def test_frontier_is_smooth_no_partial_window_jump():
    """Provider cost must vary smoothly with C.

    Using ceil(horizon/C) ran a full dispatch for the final PARTIAL window, so
    provider cost jumped whenever horizon/C crossed an integer: 106.7 -> 99.1
    km/h between C=0.384 and C=0.400 at a 4h horizon. That made the frontier
    jagged and any interpolation across it meaningless, which produced a
    spurious result in a heterogeneity experiment.
    """
    sc = _scen(lam=60.0, h=4.0, n=120, seed=77)
    dm = np.zeros(4, dtype=int)
    Cs = [0.350, 0.375, 0.384, 0.400, 0.425, 0.450]
    prov, user = [], []
    for C in Cs:
        u, p = simulate_batched(sc, DEPOT, dm, [C], SPEED, 1)
        prov.append(p.rate_kmph().mean)
        user.append(np.mean(u.wait_h) + np.mean(u.invehicle_h))
    # monotone: longer interval => less driving, more user time
    for a, b in zip(prov, prov[1:]):
        assert b <= a + 1e-9, f"provider not monotone in C: {prov}"
    for a, b in zip(user, user[1:]):
        assert b >= a - 1e-12, f"user time not monotone in C: {user}"
    # and no step change larger than the surrounding trend
    d = [abs(prov[i] - prov[i+1]) for i in range(len(prov)-1)]
    assert max(d) < 3.0 * (sum(d) / len(d)), (
        f"a discontinuity remains in the provider frontier: steps {d}")


def test_identical_intervals_equal_uniform():
    """Three identical intervals ARE a uniform design; must match exactly."""
    sc = _scen(lam=60.0, h=4.0, n=80, seed=77)
    dm = np.array([0, 0, 1, 1])
    a_u, a_p = simulate_batched(sc, DEPOT, dm, [0.384, 0.384], SPEED, 2)
    b_u, b_p = simulate_batched(sc, DEPOT, dm, [0.384] * 2, SPEED, 2)
    assert abs(np.mean(a_u.invehicle_h) - np.mean(b_u.invehicle_h)) < 1e-12
    assert abs(a_p.rate_kmph().mean - b_p.rate_kmph().mean) < 1e-12


def test_on_demand_finite_fleet_queues():
    sc = _scen(lam=200.0)
    free_u, _ = simulate_on_demand(sc, DEPOT, SPEED, fleet_size=None)
    tight_u, _ = simulate_on_demand(sc, DEPOT, SPEED, fleet_size=1)
    assert np.mean(tight_u.wait_h) > np.mean(free_u.wait_h), (
        "a one-vehicle fleet must queue where an unlimited fleet does not")


def test_provider_rate_has_a_standard_error():
    sc = _scen()
    _, p = simulate_batched(sc, DEPOT, np.zeros(4, dtype=int), [0.5], SPEED, 1)
    est = p.rate_kmph()
    assert est.n == len(sc), f"expected {len(sc)} replicates, got {est.n}"
    assert est.se > 0, "provider rate must carry sampling error"


def test_fixed_route_walk_and_wait_are_real():
    sc = _scen()
    stops = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]])
    u, p = simulate_fixed_route(sc, stops, cycle_time_h=0.5,
                                route_length_km=8.0, speed_kmh=SPEED)
    assert np.mean(u.walk_h) > 0, "users must walk to a stop"
    assert np.max(u.wait_h) <= 0.5 + 1e-9, "wait cannot exceed one cycle"
    assert p.rate_kmph().mean > 0


def test_batched_finite_fleet_queues():
    """A district whose tour outlasts its interval must build a queue.

    With one vehicle and a dispatch interval far shorter than the round trip,
    the vehicle cannot be back for the next window, so waits have to exceed the
    interval.  The unlimited-fleet run is the control: it dispatches on schedule
    and its waits stay inside the interval.  If the two agree, the fleet
    argument is not reaching the dispatch logic -- which is exactly what
    happened before, when simulate_batched had no fleet parameter at all and
    the model's binary-search V_i was computed and then discarded.
    """
    sc = _scen()
    dmap = np.zeros(4, dtype=int)
    C = 0.05
    u_inf, _ = simulate_batched(sc, DEPOT, dmap, [C], SPEED, 1)
    u_one, _ = simulate_batched(sc, DEPOT, dmap, [C], SPEED, 1,
                                fleet_by_district=[1])
    w_inf, w_one = float(np.mean(u_inf.wait_h)), float(np.mean(u_one.wait_h))
    assert w_inf <= C + 1e-9, f"unlimited fleet waited {w_inf:.4f} > interval {C}"
    assert w_one > w_inf * 2.0, \
        f"finite fleet did not queue: {w_one:.4f} vs unlimited {w_inf:.4f}"


def test_batched_serves_every_user_in_horizon():
    """No arrival inside the horizon may be dropped.

    An earlier version ran only complete windows, so a service on a long
    headway was scored on a fraction of the demand: the HCT incumbent at a
    2.55 h headway saw 64% of the users Joint saw on the same scenario, and
    its provider rate used a 2.55 h denominator against Joint's 3.84 h.
    """
    sc = _scen()
    dmap = np.zeros(4, dtype=int)
    expected = sum(len(x) for x in sc.scenarios)
    for C in (0.3, 0.7, 1.55, 1.9):
        u, _ = simulate_batched(sc, DEPOT, dmap, [C], SPEED, 1)
        assert len(u) == expected, f"C={C}: served {len(u)} of {expected} users"


def test_fleet_does_not_change_provider_km():
    """Queueing delays users; it does not change the distance driven.

    Same dispatches, same tours, later departures.  If provider km moves with
    the fleet, the queue is dropping or duplicating batches.
    """
    sc = _scen()
    dmap = np.zeros(4, dtype=int)
    _, p_inf = simulate_batched(sc, DEPOT, dmap, [0.05], SPEED, 1)
    _, p_one = simulate_batched(sc, DEPOT, dmap, [0.05], SPEED, 1,
                                fleet_by_district=[1])
    a, b = p_inf.rate_kmph().mean, p_one.rate_kmph().mean
    assert abs(a - b) < 1e-9, f"provider km changed with fleet: {a:.6f} vs {b:.6f}"


def test_per_district_split_reconstructs_the_pool():
    """Per-district users must partition the pooled users, losing none.

    The joint model minimises the WORST district's cost. Scoring it only on the
    pooled mean measures something it never targeted, so the split has to be
    available -- and has to be exact, or a "worst district" number would be
    computed from a subset of the demand.
    """
    sc = _scen()
    dmap = np.array([0, 0, 1, 1], dtype=int)
    u, p = simulate_batched(sc, DEPOT, dmap, [0.4, 0.6], SPEED, 2,
                            per_district=True)
    assert u.by_district is not None and p.km_by_district is not None
    split = sum(len(u.by_district[d]) for d in (0, 1))
    assert split == len(u), f"per-district users {split} != pooled {len(u)}"
    km_split = sum(p.km_by_district.values())
    km_pool = sum(p.km_per_scenario)
    assert abs(km_split - km_pool) < 1e-6, f"km {km_split} != {km_pool}"


def test_worst_district_differs_from_the_mean():
    """With unequal intervals the worst district must be worse than the mean.

    If these coincide, the max is not being computed over districts and the
    equity metric would silently equal the average one.
    """
    sc = _scen()
    dmap = np.array([0, 0, 1, 1], dtype=int)
    u, _ = simulate_batched(sc, DEPOT, dmap, [0.1, 1.5], SPEED, 2,
                            per_district=True)
    pooled = float(np.mean(u.wait_h))
    worst = max(float(np.mean(u.by_district[d].wait_h)) for d in (0, 1))
    assert worst > pooled * 1.2, f"worst {worst:.4f} vs pooled mean {pooled:.4f}"


def test_per_district_is_off_by_default():
    """The extra bookkeeping must not appear unless asked for."""
    sc = _scen()
    u, p = simulate_batched(sc, DEPOT, np.zeros(4, dtype=int), [0.5], SPEED, 1)
    assert u.by_district is None and p.km_by_district is None


if __name__ == "__main__":
    print("simulation-based per-user metrics")
    check("cumulative is each user's actual ride", test_cumulative_is_each_users_actual_ride)
    check("batched never rides less than direct", test_batched_user_never_rides_less_than_direct)
    check("single-user batch == direct", test_single_user_batch_equals_direct)
    check("batched wait bounded by interval", test_batched_wait_bounded_by_interval)
    check("longer interval trades wait for km", test_longer_interval_trades_wait_for_consolidation)
    check("frontier smooth, no window jump", test_frontier_is_smooth_no_partial_window_jump)
    check("identical intervals == uniform", test_identical_intervals_equal_uniform)
    check("batched finite fleet queues", test_batched_finite_fleet_queues)
    check("fleet does not change provider km", test_fleet_does_not_change_provider_km)
    check("batched serves every user in horizon", test_batched_serves_every_user_in_horizon)
    check("per-district split reconstructs pool", test_per_district_split_reconstructs_the_pool)
    check("worst district differs from mean", test_worst_district_differs_from_the_mean)
    check("per-district off by default", test_per_district_is_off_by_default)
    check("on-demand finite fleet queues", test_on_demand_finite_fleet_queues)
    check("provider rate has a standard error", test_provider_rate_has_a_standard_error)
    check("fixed route walk and wait are real", test_fixed_route_walk_and_wait_are_real)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
