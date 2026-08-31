#!/usr/bin/env python3
"""The evaluated fleet must deliver the return-time constraint it claims.

Proposition thm:fleet_lb sizes V so a vehicle is back within C*V on 1-eps of
dispatches. If that holds, a simulated user waits about C/2 -- the free-dispatch
wait -- and never much more. The closed form did not hold it: it randomises over
the NUMBER of demands but takes the tour given that number as its mean-field BHH
value, which at batch sizes of order ten is biased low. Districts with identical
demand mass drew different fleets, one of them at rho > 1.3 with a queue seven
times the headway's worth of wait.

These tests pin the evaluation layer to the realised tours instead, which is
what .claude/CLAUDE.md's two-layer rule requires: the design layer may use BHH,
the evaluation layer may not inherit it.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from lib.fleet_sizing import fleet_from_tour_sample

_fail = []


def check(label, fn):
    try:
        fn()
        print(f"  PASS  {label}")
    except AssertionError as e:
        print(f"  FAIL  {label}: {e}")
        _fail.append(label)


def test_v_covers_the_quantile_not_the_mean():
    """A long tail must buy vehicles; a rule that reads the mean would not."""
    # 90 tours of 0.1 h and 10 of 1.0 h. The mean is 0.19 h, the 95th percentile
    # is 1.0 h. With C = 0.25 h the mean would say one vehicle and the quantile
    # says four. (A 95/5 split is deliberately NOT used: the empirical quantile
    # interpolates right at the boundary and lands at 0.145, which is correct
    # and would make this test about numpy's interpolation rather than the rule.)
    tours = [0.1] * 90 + [1.0] * 10
    V, info = fleet_from_tour_sample(tours, C_star=0.25, eps=0.05)
    assert V == 4, f"expected 4 vehicles for a 1.0 h tail on a 0.25 h headway, got {V}"
    assert info["quantile_h"] >= 0.99, info
    mean_V = math.ceil(float(np.mean(tours)) / 0.25)
    assert V > mean_V, "the quantile must be able to ask for more than the mean"


def test_eps_is_honoured():
    """A wider eps tolerates the tail and buys fewer vehicles."""
    tours = [0.1] * 90 + [1.0] * 10
    strict, _ = fleet_from_tour_sample(tours, C_star=0.25, eps=0.05)
    loose, _ = fleet_from_tour_sample(tours, C_star=0.25, eps=0.20)
    assert strict > loose, (
        f"eps=0.05 must not size below eps=0.20 (got {strict} vs {loose})")


def test_never_returns_zero():
    """A district nobody travelled to still has a vehicle assigned to it."""
    V, info = fleet_from_tour_sample([], C_star=0.5, eps=0.05)
    assert V == 1, f"empty sample must give 1, got {V}"
    assert info["n_tours"] == 0, info
    V2, _ = fleet_from_tour_sample([0.0, 0.0], C_star=0.5, eps=0.05)
    assert V2 == 1, f"zero-length tours must still give 1, got {V2}"


def test_nonfinite_tours_are_dropped():
    tours = [0.2, float("nan"), 0.2, float("inf")]
    V, info = fleet_from_tour_sample(tours, C_star=0.25, eps=0.05)
    assert info["n_tours"] == 2, f"nan/inf must be dropped, kept {info['n_tours']}"
    assert V == 1, V


def test_bad_headway_raises():
    for bad in (0.0, -1.0):
        try:
            fleet_from_tour_sample([0.1], C_star=bad)
        except ValueError:
            continue
        raise AssertionError(f"C_star={bad} must raise")


def test_the_queue_actually_clears_end_to_end():
    """The point of the whole change: sized this way, the queue does not build.

    Runs the real pipeline -- a Carlsson partition, CRN demand, the batched
    simulator -- at the configuration where the closed form failed worst
    (Lambda=100, C=0.30 h gave a 32 min pooled wait against a 9 min headway).
    """
    from baseline_comparison import make_toy_geodata
    from lib.crn import sample_demand_scenarios
    from lib.sim_metrics import simulate_batched, district_tour_hours
    from lib.baselines.base import _get_pos
    from lib.baselines.carlsson import CarlssonPartition

    SPEED, EPS, C, LAM = 30.0, 0.05, 0.30, 100.0
    geo = make_toy_geodata(5)
    blocks = list(geo.short_geoid_list)
    prob = {b: 1.0 / len(blocks) for b in blocks}
    d = CarlssonPartition(T_fixed=C).design(geo, prob, {}, lambda *a, **k: 0.0, 3,
                                            Lambda=LAM, wr=1.0, wv=1.0)
    roots = list(d.district_roots)
    ridx = {r: k for k, r in enumerate(roots)}
    dmap = np.full(len(blocks), -1, dtype=int)
    for j in range(len(blocks)):
        for r in roots:
            if round(d.assignment[j, blocks.index(r)]) == 1:
                dmap[j] = ridx[r]
                break
    dmap[dmap < 0] = 0
    depot = np.asarray(_get_pos(geo, d.depot_id or roots[0]), float) / 1000.0
    scen = sample_demand_scenarios(geo, prob, Lambda=LAM, horizon_h=6.0,
                                   n_scenarios=60, seed=20260830)
    ivs = [C] * len(roots)
    tours = district_tour_hours(scen, depot, dmap, ivs, SPEED, len(roots))
    fleet = [fleet_from_tour_sample(tours[k], C, eps=EPS)[0] for k in range(len(roots))]
    u, _p = simulate_batched(scen, depot, dmap, ivs, SPEED, len(roots),
                             fleet_by_district=fleet)
    wait_min = float(np.mean(u.wait_h)) * 60.0
    free_min = C / 2 * 60.0
    assert wait_min < 1.25 * free_min, (
        f"sized from realised tours the queue must stay near the free-dispatch "
        f"wait: got {wait_min:.2f} min against {free_min:.2f} min "
        f"(fleet {fleet})")


def test_user_time_is_monotone_in_the_headway():
    """A longer headway cannot make users better off, once the fleet is honest.

    Both components of user time rise with T: the wait is bounded by T, and a
    longer window collects a bigger batch, so the ride is longer too.  Total user
    time must therefore increase with T.  Under the BHH-sized fleet it did not --
    at Lambda=100 the evaluator reported 0.232 h at T=0.2, 0.681 h at T=0.3 and
    0.473 h at T=0.5, because the fleet each design happened to draw let a queue
    build in some rows and not others.  The non-monotonicity was the artefact,
    not the service.
    """
    from baseline_comparison import make_toy_geodata
    from lib.baselines.base import simulate_design
    from lib.baselines.carlsson import CarlssonPartition

    geo = make_toy_geodata(5)
    blocks = geo.short_geoid_list
    prob = {b: 1.0 / len(blocks) for b in blocks}
    J = lambda *a, **k: 0.0
    LAM = 100.0

    seen = []
    for T in (0.2, 0.3, 0.5):
        d = CarlssonPartition(T_fixed=T).design(geo, prob, {}, J, 3,
                                                Lambda=LAM, wr=1.0, wv=1.0)
        r = simulate_design(d, geo, prob, {}, J, LAM, 1.0, 1.0,
                            fleet_cost_rate=4.0, queueing=True)
        seen.append((T, r.total_user_time))
    for (t0, u0), (t1, u1) in zip(seen, seen[1:]):
        assert u1 > u0, (
            f"user time fell from {u0:.4f} h at T={t0} to {u1:.4f} h at T={t1}; "
            f"a longer headway cannot help users, so this is a queue artefact "
            f"({seen})")


def test_evaluation_layer_does_not_size_from_bhh():
    """Guard the layering rule itself, not just today's numbers."""
    import pathlib
    src = pathlib.Path("lib/baselines/base.py").read_text()
    start = src.index("    if queueing:")
    end = src.index("    else:\n        acc_wait", start)
    block = src[start:end]
    assert "fleet_from_tour_sample" in block, (
        "the queueing path must size its fleet from the realised tours")
    # A CALL, not a mention: the block's comment names the closed form to explain
    # why it is not used there, and a substring check would trip on that.
    assert "optimal_fleet_from_moments(" not in block, (
        "the queueing path is sizing from the BHH closed form again; that is a "
        "design-layer approximation and .claude/CLAUDE.md forbids the evaluation "
        "layer inheriting it")


if __name__ == "__main__":
    print("fleet sized from realised tours")
    check("V covers the quantile, not the mean", test_v_covers_the_quantile_not_the_mean)
    check("eps is honoured", test_eps_is_honoured)
    check("never returns zero", test_never_returns_zero)
    check("non-finite tours are dropped", test_nonfinite_tours_are_dropped)
    check("bad headway raises", test_bad_headway_raises)
    check("the queue actually clears end to end", test_the_queue_actually_clears_end_to_end)
    check("user time is monotone in the headway", test_user_time_is_monotone_in_the_headway)
    check("evaluation layer does not size from BHH", test_evaluation_layer_does_not_size_from_bhh)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}")
        sys.exit(1)
    print("All passed.")
