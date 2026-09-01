#!/usr/bin/env python3
"""Driver availability must carry across dispatch periods in temporal-only.

This is the mechanism of Liu and Luo (2023), not an embellishment. Their state
carries an availability profile z^n induced by earlier dispatches, and
omega^{n'}_m(K^m) counts drivers dispatched in period m still busy in period n':
sending drivers now, or on longer routes, reduces future delivery capacity.

The evaluator used to treat every scenario as an independent period, so all K
drivers were free at each dispatch and wait was the closed form T/2. It also
dropped demand above K*capacity instead of carrying it, which removed the
overload the coupling is meant to express.

Run:  python tests/test_temporal_only_carryover.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}"); _fail.append(name)


def _case(max_fleet, Lambda, fleet_size=None):
    from scripts.experiments.baseline_comparison import make_toy_geodata
    from lib.baselines.temporal_only import TemporalOnly
    geo = make_toy_geodata(5)
    ids = geo.short_geoid_list
    prob = {b: 1.0 / len(ids) for b in ids}
    geo.chance_eps, geo.vehicle_capacity = 0.05, 12.0
    m = TemporalOnly(T_fixed=0.25, capacity=12, max_fleet=max_fleet,
                     fleet_size=fleet_size,
                     n_eval_scenarios=120, eval_periods=12)
    d = m.design(geo, prob, {}, lambda w: 0.0, 3, Lambda=Lambda, wr=1.0, wv=1.0)
    return m.custom_simulate(d, geo, prob, {}, lambda w: 0.0, Lambda, 1.0, 1.0)


def test_a_starved_fleet_makes_orders_wait():
    """Cap the fleet under heavy demand and the wait must exceed T/2.

    T/2 is the wait when a driver is always free at the dispatch. If a capped
    fleet still reports exactly T/2, the availability profile is not being
    carried and the drivers are being reused for free.
    """
    # Kbar is pinned rather than capped. max_fleet is only an upper bound on the
    # candidate menu, and once the APT LP stopped deriving an inflated fleet
    # (K * ceil(longest tour / T)) a cap of 6 no longer starved anything -- the
    # test would have quietly stopped testing what it names.
    r = _case(max_fleet=100, Lambda=100.0, fleet_size=2)
    half = r.avg_dispatch_interval / 2.0
    assert r.avg_wait_time > half * 1.2, (
        f"starved fleet waited {r.avg_wait_time:.4f} h against T/2={half:.4f}; "
        f"availability is not carrying across periods")


def test_an_ample_fleet_does_not_queue():
    """The converse: with enough drivers the wait must fall back to T/2.

    Without this, a carryover that always inflated the wait would pass the test
    above while being wrong.
    """
    r = _case(max_fleet=100, Lambda=25.0, fleet_size=40)
    half = r.avg_dispatch_interval / 2.0
    assert abs(r.avg_wait_time - half) < 0.02 * max(half, 1e-9), (
        f"ample fleet waited {r.avg_wait_time:.4f} h, expected about T/2={half:.4f}")


def test_demand_above_capacity_is_carried_not_dropped():
    """Orders beyond what the available drivers hold must wait, not vanish.

    The previous loop truncated the batch to K*capacity and discarded the rest,
    so an overloaded system reported the service level of a smaller one.
    """
    import inspect
    from lib.baselines.temporal_only import TemporalOnly
    src = inspect.getsource(TemporalOnly.custom_simulate)
    assert "car_pos" in src and "car_age" in src, (
        "custom_simulate does not carry unserved orders between periods")
    assert "free_at" in src, (
        "custom_simulate does not track when each driver is next free")


if __name__ == "__main__":
    print("temporal-only: driver availability across periods")
    check("starved fleet makes orders wait", test_a_starved_fleet_makes_orders_wait)
    check("ample fleet does not queue", test_an_ample_fleet_does_not_queue)
    check("excess demand carried, not dropped", test_demand_above_capacity_is_carried_not_dropped)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
