#!/usr/bin/env python3
"""Tests for lib/capacity.py -- the shared capacity screen.

The screen exists because each baseline had picked its own vehicle size (20, 15,
12, 3, or none at all), so the service comparison was partly a comparison of
whose vehicle was biggest.

Run:  python tests/test_capacity.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from lib.capacity import (feasibility, district_loads, max_interval_for_capacity,
                          CapacityCheck)
from lib.fleet_sizing import lambda_bar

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


PROB = {'a': 0.25, 'b': 0.25, 'c': 0.25, 'd': 0.25}


class _Design:
    """Two districts: root 'a' holds {a,b}, root 'c' holds {c,d}."""
    def __init__(self, intervals):
        A = np.zeros((4, 4))
        A[0, 0] = A[1, 0] = 1.0      # a, b -> district rooted at a
        A[2, 2] = A[3, 2] = 1.0      # c, d -> district rooted at c
        self.assignment = A
        self.dispatch_intervals = dict(intervals)


def test_load_is_lambda_times_mass_times_interval():
    d = _Design({'a': 0.5, 'c': 0.25})
    loads = district_loads(d, _Geo(), PROB, Lambda=100.0)
    # each district holds mass 0.5
    assert abs(loads['a'] - 100.0 * 0.5 * 0.5) < 1e-9, loads
    assert abs(loads['c'] - 100.0 * 0.5 * 0.25) < 1e-9, loads


def test_the_sp_lit_case_is_rejected_at_q12():
    """The concrete case that motivated this: 50 users into a 12-seat vehicle.

    Lambda=300 over 3 equal districts is 100 arrivals/h each; Spatial-only's fixed
    T=0.5 h therefore collects 50 per dispatch.
    """
    d = _Design({'a': 0.5, 'c': 0.5})
    chk = feasibility(d, _Geo(), PROB, Lambda=300.0, capacity=12, eps=0.05)
    assert chk.applicable
    assert not chk.feasible, f"50 users in a 12-seat vehicle must fail: {chk}"
    assert abs(chk.max_load - 75.0) < 1e-9, chk.max_load


def test_joint_style_interval_passes_at_q12():
    """A headway on the capacity boundary must be accepted, not rejected."""
    mass = 0.5
    C = max_interval_for_capacity(Lambda=100.0, mass=mass, capacity=12, eps=0.05)
    d = _Design({'a': C, 'c': C})
    chk = feasibility(d, _Geo(), PROB, Lambda=100.0, capacity=12, eps=0.05)
    assert chk.feasible, f"boundary design must pass: {chk}"
    assert abs(chk.max_load - lambda_bar(12, 0.05)) < 1e-6


def test_capacity_changes_the_verdict():
    """Same design, bigger vehicle, different answer. Otherwise Q does nothing."""
    d = _Design({'a': 0.2, 'c': 0.2})       # 20 users per dispatch at Lambda=200
    small = feasibility(d, _Geo(), PROB, Lambda=200.0, capacity=12, eps=0.05)
    large = feasibility(d, _Geo(), PROB, Lambda=200.0, capacity=40, eps=0.05)
    assert not small.feasible, "20 users must not fit a 12-seat vehicle"
    assert large.feasible, "20 users must fit a 40-seat vehicle"


def test_fixed_route_is_not_applicable_rather_than_feasible():
    """A design with no dispatch interval must not be silently passed as OK.

    Fixed routes board en route, so the binding quantity is peak occupancy, not
    batch size. Reporting applicable=False keeps that visible instead of
    reintroducing the same unfairness in the other direction.
    """
    class _FR:
        assignment = None
        dispatch_intervals = {}
    chk = feasibility(_FR(), _Geo(), PROB, Lambda=300.0, capacity=12)
    assert not chk.applicable, "fixed route must report not-applicable"
    assert chk.reason, "not-applicable must carry a reason"


def test_worst_district_decides():
    """One overloaded district makes the whole design infeasible."""
    d = _Design({'a': 0.01, 'c': 1.0})
    chk = feasibility(d, _Geo(), PROB, Lambda=300.0, capacity=12, eps=0.05)
    assert not chk.feasible
    assert abs(chk.max_load - 150.0) < 1e-9, chk.max_load


def test_every_baseline_accepts_the_capacity_argument_the_sweep_passes():
    """The sweep must call each baseline with the name that baseline defines.

    The names genuinely differ -- TemporalOnly and FRDetour take `capacity`,
    VCC and the joint methods take `vehicle_capacity` -- and there is no single
    spelling that works everywhere. Passing the wrong one is a TypeError raised
    only when that service's first cell runs, which in a long sweep is hours in:
    `vehicle_capacity` on TemporalOnly killed all nine Temporal-only cells and was not
    noticed until the run was 58/72 through.

    Constructing each class with what the sweep sends is cheap and catches it
    at once.
    """
    import inspect
    from lib.baselines.temporal_only import TemporalOnly
    from lib.baselines.vcc import VCC
    from lib.baselines.spatio_temporal import JointNom, JointDRO
    from lib.baselines.fr_detour import FRDetour

    Q = 12
    for cls, kwargs in (
        (TemporalOnly, {"capacity": Q}),
        (FRDetour,     {"capacity": Q}),
        (VCC,          {"vehicle_capacity": Q}),
        (JointNom,     {"vehicle_capacity": float(Q), "chance_eps": 0.05}),
        (JointDRO,     {"vehicle_capacity": float(Q), "chance_eps": 0.05}),
    ):
        params = inspect.signature(cls.__init__).parameters
        for name in kwargs:
            assert name in params, (
                f"{cls.__name__} has no '{name}' argument; the sweep passes it. "
                f"Its capacity-like arguments are "
                f"{[p for p in params if 'capac' in p.lower()]}")
        cls(**kwargs)      # must not raise


def test_joint_methods_forward_capacity_to_the_solver():
    """Setting the argument has to reach Partition, not just sit on the object.

    JointNom/JointDRO used to accept nothing and let Partition default to 12, so
    a sweep-wide capacity silently did not apply to the joint methods.
    """
    from lib.baselines.spatio_temporal import JointNom, JointDRO
    for cls in (JointNom, JointDRO):
        m = cls(vehicle_capacity=40.0, chance_eps=0.01)
        assert m.vehicle_capacity == 40.0, f"{cls.__name__} dropped vehicle_capacity"
        assert m.chance_eps == 0.01, f"{cls.__name__} dropped chance_eps"


def test_a_design_from_another_block_space_is_refused():
    """A shape mismatch must raise, not silently score the wrong districts.

    The joint baselines refine a synthetic grid before solving, so a 5x5 design
    carries a 100x100 assignment.  Screening that against the original 25-block
    geodata succeeded -- every index was in range -- and returned loads for
    districts that do not exist.  A wrong answer here is indistinguishable from
    a right one, which is worse than an exception.
    """
    import numpy as np
    from lib.capacity import district_loads

    class _Geo:
        short_geoid_list = [f"B{i:03d}" for i in range(25)]

    refined = np.eye(100)
    design = type("D", (), {
        "assignment": refined,
        "dispatch_intervals": {"B000": 0.5},
        "service_metadata": {},
    })()
    try:
        district_loads(design, _Geo(), {b: 1 / 25 for b in _Geo.short_geoid_list}, 25.0)
    except ValueError as e:
        assert "different block sets" in str(e), e
        return
    raise AssertionError("a 100x100 assignment against 25 blocks must raise")


if __name__ == "__main__":
    print("shared capacity screen")
    check("load = Lambda * mass * interval", test_load_is_lambda_times_mass_times_interval)
    check("Spatial-only's 50-user dispatch rejected at Q=12", test_the_sp_lit_case_is_rejected_at_q12)
    check("boundary interval accepted", test_joint_style_interval_passes_at_q12)
    check("capacity changes the verdict", test_capacity_changes_the_verdict)
    check("fixed route is not-applicable", test_fixed_route_is_not_applicable_rather_than_feasible)
    check("worst district decides", test_worst_district_decides)
    check("every baseline accepts the sweep's capacity arg", test_every_baseline_accepts_the_capacity_argument_the_sweep_passes)
    check("joint methods forward capacity", test_joint_methods_forward_capacity_to_the_solver)
    check("design from another block space refused", test_a_design_from_another_block_space_is_refused)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
