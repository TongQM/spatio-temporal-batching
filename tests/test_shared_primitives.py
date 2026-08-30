#!/usr/bin/env python3
"""Tests that the shared evaluation primitives stay single implementations.

Different services may use different simulators -- a bus boarding en route is
not a batched dispatch -- but everything that is not the service must be shared,
or the comparison stops being like-for-like without anyone noticing.

The nearest-neighbour tour had three copies. They agreed when measured, so
nothing was wrong yet; the hazard was that tour length feeds provider cost,
in-vehicle time, the BHH calibration and the return-time constraint, so a change
applied to one copy would have moved some services' numbers and not others.

Run:  python tests/test_shared_primitives.py
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np
from lib.geometry import nn_tour, nn_tour_length

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)
    except Exception as e:
        print(f"  ERROR {name}: {type(e).__name__}: {e}"); _fail.append(name)


def test_one_tour_implementation():
    """Every alias must BE the shared function, not a copy that matches today."""
    from lib.sim_metrics import _nn_tour
    from lib.baselines.base import _nn_tsp_route, _nn_tsp_length
    assert _nn_tour is nn_tour, "sim_metrics._nn_tour is a separate implementation"
    assert _nn_tsp_route is nn_tour, "base._nn_tsp_route is a separate implementation"
    assert _nn_tsp_length is nn_tour_length, "base._nn_tsp_length is separate"


def test_no_module_redefines_the_tour():
    """A future copy would pass the identity test only until someone edits it."""
    import pathlib, re
    for path in ("lib/sim_metrics.py", "lib/baselines/base.py",
                 "lib/baselines/carlsson.py", "lib/baselines/temporal_only.py"):
        src = pathlib.Path(path).read_text()
        assert not re.search(r"^def _?nn_t(our|sp_route|sp_length)\(", src, re.M), (
            f"{path} defines its own nearest-neighbour tour; import it from "
            f"lib.geometry instead")


def test_cumulative_is_the_ride_and_total_includes_the_return():
    """The two quantities must stay distinct: users ride one, the provider drives the other."""
    depot = np.array([0.0, 0.0])
    pts = np.array([[3.0, 0.0], [3.0, 4.0]])
    order, cum, total = nn_tour(depot, pts)
    assert list(order) == [0, 1], order
    assert abs(cum[0] - 3.0) < 1e-12 and abs(cum[1] - 7.0) < 1e-12, cum
    # return leg from (3,4) back to the depot is 5
    assert abs(total - 12.0) < 1e-12, total
    assert total > cum[-1], "total must include the return leg the last user does not ride"


def test_empty_and_single_point():
    depot = np.array([1.0, 1.0])
    o, c, t = nn_tour(depot, np.empty((0, 2)))
    assert len(o) == 0 and len(c) == 0 and t == 0.0
    o, c, t = nn_tour(depot, np.array([[4.0, 5.0]]))
    assert abs(c[0] - 5.0) < 1e-12 and abs(t - 10.0) < 1e-12, (c, t)


def test_one_fleet_rule_for_every_partition_evaluator():
    """simulate_design and evaluate_design must size a fleet the same way.

    They did not. evaluate_design supplied the demand moments and got the
    model's rule (Proposition thm:fleet_lb); simulate_design called
    _effective_fleet_size positionally, supplied nothing, and fell through to
    the utilisation proxy ceil(tour/(speed*T)). The joint methods reach their
    sweep numbers through simulate_design, so they were being sized by the proxy
    while the same design evaluated by evaluate_design got the chance
    constraints.

    The proxy under-counted: on the 5x5 grid at Lambda=100 it gave the joint
    design 3 vehicles where the chance constraints require 6, because short
    intervals need vehicles that a utilisation ratio cannot see. At the sweep's
    fleet_cost_rate of 4.0 that is 12 units of provider cost the joint design
    was not being charged.
    """
    import inspect
    from lib.baselines.base import simulate_design, evaluate_design
    for f in (simulate_design, evaluate_design):
        p = inspect.signature(f).parameters
        for name in ("chance_eps", "vehicle_capacity", "speed_kmh"):
            assert name in p, f"{f.__name__} is missing {name}"
    import pathlib
    src = pathlib.Path("lib/baselines/base.py").read_text()
    sim = src[src.index("def simulate_design("):src.index("def evaluate_design(")]
    assert "optimal_fleet_from_moments" in sim, (
        "simulate_design must size its fleet by the model's rule, not a proxy")


def test_carlsson_uses_the_shared_fleet_rule():
    """Carlsson had no fleet decision, so its fleet is an evaluation choice.

    It must therefore follow the common standard rather than a proxy of its own.
    TemporalOnly is deliberately excluded: it optimises its fleet in an APT LP,
    which is part of its method, not an evaluation artefact.
    """
    import pathlib
    src = pathlib.Path("lib/baselines/carlsson.py").read_text()
    assert "optimal_fleet_from_moments" in src, (
        "carlsson must size its effective fleet by the shared rule")
    assert "_effective_fleet_size(float(avg_route_km" not in src, (
        "carlsson still calls the utilisation proxy")


def test_one_linehaul_and_one_alpha():
    """K_i and the BHH alpha must each have a single definition."""
    import pathlib, re
    from lib.moments import round_trip_linehaul, bhh_alpha
    from lib.baselines.base import _bhh_alpha
    assert _bhh_alpha is bhh_alpha, "base._bhh_alpha is a separate implementation"
    sim = pathlib.Path("lib/baselines/base.py").read_text()
    body = sim[sim.index("def simulate_design("):sim.index("def evaluate_design(")]
    assert "K_dist[d] =" not in body, (
        "simulate_design computes a K_dist again; its tour already includes the "
        "depot legs, so the value is unused and can only disagree with "
        "evaluate_design's")


if __name__ == "__main__":
    print("shared evaluation primitives")
    check("one tour implementation", test_one_tour_implementation)
    check("no module redefines the tour", test_no_module_redefines_the_tour)
    check("cumulative vs total stay distinct", test_cumulative_is_the_ride_and_total_includes_the_return)
    check("empty and single point", test_empty_and_single_point)
    check("one fleet rule for partition evaluators", test_one_fleet_rule_for_every_partition_evaluator)
    check("carlsson uses the shared fleet rule", test_carlsson_uses_the_shared_fleet_rule)
    check("one linehaul and one alpha", test_one_linehaul_and_one_alpha)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
