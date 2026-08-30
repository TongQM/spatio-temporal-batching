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


if __name__ == "__main__":
    print("shared evaluation primitives")
    check("one tour implementation", test_one_tour_implementation)
    check("no module redefines the tour", test_no_module_redefines_the_tour)
    check("cumulative vs total stay distinct", test_cumulative_is_the_ride_and_total_includes_the_return)
    check("empty and single point", test_empty_and_single_point)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
