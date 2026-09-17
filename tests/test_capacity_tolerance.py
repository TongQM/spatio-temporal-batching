#!/usr/bin/env python3
"""The screen must not reject a design for sitting exactly on the constraint.

The joint model CLIPS each district's headway to its capacity bound, so an
optimal design at a binding regime lands exactly at lambda_bar.  The screen then
recomputes the load independently -- the model uses the CQCP's worst-case mass
(x_star^2, accurate to solver tolerance), the screen uses the exact nominal mass
-- and the two agree only to about 1e-8 relative.

With an absolute 1e-9 tolerance the screen was stricter than the optimiser's own
precision, so it rejected designs that satisfy the constraint.  Measured on
Pittsburgh: load 7.689578588972562 against a limit of 7.689578291630865, a gap
of 3e-7, which killed five of nine cells in the policy ablation -- every one of
them at w_r=1, where capacity binds and the clip fires.

The tolerance therefore has to scale with the limit, and still catch a real
violation.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.capacity import feasibility
from lib.baselines.base import ServiceDesign
from lib.fleet_sizing import lambda_bar


class _Geo:
    short_geoid_list = ["B0", "B1"]
    pos = {"B0": (0.0, 0.0), "B1": (1000.0, 0.0)}

    def get_area(self, _):
        return 1.0


def _design_at_load(load, Lambda, mass):
    """One district whose headway puts it at exactly `load` riders per dispatch."""
    a = np.zeros((2, 2))
    a[0, 0] = a[1, 0] = 1
    return ServiceDesign(name="X", assignment=a, depot_id="B0",
                         district_roots=["B0"],
                         dispatch_intervals={"B0": load / (Lambda * mass)})


class CapacityToleranceTests(unittest.TestCase):
    def setUp(self):
        self.Q, self.eps, self.L = 12.0, 0.05, 50.0
        self.limit = lambda_bar(self.Q, self.eps)
        self.prob = {"B0": 0.5, "B1": 0.5}   # one district holds all of it
        self.mass = 1.0

    def _check(self, load):
        d = _design_at_load(load, self.L, self.mass)
        return feasibility(d, _Geo(), self.prob, self.L, self.Q, self.eps)

    def test_a_design_exactly_on_the_bound_is_feasible(self):
        self.assertTrue(self._check(self.limit).feasible)

    def test_the_measured_pittsburgh_discrepancy_is_tolerated(self):
        """3e-7 over: the optimiser's own accuracy, not a violation."""
        chk = self._check(self.limit + 2.973416970419862e-07)
        self.assertTrue(chk.feasible,
                        f"rejected a design {chk.max_load - chk.limit:.2e} over "
                        f"the bound -- inside the solver's precision")

    def test_a_design_comfortably_under_is_feasible(self):
        self.assertTrue(self._check(self.limit * 0.5).feasible)

    def test_a_real_violation_is_still_caught(self):
        """The tolerance must not become a licence to overload the vehicle."""
        for factor in (1.01, 1.5, 2.0):
            with self.subTest(factor=factor):
                self.assertFalse(self._check(self.limit * factor).feasible)

    def test_the_tolerance_is_relative_not_absolute(self):
        """A large limit needs a proportionally larger slack, and vice versa.

        An absolute tolerance is either too tight for a big lambda_bar or too
        loose for a small one; the discrepancy it must absorb comes from a
        relative solver accuracy.
        """
        big = lambda_bar(200.0, 0.05)
        a = np.zeros((2, 2))
        a[0, 0] = a[1, 0] = 1
        d = ServiceDesign(name="X", assignment=a, depot_id="B0",
                          district_roots=["B0"],
                          dispatch_intervals={"B0": big * (1 + 1e-9) / self.L})
        self.assertTrue(feasibility(d, _Geo(), self.prob, self.L, 200.0,
                                    self.eps).feasible)


if __name__ == "__main__":
    unittest.main()
