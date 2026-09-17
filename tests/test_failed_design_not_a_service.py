#!/usr/bin/env python3
"""A design the method failed to produce must not be scored as a free service.

FRDetour falls back to a ServiceDesign with no routes when Benders returns
nothing.  Evaluated, that design has zero fleet, zero travel and zero wait, so
its aggregate cost is 0.0 -- cheaper than any real service, and it sorted to the
top of the panel.  It did: Multi-FR led six of LA's and Manhattan's aggregate
cells at wr=10 with a score of 0.0, with a fleet of zero vehicles.
"""

from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from two_panel_report import _aggregate_point, _not_a_service, _rank


def _row(**kw):
    base = dict(baseline="Multi-FR (Jacquillat)", Lambda=25.0, wr=10.0)
    base.update({"Provider cost": 40.0, "User Total (h)": 0.2,
                 "Raw fleet": 4, "Total travel": 12.0,
                 "Dispatch interval (h)": 0.5,
                 "capacity_infeasible": False})
    base.update(kw)
    return base


class FailedDesignTests(unittest.TestCase):
    def test_zero_fleet_and_zero_travel_is_not_a_service(self):
        self.assertTrue(_not_a_service(
            _row(**{"Raw fleet": 0, "Total travel": 0.0,
                    "Provider cost": 0.0, "User Total (h)": 0.0})))

    def test_an_explicit_failure_flag_is_honoured(self):
        self.assertTrue(_not_a_service(_row(design_failed="Benders found nothing")))

    def test_a_real_design_is_a_service(self):
        self.assertFalse(_not_a_service(_row()))

    def test_capacity_infeasible_still_counts(self):
        self.assertTrue(_not_a_service(_row(capacity_infeasible=True)))

    def test_the_null_design_is_marked_and_sorted_last(self):
        """It costs 0.0, so sorting on cost alone puts it first."""
        null = _row(**{"Raw fleet": 0, "Total travel": 0.0,
                       "Provider cost": 0.0, "User Total (h)": 0.0})
        real = _row()
        pts = {
            "Multi-FR (Jacquillat)": _aggregate_point(null, 25.0, 10.0),
            "Joint-Nom": _aggregate_point(real, 25.0, 10.0),
        }
        self.assertTrue(pts["Multi-FR (Jacquillat)"]["infeasible"])
        self.assertFalse(pts["Joint-Nom"]["infeasible"])
        self.assertLess(pts["Multi-FR (Jacquillat)"]["cost"], pts["Joint-Nom"]["cost"],
                        "the null design really is cheaper on cost alone -- "
                        "which is exactly why cost cannot be the only sort key")
        self.assertEqual(sorted(pts, key=_rank(pts))[-1], "Multi-FR (Jacquillat)")


if __name__ == "__main__":
    unittest.main()
