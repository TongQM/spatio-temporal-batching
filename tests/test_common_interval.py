#!/usr/bin/env python3
"""One headway for every district: the temporal lever of the 2x2 ablation.

The joint model gives each district its own C_i.  Whether that DIFFERENTIATION
is worth anything is a separate question from whether optimizing the partition
is, and the two have never been separated -- the comparison has always been
against an external method with an arbitrarily fixed headway, which confounds
"a common interval is worse" with "their interval was badly chosen".

Holding the partition fixed and giving every district the same optimized C-bar
isolates it: any gap is the value of temporal differentiation alone.
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from lib.baselines.base import ServiceDesign, with_common_interval


def _design():
    a = np.zeros((4, 4))
    a[0, 0] = a[1, 0] = 1
    a[2, 2] = a[3, 2] = 1
    return ServiceDesign(
        name="Joint-Nom", assignment=a, depot_id="B0",
        district_roots=["B0", "B2"],
        dispatch_intervals={"B0": 0.4, "B2": 0.7},
        vehicles_by_district={"B0": 2, "B2": 1},
    )


class CommonIntervalTests(unittest.TestCase):
    def test_every_district_gets_the_same_headway(self):
        d = with_common_interval(_design(), 0.5)
        self.assertEqual(d.dispatch_intervals, {"B0": 0.5, "B2": 0.5})

    def test_the_partition_is_untouched(self):
        """Only the temporal lever moves; the spatial one must not."""
        src = _design()
        d = with_common_interval(src, 0.5)
        self.assertEqual(d.district_roots, src.district_roots)
        self.assertEqual(d.depot_id, src.depot_id)
        np.testing.assert_array_equal(d.assignment, src.assignment)

    def test_the_original_is_not_mutated(self):
        """_scaled learned this the hard way: mutating rewrites the memo."""
        src = _design()
        with_common_interval(src, 0.5)
        self.assertEqual(src.dispatch_intervals, {"B0": 0.4, "B2": 0.7})

    def test_the_stale_fleet_is_dropped(self):
        """vehicles_by_district was sized for the OLD headway."""
        d = with_common_interval(_design(), 0.5)
        self.assertEqual(d.vehicles_by_district, {})

    def test_it_is_recognisable_as_a_common_interval_design(self):
        from lib.baselines.base import serialize_design
        d = with_common_interval(_design(), 0.5)
        s = serialize_design(d, ["B0", "B1", "B2", "B3"])
        self.assertTrue(s["common_interval"])
        self.assertFalse(serialize_design(_design(), ["B0", "B1", "B2", "B3"])["common_interval"])

    def test_a_non_positive_interval_is_refused(self):
        """A zero headway is not 'dispatch continuously', it is a divide by zero."""
        for bad in (0.0, -0.1):
            with self.assertRaises(ValueError):
                with_common_interval(_design(), bad)

    def test_a_design_with_no_intervals_is_left_alone(self):
        """OD and VCC have no districts to give a common headway to."""
        d = ServiceDesign(name="OD", service_mode="fully_od")
        self.assertEqual(with_common_interval(d, 0.5).dispatch_intervals, {})


if __name__ == "__main__":
    unittest.main()
