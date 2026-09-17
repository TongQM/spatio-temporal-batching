#!/usr/bin/env python3
"""The sanity checker must catch real defects and not cry wolf on healthy rows.

Both directions matter.  A check that fires on a legitimate design gets muted,
and a muted check catches nothing -- which is how a fleet of zero vehicles
reached the top of six aggregate cells.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "scripts", "experiments"))

from check_sweep_sanity import check


def _row(**kw):
    row = {
        "baseline": "Joint-Nom",
        "Lambda": 25.0, "wr": 1.0,
        "Wait (h)": 0.25, "In-vehicle (h)": 0.1, "Walk (h)": 0.0,
        "User Total (h)": 0.35,
        "Provider cost": 40.0, "User cost": 8.75, "Total cost": 48.75,
        "Raw fleet": 3, "Total travel": 12.0,
        "Dispatch interval (h)": 0.5,
        "capacity_infeasible": False,
        "selection_candidates": [{"provider_cost": 40.0, "user_time_h": 0.35}] * 5,
    }
    row.update(kw)
    return row


def _tree(rows, horizon=6.0):
    d = tempfile.mkdtemp()
    for i, row in enumerate(rows, 1):
        sub = os.path.join(d, "city", row["baseline"].split()[0].lower())
        os.makedirs(sub, exist_ok=True)
        with open(os.path.join(sub, f"setting_{i:02d}.json"), "w") as fh:
            json.dump({"experiment": {"horizon_h": horizon}, "row": row}, fh)
    return d


class SanityCheckTests(unittest.TestCase):
    def _problems(self, rows, **kw):
        _, _, problems, notes = check(_tree(rows), **kw)
        return problems, notes

    def test_a_healthy_row_raises_nothing(self):
        problems, _ = self._problems([_row()])
        self.assertEqual(problems, [], problems)

    def test_a_long_headway_is_not_a_backed_up_queue(self):
        """T/2 with a 3 h headway is 1.5 h of wait by construction.

        Comparing the wait to the horizon alone reported a short smoke horizon
        as a defect, which is how a useful check becomes noise.
        """
        problems, _ = self._problems(
            [_row(**{"Wait (h)": 1.5, "User Total (h)": 1.6,
                     "Dispatch interval (h)": 3.0})],
            max_wait_h=1.0)
        self.assertEqual(problems, [], problems)

    def test_a_wait_far_past_the_headway_is_caught(self):
        problems, _ = self._problems(
            [_row(**{"Wait (h)": 5.0, "User Total (h)": 5.1,
                     "Dispatch interval (h)": 0.5})],
            max_wait_h=1.0)
        self.assertTrue(any("queue is not clearing" in p for p in problems), problems)

    def test_user_total_must_match_its_components(self):
        problems, _ = self._problems([_row(**{"User Total (h)": 9.9})])
        self.assertTrue(any("User Total" in p for p in problems), problems)

    def test_total_cost_must_match_provider_plus_user(self):
        problems, _ = self._problems([_row(**{"Total cost": 1.0})])
        self.assertTrue(any("Total cost" in p for p in problems), problems)

    def test_a_zero_fleet_row_is_a_problem(self):
        problems, _ = self._problems(
            [_row(**{"Raw fleet": 0, "Total travel": 0.0})])
        self.assertTrue(any("failed design" in p for p in problems), problems)

    def test_an_infeasible_winner_is_a_problem(self):
        problems, _ = self._problems([_row(capacity_infeasible=True,
                                           infeasible_reason="capacity")])
        self.assertTrue(any("does not fit the vehicle" in p for p in problems),
                        problems)

    def test_a_return_time_failure_is_named_as_such(self):
        """One flag covers both screens, so the reason must say which bound."""
        problems, _ = self._problems([_row(capacity_infeasible=True,
                                           infeasible_reason="return_time")])
        self.assertTrue(any("cannot return in time" in p for p in problems),
                        problems)

    def test_a_grid_missing_everywhere_is_only_a_note(self):
        """A corner mode records no grid; that is its shape, not a defect."""
        rows = [_row(baseline="OD", selection_candidates=None) for _ in range(3)]
        problems, notes = self._problems(rows)
        self.assertEqual(problems, [], problems)
        self.assertTrue(any("PER-RIDER" in n for n in notes), notes)

    def test_a_grid_missing_sometimes_is_the_capacity_fallback(self):
        rows = [_row(), _row(selection_candidates=None)]
        problems, _ = self._problems(rows)
        self.assertTrue(any("capacity fallback" in p for p in problems), problems)

    def test_a_service_carrying_nobody_is_caught(self):
        """Rejected riders walk, so a collapsed service looks cheap.

        VCC at Lambda=100 in Pittsburgh: 0.1 min in-vehicle against 34.6 min of
        walking, with provider cost FALLING from 76 to 30 as demand doubled.
        """
        problems, _ = self._problems(
            [_row(baseline="VCC", **{"Wait (h)": 0.0, "In-vehicle (h)": 0.0017,
                                     "Walk (h)": 0.577, "User Total (h)": 0.5787,
                                     "Provider cost": 30.29, "User cost": 0.5787,
                                     "Total cost": 30.87, "Total travel": 10.29})])
        self.assertTrue(any("almost no one is being carried" in p for p in problems),
                        problems)

    def test_a_service_with_real_ridership_and_some_walking_is_fine(self):
        """Chicago's Lambda=100 row: 0.9 min in-vehicle, 9.9 min walk."""
        problems, _ = self._problems(
            [_row(baseline="VCC", **{"Wait (h)": 0.01, "In-vehicle (h)": 0.015,
                                     "Walk (h)": 0.165, "User Total (h)": 0.19,
                                     "Provider cost": 60.25, "User cost": 0.19,
                                     "Total cost": 60.44, "Total travel": 40.25})])
        self.assertEqual(problems, [], problems)

    def test_a_missing_service_is_caught(self):
        problems, _ = self._problems([_row()], expect_services=8)
        self.assertTrue(any("expected 8" in p for p in problems), problems)


if __name__ == "__main__":
    unittest.main()
