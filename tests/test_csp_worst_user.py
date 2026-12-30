"""Worst-user tail statistics of locked v4 designs (lib/campaign/csp_worst_user.py)."""
import unittest

import numpy as np

from lib.campaign.csp_worst_user import day_worst, rider_tail


def _pax(rng, S=30, n=900):
    scen = np.sort(rng.integers(0, S, n)).astype(np.int32)
    wait = rng.exponential(0.1, n).astype(np.float32)
    total = wait + rng.uniform(0.05, 0.3, n).astype(np.float32)
    return {"scen": scen, "wait": wait, "total": total, "block": rng.integers(0, 5, n).astype(np.int32)}


class TestWorstUser(unittest.TestCase):
    def test_day_worst_marks_empty_days(self):
        v = np.array([1.0, 3.0, 2.0])
        dw = day_worst(v, np.array([0, 0, 2]), 4)
        self.assertEqual(dw[0], 3.0)
        self.assertEqual(dw[2], 2.0)
        self.assertTrue(np.isnan(dw[1]) and np.isnan(dw[3]))

    def test_identity_replicate_reproduces_points(self):
        rng = np.random.default_rng(3)
        pax = _pax(rng)
        S = 30
        t = rider_tail(pax, S, np.ones((1, S), dtype=np.int64))
        for k in ("day_worst_trip_min", "p99_trip_min", "day_worst_wait_min", "p99_wait_min",
                  "mean_trip_min"):
            self.assertAlmostEqual(t["boot"][k][0], t["point"][k], places=9, msg=k)
        trip = pax["total"].astype(float) * 60
        self.assertAlmostEqual(t["point"]["p99_trip_min"], float(np.quantile(trip, .99, method="inverted_cdf")))
        self.assertAlmostEqual(t["point"]["max_trip_min"], float(trip.max()))
        per_day = [trip[pax["scen"] == s].max() for s in range(S) if np.any(pax["scen"] == s)]
        self.assertAlmostEqual(t["point"]["day_worst_trip_min"], float(np.mean(per_day)))

    def test_doubling_a_day_weights_it_twice(self):
        rng = np.random.default_rng(4)
        pax = _pax(rng, S=3, n=60)
        W = np.array([[2, 1, 0]])
        t = rider_tail(pax, 3, W)
        trip = pax["total"].astype(float) * 60
        m = [trip[pax["scen"] == s].max() for s in range(3)]
        self.assertAlmostEqual(t["boot"]["day_worst_trip_min"][0], (2 * m[0] + m[1]) / 3)


if __name__ == "__main__":
    unittest.main()
