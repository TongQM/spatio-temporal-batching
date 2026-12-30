import unittest
import numpy as np
from model import bounds, samples


class GeometryTests(unittest.TestCase):
    def test_center_does_not_move_when_width_shrinks(self):
        for d in [2, 7.5, 10, 14, 18]:
            for w in [0.5, 1, 2]:
                b = bounds(w, d)
                np.testing.assert_allclose((b[:, 0] + b[:, 1]) / 2, [-d / 2, d / 2])
                np.testing.assert_allclose((b[:, 2] + b[:, 3]) / 2, 10)
                self.assertTrue(np.all(b[:, 0] >= -10) and np.all(b[:, 1] <= 10))

    def test_invalid_width_is_rejected_instead_of_clipped(self):
        with self.assertRaises(ValueError):
            bounds(8, 18)

    def test_uniform_is_exactly_independent_of_cluster_parameters(self):
        rng = np.random.default_rng(12)
        raw = rng.random((1000, 4))
        a = samples(0, 2, 2, raw)
        b = samples(0, 2, 18, raw)
        np.testing.assert_array_equal(a, b)

    def test_cluster_mean_and_geographic_share(self):
        # Antithetic destination pairs establish symmetry without sampling noise.
        raw = np.array([[0, 0.1, 0.1, 0.2], [0, 0.9, 0.9, 0.8]])
        a = samples(1, 2, 18, raw)
        np.testing.assert_allclose(a.mean(0), [0, 10])
        self.assertEqual(np.sum(a[:, 0] < 0), 1)

    def test_uniform_region(self):
        raw = np.array([[0.5, 0, 0, 0], [0.5, 1, 1, 1]])
        np.testing.assert_allclose(samples(0, 2, 10, raw), [[-10, 4], [10, 16]])


if __name__ == "__main__":
    unittest.main()
