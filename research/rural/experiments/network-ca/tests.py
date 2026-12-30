"""Exhaust small deterministic examples. The comparisons do not use sampled trips."""

from itertools import permutations, product
import numpy as np
from math import factorial
from model import *
from grid import ref4, grid_check
from run import dp
from cpp import postman, dense_lower, gap_fraction
from scipy.integrate import quad
from continuous import *


def brute(d, ids):
    if not len(ids):
        return 0.0
    return min(sum(d[i, j] for i, j in zip((0,) + perm, perm + (0,))) for perm in permutations(ids))


def check():
    assert postman([(0, 1), (1, 2), (2, 0)], [2, 2, 2]) == 6
    assert postman([(0, 1), (1, 2)], [2, 2]) == 8
    for b in [1, 2, 4, 8, 24, 150]:
        for p in [0.0, 0.1, 0.5, 1.0]:
            expected = quad(lambda u: (1.0 - p * u) ** b * (-np.log(u)), 0.0, 1.0)[0]
            assert abs(gap_fraction(p, b) - expected) < 1.0e-7
        assert dense_lower(8.0, [0.5, 0.5], [2.0, 2.0], b) <= 8 * b / (b + 1)
    for panel in panels():
        d, ell, cnt = make_arrays(panel)
        T = exact_table(d)
        G = incidence(len(cnt))
        # exact reconstruction and cut validity on every subset of the county
        A, w = fit(d)
        induced = (G @ A.T > 0) @ w
        assert np.min(T - induced) > -1.0e-7
        hit = G @ G.T > 0
        assert np.max(abs(hit @ mobius(T) - T)) < 1.0e-8
        k = min(5, len(cnt))
        for i in range(1 << k):
            assert np.isclose(T[i], brute(d, tuple(1 + np.where(G[i] > 0)[0])))
        small = d[: k + 1, : k + 1]
        z = cnt[:k] / sum(cnt[:k])
        for b in [2, 3, 4]:
            actual = sum(
                np.prod(z[list(key)]) * T[sum(1 << x for x in set(key))]
                for key in product(range(k), repeat=b)
            )
            assert np.isclose(actual, evaluate(z, b, np.zeros(k), reference(small)))
        val = ref4(small)
        assert np.isclose(val, evaluate(np.ones(k), 4, np.zeros(k), reference(small)))
    for n in (3, 5, 7, 9):
        cyc = np.arange(n + 1)
        d = abs(cyc[:, None] - cyc)
        d = np.minimum(d, n + 1 - d)
        A, w = fit(d)
        T = exact_table(d)
        assert np.max(abs((incidence(n) @ A.T > 0) @ w - T)) < 1.0e-7
    # Continuous cycle and tree formulas for uniform edge demand
    for b in [1, 2, 3, 4, 8, 24]:
        ed = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
        cuts = np.c_[np.zeros(7), incidence(3)[1:]]
        z = np.ones(4)
        sign = balanced_signs(ed, cuts, z)
        w = continuous_fit(ed, z, z, cuts, b, sign)
        assert abs(2 * cut_hits(ed, z, cuts, b, sign) @ w - 4 * (1 - 2.0 ** (-b))) < 1.0e-8
        ed = np.array([[0, 1], [1, 2], [2, 3]])
        z = np.ones(3)
        w = continuous_fit(ed, z, z, cuts, b)
        assert abs(2 * cut_hits(ed, z, cuts, b) @ w - 6 * b / (b + 1)) < 1.0e-8
    # Compare minimax set packing to brute-force allocation of areas, vehicles and sizes.
    n = 4
    V = 3
    Z = (np.arange((2**n) * (V + 1) * 4).reshape(2**n, V + 1, 4) * 37 + 11) % 41 + 1.0
    Z[:, 0, :] = np.inf
    Z[:, :, 0] = np.inf
    Z[0] = np.inf
    best = np.inf
    for k in range(1, V + 1):
        for labels in product(range(k), repeat=n):
            if len(set(labels)) < k:
                continue
            masks = [sum(1 << i for i, j in enumerate(labels) if j == t) for t in range(k)]
            for fleets in product(range(1, V + 1), repeat=k):
                if sum(fleets) <= V:
                    best = min(best, max(min(Z[a, v]) for a, v in zip(masks, fleets)))
    assert best == dp(Z, V)[0]
    print("All deterministic checks passed.")


if __name__ == "__main__":
    check()
