"""Deterministic cross-checks on small examples. Exhaustive summation is for testing only."""

from itertools import product, permutations
import numpy as np
from four import FourNN
from analytic_rides import AnalyticRide
from tree_model import tree_means


def enumerate_law(d, p, b, kind, order=None):
    R = S = 0.0
    for z in product(range(1, len(d)), repeat=b):
        weight = np.prod([p[i - 1] for i in z])
        left = list(z)
        x = 0
        clock = 0.0
        total = 0.0
        anchor = 0
        while left:
            if kind == "fixed":
                y = min(left, key=order.index)
            else:
                root = x if kind == "nn" else anchor
                y = min(left, key=lambda j: (d[root, j], j))
            if len(left) == b:
                anchor = y
            clock += d[x, y]
            total += clock
            left.remove(y)
            x = y
        R += weight * total / b
        S += weight * (clock + d[x, 0])
    return np.array([R, S])


def main():
    d = np.array(
        [[0.0, 2, 5, 7, 3], [2, 0, 3, 5, 1], [5, 3, 0, 2, 4], [7, 5, 2, 0, 6], [3, 1, 4, 6, 0]]
    )
    ds = [
        d,
        d + np.arange(5)[:, None] * 0.1 - np.arange(5)[None, :] * 0.1,
        np.array(
            [
                [0.0, 4.0, 4.0, 7.0, 5.0],
                [3.0, 0.0, 3.0, 5.0, 6.0],
                [3.0, 4.0, 0.0, 2.0, 5.0],
                [6.0, 5.0, 5.0, 0.0, 4.0],
                [4.0, 4.0, 4.0, 6.0, 0.0],
            ]
        ),
    ]
    order = [3, 2, 4, 1]
    for t in ds:
        fixed = AnalyticRide(t, False, order)
        adapt = AnalyticRide(t)
        nn = FourNN(t)
        for p in [[0.1, 0.3, 0.4, 0.2], [1.0, 0.0, 0.0, 0.0], [0.35, 0.0, 0.25, 0.40]]:
            for b in [1, 2, 3, 4, 5]:
                ref = enumerate_law(t, p, b, "fixed", order)
                assert np.allclose(ref, fixed(p, b), rtol=0, atol=1.0e-10)
                ref = enumerate_law(t, p, b, "pivot")
                assert np.allclose(ref, adapt(p, b), rtol=0, atol=1.0e-10)
                if b <= 3:
                    assert np.allclose(ref, enumerate_law(t, p, b, "nn"), rtol=0, atol=1.0e-10)
                if b == 4:
                    err = abs(enumerate_law(t, p, b, "nn") - nn(p))
                    assert err[0] < nn.ride_bound + 1.0e-10 and err[1] < nn.cycle_bound + 1.0e-10
    par = [-1, 0, 0, 1, 1, 2]
    lengths = [0.0, 3.0, 2.0, 4.0, 3.0, 5.0]
    dist = np.full((6, 6), np.inf)
    np.fill_diagonal(dist, 0.0)
    for i in range(1, 6):
        dist[i, par[i]] = dist[par[i], i] = lengths[i]
    for k in range(6):
        dist = np.minimum(dist, dist[:, k, None] + dist[k, None, :])
    for pp in [[0.0, 0.1, 0.2, 0.15, 0.25, 0.3], [0.0, 0.0, 0.0, 0.15, 0.25, 0.6]]:
        for b in [1, 2, 3, 4, 5, 8, 18]:
            opt, cycle, seq, rand = tree_means(par, lengths, pp, b, True)
            allval = []
            for rev1, rev2 in product([False, True], repeat=2):
                l = [1] + ([4, 3] if rev1 else [3, 4])
                o = [2, 5] + l if rev2 else l + [2, 5]
                v, rt = AnalyticRide(dist, False, o)(pp[1:], b)
                if b == 4:
                    assert np.allclose([v, rt], enumerate_law(dist, pp[1:], 4, "fixed", o))
                assert abs(rt - cycle) < 1e-10
                allval.append(v)
            assert abs(min(allval) - opt) < 1e-10
            assert abs(np.mean(allval) - rand) < 1e-10
            assert abs(AnalyticRide(dist, False, seq[1:])(pp[1:], b)[0] - opt) < 1e-10
            if pp[1] == 0:
                assert abs(rand - cycle / 2) < 1.0e-10
    print(
        "Passed deterministic tests for ordered routes, pivot routes, four-rider NN, tree order and random reversal."
    )


if __name__ == "__main__":
    main()
