"""Exact rational enumeration for finite-batch-rides.tex (standard Python 3).

The queue calculation uses an analytic bound with an exponential series
rounded upward in rational arithmetic. The checks do not fit a queue model.
"""

from fractions import Fraction as F
from itertools import product, permutations
from math import prod, factorial
from collections import defaultdict
from random import Random


def latency(start, d, order):
    travel = total = 0
    for x in order:
        travel += d[start][x]
        total += travel
        start = x
    return F(total, len(order)), travel + d[start][0]


def nearest(d, xs):
    remain = list(xs)
    order = []
    here = 0
    while remain:
        pos = min(range(len(remain)), key=lambda j: d[here][remain[j]])
        here = remain.pop(pos)
        order.append(here)
    return order


def outcomes(p, b):
    for xs in product(p, repeat=b):
        yield xs, prod(p[x] for x in xs)


def verify_counterexample():
    # Vertex 0 is the common hub. Short links take 13 minutes each.
    edges = [(0, x) for x in range(1, 6)] + [(1, 2), (1, 3), (2, 3), (4, 5), (1, 4), (2, 5), (3, 5)]
    d = [[0 if x == y else 999 for y in range(6)] for x in range(6)]
    for x, y in edges:
        d[x][y] = d[y][x] = 13
    for k, x, y in product(range(6), repeat=3):
        d[x][y] = min(d[x][y], d[x][k] + d[k][y])
    stats = []
    for label, weights in [("A", [10, 1, 9, 10, 10]), ("B", [1, 10, 9, 10, 10])]:
        p = {i + 1: F(x, 40) for i, x in enumerate(weights)}
        left = {x: 2 * p[x] for x in (1, 2, 3)}
        right = {x: 2 * p[x] for x in (4, 5)}
        assert sum(left.values()) == sum(right.values()) == 1
        joint = defaultdict(F)
        marginal = defaultdict(F)
        for (x, y), mass in outcomes(p, 2):
            joint[(x <= 3, y <= 3, d[x][y])] += mass
            marginal[d[x][y]] += mass
        assert marginal == {0: F(191, 800), 13: F(409, 800), 26: F(1, 4)}
        means = []
        for law, cap in [(p, 65), (left, 52), (right, 52)]:
            mean = disp = F()
            for xs, mass in outcomes(law, 3):
                x, y, z = xs
                ride, s = latency(0, d, nearest(d, xs))
                assert ride == 13 + F(2 * min(d[x][y], d[x][z]) + d[y][z], 3)
                assert s <= cap
                mean += mass * ride
                disp += mass * abs(d[x][y] - d[x][z])
            ed = sum(w * d[x][y] for (x, y), w in outcomes(law, 2))
            assert mean == 13 + ed - disp / 3
            means.append(mean)
            if law == p:
                print(label, "pair mean", ed, "E|d12-d13|", disp, "global ride", mean)
        stats.append((joint, means))
    assert stats[0][0] == stats[1][0]
    A, B = [v for joint, v in stats]
    assert A[1:] == B[1:] == [F(21619, 1200), F(52, 3)]
    assert (A[0], B[0]) == (F(73463, 3200), F(14833, 640))

    # Positive rational upper bounds on exp(x) from geometric tail domination.
    def exp_upper(x, n=100):
        assert 0 < x < n + 2
        return sum(x**j / factorial(j) for j in range(n + 1)) + x ** (n + 1) / factorial(n + 1) / (
            1 - x / F(n + 2)
        )

    def wait(k, t):
        z = exp_upper(F(t, 5)) / 2**27
        assert z < 1
        return 5 * 2 ** (2 * (k - 1)) * z / (1 - z)

    qg, qp = wait(1, 65), wait(2, 52)
    assert qg < F(166, 10000) and qp < F(49, 10000)
    g1, g2, split = A[0] + 5, B[0] + 5, 10 + max(A[1:])
    assert g1 + qg < split and split + qp < g2
    ext = F(1, 100)
    qge, qpe = wait(1, 65 + 6 * ext), wait(2, 52 + 6 * ext)
    assert qge < F(17, 1000) and qpe < F(5, 1000)
    assert g1 + qge + 3 * ext < split and split + qpe + 3 * ext < g2
    print("Continuous variant: queue bounds", float(qge), float(qpe))
    # Coefficient of epsilon when replacing law A by (1-epsilon)*A + epsilon*B.
    left = {i: F(v, 40) for i, v in enumerate((10, 1, 9, 10, 10), 1)}
    right = {i: F(v, 40) for i, v in enumerate((1, 10, 9, 10, 10), 1)}

    def ride(x):
        return latency(0, d, nearest(d, x))[0]

    def mixture(t):
        f = {i: (1 - t) * left[i] + t * right[i] for i in left}
        return sum(prob * ride(xs) for xs, prob in outcomes(f, 3))

    derivative = (
        -11 * mixture(0) + 18 * mixture(F(1, 3)) - 9 * mixture(F(2, 3)) + 2 * mixture(1)
    ) / 2
    value = 0
    for i in range(3):
        for ys, prob in outcomes(left, 2):
            for x, px in right.items():
                value += px * prob * ride(ys[:i] + (x,) + ys[i:])
    assert derivative == value - 3 * mixture(0)
    print("Directional derivative of global ride from A toward B:", float(derivative))
    print("Upper bounds on waits:", float(qg), float(qp))
    print(
        "Full time brackets:",
        [(float(t), float(t + q)) for t, q in [(g1, qg), (g2, qg), (split, qp)]],
    )
    print("Minimum winning margins, minutes:", float(split - g1 - qg), float(g2 - split - qp))


def verify_bounds():
    # Test arbitrary short sequences on nonuniform metric graphs. Node 0 is depot.
    rng = Random(239)
    count = 0
    for t in range(20):
        d = [[0] * 7 for _ in range(7)]
        for j in range(1, 7):
            for i in range(j):
                d[i][j] = d[j][i] = rng.randrange(1, 21)
        for k, x, y in product(range(7), repeat=3):
            d[x][y] = min(d[x][y], d[x][k] + d[k][y])
        r = d[0]
        for b in range(2, 8):
            xs = tuple(rng.randrange(1, 7) for _ in range(b))
            pairs = sum(d[xs[i]][xs[j]] for i in range(b) for j in range(i + 1, b))
            r_nn = latency(0, d, nearest(d, xs))[0]
            assert r_nn <= min(r[x] for x in xs) + F(pairs, b)
            if b == 2:
                assert r_nn == min(r[x] for x in xs) + F(pairs, b)
            # Two arbitrary cores plus uncovered background at 3 and 6.
            cores = [(1, 2), (4, 5)]
            delta = min(d[x][y] - abs(r[x] - r[y]) for x in cores[0] for y in cores[1])
            occ = min(sum(x in core for x in xs) for core in cores)
            direct = F(sum(r[x] for x in xs), b)
            for order in set(permutations(xs)):
                ride, s = latency(0, d, order)
                detours = [r[x] + d[x][y] - r[y] for x, y in zip(order, order[1:])]
                assert ride - direct == F(sum((b - j) * z for j, z in enumerate(detours, 1)), b)
                assert ride - direct >= F(delta * occ, b)
                count += 1
    print("General detour and routing bounds:", count, "ordered batches on 20 metric graphs.")


def verify_occupancy():
    # Exact equality on equally spaced point clusters under decreasing counts.
    for w in [(1, 1), (1, 4), (1, 2, 6), (1, 1, 1, 1)]:
        p = {j + 1: F(v, sum(w)) for j, v in enumerate(w)}
        old = F(0)
        old_norm = None
        for b in range(2, 8):
            psi = F(0)
            for xs, prob in outcomes(p, b):
                n = sorted((xs.count(i) for i in p), reverse=True)
                h = sum(i * u for i, u in enumerate(n))
                assert h == sum(min(x, y) for i, x in enumerate(n) for y in n[i + 1 :])
                psi += prob * F(h, b)
            if b == 2:
                assert psi == (1 - sum(q * q for q in p.values())) / 2
            assert old <= psi
            if old_norm is not None:
                assert old_norm >= psi / (b - 1)
            old, old_norm = psi, psi / (b - 1)
    print("Occupancy inequalities: 4 laws, b=2,...,7.")


if __name__ == "__main__":
    verify_counterexample()
    verify_bounds()
    verify_occupancy()
