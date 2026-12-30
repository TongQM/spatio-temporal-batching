"""Reproduce the checks in optimal-district-count.tex (Python 3, stdlib only).

Exact rational arithmetic for the discrete comparison. The queue upper bound
is analytic. No simulation is used to establish the finite-fleet example.
"""

from fractions import Fraction as F
from itertools import combinations
from math import exp
from random import Random


def block_cost(x, w, i, j, mix):
    """Passenger mass times mean half-tour duration on x[i:j] for a common mix of counts."""
    weight = sum(w[i:j])
    total = 0
    for b, prob in mix:
        reach = 0
        for sign in (-1, 1):
            s = 0
            for r, mass in sorted((max(0, sign * x[h]), w[h]) for h in range(i, j)):
                reach += r * (F(s + mass, weight) ** b - F(s, weight) ** b)
                s += mass
        total += prob * reach
    return F(weight, sum(w)) * total


def check(x, w, mix, a):
    n = len(w)
    c = {(i, j): block_cost(x, w, i, j, mix) for i in range(n) for j in range(i + 1, n + 1)}
    for i, j, l, t in combinations(range(n + 1), 4):
        assert c[i, l] + c[j, t] <= c[i, t] + c[j, l]
    R = [None] * (n + 1)
    for bits in range(1 << (n - 1)):
        edges = [0] + [j for j in range(1, n) if bits & (1 << (j - 1))] + [n]
        k = len(edges) - 1
        cost = sum(c[i, j] for i, j in zip(edges, edges[1:]))
        if R[k] is None or cost < R[k]:
            R[k] = cost
    gains = [R[k] - R[k + 1] for k in range(1, n)]
    assert all(t >= u >= 0 for t, u in zip(gains, gains[1:]))
    k0 = 1 + sum(g > a for g in gains)
    best = min((R[k] + k * a, k) for k in range(1, n + 1))
    assert (R[k0] + k0 * a, k0) == best
    assert (k0 == 1) == (gains[0] <= a)
    dp = [(F(0), 0)]
    for j in range(1, n + 1):
        dp.append(min((dp[i][0] + c[i, j] + a, dp[i][1] + 1) for i in range(j)))
    assert dp[-1] == best
    return 1 << (n - 1)


def main():
    rng = Random(20261218)
    maps = 0
    cases = 0
    for n in range(3, 10):
        for _ in range(20):
            x = sorted(rng.sample(range(-30, 31), n))
            w = [rng.randint(1, 15) for __ in x]
            a = F(rng.randint(1, 30), 10)
            for mix in [
                [(2, 1)],
                [(3, 1)],
                [(4, 1)],
                [(7, 1)],
                [(1, F(1, 4)), (2, F(1, 2)), (5, F(1, 4))],
            ]:
                maps += check(x, w, mix, a)
                cases += 1
    print(f"Corridor: {cases} cases and {maps} interval maps checked, exact arithmetic.")
    tests = 0
    for b in [2, 3, 4, 6]:
        for rate in range(1, 101):
            for length in (1, 5, 10, 20, 30, 60, 90):
                u = F(rate * length, 60 * (b + 1))
                k = 1
                while k * (k + 1) < u:
                    k += 1
                assert (k - 1) * k < u <= k * (k + 1)
                assert (F(k) + u / k, k) == min((F(t) + u / t, t) for t in range(1, 26))
                tests += 1
    print(f"Uniform line: {tests} comparisons incl. ties.")
    # Two opposite arms, distances iid uniform [12,13], b=2, m=4, 6 per hour.
    rbar = F(25, 2)
    a = F(5)
    R2 = 12 + F(2, 3)
    R1 = (R2 + 2 * rbar) / 2
    assert 2 * R1 / 80 < 1 and 2 * R2 / 80 < 1
    ratio = exp(26 / 5) / 3**8
    qbound = 15 * ratio / (1 - ratio)
    ub = float(2 * a + R2) + qbound
    lb1 = float(a + R1)
    lb3 = float(3 * a + rbar)
    assert ratio < 1 and qbound < 0.427 and ub < 23.094 < min(lb1, lb3)
    print(f"Queue UB {qbound:.6f} min. K=1 LB {lb1:.6f}, K=2 UB {ub:.6f}, K>=3 LB {lb3:.6f}.")
    print("K=2 is certified for mean passenger time including the vehicle queue at fixed b=2.")


if __name__ == "__main__":
    main()
