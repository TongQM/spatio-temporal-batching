"""Reproduce the checks for worst-district-design.tex, with Python 3 stdlib only.

All numerical rates in this script use minutes except when explicitly converted.
The checks use exact formulae and an analytic upper bound, not a fitted queue.
"""

from fractions import Fraction as F
from math import exp, isclose, sqrt, inf
from itertools import combinations, product, permutations
from random import Random


def near(a, b):
    assert isclose(a, b, abs_tol=1e-9, rel_tol=1e-9), (a, b)


def check_clock():
    # Ready times, numbers seated, round trips. A one-vehicle deliberately late trace.
    ready, count, duration = [10, 20, 30], [1, 4, 2], [16, 8, 7]
    free = [0]
    delay = []
    for t, s in zip(ready, duration):
        j = free.index(min(free))
        d = max(t, free[j])
        delay.append(d - t)
        free[j] = d + s
    assert delay == [0, 6, 4]
    assert F(sum(b * q for b, q in zip(count, delay)), sum(count)) == F(32, 7)
    assert F(sum(b * s for b, s in zip(count, duration)), 2 * sum(count)) == F(31, 7)
    print("Trace: vehicle delay 32/7, expected ride 31/7 minutes per passenger.")


def check_point():
    r, d, q, a = F(10), F(20), F(1, 10), F(4, 5)
    p = 1 - q
    globalop = r + a + d * p * q
    splitavg = r + 2 * a
    globalcomm = r + a + d * p / 2
    splitworst = r + a / q
    assert (globalop, splitavg, globalcomm, splitworst) == (F(63, 5), F(58, 5), F(99, 5), F(18))
    print("Two villages: G regional/op/comm 12.6/12.6/19.8; split 11.6/18/18.")
    for i in range(1, 51):
        q = F(i, 100)
        p = 1 - q
        for a in [d * q * q, d * q / 2, d * q * p, F(4, 5)]:
            g = r + a + d * p * q
            y = r + a / q
            assert (y < g) == (a < d * q * q)
            assert (y < r + a + d * p / 2) == (a < d * q / 2)
            assert (r + 2 * a < g) == (a < d * q * p)


def check_uniform():
    # 20 riders/h, b=4, L=60. q is far share.
    q = (5 + sqrt(241)) / 24
    p = 1 - q
    assert p < 9 / 55
    near(4.5 / q + 60 - 12 * q, 55)
    assert 4.5 / p + 48 * p < 55
    assert q > 0.5
    print(
        f"Uniform, cap 55: shares {p:.6f}, {q:.6f}, work {10 * (30 + 18 * (p * p + q * q)):.6f} vehicle-min/h."
    )

    def both(x):
        return 4.5 / x + 48 * x, 4.5 / (1 - x) + 48 + 12 * x

    lo, hi = 0.0, 0.5
    for _ in range(70):
        x = (lo + hi) / 2
        l, r = both(x)
        if l > r:
            lo = x
        else:
            hi = x
    near(l, r)
    assert l > 54
    print(f"Uniform: smallest service limit with a two-way split {l:.6f} min.")
    assert min((30 + 4.5 * k + 18 / k, k) for k in range(1, 100)) == (48.0, 2)


def blocks(points, weights, b, a):
    # Index [i,j), one-sided road, random tour direction, no queues, fixed count.
    c = {}
    for i in range(len(points)):
        mass = F(0)
        max_sum = F(0)
        for j in range(i + 1, len(points) + 1):
            m = mass + F(weights[j - 1], sum(weights))
            max_sum += (m**b - mass**b) * points[j - 1]
            mass = m
            R = max_sum / mass**b
            c[i, j] = (2 * mass * R / b, a / mass + R)
    return c


def enumerate_maps(c, n):
    for k in range(1, n + 1):
        for cuts in combinations(range(1, n), k - 1):
            edges = (0,) + cuts + (n,)
            seq = [c[i, j] for i, j in zip(edges, edges[1:])]
            yield k, sum(w for w, t in seq), max(t for w, t in seq)


def cap_dp(c, n, limit):
    dp = [(F(0), 0)]
    for j in range(1, n + 1):
        dp.append(
            min(
                [
                    (dp[i][0] + c[i, j][0], dp[i][1] + 1)
                    for i in range(j)
                    if dp[i][0] != inf and c[i, j][1] <= limit
                ],
                default=(inf, None),
            )
        )
    return dp[n]


def check_corridor():
    c = blocks([5, 10, 15], [1, 2, 1], 2, F(10))
    ans = [(k, float(w), float(m), float(w + m / 20)) for k, w, m in enumerate_maps(c, 3)]
    print("Counterexample (k, drive per rider, worst mean, weighted score):", ans)
    best = [min(z[3] for z in ans if z[0] == k) for k in (1, 2, 3)]
    assert best[2] < best[0] < best[1]
    rng = Random(293)
    count = 0
    checked = 0
    for n in range(2, 10):
        for _ in range(30):
            x = sorted(rng.sample(range(1, 41), n))
            w = [rng.randint(1, 12) for i in x]
            c = blocks(x, w, rng.randint(2, 5), F(rng.randint(1, 30), 10))
            opts = list(enumerate_maps(c, n))
            checked += len(opts)
            assert all(m > opts[0][2] for k, y, m in opts if k > 1)
            for limit in [opts[0][2] - 1, opts[0][2], opts[-1][2], rng.choice(opts)[2]]:
                brute = min(((y, k) for k, y, m in opts if m <= limit), default=(inf, None))
                assert brute == cap_dp(c, n, limit)
                count += 1
    print(f"Corridor: {checked} maps and {count} service-cap optimizations checked.")


def check_queue():
    alpha = exp(5.2) / 3**8
    q2 = 15 * alpha / (1 - alpha)
    r2 = 12 + 2 / 3
    r1 = (r2 + 25) / 2
    a = 5
    u2 = 2 * a + q2 + r2
    assert u2 < 23.094 < 23.5 < r1 + a < 27.5
    assert u2 - 2 * a - 12.5 < min(a, 24 * 0.5 / 2 - a)
    near(6 * r2, 76)
    near(6 * r1, 113)
    print(f"Finite fleet: Q2 <= {q2:.8f}, M2 <= {u2:.8f}, M1 >= {r1 + a:.8f}, M3+ >= 27.5")


def check_periodic():
    # Same h, distinct point clusters, symmetric distances. Weighted ride time including solo skips.
    checks = 0
    for rate in [0.01, 0.25, 1.1]:
        for h in [1, 2, 7, 12]:
            for q in [0.1, 0.25, 0.5]:
                for d in [0, 5, 14, 20]:
                    r = 10
                    u = 1 - exp(-rate * (1 - q) * h)
                    v = 1 - exp(-rate * q * h)
                    g = (2 * r * (u * (1 - v) + v * (1 - u)) + (2 * r + d) * u * v) / h
                    s = 2 * r * (u + v) / h
                    near(s - g, (2 * r - d) * u * v / h)
                    near(g, ((2 * r - d) * (1 - exp(-rate * h)) + d * (u + v)) / h)
                    assert g <= s + 1e-10
                    assert (1 - q) * v + q * u <= u + 1e-10
                    checks += 1
    print(f"Periodic: {checks} work comparisons checked.")


def check_dedicated():
    # Reflected walk on nonnegative multiples of u. Stationary balance at 0 and j>0.
    for u, up, zero, down, mean in [
        (2, F(1, 4), F(0), F(3, 4), 1),
        (8, F(1, 4), F(3, 8), F(3, 8), 16),
    ]:
        assert up + down + zero == 1
        assert down + zero == F(3, 4)
        assert 10 + u * (up - down) == 9
        r = up / down
        pi = lambda j: (1 - r) * r**j
        assert pi(0) == pi(0) * (zero + down) + pi(1) * down
        for j in range(1, 101):
            assert pi(j) == pi(j - 1) * up + pi(j) * zero + pi(j + 1) * down
        assert u * r / (1 - r) == mean
        assert u * up <= mean <= u * u * (up + down) / (-2 * u * (up - down))
    print(
        "Dedicated fleet: equal 9-minute tours in expectation and 75% return probability, mean waits 1 and 16 minutes."
    )
    # Independently propagate the sorted free-time vector for a 2-vehicle periodic queue.
    # I=10, S=0 (1/2) or 30 (1/2); V=2. Last 2 trips running gives 2.5 min lower bound.
    states = {(0, 0): 1.0}
    for _ in range(120):
        nxt = {}
        for (x, y), probability in states.items():
            for service in (0, 30):
                key = tuple(sorted((max(x + service - 10, 0), max(y - 10, 0))))
                nxt[key] = nxt.get(key, 0) + probability / 2
        states = nxt
    near(sum(states.values()), 1)
    q = sum(p * x for (x, y), p in states.items())
    lo = 10 * (0.5**2)
    hi = (0.5 * 20**2 + 0.5 * 10**2) / (2 * (20 - 15))
    assert lo <= q <= hi
    print(
        f"Two-vehicle check: lower {lo}, slot 121 mean from empty {q:.5f}, stationary upper {hi} min."
    )


def check_minimax():
    # Two-way split, a=4.5, uniform [0,60] and nearest first.
    p = (39 - sqrt(981)) / 60
    near(4.5 / p + 30 * p, 39)
    near(4.5 / (1 - p) + 30 + 30 * p, 39)
    bound = 15 * exp(5.2) / (3**8 - exp(5.2))
    assert 10 + 12.5 + bound < 22.927 < 23.666 < 5 + 12.5 + (12 + 1 / 3) / 2
    print(f"Nearest first: near share {p:.8f}, two arms time <= {22.5 + bound:.6f}.")
    # Generic interval values (minutes). Verify fleet-limited minimax recurrence.
    rng = Random(932)

    def allocations(n, m):
        for cuts in combinations(range(1, m), n - 1):
            ends = (0,) + cuts + (m,)
            yield tuple(b - a for a, b in zip(ends, ends[1:]))

    cases = 0
    for n in range(1, 8):
        for m in range(1, 7):
            base = {(i, j): rng.randint(2, 40) for j in range(1, n + 1) for i in range(j)}

            def time(i, j, v):
                return base[i, j] + (12 + v - 1) // v

            z = {(0, 0): 0}
            for j in range(1, n + 1):
                for u in range(1, m + 1):
                    z[j, u] = min(
                        max(z.get((i, u - v), inf), time(i, j, v))
                        for i in range(j)
                        for v in range(1, u + 1)
                    )
            brute = inf
            for u in range(1, m + 1):
                for k in range(1, min(n, u) + 1):
                    for areas in allocations(k, n):
                        for fleet in allocations(k, u):
                            x = 0
                            worst = 0
                            for size, v in zip(areas, fleet):
                                worst = max(worst, time(x, x + size, v))
                                x += size
                            brute = min(brute, worst)
            assert brute == min(z[n, u] for u in range(1, m + 1))
            cases += 1
    print(f"Fleet minimax: {cases} exact comparisons with enumeration.")


def check_geography():
    # Hub with one branch of length 3 plus a 4-minute extension, and another arm of length 5.
    r = [3, 7, 5]
    d = [[0, 4, 8], [4, 0, 12], [8, 12, 0]]
    prob = [F(2, 10), F(3, 10), F(5, 10)]
    edges = [(3, prob[0] + prob[1]), (4, prob[1]), (5, prob[2])]
    pairs = 0
    seqs = 0
    for b in range(2, 5):
        mean = F(0)
        for dest in product(range(3), repeat=b):
            mass = F(1)
            for j in dest:
                mass *= prob[j]
            min_trip = inf
            lower = (
                sum(F(d[x][y] - abs(r[x] - r[y]), 2) for x, y in combinations(dest, 2))
                * 2
                / (b * (b - 1))
            )
            direct = F(sum(r[x] for x in dest), b)
            for order in set(permutations(dest)):
                t = r[order[0]]
                acc = t
                for x, y in zip(order, order[1:]):
                    t += d[x][y]
                    acc += t
                ride = F(acc, b)
                min_trip = min(min_trip, t + r[order[-1]])
                assert ride >= direct + lower
                if b == 2 and r[order[0]] <= r[order[1]]:
                    assert ride == direct + lower
                    pairs += 1
                seqs += 1
            mean += mass * min_trip
        assert mean == 2 * sum(length * (1 - (1 - q) ** b) for length, q in edges)
    print(
        f"Tree tours and ride lower bounds checked on {seqs} ordered batches and {pairs} nearest-first pairs."
    )


if __name__ == "__main__":
    check_minimax()
    check_geography()
    check_clock()
    check_point()
    check_uniform()
    check_corridor()
    check_queue()
    check_periodic()
    check_dedicated()
