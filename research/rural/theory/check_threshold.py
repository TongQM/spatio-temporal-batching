"""Two point clusters with periodic dispatch and a protected community mean.
No external dependencies. All time inputs use the same units.
The input rate is in riders per time unit. Work is vehicle time per time unit.
"""

from math import expm1, isclose
from itertools import product


def active(rate, h):
    return -expm1(-rate * h)


def root(f, a, b):
    assert f(a) <= 0 and f(b) >= 0
    for _ in range(70):
        m = (a + b) / 2
        if f(m) > 0:
            b = m
        else:
            a = m
    return (a + b) / 2


def work(rate, r, d, h, p):
    u, v = active(rate * p, h), active(rate * (1 - p), h)
    g = (2 * r * (u * (1 - v) + v * (1 - u)) + (2 * r + d) * u * v) / h
    s = 2 * r * (u + v) / h
    assert isclose(s - g, (2 * r - d) * u * v / h, abs_tol=1.0e-11)
    return g, s


def optimal(rate, r, H, eta, d):
    # H = 2(tau-r) is the largest feasible local headway.
    assert rate > 0 and r > 0 and H > 0 and 0 <= eta < 0.5 and 0 <= d <= 2 * r
    g_h = root(lambda h: h + d * active(rate * (0.5 + eta), h) - H, 0, H)
    g = work(rate, r, d, g_h, 0.5)[0]
    s = work(rate, r, d, H, 0.5)[1]
    return g_h, g, s


def critical(rate, r, H, eta):
    def diff(d):
        _, g, s = optimal(rate, r, H, eta, d)
        return g - s

    return root(diff, 0, 2 * r)


def check():
    rows = 0
    for rate, r, H in product(
        [0.025, 0.1, 0.2, 0.45, 1.1], [5.0, 12.0, 20.0], [4.0, 10.0, 18.0, 30.0]
    ):
        last = 2 * r
        for eta in [0.0, 0.1, 0.25, 0.4]:
            d0 = critical(rate, r, H, eta)
            assert 0 < d0 < last
            last = d0
            h0, g0, s0 = optimal(rate, r, H, eta, d0)
            assert abs(g0 - s0) < 1.0e-10
            prior = -1.0
            for k in range(21):
                d = 2 * r * k / 20.0
                h, g, s = optimal(rate, r, H, eta, d)
                assert g > prior
                prior = g
                assert (d > d0) == (g > s)
                shares = [0.5 + eta * (j / 10 - 1) for j in range(21)]
                worst = max(
                    h + d * max(active(rate * p, h), active(rate * (1 - p), h)) for p in shares
                )
                assert isclose(worst, H, abs_tol=1.0e-10)
                assert isclose(g, max(work(rate, r, d, h, p)[0] for p in shares))
                assert isclose(s, max(work(rate, r, d, H, p)[1] for p in shares))
                assert work(rate, r, d, 0.9 * h, 0.5)[0] > g
                assert work(rate, r, d, 0.9 * H, 0.5)[1] > s
                rows += 1
    print(f"Passed {rows} combinations of rates, geometries, limits and share budgets.")
    r = 12.0
    H = 16.0
    rate = 8 / 60
    for eta in [0.0, 0.1, 0.2, 0.3, 0.4]:
        ds = critical(rate, r, H, eta)
        h, g, s = optimal(rate, r, H, eta, ds)
        print(f"eta={eta:.2f}  d*={ds:.5f}  hG*={h:.5f}  hP*={H:.1f}  common work={s:.5f}")


if __name__ == "__main__":
    check()
