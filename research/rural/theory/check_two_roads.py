"""Cross-check the general pair integrals against the continuous tree identities.
Gauss nodes evaluate polynomials deterministically. No trip sampling.
"""

import numpy as np
from numpy.polynomial.legendre import leggauss


def compare(p, a, b, L=10.0):
    # Conditional law on branches A and B is uniform in radial time.
    t, w = leggauss(20)
    t, w = (t + 1) / 2, w / 2
    s = t[:, None]
    r = t[None, :]
    x = p * s
    y = p + (1 - p) * r
    u = 1 - y + x
    # Outward travel has zero detour on either branch. A to B costs 2Ls extra.
    c = 2 * L * s
    W = (b - 1) * (u ** (b - 2) + (b - 2) * (1 - y) * u ** (b - 3))
    R = p * L / 2 + (1 - p) * a / 2 + p * (1 - p) * w @ (c * W) @ w
    S = (
        2
        * b
        * (w @ (p * L * t * (p * t) ** (b - 1) + (1 - p) * a * t * (p + (1 - p) * t) ** (b - 1)))
    )
    S += b * (b - 1) * p * (1 - p) * w @ (c * u ** (b - 2)) @ w
    m = lambda n, z: 1 - (1 - (1 - z) ** (n + 1)) / ((n + 1) * z)
    RT = p * L / 2 + (1 - p) * a / 2 + 2 * (1 - p) * L * m(b - 1, p)
    ST = 2 * (L * m(b, p) + a * m(b, 1 - p))
    return R, S, max(abs(R - RT), abs(S - ST))


if __name__ == "__main__":
    errs = [
        compare(p, a, b)[2]
        for p in [0.03, 0.4, 0.5, 0.8, 0.97]
        for a in (6.0, 10.0, 23.0)
        for b in (2, 3, 4, 6, 8, 12, 18)
    ]
    print(len(errs), "comparisons. Max error in minutes", max(errs))
    print("R, E[S], error", compare(0.5, 10.0, 4))
    assert max(errs) < 1.0e-10
    assert abs(compare(0.5, 10.0, 4)[0] - 10.3125) < 1.0e-10
