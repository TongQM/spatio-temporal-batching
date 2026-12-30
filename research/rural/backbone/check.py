"""Verify the two counterexamples and test closed tour metrics. Usage: python check.py
Requires Python 3.10+ and numpy. Matrices from OpenStreetMap contributors (ODbL).
Bit 0 in a subset mask is gateway 1. The depot is index 0 in the distance matrix."""

import numpy as np
import itertools as it, json, math, csv
from pathlib import Path
from fractions import Fraction

ROOT = Path(__file__).resolve().parent
TOL = 1e-8  # absolute, in miles (or unit lengths for synthetic cases)


def tsp(d):
    n = len(d) - 1
    dp = np.full((1 << n, n), np.inf)
    c = np.zeros(1 << n)
    for m in range(1, 1 << n):
        inds = [k for k in range(n) if m & (1 << k)]
        for k in inds:
            t = m ^ (1 << k)
            dp[m, k] = d[0, k + 1] if not t else min(dp[t] + d[1:, k + 1])
        c[m] = min(dp[m] + d[1:, 0])
    return c


def hess(c):
    bit = 1 << np.arange(int(math.log2(len(c))))
    s = np.arange(len(c))
    singles = c[s[:, None] | bit]
    return (
        c[s[:, None, None] | bit[:, None] | bit[None, :]]
        - singles[:, :, None]
        - singles[:, None, :]
        + c[:, None, None]
    )


def mobius(c):
    w = c[-1] - c[::-1]
    for i in range(int(math.log2(len(c)))):
        t = w.reshape((-1, 2, 1 << i))
        t[:, 1] -= t[:, 0]
    return w


def perm(d):  # exact search over circular orders, pruning on quadruples
    def search(path, rest):
        if not rest:
            return path
        for t in rest:
            if all(
                d[a, c] + d[b, t] + TOL >= max(d[a, b] + d[c, t], d[a, t] + d[b, c])
                for a, b, c in it.combinations(path, 3)
            ):
                r = search(path + [t], [z for z in rest if z != t])
                if r:
                    return r

    return search([0], list(range(1, len(d))))


def maxeig(c):
    H = hess(c)
    ev = np.linalg.eigvalsh(H)[:, -1]
    S = int(np.argmax(ev))
    return ev[S], S


def incidence(n):
    return (np.arange(2**n)[:, None] >> np.arange(n)) & 1


def pois(c, z):
    q = 1 - np.exp(-np.array(z))
    return np.where(incidence(len(z)), q, 1 - q).prod(axis=1) @ c


def batch(c, p, b):
    return sum(
        Fraction(round(c[sum(1 << j for j in set(draw))])) * math.prod(p[j] for j in draw)
        for draw in it.product(range(len(p)), repeat=b)
    )


def checks():
    # K2,3. Vertices in order depot, a, u, v, w. Edge lengths 1.
    d = np.array(
        [[0 if i == j else 1 if (i < 2) != (j < 2) else 2 for i in range(5)] for j in range(5)],
        float,
    )
    c = tsp(d)
    assert all(c[s] == max(4 * (s & 1), 2 * (s >> 1).bit_count()) for s in range(16))
    assert perm(d) is None
    for x in [Fraction(i, 100) for i in range(51)]:
        p = [Fraction(1, 2) - x] * 2 + [x] * 2
        assert batch(c, p, 3) == Fraction(15, 4) + Fraction(3, 2) * x + 3 * x * x - 14 * x**3
        for t in [0.25, 1.0, 2.0, 4.0, 8.0]:
            v, u = math.exp(-t / 2), math.exp(-t * float(x))
            val = 2 * (3 + 2 * v + v * v - (1 + 2 * v) * v / u - (2 + 2 * v) * u + u * u)
            assert abs(val - pois(c, t * np.array(p, float))) < 1e-11
    xs = [Fraction(1, 100), Fraction(3, 100), Fraction(5, 100)]
    vals = []
    for x in xs:
        p = [Fraction(1, 2) - x] * 2 + [x] * 2
        vals.append([pois(c, 4 * np.array(p, float)), float(batch(c, p, 3)), float(batch(c, p, 4))])
    vals = np.array(vals)
    print(
        "K23 columns: mean 4 / fixed 3 / fixed 4", vals, "gaps", (vals[0] + vals[2]) / 2 - vals[1]
    )
    assert (((vals[0] + vals[2]) / 2 - vals[1]) > 0).all()
    # Check the discrete Hessian identity from independent signed split coefficients
    w = mobius(c)
    mask = incidence(len(d) - 1)
    H = hess(c)
    assert np.allclose((mask @ mask.T > 0) @ w, c)
    for s in range(len(c)):
        assert np.allclose(H[s], -mask.T @ ((w * ((mask @ mask[s]) == 0))[:, None] * mask))
    # A star and a unit cycle
    for n in range(3, 10):
        d = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
        for test in [
            np.minimum(d, n - d),
            np.where(d > 0, 2.0 - (np.minimum.outer(np.arange(n), np.arange(n)) == 0), 0.0),
        ]:
            C = tsp(test)
            assert perm(test) and mobius(C).min() >= -TOL and maxeig(C)[0] < TOL


def audit(panel):
    d = np.array(panel["dist_mi"])
    n = len(d) - 1
    assert np.allclose(d, d.T)
    assert max((d - d[:, k, None] - d[None, k, :]).max() for k in range(len(d))) < TOL
    c = tsp(d)
    mask = incidence(n)
    weights = mobius(c)
    assert np.abs((mask @ mask.T > 0) @ weights - c).max() < TOL
    H = hess(c)
    p = perm(d)
    worst, S = maxeig(c)
    rows = []
    for A in range(1, 2**n):
        sq = np.where(np.arange(2**n) & A == np.arange(2**n))[0]
        ids = np.where(mask[A])[0]
        w = mobius(c[sq])
        lmax = np.linalg.eigvalsh(H[sq][:, ids][:, :, ids])[:, -1]
        mm = int(lmax.argmax())
        ic = int(sq[mm])
        val = float(lmax[mm])
        assert not ((w.min() >= -TOL or len(ids) <= 3) and val > TOL)
        rows.append(
            [panel["county"], A, len(ids), val, ic, int(val < TOL), w.min(), int(w.min() > -TOL)]
        )
    print(
        panel["county"],
        n,
        "Kalmanson order:",
        p,
        "min w",
        weights.min(),
        "max ev",
        worst,
        "at",
        S,
        "NSD",
        sum(r[5] for r in rows),
        "cov",
        sum(r[-1] for r in rows),
        "total",
        len(rows),
    )
    if p:
        assert weights.min() >= -TOL and worst < TOL
    # An explicit finite positive-mass witness for concavity failures, including simplex case
    if worst > TOL:
        v = np.linalg.eigh(H[S])[1][:, -1]
        z = 12.0 * mask[S] + 0.1 * (1 - mask[S])
        if S:
            v -= v.sum() * mask[S] / mask[S].sum()
        gap = (pois(c, z + 0.08 * v) + pois(c, z - 0.08 * v)) / 2 - pois(c, z)
        print("witness", gap, "zsum", z.sum(), "fixed total", abs(v.sum()) < 1e-7)
    return rows


if __name__ == "__main__":
    checks()
    data = json.loads((ROOT / "matrices.json").read_text())
    with (ROOT / "districts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "county",
                "district_mask",
                "num_gateways",
                "max_discrete_eigenvalue_miles",
                "active_mask",
                "nsd_pass",
                "min_coefficient_miles",
                "nonnegative_pass",
            ]
        )
        for case in data:
            writer.writerows(audit(case))
