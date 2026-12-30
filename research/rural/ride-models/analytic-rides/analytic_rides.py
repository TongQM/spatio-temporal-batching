"""Analytical, deterministic routing moments on a directed time matrix.
No sample paths, composition coefficients or numerical integration are used.
Index 0 is the depot. The remaining rows are ordered as the demand vector.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _coefficients(d, start, stops, tol):
    # Mixed differences for all contiguous stop intervals. Entry and exit
    # nodes need not agree. The exit (depot) affects vehicle time alone.
    m = len(stops)
    left = np.empty(m * (m + 1) // 2, np.int32)
    end = np.empty_like(left)
    delta = np.empty(len(left))
    k = 0
    for a in range(m):
        x = start if a == 0 else stops[a - 1]
        y = stops[a]
        for r in range(a, m):
            t = stops[r]
            z = 0 if r == m - 1 else stops[r + 1]
            h = (d[x, t] - d[x, z]) + (d[y, z] - d[y, t])
            if abs(h) > tol:
                left[k], end[k], delta[k] = a, r + 1, h
                k += 1
    return left[:k].copy(), end[:k].copy(), delta[:k].copy()


@njit(cache=True)
def _moments(p, b, ids, orders, rad, home, firstleg, ptr, lo, hi, delta, adaptive):
    n = len(p)
    # s[i] is the mass at and after position i in the depot order.
    s = np.zeros(n + 1)
    for i in range(n - 1, -1, -1):
        s[i] = s[i + 1] + p[ids[i]]
    prefix = np.zeros(n + 1)
    ride, cycle = 0.0, 0.0
    for row in range(len(ptr) - 1):
        if adaptive:
            if p[ids[row]] == 0:
                continue
            t, u = s[row], s[row + 1]
            prob = t**b - u**b
            base = t ** (b - 1) - u ** (b - 1)
            ride += rad[row] * prob
            cycle += (rad[row] + home[row]) * prob
            m = n - row - 1
        else:
            t, u, prob, base, m = 1.0, 0.0, 1.0, 1.0, n
        for j in range(m):
            v = p[orders[row, j]]
            prefix[j + 1] = prefix[j] + v
            ride += base * v * firstleg[row, j]
        for a in range(ptr[row], ptr[row + 1]):
            stop = hi[a]
            x = prefix[stop] - prefix[lo[a]]
            if x <= 0:
                continue
            tail = max(0.0, prefix[m] - prefix[stop])
            t0 = max(0.0, t - x)
            u0 = max(0.0, u - x)
            if adaptive:
                touched = prob - (t0**b - u0**b)
                tagged = base - (t0 ** (b - 1) - u0 ** (b - 1))
            else:
                touched = 1.0 - t0**b
                tagged = 1.0 - t0 ** (b - 1)
            ride += delta[a] * tail * tagged
            cycle += delta[a] * touched
    return ride, cycle


class AnalyticRide:
    """Build once per road matrix and hub. Inputs may have zero mass outside a district.

    adaptive=True sorts remaining stops by distance from the first visited stop.
    adaptive=False uses a single depot-distance order, or a supplied 1-based permutation.
    Ties are resolved by the smaller node index. Co-located riders leave together.
    tol is in matrix units and only removes numerical round-off by default.
    """

    def __init__(self, travel, adaptive=True, order=None, tol=0.0):
        d = np.ascontiguousarray(travel, dtype=float)
        n = len(d) - 1
        if (
            n < 1
            or d.shape != (n + 1, n + 1)
            or not np.isfinite(d).all()
            or d.min() < 0
            or np.any(d.diagonal() != 0)
        ):
            raise ValueError("Use a finite nonnegative matrix with a zero diagonal")
        if tol < 0:
            raise ValueError("tol must be nonnegative")
        ids = np.argsort(d[0, 1:], kind="stable") + 1
        if order is not None:
            ids = np.array(order, dtype=int)
            if adaptive or not np.array_equal(np.sort(ids), np.arange(1, n + 1)):
                raise ValueError(
                    "Specify a fixed order as a permutation of 1..n with adaptive=False"
                )
        self.n = n
        self.adaptive = adaptive
        rows = n if adaptive else 1
        orders = np.zeros((rows, n), np.int32)
        firstleg = np.zeros((rows, n))
        ptr = [0]
        parts = []
        for row in range(rows):
            start = ids[row] if adaptive else 0
            if adaptive:
                rest = ids[row + 1 :]
                seq = rest[np.lexsort((rest, d[start, rest]))]
            else:
                seq = ids
            orders[row, : len(seq)] = seq - 1
            firstleg[row, : len(seq)] = d[start, seq]
            packed = _coefficients(d, start, seq, tol)
            ptr.append(ptr[-1] + len(packed[0]))
            parts.append(packed)
        self.nnz = ptr[-1]
        self.args = (
            ids - 1,
            orders,
            d[0, ids],
            d[ids, 0],
            firstleg,
            np.array(ptr),
            *(np.concatenate(xs) for xs in zip(*parts)),
            adaptive,
        )

    def __call__(self, mass, b):
        """Return mean passenger ride and mean vehicle round trip, in the matrix units."""
        u = np.asarray(mass, dtype=float)
        if u.shape != (self.n,) or not np.all(np.isfinite(u)) or np.any(u < 0) or not u.sum() > 0:
            raise ValueError("Supply one nonnegative mass per destination and positive total mass")
        if int(b) != b or b < 1:
            raise ValueError("b must be a positive integer")
        return _moments(u / u.sum(), int(b), *self.args)
