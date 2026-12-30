"""Mean nearest-neighbor ride and cycle for four independent destinations.

Uses only the directed time matrix and probabilities. All calculations through
the third drop are exact. The directed time on the last interstop leg uses
a bounded skew approximation, exact on symmetric and potential-skew metrics.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def _solve(d, order, rank0, h, p):
    n = len(p) - 1
    mean_ride, mean_cycle, mass_check = 0.0, 0.0, 0.0
    # i and j are the first two deliveries, allowing the same location twice.
    for ix in range(n):
        i = order[0, ix]
        if not p[i]:
            continue
        # V consists of points after i in depot order and after j in i's order.
        live = np.zeros(n + 1, np.bool_)
        size = 0
        ids = np.empty(n, np.int32)
        tot, summed_d, home_sum, h_sum = 0.0, 0.0, 0.0, 0.0
        for t in range(n - 1, -2, -1):
            j = i if t == -1 else order[i, t]
            if t != -1 and rank0[j] <= ix:
                continue
            if not p[j]:
                continue
            v = 0.0
            for kx in range(size):
                v += d[j, ids[kx]] * p[ids[kx]]
            # Partition the two remaining requests by how many also equal j.
            # When both are later in V, compute their distance-to-j minimum
            # and their ordered endpoint moments in a single reverse scan.
            min_sum = 0.0
            near_home = 0.0
            near_h = 0.0
            tail = 0.0
            if size:
                for kx in range(n - 1, -1, -1):
                    k = order[j, kx]
                    if live[k]:
                        w = p[k] * (p[k] + 2.0 * tail)
                        min_sum += w * d[j, k]
                        near_home += w * d[k, 0]
                        near_h += w * h[k]
                        tail += p[k]
            # The mean symmetric part equals the unrestricted ordered-pair sum.
            last = summed_d + near_h - tot * h_sum
            far_home = 2.0 * tot * home_sum - near_home
            if i != j:
                w2 = 12.0 * p[i] * p[j]
                w1 = 12.0 * p[i] * p[j] ** 2
                w0 = 4.0 * p[i] * p[j] ** 3
            else:
                w2 = 6.0 * p[i] ** 2
                w1 = 4.0 * p[i] ** 3
                w0 = p[i] ** 4
            prob = w2 * tot * tot + w1 * tot + w0
            mass_check += prob
            mean_ride += (
                prob * (d[0, i] + 0.75 * d[i, j])
                + w2 * (0.5 * min_sum + 0.25 * last)
                + w1 * 0.25 * v
            )
            mean_cycle += (
                prob * (d[0, i] + d[i, j])
                + w2 * (min_sum + last + far_home)
                + w1 * (v + home_sum)
                + w0 * d[j, 0]
            )
            if t < 0:
                break
            # Add j to the suffix. Update the quadratic form incrementally.
            incoming = 0.0
            for kx in range(size):
                k = ids[kx]
                incoming += p[k] * d[k, j]
            summed_d += p[j] * (v + incoming)
            home_sum += p[j] * d[j, 0]
            h_sum += p[j] * h[j]
            tot += p[j]
            ids[size] = j
            live[j] = True
            size += 1
    return mean_ride, mean_cycle, mass_check


class FourNN:
    """Index 0 is the depot, 1..n are support sites. Zero mass excludes a site.
    Duplicates at the same road node are combined. Other ties use site ID.
    """

    def __init__(self, travel):
        d = np.ascontiguousarray(travel, dtype=float)
        if (
            len(d) < 2
            or d.shape != (len(d), len(d))
            or not np.isfinite(d).all()
            or d.min() < 0
            or np.any(d.diagonal() != 0)
        ):
            raise ValueError("A finite nonnegative travel matrix with zero diagonal is required")
        self.raw = len(d) - 1
        # Keep the first ID for coincident sites in the same equivalence class.
        _, ix, inv = np.unique(
            np.column_stack((d[1:, :], d[:, 1:].T)), axis=0, return_index=True, return_inverse=True
        )
        self.group = np.argsort(np.argsort(ix))[inv.reshape(-1)]
        sub = np.r_[0, np.sort(ix) + 1]
        self.d = np.ascontiguousarray(d[np.ix_(sub, sub)])
        s = self.d[1:, 1:]
        if (s + np.eye(len(s)) <= 0).any():
            raise ValueError("Distinct sites must have positive travel time after coalescing")
        self.order = (np.argsort(self.d[:, 1:], axis=1, kind="stable") + 1).astype(np.int32)
        self.rank0 = np.r_[0, np.argsort(self.order[0])]
        skew = s - s.T
        choices = [np.zeros(len(s)), skew.mean(axis=1), self.d[1:, 0] - self.d[0, 1:]]
        loss = [abs(skew - a[:, None] + a[None, :]).max() for a in choices]
        self.h = np.r_[0.0, choices[np.argmin(loss)]]
        self.ride_bound = min(loss) / 8.0
        self.cycle_bound = min(loss) / 2.0

    def __call__(self, mass):
        u = np.asarray(mass, dtype=float)
        if (
            u.shape != (self.raw,)
            or not np.isfinite(u).all()
            or np.any(u < 0.0)
            or not u.sum() > 0.0
        ):
            raise ValueError("Supply one nonnegative mass per destination and positive total mass")
        p = np.r_[0.0, np.bincount(self.group, weights=u / u.sum(), minlength=len(self.d) - 1)]
        r, s, tot = _solve(self.d, self.order, self.rank0, self.h, p)
        if abs(tot - 1.0) > 1.0e-8:
            raise ArithmeticError("prefix probabilities do not sum to one")
        return r, s
