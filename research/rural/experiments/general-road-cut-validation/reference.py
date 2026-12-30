"""Estimate mean optimal mileage. Independent batches. Exact continuous edge metric and depot TSP in each batch."""

from common import *
import itertools, sys, time
from numba import njit
import pandas as pd


@njit(cache=True)
def tours(e, L, F, D, dep, edge, unif, order=False):
    n, b = edge.shape
    dist = np.zeros((b, b))
    dp = np.empty((1 << b, b))
    R = np.empty((n, 2 + b if order else 2))
    r = np.empty(b)
    a = np.empty(b, np.int64)
    c = a.copy()
    x = np.empty(b)
    y = x.copy()
    for t in range(n):
        for i in range(b):
            g = edge[t, i]
            a[i] = F[e[g, 0]]
            c[i] = F[e[g, 1]]
            x[i] = L[g] * unif[t, i]
            y[i] = L[g] - x[i]
            r[i] = min(dep[a[i]] + x[i], dep[c[i]] + y[i])
            for j in range(i):
                u = min(
                    x[i] + D[a[i], a[j]] + x[j],
                    x[i] + D[a[i], c[j]] + y[j],
                    y[i] + D[c[i], a[j]] + x[j],
                    y[i] + D[c[i], c[j]] + y[j],
                )
                if g == edge[t, j]:
                    u = min(u, abs(x[i] - x[j]))
                dist[i, j] = dist[j, i] = u
        for mask in range(1, 1 << b):
            for j in range(b):
                if (mask >> j) & 1 == 0:
                    continue
                other = mask ^ (1 << j)
                if other == 0:
                    dp[mask, j] = r[j]
                else:
                    val = 1e30
                    for i in range(b):
                        if (other >> i) & 1:
                            val = min(val, dp[other, i] + dist[i, j])
                    dp[mask, j] = val
        R[t, 0] = min(dp[-1] + r)
        R[t, 1] = 2 * max(r)
        if order:
            v = np.argmin(dp[-1] + r)
            rem = (1 << b) - 1
            check = r[v]
            for j in range(b):
                R[t, j + 2] = v
                rem ^= 1 << v
                if not rem:
                    break
                kbest = -1
                best = 1.0e30
                for l in range(b):
                    if (rem >> l) & 1 and dp[rem, l] + dist[l, v] < best:
                        kbest = l
                        best = dp[rem, l] + dist[l, v]
                check += dist[kbest, v]
                v = kbest
            assert abs(check + r[v] - R[t, 0]) < 1.0e-8
    return R


def brute(g, u, L, E, D):
    def far(i):
        j = g[i]
        return [(E[j, 0], L[j] * u[i]), (E[j, 1], L[j] * (1 - u[i]))] if i != -1 else [(0, 0.0)]

    def pair(i, j):
        d = min(x + y + D[a, b] for a, x in far(i) for b, y in far(j))
        if min(i, j) >= 0 and g[i] == g[j]:
            d = min(d, abs(u[i] - u[j]) * L[g[i]])
        return d

    n = len(u)
    T = np.array([[pair(i, j) for j in range(-1, n)] for i in range(-1, n)])
    return min(
        sum(T[i, j] for i, j in zip((0,) + p, p + (0,)))
        for p in itertools.permutations(range(1, n + 1))
    )


def run(tag, N=65536):
    start = time.time()
    E, L, xy, G, mass, dist, meta = get(tag)
    R = farthest(E, L, dist, mass)
    nodes = np.unique(np.r_[0, E[mass.sum(0) > 0].ravel()])
    F = np.full(len(xy), -1, np.int64)
    F[nodes] = np.arange(len(nodes))
    D = np.empty((len(nodes), len(nodes)))
    for k in range(0, len(nodes), 128):
        D[k : k + 128] = dijkstra(G, indices=nodes[k : k + 128])[:, nodes]
    assert np.max(abs(D - D.T)) < 1e-8
    records = []
    for law, p in enumerate(mass):
        for b in sizes:
            n = N if b > 1 else 4096
            rng = np.random.default_rng(51991 + ord(tag) * 1000 + law * 100 + b)
            ed = rng.choice(len(E), (n, b), p=p)
            u = rng.random((n, b))
            vals = tours(E, L, F, D, dist[nodes], ed, u)
            t, r = vals.T
            assert np.min(t - r) > -1e-8
            if b <= 6:
                for k in range(3):
                    assert abs(brute(ed[k], u[k], L, F[E], D) - t[k]) < 1e-7
            radial = R[b][law]
            assert abs(r.mean() - radial) < 5 * r.std() / np.sqrt(n) + 1.0e-8
            # Unit-coefficient control variate with a known expectation. No weights fitted from these draws.
            ref = radial + (t - r).mean()
            se = (t - r).std(ddof=1) / np.sqrt(n)
            records.append(
                dict(
                    county=meta["county"],
                    law=laws[law],
                    b=b,
                    n=n,
                    reference=ref,
                    se=se,
                    raw_mean=t.mean(),
                    raw_se=t.std(ddof=1) / np.sqrt(n),
                    radial=radial,
                    radial_sample=r.mean(),
                )
            )
    pd.DataFrame(records).to_csv(root / f"{tag}-ref.csv", index=False)
    print(tag, "reference complete", time.time() - start, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or "ABCDE":
        run(tag)
