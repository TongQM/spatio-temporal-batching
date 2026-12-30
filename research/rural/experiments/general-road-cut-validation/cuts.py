"""Continuous cuts and edge budgets. No TSP costs are used to select or optimize the cuts."""

from common import *
import time, sys
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
import pandas as pd


def subdivide(E, L, xy, dist, mass):
    # Split a chain at its interior maximum of depot distance, including self-loops.
    r = (L + dist[E[:, 1]] - dist[E[:, 0]]) / 2
    jj = np.flatnonzero(np.minimum(r, L - r) > 1.0e-6)
    t = r[jj] / L[jj]
    v = np.arange(len(xy), len(xy) + len(jj))
    f = E.copy()
    f[jj, 1] = v
    f = np.vstack([f, np.c_[v, E[jj, 1]]])
    P = np.c_[mass, mass[:, jj] * (1 - t)]
    P[:, jj] *= t
    lengths = np.r_[L, L[jj] - r[jj]]
    lengths[jj] = r[jj]
    assert (lengths > 0).all() and np.allclose(P.sum(1), 1.0)
    return f, lengths, P, jj, t


def generate(tag, extra=0):
    start = time.time()
    E, L, xy, G, mass, d, meta = get(tag)
    f, ww, Q, jj, t = subdivide(E, L, xy, d, mass)
    n = len(xy) + len(jj)
    weights = np.array([np.bincount(f.ravel(), np.repeat(p * 0.5, 2), minlength=n) for p in Q]).T
    adj = [[] for _ in range(n)]
    for k, (i, j) in enumerate(f):
        adj[i].append((j, k))
        adj[j].append((i, k))
    seen = set()
    bd = []
    offset = [0]
    means = []
    source = []
    modes = []

    def push(front, mean, mode):
        # The edge boundary determines a cut of a connected undirected graph up to complementation.
        if mean[1] < 1.0e-14 or not front:
            return
        a = np.asarray(sorted(front), dtype=np.int32)
        key = a.tobytes()
        if key in seen:
            return
        seen.add(key)
        bd.extend(a)
        offset.append(len(bd))
        means.append(mean.copy())
        source.append(mode)

    def sweep(coord, mode, cap=999999, stride=1):
        # Every connected component at every threshold is a valid geographic cut.
        # Build a nested family with a union-find sweep.
        parent = np.full(n, -1, int)
        member = np.zeros(n, int)
        total = weights.copy()
        has = np.zeros(n, bool)
        has[0] = True
        boundary = [None] * n

        def find(j):
            while parent[j] != j:
                parent[j] = parent[parent[j]]
                j = parent[j]
            return j

        for p, i in enumerate(np.argsort(coord, kind="stable")):
            parent[i] = i
            member[i] = 1
            boundary[i] = set(k for _, k in adj[i])
            s = i
            for j, k in adj[i]:
                if parent[j] == -1:
                    continue
                u = find(j)
                if u == s:
                    continue
                if member[s] < member[u]:
                    u, s = s, u
                parent[u] = s
                member[s] += member[u]
                total[s] += total[u]
                has[s] |= has[u]
                boundary[s].symmetric_difference_update(boundary[u])
                boundary[u] = None
            a = boundary[s]
            if len(a) <= cap and (len(a) <= 3 or p % stride == 0):
                push(a, 1 - total[s] if has[s] else total[s], mode)

    def extend(dd):
        return np.r_[dd, np.minimum(dd[E[jj, 0]] + t * L[jj], dd[E[jj, 1]] + (1 - t) * L[jj])]

    D = extend(d)
    sweep(-D, 0)
    modes.append(len(means))
    # Junction singletons. Degree-one cuts and the midpoint of a ring are included.
    for i in range(1, n):
        push([k for _, k in adj[i]], weights[i], 1)
    # North-south and east-west sweeps, in both directions. Coordinates on chains are interpolated.
    proj = np.vstack([xy, xy[E[jj, 0]] * (1 - t[:, None]) + xy[E[jj, 1]] * t[:, None]])
    for axis in proj.T:
        for sign in [-1, 1]:
            sweep(axis * sign, 1, 150, 3)
    modes.append(len(means))
    # Landmarks by farthest point sampling among vertices on county chains.
    pool = np.unique(E[mass[1] > 0])
    far = d[pool].copy()
    for j in range(extra):
        i = pool[far.argmax()]
        dd = dijkstra(G, indices=i)
        far = np.minimum(far, dd[pool])
        dm = extend(dd)
        sweep(dm, 2, 90, 5)
        sweep(dm - D, 2, 90, 5)
    modes.append(len(means))
    idx = np.array(bd, dtype=np.int32)
    off = np.array(offset, dtype=np.int32)
    B = csc_matrix((np.ones(len(idx)), idx, off), shape=(len(ww), len(means)))
    # A swept edge is included from its interior endpoint for t or 1-t of its length.
    # Freeze the direction by balancing reference boundary masses, even for shifted demand.
    M = np.array(means).T
    gap = np.zeros_like(M)
    for k, (a, b) in enumerate(zip(off, off[1:])):
        ix = idx[a:b]
        g = np.zeros(4)
        for l in ix[np.argsort(-Q[0, ix], kind="stable")]:
            g += Q[:, l] if g[0] <= 0 else -Q[:, l]
        gap[:, k] = g * 0.5
    a, c = M - gap, M + gap
    assert min(a.min(), c.min()) > -1e-8 and max(a.max(), c.max()) < 1 + 1.0e-8
    name = root / f"{tag}-cuts{extra}.npz"
    np.savez_compressed(name, idx=idx, off=off, a=a.clip(0, 1), c=c.clip(0, 1), L=ww, source=source)
    print(
        tag,
        "E",
        len(ww),
        "cuts",
        modes,
        "nnz",
        len(idx),
        "elapsed",
        time.time() - start,
        flush=True,
    )


def evaluate(a, c, b):
    return 2 * (1.0 - sum((1.0 - a) ** j * (1.0 - c) ** (b - j) for j in range(b + 1)) / (b + 1))


def load(tag, extra):
    h = np.load(root / f"{tag}-cuts{extra}.npz")
    L, off, idx, a, c = [h[k] for k in ["L", "off", "idx", "a", "c"]]
    B = csc_matrix((np.ones(len(idx)), idx, off), shape=(len(L), len(a[0])))
    return B, L, a, c, h["source"]


def fit(B, L, H, method="highs"):
    start = time.time()
    r = linprog(
        -H,
        A_ub=B,
        b_ub=L,
        method=method,
        options={"primal_feasibility_tolerance": 1e-8, "dual_feasibility_tolerance": 1e-8},
    )
    if not r.success:
        raise RuntimeError(r.message)
    w = np.maximum(0.0, r.x)
    ratio = np.max((B @ w) / L)
    assert (B @ w - L).max() < 2e-7
    if ratio > 1:
        # Reduce only the weights incident to a violated row.
        x = (B @ w) / L
        bad = np.flatnonzero(x > 1)
        for j in bad:
            w[B.getrow(j).indices] /= x[j]
    assert np.min(w) >= 0 and np.max(B @ w - L) < 1.0e-10 and abs(w @ H + r.fun) < 1e-4
    return w, time.time() - start


def trial(tag, extra, method):
    B, L, a, c, source = load(tag, extra)
    H = evaluate(a, c, 4)
    for mode in sorted(set(source)):
        q = source <= mode
        w, dt = fit(B[:, q], L, H[0, q], method)
        print(tag, mode, "active", sum(w > 0), "seconds", dt, "lb", H[:, q] @ w, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[2:]:
        extra = int(sys.argv[1])
        generate(tag, extra)
        trial(tag, extra, "highs")
