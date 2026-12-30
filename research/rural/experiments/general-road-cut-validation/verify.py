"""Independent small-case checks. Insert each sampled point as a vertex, then enumerate visit orders."""

from common import *
from reference import tours
from cuts import load, subdivide, evaluate
from scipy.sparse.csgraph import dijkstra
from scipy.sparse import coo_matrix
from itertools import permutations
import pandas as pd


def check(tag):
    E, L, xy, G, mass, dep, _ = get(tag)
    rng = np.random.default_rng(ord(tag))
    n = len(xy)
    samples = []
    for b in [2, 4, 6]:
        for k in range(8):
            inds = rng.choice(len(E), size=b, p=mass[k % 2])
            if k < 4:
                inds[1] = inds[0]
            if k == 1:
                inds[0:2] = np.flatnonzero(E[:, 0] == E[:, 1])[0]
            u = rng.random(b)
            samples.append((inds, u))
    sel = np.unique(E[np.concatenate([x[0] for x in samples])])
    F = np.full(n, -1, dtype=np.int64)
    F[sel] = np.arange(len(sel))
    D = dijkstra(G, indices=sel)[:, sel]
    for g, u in samples:
        x = tours(E, L, F, D, dep[sel], g[None], u[None])[0, 0]
        # Explicit subdivision in a multigraph, inserting stops in their true order.
        edges = {}
        for k, (i, j) in enumerate(E):
            if i == j or k in g:
                continue
            edges[min(i, j), max(i, j)] = min(edges.get((min(i, j), max(i, j)), np.inf), L[k])
        for k in np.unique(g):
            q = np.where(g == k)[0]
            q = q[np.argsort(u[q])]
            v = np.r_[E[k, 0], n + q, E[k, 1]]
            for i, j, w in zip(v, v[1:], np.diff(np.r_[0, u[q], 1]) * L[k]):
                edges[min(i, j), max(i, j)] = min(edges.get((min(i, j), max(i, j)), np.inf), w)
        mat = coo_matrix(
            (list(edges.values()), np.array(list(edges)).T), shape=(n + len(g), n + len(g))
        ).tocsr()
        ids = np.r_[0, n + np.arange(len(g))]
        H = dijkstra(mat + mat.T, indices=ids)[:, ids]
        exact = min(
            sum(H[i, j] for i, j in zip((0,) + p, p + (0,)))
            for p in permutations(range(1, len(g) + 1))
        )
        assert abs(x - exact) < 1.0e-8
    # Independent Gauss-Legendre quadrature is exact through degree 9.
    B, cap, a, c, _ = load(tag, 6)
    w = np.load(root / f"{tag}-fit6.npz")["w"]
    nodes, ws = np.polynomial.legendre.leggauss(5)
    for b in sizes:
        P = sum(s * (1.0 - (1 - ((1 + t) * a + (1 - t) * c) * 0.5) ** b) for t, s in zip(nodes, ws))
        assert abs(P - evaluate(a, c, b)).max() < 1.0e-10
    assert np.all(B @ w <= cap + 1.0e-9)
    print(
        tag,
        len(samples),
        "exact routing checks and",
        len(sizes) * 4,
        "quadrature checks passed",
        flush=True,
    )


if __name__ == "__main__":
    for t in "ABCDE":
        check(t)
