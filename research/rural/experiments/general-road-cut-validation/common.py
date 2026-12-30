"""Network primitives. Node zero is always the depot. All lengths in road miles."""

import numpy as np, json
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

root = Path(__file__).resolve().parent
laws = ["Sites", "Uniform", "Side 1", "Side 2"]
sizes = [1, 2, 4, 6, 8]


def get(tag):
    f = np.load(root / (tag + ".npz"))
    E, L, h, v, side, xy = [f[x] for x in ("e", "L", "hits", "valid", "side", "xy")]
    # Shortest parallel arc only for vertex paths. All edges kept in the demand law.
    i, j = E.T
    n = len(xy)
    code = np.minimum(i, j) * n + np.maximum(i, j)
    order = np.argsort(L)
    _, ids = np.unique(code[order], return_index=True)
    ix = order[ids]
    ix = ix[i[ix] != j[ix]]
    G = csr_matrix((L[ix], (i[ix], j[ix])), shape=(n, n))
    G = G + G.T
    d = dijkstra(G, indices=0)
    assert np.isfinite(d).all()
    mass = np.array([h, L * v, h * side, h * (~side)], float)
    mass /= mass.sum(1, keepdims=True)
    return E, L, xy, G, mass, d, json.loads(str(f["metadata"]))


def farthest(E, L, dist, mass):
    # Along edge e, d(o,x)=min(d(o,u)+x,d(o,v)+length-x).
    # Push each increasing/decreasing branch into a uniform interval, then integrate its CDF.
    l = dist[E].T
    peak = (l.sum(0) + L) / 2.0
    h = np.concatenate([l.ravel(), peak])
    order = np.argsort(h)
    vals = h[order]
    widths = np.diff(vals)
    y = mass / L
    density = np.concatenate((y, y, -2 * y), axis=1)[:, order].cumsum(axis=1)[:, :-1]
    cdf = np.c_[np.zeros(len(y)), (widths * density).cumsum(axis=1)]
    assert abs(cdf[:, -1] - 1).max() < 1.0e-7
    cdf = cdf.clip(0, 1)
    a, b = cdf[:, :-1], cdf[:, 1:]
    return {
        k: 2 * (1 - sum(a**j * b ** (k - j) for j in range(k + 1)) / (k + 1)) @ widths
        for k in sizes
    }
