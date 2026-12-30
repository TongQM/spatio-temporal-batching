"""Stress test with continuous demand on a cyclic grid. Deterministic reference."""

from continuous import *
from numba import njit
from scipy.sparse.csgraph import shortest_path
from itertools import combinations


@njit(cache=True)
def ref4(a):
    # Sum all multisets of four endpoints, with permutation multiplicities.
    # Enumerate the 3 undirected paths between each possible pair of hub neighbors
    # by an equivalent assignment of the 2 interior stops (12 paths overall).
    n = len(a) - 1
    total = 0.0
    for i in range(1, n + 1):
        for j in range(i, n + 1):
            for k in range(j, n + 1):
                for l in range(k, n + 1):
                    m = 1
                    if j == i:
                        m *= 2
                    if k == j:
                        m *= 3 if k == i else 2
                    if l == k:
                        m *= 4 if l == i else (3 if l == j else 2)
                    ij = a[i, j] + a[k, l]
                    ik = a[i, k] + a[j, l]
                    il = a[i, l] + a[j, k]
                    best = min(
                        a[0, i] + a[0, j] + a[k, l] + min(ik, il),
                        a[0, k] + a[0, l] + a[i, j] + min(ik, il),
                        a[0, i] + a[0, k] + a[j, l] + min(ij, il),
                        a[0, j] + a[0, l] + a[i, k] + min(ij, il),
                        a[0, i] + a[0, l] + a[j, k] + min(ij, ik),
                        a[0, j] + a[0, k] + a[i, l] + min(ij, ik),
                    )
                    total += best * (24 // m)
    return total / n**4


def grid_check(m=24):
    import networkx as nx

    pos = np.array([[i, j] for i in range(3) for j in range(3)])
    d = abs(pos[:, None, :] - pos[None, :, :]).sum(2)
    edges = np.array([(i, j) for i, j in combinations(range(9), 2) if d[i, j] == 1])
    L = np.ones(len(edges))
    cuts = np.c_[np.zeros(255), incidence(8)[1:]]
    w = continuous_fit(edges, L, L, cuts, 4)
    low = 2 * w @ cut_hits(edges, L, cuts, 4)
    flip = balanced_signs(edges, cuts, L)
    w2 = continuous_fit(edges, L, L, cuts, 4, flip)
    print("balanced", 2 * w2 @ cut_hits(edges, L, cuts, 4, flip))
    # Midpoint quantization, uniform samples within each of m equal subedges.
    t = (np.arange(m) + 0.5) / m
    a, b = np.repeat(edges, m, axis=0).T
    t = np.tile(t, len(edges))
    d0 = np.minimum(d[0, a] + t, d[0, b] + 1 - t)
    z = np.minimum(d[a[:, None], a] + t[:, None] + t, d[a[:, None], b] + t[:, None] + 1 - t)
    z = np.minimum(
        z,
        np.minimum(
            d[b[:, None], a] + 1 - t[:, None] + t, d[b[:, None], b] + 1 - t[:, None] + 1 - t
        ),
    )
    z = np.where((a[:, None] == a) & (b[:, None] == b), abs(t[:, None] - t), z)
    mat = np.vstack([np.r_[0.0, d0], np.c_[d0, z]])
    ref = ref4(mat)
    # All edges have unit length. The four odd vertices have pair distance 2.
    g = nx.Graph()
    g.add_edges_from(edges)
    odd = [i for i, v in g.degree if v % 2]
    comp = nx.Graph()
    comp.add_weighted_edges_from((a, b, d[a, b]) for a, b in combinations(odd, 2))
    cp = len(edges) + sum(d[a, b] for a, b in nx.min_weight_matching(comp))
    eps = 2 / m
    print(
        "Grid lower",
        low,
        "midpoint",
        ref,
        "bounds",
        ref - eps,
        ref + eps,
        "gap",
        1 - low / (ref - eps),
        1 - low / (ref + eps),
        "CPP",
        cp,
    )
    print(
        "asymptotic best cut value on original vertices",
        -2
        * linprog(
            -np.ones(255),
            A_ub=abs(cuts[:, edges[:, 0]] - cuts[:, edges[:, 1]]).T,
            b_ub=L,
            method="highs",
        ).fun,
    )
    return low, ref, eps, cp


if __name__ == "__main__":
    grid_check()
