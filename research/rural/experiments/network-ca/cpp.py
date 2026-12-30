"""CPP end of the bound for an undirected metric graph, depot already a vertex."""

from functools import lru_cache
import numpy as np
from scipy.stats import binom
import networkx as nx


def postman(edges, lengths):
    """Full road length plus the metric pairing of odd-degree vertices."""
    graph = nx.MultiGraph()
    for (i, j), c in zip(edges, lengths):
        graph.add_edge(i, j, weight=float(c))
    if not nx.is_connected(graph):
        raise ValueError("Expected a connected undirected road network")
    odds = [i for i, n in graph.degree if n % 2]
    if not odds:
        return float(sum(lengths))
    K = nx.Graph()
    for h, i in enumerate(odds):
        ds = nx.single_source_dijkstra_path_length(graph, i)
        for j in odds[h + 1 :]:
            K.add_edge(i, j, weight=ds[j])
    paired = nx.min_weight_matching(K)
    assert 2 * len(paired) == len(odds)
    return float(sum(lengths) + sum(K[i][j]["weight"] for i, j in paired))


def gap_fraction(p, b):
    # Stable for large b. O(b) per distinct probability.
    w = np.arange(b + 1)
    h = np.cumsum(1 / (w + 1.0)) / (w + 1.0)
    P = np.asarray(p, dtype=float)
    return binom.pmf(w, b, P[..., None]) @ h


def dense_lower(cpp, prob, ell, b):
    p = np.asarray(prob, float)
    p = p / p.sum()
    return float(cpp - 2 * np.dot(ell, gap_fraction(p, b)))
