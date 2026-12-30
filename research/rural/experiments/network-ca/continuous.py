"""Analytical cut lower bound, uniform conditional density within each road segment."""

from model import *


def phi(a, c, b):
    # Integral of 1 - (1 - a - (c-a)*t)^b over t in [0,1].
    return 1 - sum((1 - a) ** k * (1 - c) ** (b - k) for k in range(b + 1)) / (b + 1)


def balanced_signs(edges, cuts, nominal):
    # For each vertex cut one can sweep any boundary-edge threshold in either direction.
    # Greedily balance the reference edge masses. Freeze these signs before reweighting.
    i, j = np.asarray(edges).T
    cross = abs(cuts[:, i] - cuts[:, j])
    flips = np.zeros_like(cross)
    for row in range(len(cuts)):
        gap = 0.0
        for k in np.argsort(-np.asarray(nominal, float), kind="stable"):
            if cross[row, k] > 0:
                flips[row, k] = gap > 0
                gap += nominal[k] * (1 - 2 * flips[row, k])
    return flips


def cut_hits(edges, edge_probs, cuts, b, flips=None):
    prob = np.asarray(edge_probs, dtype=float)
    prob = prob / prob.sum()
    j, k = np.asarray(edges).T
    inside = cuts[:, j] * cuts[:, k]
    cross = abs(cuts[:, j] - cuts[:, k])
    if flips is None:
        flips = np.zeros_like(cross)
    start = (inside + cross * flips) @ prob
    end = (inside + cross * (1 - flips)) @ prob
    return phi(start, end, b)


def continuous_fit(edges, lengths, edge_probs, cuts, b=4, flips=None):
    # cuts: rows of indicators with depot (node 0) excluded.
    assert np.all(cuts[:, 0] == 0) and np.all((cuts == 0) | (cuts == 1))
    i, j = np.asarray(edges).T
    A = abs(cuts[:, i] - cuts[:, j])
    h = cut_hits(edges, edge_probs, cuts, b, flips)
    ans = linprog(-h, A_ub=A.T, b_ub=lengths, method="highs")
    if not ans.success:
        raise ValueError(ans.message)
    assert (ans.x @ A <= lengths + 1.0e-8).all()
    return ans.x
