"""First and last leg timing on a rooted tree with symmetric edge times.
Node 0 is the depot. parent[0] is -1. Every parent precedes its children.
No routing simulation or stored trip combinations.
"""

import numpy as np


def touch(w, n):
    if n == 0:
        return np.zeros_like(w)
    with np.errstate(divide="ignore"):
        return -np.expm1(n * np.log1p(-np.clip(w, 0.0, 1.0)))


def tree_means(parent, minutes, mass, b, optimize_order=False):
    """Conditional i.i.d. rider distribution. Include one mass per vertex, even the depot.
    Visit occupied subtrees in node-ID order or choose a law-specific order.
    Return (mean ride, mean tour, depth-first order, random sibling order mean).
    """
    parent = np.asarray(parent, int)
    p = np.asarray(mass, float)
    length = np.asarray(minutes, float)
    n = len(parent)
    if (
        p.shape != (n,)
        or length.shape != (n,)
        or n == 0
        or parent[0] != -1
        or np.any(parent[1:] < 0)
        or np.any(parent[1:] >= np.arange(1, n))
        or np.any(p < 0)
        or p.sum() <= 0
        or np.any(length < 0)
        or length[0] != 0
        or not np.isfinite(p + length).all()
        or int(b) != b
        or b < 1
    ):
        raise ValueError("Invalid tree, masses or batch size")
    p = p / p.sum()
    children = [[] for _ in range(n)]
    w = p.copy()
    for v in range(1, n):
        children[parent[v]].append(v)
    for v in range(n - 1, 0, -1):
        w[parent[v]] += w[v]
    own = 2 * length * touch(w, b - 1)
    cost = own.copy()
    for v in range(n - 1, 0, -1):
        cost[parent[v]] += cost[v]
    if optimize_order:
        for ch in children:
            ch.sort(key=lambda v: cost[v] / w[v] if w[v] > 0 else float("inf"))
    # Each unordered sibling pair contributes the cost of its earlier
    # subtree times the later one's passenger share.
    direct = float(length @ w)
    extra = 0.0
    random_extra = 0.0
    for ch in children:
        earlier = 0.0
        earlier_p = 0.0
        for v in ch:
            extra += earlier * w[v]
            random_extra += 0.5 * (earlier * w[v] + earlier_p * cost[v])
            earlier += cost[v]
            earlier_p += w[v]
    stack = [0]
    order = []
    while stack:
        i = stack.pop()
        order.append(i)
        stack.extend(reversed(children[i]))
    return direct + extra, 2 * float(length @ touch(w, b)), order, direct + random_extra


def queue_bound(mean, second, lam, b, vehicles):
    """Stationary upper bound on post-formation FCFS delay, same time units as service.
    The second argument is E[S^2] or any upper bound. Return inf at overload.
    """
    if lam <= 0 or b < 1 or vehicles < 1 or mean < 0 or second < mean**2 - 1e-9:
        raise ValueError("Check queue inputs")
    a = b / lam
    if mean >= vehicles * a:
        return np.inf
    return (second - mean**2 / vehicles + vehicles * a * a / b) / (2 * (vehicles * a - mean))
