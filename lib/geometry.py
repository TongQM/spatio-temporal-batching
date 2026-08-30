"""Route geometry shared by every evaluator.

WHY THIS MODULE EXISTS
----------------------
The nearest-neighbour tour was implemented three times: `_nn_tour` in
lib/sim_metrics.py, and `_nn_tsp_route` / `_nn_tsp_length` in
lib/baselines/base.py.  Checked against each other on 300 random instances they
agreed exactly -- same visit order, same cumulative distances, same total -- so
they were duplication rather than three deliberate conventions.

That is worth removing even though the copies agreed today.  Tour length feeds
provider cost, in-vehicle time, the BHH calibration and the return-time
constraint, so a change applied to one copy and not the others would move some
services' results and not others, and the comparison would silently stop being
like-for-like.  One implementation cannot drift from itself.

The tour is depot -> points -> depot.  `cumulative[k]` is the distance from the
depot to the k-th visited point, which is exactly the distance that user rides,
and `total` includes the return leg to the depot, which the provider drives but
no user rides.  Evaluators that need the ride must read `cumulative`; those that
need the provider's distance must read `total`.
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


def nn_tour(depot: np.ndarray, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Nearest-neighbour tour depot -> points -> depot.

    Returns
    -------
    order : permutation of point indices in visit order
    cumulative : distance from the depot to each visited point, in visit order
    total : full route length including the return leg to the depot
    """
    n = len(points)
    if n == 0:
        return np.array([], dtype=int), np.array([], dtype=float), 0.0

    pts = np.asarray(points, dtype=float)
    used = np.zeros(n, dtype=bool)
    order = np.empty(n, dtype=int)
    cumulative = np.empty(n, dtype=float)
    current = np.asarray(depot, dtype=float)
    total = 0.0
    for k in range(n):
        d = np.linalg.norm(pts - current, axis=1)
        d[used] = np.inf
        j = int(np.argmin(d))
        total += float(d[j])
        order[k] = j
        cumulative[k] = total
        current = pts[j]
        used[j] = True
    total += float(np.linalg.norm(current - np.asarray(depot, dtype=float)))
    return order, cumulative, total


def nn_tour_length(depot: np.ndarray, points: np.ndarray) -> float:
    """Length of the nearest-neighbour tour depot -> points -> depot, in km."""
    return nn_tour(depot, points)[2]
