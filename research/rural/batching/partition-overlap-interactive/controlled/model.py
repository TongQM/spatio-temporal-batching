"""Unclipped, center-preserving demand geometry. All distances are miles."""

import numpy as np


def bounds(w, d):
    if not (0 < w <= 12 and 2 <= d <= 18 and w <= 20 - d + 1e-12):
        raise ValueError("Cluster square must fit the fixed region; clipping is prohibited.")
    return np.array([[c - w / 2, c + w / 2, 10 - w / 2, 10 + w / 2] for c in [-d / 2, d / 2]])


def samples(alpha, w, d, raw):
    box = bounds(w, d)
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    u = raw[:, 2]
    v = raw[:, 3]
    uniform = np.column_stack((-10 + 20 * u, 4 + 12 * v))
    if alpha == 0:
        return uniform
    which = (raw[:, 1] >= 0.5).astype(int)
    b = box[which]
    cluster = np.column_stack((b[:, 0] + w * u, b[:, 2] + w * v))
    return np.where((raw[:, 0] < alpha)[:, None], cluster, uniform)


def experiment_grid():
    distances = np.arange(2.0, 18.01, 0.5)
    alphas = np.round(np.arange(0, 1.001, 0.025), 3)
    widths = np.arange(0.5, 10.01, 0.25)[::-1]
    cases = []
    lookup = {}

    def add(a, w, d):
        key = (float(a), float(w), float(d)) if a else (0.0, 2.0, 10.0)
        if key not in lookup:
            lookup[key] = len(cases)
            cases.append(key)
        return lookup[key]

    mixture = [[add(a, 2, d) for d in distances] for a in alphas]
    tighten = [
        [add(1, w, d) if w <= min(d, 20 - d, 12) + 1e-9 else None for d in distances]
        for w in widths
    ]
    return cases, dict(
        distances=distances.tolist(),
        alphas=alphas.tolist(),
        widths=widths.tolist(),
        mixture=mixture,
        tighten=tighten,
    )
