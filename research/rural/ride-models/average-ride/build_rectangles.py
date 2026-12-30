"""Coefficient tables for the existing two-dimensional mixture example."""

from pathlib import Path
import csv, itertools
from math import comb
import numpy as np
from scipy.stats import qmc
from numba import njit
from ride_kernel import ROOT, rectangles

PERMS = np.array([p for p in itertools.permutations(range(4)) if p[0] < p[-1]], dtype=np.int64)


@njit(cache=True)
def block(raw, j, d, w):
    M = np.empty((5, 5))
    x = np.zeros(5)
    y = np.zeros(5)
    marked = np.zeros(4, np.bool_)
    nn = 0.0
    cycle = 0.0
    for u in raw:
        for i in range(4):
            t = u[2 * i]
            v = u[2 * i + 1]
            if i < j:
                right = int(t >= 0.5)
                x[i] = d * (right - 0.5) + w * (2 * t - right - 0.5)
                y[i] = 10 + w * (v - 0.5)
            else:
                x[i] = 20 * t - 10
                y[i] = 12 * v + 4
            marked[i] = False
        for i in range(5):
            for h in range(i):
                M[i, h] = M[h, i] = ((x[i] - x[h]) ** 2 + (y[i] - y[h]) ** 2) ** 0.5
        # Shortest closed tour, reverse fairly. Miles equal mean minutes at 30 mph.
        shortest = 1e6
        for p in PERMS:
            val = M[4, p[0]] + M[p[0], p[1]] + M[p[1], p[2]] + M[p[2], p[3]] + M[p[3], 4]
            if val < shortest:
                shortest = val
        cycle += shortest
        here = 4
        for k in range(4):
            best = 1e6
            nxt = -1
            for h in range(4):
                if not marked[h] and M[here, h] < best:
                    nxt = h
                    best = M[here, h]
            nn += best * (4 - k) * 0.5
            marked[nxt] = True
            here = nxt
    return np.array([nn / len(raw), cycle / len(raw)])


def build():
    dist = np.arange(2.0, 19.0, 2.0)
    fraction = np.linspace(0, 1, 9)
    grids = np.vstack([qmc.Sobol(8, seed=41791 + t).random_base2(14) for t in range(4)])
    m = np.array([[block(grids, j, d, 2.0) for d in dist] for j in range(5)])
    w = np.array(
        [[block(grids, 4, d, 0.5 + f * (min(d, 20 - d) - 0.5)) for d in dist] for f in fraction]
    )
    np.savez(
        ROOT / "tables" / "rectangles.npz",
        distance=dist,
        fraction=fraction,
        nn=m[:, :, 0],
        cycle=m[:, :, 1],
        nn_width=w[:, :, 0],
        cycle_width=w[:, :, 1],
    )
    print("d=12", m[:, 5])


def validate():
    prior = ROOT / "inputs" / "controlled.npz"
    if not prior.exists():
        parent = next(
            p
            for p in ROOT.parents
            if (p / "batching/partition-overlap-interactive/controlled/replicates.npz").exists()
        )
        old = np.load(parent / "batching/partition-overlap-interactive/controlled/replicates.npz")
        np.savez_compressed(prior, cases=old["cases"], ride=old["tour"][:, :, 0])
    data = np.load(prior)
    cases = data["cases"]
    ref = data["ride"].mean(0)
    pred = np.array([rectangles(a, d, w, "cycle") for a, w, d in cases])
    err = abs(pred - ref)
    print(
        "archived cycle sample",
        len(err),
        err.mean(),
        np.quantile(err, 0.95),
        max(err),
        "ref SE",
        np.mean(data["ride"].std(0, ddof=1) / np.sqrt(8)),
    )
    with (ROOT / "rectangles.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "alpha",
                "side",
                "separation",
                "estimate_min",
                "archived_mean_min",
                "reference_se",
                "absolute_error_min",
            ]
        )
        for t, (a, w, d) in enumerate(cases):
            writer.writerow(
                [a, w, d, pred[t], ref[t], data["ride"][:, t].std(ddof=1) / np.sqrt(8), err[t]]
            )
    # Independent draws from the whole mixture, outside the coefficient knots.
    rng = np.random.default_rng(71826)
    new = []
    for d in (3.0, 7.0, 11.0, 15.0, 17.0):
        for a in (0.05, 0.25, 0.5, 0.75, 0.95):
            raw = rng.random((262144, 9))
            # choose each of four mixture components jointly, permuting them first
            labels = rng.binomial(4, a, len(raw))
            results = np.array(
                [
                    block(raw[labels == j, :8], j, d, 2) if np.any(labels == j) else np.zeros(2)
                    for j in range(5)
                ]
            )
            sample = np.bincount(labels, minlength=5) @ results / len(raw)
            new.append((a, d, rectangles(a, d), sample[0]))
    np.savetxt(
        ROOT / "rectangles_nn.csv",
        new,
        header="alpha,separation,estimate_min,independent_mean_min",
        comments="",
        delimiter=",",
    )
    E = np.abs(np.diff(np.array(new)[:, 2:], axis=1)).ravel()
    print("NN synthetic", len(E), E.mean(), np.quantile(E, 0.95), max(E))


if __name__ == "__main__":
    build()
    validate()
