"""Numerical coefficient construction and exact validation for road panels."""

import numpy as np
from numba import njit
from scipy.stats import qmc
from ride_kernel import ROOT, compositions, RideKernel
import time


@njit(cache=True)
def ride(matrix, ids, used):
    n = len(ids)
    for j in range(n):
        used[j] = False
    here = 0
    score = 0.0
    for k in range(n):
        best = 1e30
        jbest = -1
        for j in range(n):
            if not used[j] and matrix[here, ids[j]] < best:
                best = matrix[here, ids[j]]
                jbest = j
        score += best * (n - k)
        here = ids[jbest]
        used[jbest] = True
    return score / n


@njit(cache=True)
def coeffs(M, labels, sites):
    nq, b = sites.shape
    ids = np.zeros(b, np.int32)
    taken = np.zeros(b, np.bool_)
    vals = np.zeros(len(labels))
    for h in range(len(labels)):
        for rep in range(nq):
            for k in range(b):
                ids[k] = 1 + 16 * labels[h, k] + sites[rep, k]
            vals[h] += ride(M, ids, taken)
        vals[h] /= nq
    return vals


def product_grid(b):
    return np.indices((16,) * b, dtype=np.int16).reshape(b, -1).T.copy()


def rule(b, seed):
    # Four independent digital scrambles, 1024 sites per scramble.
    return np.vstack(
        [
            (16 * qmc.Sobol(b, scramble=True, seed=seed + rep).random_base2(10)).astype(np.int16)
            for rep in range(4)
        ]
    )


def make(code):
    t0 = time.time()
    data = np.load(ROOT / "inputs" / f"{code}.npz")
    M = data["minutes"].copy()
    # If no two distinct nodes tie, the ordering of iid arrivals within a
    # count vector is immaterial. Co-located observations may be permuted.
    _, idx = np.unique(M, axis=0, return_index=True)
    assert all(len(set(row[idx])) == len(idx) for row in M)
    m = len(data["names"])
    out = {k: data[k] for k in ["names", "county", "count", "hub"]}
    for b in range(1, 9):
        labels = compositions(m, b)
        base = 700000 + ord(code) * 100 + 10 * b
        nodes = product_grid(b) if b <= 3 else rule(b, base)
        c = coeffs(M, labels, nodes)
        out["c" + str(b)] = c
        if b == 4:
            exact = coeffs(M, labels, product_grid(b))
            out["exact4"] = exact
            print("b4 max coeff error", abs(exact - c).max(), flush=True)
        print(code, "b", b, len(labels), round(time.time() - t0, 2), flush=True)
    np.savez_compressed(ROOT / "tables" / f"{code}.npz", **out)


if __name__ == "__main__":
    (ROOT / "tables").mkdir(exist_ok=True)
    for code in "ABCDE":
        make(code)
