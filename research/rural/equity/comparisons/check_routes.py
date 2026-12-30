"""Independent finite-batch estimates and the exact equal-chance corridor construction.
Run with Python 3.10+, numpy, scipy, matplotlib in the output directory.
The original dashboard data and exact-selection CSV are only needed for cross-checks.
"""

from pathlib import Path
from itertools import permutations
from math import comb
import numpy as np
from scipy.stats import binom, t
import csv

base = Path(__file__).resolve().parent
data = base.parents[1]
n = 32768
reps = 12
orders = [p for p in permutations((1, 2, 3, 4)) if p[0] < p[-1]]


def tsp(x, y):
    # Symmetric metric, 24 orders paired with their reversals.
    x = np.column_stack((np.zeros(n), x))
    y = np.column_stack((np.zeros(n), y))
    cost = {
        (i, j): np.hypot(x[:, i] - x[:, j], y[:, i] - y[:, j]) for i in range(5) for j in range(i)
    }
    best = np.full(n, np.inf)
    for p in orders:
        length = sum(cost[max(i, j), min(i, j)] for i, j in zip((0,) + p, p + (0,)))
        np.minimum(best, length, out=best)
    return best


def estimate(d, seed):
    rng = np.random.default_rng(seed)
    u = rng.random((n, 4))
    v = rng.random((n, 4))
    signs = rng.choice([-1, 1], size=(n, 4))
    vals = []
    for j in range(5):
        x = u * 10
        y = 4 + 12 * v
        # Conditional on j cluster draws, set them to be the first j by exchangeability.
        x[:, :j] = d / 2 - 1 + 2 * u[:, :j]
        y[:, :j] = 9 + 2 * v[:, :j]
        # Reflect all points onto one side for the conditional district law.
        vals.append((tsp(x * signs, y) - tsp(x, y)).mean())
    return np.array(vals)


def fairness():
    N = 100
    ns = np.arange(N + 1)
    prob = binom.pmf(ns, N, 0.2)
    out = []

    def ell(k, j):
        return np.where(j == 0, 2 + 2 * k / (1 + k), 22 + 2 * j / (1 + j))

    for k in range(1, N + 1):
        lo = np.maximum(0, k - N + ns)
        hi = np.minimum(k, ns)
        prob_hi = np.divide(k * ns / N - lo, hi - lo, out=np.zeros(N + 1), where=(hi > lo))
        assert np.allclose(hi * prob_hi + lo * (1 - prob_hi), k * ns / N)
        mix = float(prob @ ((1 - prob_hi) * ell(k, lo) + prob_hi * ell(k, hi)))
        greedy = float(prob @ np.where(lo == 0, 2 + 2 * k / (N - ns + 1), 22 + 2 * lo / (ns + 1)))
        iid = 2 * (12 - 9 * (0.8**k) - (5 - 3 * 0.8**k) / (k + 1))
        assert greedy - 1e-10 <= mix <= iid + 1e-10
        out.append(
            [k, k / N, greedy, mix, iid, (iid - mix) / (iid - greedy) if k < 100 else np.nan]
        )
    old = data / "equity/corridor" / "curves.csv"
    if old.exists():
        x = np.genfromtxt(old, delimiter=",", names=True)
        assert np.allclose(
            [x["greedy_exact"], x["iid_exact"]], np.array(out)[:, [2, 4]].T, atol=1e-10, rtol=0
        )
    with open(base / "selection.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["k", "share", "selective", "district_lottery", "iid", "fraction_gap_recovered"])
        w.writerows(out)
    print("k=50", out[49], flush=True)


if __name__ == "__main__":
    fairness()
    with open(base / "coefficients.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["d", "j", "Hj", "half_width_95", "step_from_previous", "step_hw_95"])
        for d in (4, 10, 16):
            v = np.array([estimate(d, 2026121500 + r) for r in range(reps)])
            diff = np.diff(v, axis=1)

            def hw(m):
                return t.ppf(0.975, reps - 1) * m.std(0, ddof=1) / np.sqrt(reps)

            print(d, v.mean(0), hw(v), diff.mean(0), hw(diff), flush=True)
            for j in range(5):
                w.writerow(
                    [
                        d,
                        j,
                        v.mean(0)[j],
                        hw(v)[j],
                        diff.mean(0)[j - 1] if j else "",
                        hw(diff)[j - 1] if j else "",
                    ]
                )
