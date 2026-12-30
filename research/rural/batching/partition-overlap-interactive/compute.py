"""Continuous 2D overlap experiment: global, geographic, and latent-label batches.

Bounded uniform squares; exact four-passenger tours; simulated shared fleet.
No route restriction or district labels enter global tour optimization.
"""

from pathlib import Path
import itertools
import json
import time
import numpy as np
from numba import njit
from scipy.stats import t

OUT = Path(__file__).resolve().parent
WIDTHS = np.array([2.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 32.0, 40.0, 48.0, 56.0])
GAPS = np.arange(2.0, 19.0, 2.0)
RATES = np.arange(2.0, 28.01, 0.5)
N = 48000
TRIM = 6000
REPS = 8
PERMS = np.array([p for p in itertools.permutations(range(4)) if p[0] < p[-1]], dtype=np.int64)
POLICIES = ["Global", "Geographic", "Label"]


def bounds(w, d):
    side = w / np.sqrt(2)
    return np.array(
        [
            [
                max(-10, c - side / 2),
                min(10, c + side / 2),
                max(4, 10 - side / 2),
                min(16, 10 + side / 2),
            ]
            for c in [-d / 2, d / 2]
        ]
    )


@njit(cache=True)
def tour_lengths(ids, x, y):
    lengths = np.zeros(len(ids))
    for k in range(len(ids)):
        dist = np.zeros((5, 5))
        for a in range(4):
            ia = ids[k, a]
            dist[a, 4] = np.sqrt(x[ia] ** 2 + y[ia] ** 2)
            dist[4, a] = dist[a, 4]
            for b in range(a):
                ib = ids[k, b]
                dist[a, b] = np.sqrt((x[ia] - x[ib]) ** 2 + (y[ia] - y[ib]) ** 2)
                dist[b, a] = dist[a, b]
        best = 1e100
        for p in PERMS:
            value = (
                dist[4, p[0]]
                + dist[p[0], p[1]]
                + dist[p[1], p[2]]
                + dist[p[2], p[3]]
                + dist[p[3], 4]
            )
            best = min(best, value)
        lengths[k] = best
    return lengths


def jobs(times, groups, x, y):
    batches = []
    for g in groups:
        ids = np.flatnonzero(g)
        ids = ids[: len(ids) // 4 * 4].reshape(-1, 4)
        batches.append(ids)
    ids = np.concatenate(batches)
    ids = ids[np.argsort(times[ids[:, -1]])]
    ready = times[ids[:, -1]]
    weights = ((ids >= TRIM) & (ids < N - TRIM)).sum(axis=1)
    assert weights.sum() == N - 2 * TRIM
    return ready, weights, tour_lengths(ids, x, y)


@njit(cache=True)
def queue_means(ready, weights, lengths, rates):
    result = np.zeros(len(rates))
    denom = weights.sum()
    for j in range(len(rates)):
        free = np.zeros(4)
        total = 0.0
        for i in range(len(ready)):
            r = ready[i] / rates[j]
            k = 0
            for v in range(1, 4):
                if free[v] < free[k]:
                    k = v
            depart = max(r, free[k])
            total += weights[i] * (depart - r)
            free[k] = depart + lengths[i] / 30
        result[j] = 60 * total / denom
    return result


def main():
    start = time.time()
    shape = (REPS, len(WIDTHS), len(GAPS), 3)
    lens = np.zeros(shape)
    q = np.zeros(shape + (len(RATES),))
    mean_depot = np.zeros(shape[:3])
    disjoint_error = uniform_error = brute_error = 0.0
    for rep in range(REPS):
        rng = np.random.default_rng(2026121000 + rep)
        unit = np.cumsum(rng.exponential(size=N))
        labels = rng.integers(0, 2, size=N)
        u = rng.random(N)
        v = rng.random(N)
        for wi, w in enumerate(WIDTHS):
            for di, d in enumerate(GAPS):
                b = bounds(w, d)
                bb = b[labels]
                x = bb[:, 0] + u * (bb[:, 1] - bb[:, 0])
                y = bb[:, 2] + v * (bb[:, 3] - bb[:, 2])
                mean_depot[rep, wi, di] = np.hypot(x, y).mean()
                groups = [[np.ones(N, dtype=bool)], [x < 0, x >= 0], [labels == 0, labels == 1]]
                for pi, g in enumerate(groups):
                    ready, weights, lengths = jobs(unit, g, x, y)
                    lens[rep, wi, di, pi] = np.dot(weights, lengths) / weights.sum()
                    q[rep, wi, di, pi] = queue_means(ready, weights, lengths, RATES)
                if b[0, 1] <= b[1, 0]:
                    disjoint_error = max(
                        disjoint_error,
                        abs(lens[rep, wi, di, 1] - lens[rep, wi, di, 2]),
                        np.max(abs(q[rep, wi, di, 1] - q[rep, wi, di, 2])),
                    )
                if rep == 0 and wi == di == 0:
                    test_ids = np.arange(16).reshape(4, 4)
                    got = tour_lengths(test_ids, x, y)
                    for j, ids in enumerate(test_ids):
                        brute = min(
                            np.hypot(x[r[0]], y[r[0]])
                            + np.hypot(x[r[-1]], y[r[-1]])
                            + sum(np.hypot(x[a] - x[z], y[a] - y[z]) for a, z in zip(r[:-1], r[1:]))
                            for r in itertools.permutations(ids)
                        )
                        brute_error = max(brute_error, abs(brute - got[j]))
        print(f"Replication {rep + 1}/{REPS}; elapsed {time.time() - start:.1f}s", flush=True)
    assert disjoint_error < 1e-10 and brute_error < 1e-10
    # When the two generating distributions are identical, expected route laws
    # are exactly equal for Global and Label. Pool their estimates, preserving
    # that known identity rather than depicting Monte Carlo noise as an effect.
    for wi, w in enumerate(WIDTHS):
        for di, d in enumerate(GAPS):
            b = bounds(w, d)
            if np.allclose(b[0], b[1]):
                avg = (lens[:, wi, di, 0] + lens[:, wi, di, 2]) / 2
                lens[:, wi, di, 0] = avg
                lens[:, wi, di, 2] = avg
    uniform_error = float(np.max(np.abs(lens[:, -1, :, :] - lens[:, -1, 0:1, :])))
    assert uniform_error < 1e-10
    crit = t.ppf(0.975, REPS - 1)
    avgL = lens.mean(axis=0)
    halfL = crit * lens.std(axis=0, ddof=1) / np.sqrt(REPS)
    capacity = 480 / avgL
    capacity_lo = 480 / (avgL + halfL)
    capacity_hi = 480 / (avgL - halfL)
    full = q + lens[:, :, :, :, None] + np.array([90, 180, 180])[None, None, None, :, None] / RATES
    total = full.mean(axis=0)
    half = crit * full.std(axis=0, ddof=1) / np.sqrt(REPS)
    delta = full[:, :, :, 1:, :] - full[:, :, :, 0:1, :]
    gap = delta.mean(axis=0)
    gap_ci = crit * delta.std(axis=0, ddof=1) / np.sqrt(REPS)
    # Never publish finite-run averages from unstable/near-critical cells.
    for wi in range(len(WIDTHS)):
        for di in range(len(GAPS)):
            for pi in range(3):
                unstable = RATES > 0.97 * capacity_lo[wi, di, pi]
                total[wi, di, pi, unstable] = np.nan
                half[wi, di, pi, unstable] = np.nan
            for pi in range(2):
                unstable = RATES > 0.97 * min(capacity_lo[wi, di, 0], capacity_lo[wi, di, pi + 1])
                gap[wi, di, pi, unstable] = np.nan
                gap_ci[wi, di, pi, unstable] = np.nan

    def serial(a):
        if isinstance(a, np.ndarray):
            return serial(a.tolist())
        if isinstance(a, list):
            return [serial(x) for x in a]
        if isinstance(a, (float, np.floating)):
            return round(float(a), 4) if np.isfinite(a) else None
        return a

    data = {
        "widths": WIDTHS.tolist(),
        "distances": GAPS.tolist(),
        "rates": RATES.tolist(),
        "policies": POLICIES,
        "capacity": serial(capacity),
        "capacity_lo": serial(capacity_lo),
        "capacity_hi": serial(capacity_hi),
        "tour": serial(avgL),
        "total": serial(total),
        "total_ci": serial(half),
        "delta": serial(gap),
        "delta_ci": serial(gap_ci),
        "mean_depot": serial(mean_depot.mean(axis=0)),
        "metadata": {
            "replications": REPS,
            "requests": N,
            "trim": TRIM,
            "rho_cutoff": 0.97,
            "seeds": "2026121000..2026121007",
            "route": "exact shortest depot tour over four continuous destinations",
            "region": [-10, 10, 4, 16],
            "diameter": "unclipped square diagonal",
            "speed": 30,
            "fleet": 4,
            "batch": 4,
        },
    }
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    np.savez_compressed(
        OUT / "replicates.npz",
        mean_tour=lens,
        queue=q,
        mean_depot=mean_depot,
        widths=WIDTHS,
        distances=GAPS,
        rates=RATES,
    )
    result = {
        "elapsed_seconds": time.time() - start,
        "exact_tour_bruteforce_error": brute_error,
        "no_overlap_geographic_equals_label_error": float(disjoint_error),
        "uniform_limit_distance_invariance_error": uniform_error,
        "uniform_limit_capacities": capacity[-1, 0].tolist(),
        "uniform_limit_total_at_lambda12": serial(total[-1, 0, :, 20]),
        "uniform_limit_total_ci_at_lambda12": serial(half[-1, 0, :, 20]),
        "uniform_limit_deltas_at_lambda12": serial(gap[-1, 0, :, 20]),
        "uniform_limit_delta_ci_at_lambda12": serial(gap_ci[-1, 0, :, 20]),
    }
    (OUT / "checks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
