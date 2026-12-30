"""Geographic equity at fixed demand. Run with NumPy, SciPy and Numba.
All time columns are minutes. For the single-trip lottery see check_routes.py.
"""

from pathlib import Path
from itertools import permutations
import csv
import numpy as np
from numba import njit
from scipy.stats import t

OUT = Path(__file__).resolve().parent
RATES = np.array([8.0, 12.0, 12.5])
REPS = 16
N = 320000
TRIM = 40000
WEIGHT = np.array([0.80, 0.20])
POLICIES = [("global", 4, 4), ("district", 4, 4), ("district", 4, 3), ("district", 4, 2)]


def batch_routes(xy, idx, k):
    ids = idx[: len(idx) // k * k].reshape(-1, k)
    stops = xy[ids]
    legs = {(-1, i): np.hypot(*stops[:, i].T) for i in range(k)}
    for i in range(k):
        for j in range(i):
            legs[j, i] = np.hypot(*(stops[:, i] - stops[:, j]).T)
    best = np.full(len(ids), np.inf)
    for p in permutations(range(k)):
        if p[0] > p[-1]:
            continue
        cost = sum(legs[min(i, j), max(i, j)] for i, j in zip((-1,) + p, p + (-1,)))
        best = np.minimum(best, cost)
    for j in range(3):
        pts = np.vstack(([0.0, 0.0], stops[j]))
        brute = min(
            sum(np.linalg.norm(pts[u] - pts[v]) for u, v in zip((0,) + perm, perm + (0,)))
            for perm in permutations(range(1, k + 1))
        )
        assert abs(best[j] - brute) < 1.0e-9
    return ids, best


@njit
def wait(ready, minutes):
    free = np.zeros(4)
    q = np.empty(len(ready))
    for i in range(len(q)):
        j = np.argmin(free)
        q[i] = max(0.0, free[j] - ready[i])
        free[j] = ready[i] + q[i] + minutes[i]
    return q


def run(rep):
    rng = np.random.default_rng(2026121600 + rep)
    times = rng.exponential(size=N).cumsum()
    group = (rng.random(N) >= WEIGHT[0]).astype(int)
    xy = 2 * rng.random((N, 2)) - 1
    xy[:, 0] += group * 16 - 8
    xy[:, 1] += 10
    assert np.all((xy[:, 0] >= 0) == group)
    retained = np.arange(TRIM, N - TRIM)
    for policy, b0, b1 in POLICIES:
        global_policy = policy == "global"
        sizes = np.array([b0, b1])
        streams = (
            [(np.arange(N), b0)]
            if global_policy
            else [(np.where(group == j)[0], k) for j, k in enumerate(sizes)]
        )
        ends = []
        miles = []
        counts = []
        avg_mi = []
        formed = []
        for ix, k in streams:
            ids, length = batch_routes(xy, ix, k)
            end = ids[:, -1]
            keep = (ids >= TRIM) & (ids < N - TRIM)
            formed.append((times[end, None] - times[ids])[keep].mean())
            ends.append(end)
            miles.append(length)
            counts.append(np.column_stack([(keep & (group[ids] == j)).sum(1) for j in range(2)]))
            avg_mi.append(length[keep.all(1)].mean())
        end = np.concatenate(ends)
        order = np.argsort(end)
        jobs = times[end[order]]
        mileage = np.concatenate(miles)[order]
        people = np.concatenate(counts)[order]
        assert (people.sum(0) == np.bincount(group[retained])).all()
        # At 30 mph with a random orientation, conditional mean ride minutes equal tour miles.
        ride = float(avg_mi[0] if global_policy else WEIGHT @ avg_mi)
        for rate in RATES:
            r = rate * np.array([1.0]) if global_policy else rate * WEIGHT
            batch = np.array([b0]) if global_policy else sizes
            exact = (batch - 1) * 30 / r
            assert np.max(np.abs(np.array(formed) * 60 / rate / exact - 1)) < 0.03
            f = np.repeat(exact, 2) if global_policy else exact
            freq = r / batch
            rho = freq @ np.array(avg_mi) / 120
            assert rho < 1
            q = wait(jobs * (60 / rate), mileage * 2.0)
            qi = (people * q[:, None]).sum(0) / people.sum(0)
            # Conditional mean wait is the same for every destination under global FCFS.
            if global_policy:
                qi[:] = (q * people.sum(1)).sum() / people.sum()
            W = f + qi
            yield [
                rep,
                rate,
                policy,
                b0,
                b1,
                freq.sum(),
                rho,
                *f,
                *qi,
                *W,
                WEIGHT @ W,
                ride,
                WEIGHT @ W + ride,
            ]


def main():
    header = "replicate,rate,service,b_busy,b_quiet,trips_h,load,F_busy,F_quiet,Q_busy,Q_quiet,W_busy,W_quiet,mean_wait,mean_ride,mean_time".split(
        ","
    )
    rows = [row for rep in range(REPS) for row in run(rep)]
    with (OUT / "equity_replicates.csv").open("w") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        writer.writerows(rows)
    v = np.array([row[5:] for row in rows]).reshape(REPS, len(POLICIES), len(RATES), -1)

    def half(z):
        return t.ppf(0.975, REPS - 1) * z.std(axis=0, ddof=1) / np.sqrt(REPS)

    print(header[5:])
    for j, rate in enumerate(RATES):
        print("Rate", rate)
        print(v[:, :, j].mean(0).round(3))
        print("95% half widths", half(v[:, :, j]).round(3))
        for a, b in [(1, 0), (2, 1), (3, 2), (3, 1)]:
            diff = v[:, a, j] - v[:, b, j]
            print(
                POLICIES[a],
                "minus",
                POLICIES[b],
                diff.mean(0).round(3),
                "half widths",
                half(diff).round(3),
            )


if __name__ == "__main__":
    main()
