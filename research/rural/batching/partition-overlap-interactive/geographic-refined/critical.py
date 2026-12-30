"""Long simulations at 90% through 99.5% of global capacity; matched-radial control."""

import importlib.util
from pathlib import Path
import json
import time
import numpy as np
from numba import njit
from scipy.stats import qmc, t

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("refined", OUT / "compute.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
b = e.b
CASES = [("Uniform", 56.0, 10.0), ("Cluster D2 d10", 2.0, 10.0), ("Cluster D2 d16", 2.0, 16.0)]
RHOS = np.array([0.90, 0.95, 0.975, 0.98, 0.99, 0.995])


@njit(cache=True)
def qdiag(ready, weights, lengths, rates):
    out = np.zeros((len(rates), 3))
    mid = ready[len(ready) // 2]
    for j in range(len(rates)):
        free = np.zeros(4)
        sums = np.zeros(2)
        counts = np.zeros(2)
        for i in range(len(ready)):
            r = ready[i] / rates[j]
            k = 0
            for v in range(1, 4):
                if free[v] < free[k]:
                    k = v
            depart = max(r, free[k])
            z = 0 if ready[i] < mid else 1
            sums[z] += weights[i] * (depart - r)
            counts[z] += weights[i]
            free[k] = depart + lengths[i] / 30.0
        out[j, 0] = 60 * sums.sum() / counts.sum()
        out[j, 1] = 60 * sums[0] / counts[0]
        out[j, 2] = 60 * sums[1] / counts[1]
    return out


def main():
    start = time.time()
    cal = []
    for label, w, d in CASES:
        means = []
        for rep in range(8):
            raw = qmc.Sobol(12, scramble=True, seed=2026121300 + rep).random_base2(17)
            labels = (raw[:, :4] > 0.5).astype(int).ravel()
            u = raw[:, 4:8].ravel()
            v = raw[:, 8:12].ravel()
            x, y = e.samples(w, d, labels, u, v)
            L = b.tour_lengths(np.arange(len(x)).reshape(-1, 4), x, y)
            means.append(float(L.mean()))
        mean = np.mean(means)
        half = t.ppf(0.975, 7) * np.std(means, ddof=1) / np.sqrt(8)
        cal.append(
            {
                "case": label,
                "D": w,
                "d": d,
                "tour_mean": float(mean),
                "tour_ci95": float(half),
                "capacity": float(480 / mean),
                "capacity_lower95": float(480 / (mean + half)),
                "rates": (RHOS * 480 / (mean + half)).tolist(),
            }
        )
    print("Capacity calibration complete", flush=True)
    reps = 12
    n = 2000000
    trim = 500000
    b.N = n
    b.TRIM = trim
    Q = np.zeros((reps, 3, 2, len(RHOS), 3))
    L = np.zeros((reps, 3, 2))
    for rep in range(reps):
        times, labels, u, v = e.stream(n, 2026121400 + rep)
        for ci, (_, w, d) in enumerate(CASES):
            x, y = e.samples(w, d, labels, u, v)
            for pi, groups in enumerate([[np.ones(n, dtype=bool)], [x < 0, x >= 0]]):
                ready, weights, lengths = b.jobs(times, groups, x, y)
                L[rep, ci, pi] = weights @ lengths / weights.sum()
                Q[rep, ci, pi] = qdiag(ready, weights, lengths, np.array(cal[ci]["rates"]))
        print(f"Long queue replicate {rep + 1}/{reps}; {time.time() - start:.1f}s", flush=True)
    out = []

    def mean_ci(a):
        return float(np.mean(a)), float(
            t.ppf(0.975, len(a) - 1) * np.std(a, ddof=1) / np.sqrt(len(a))
        )

    for ci, case in enumerate(cal):
        rows = []
        for ri, rho in enumerate(RHOS):
            rate = case["rates"][ri]
            row = {"target_rho": float(rho), "rate": rate, "point_rho": rate / case["capacity"]}
            for pi, p in enumerate(["global", "partition"]):
                form = (90 if pi == 0 else 180) / rate
                total = L[:, ci, pi] + form + Q[:, ci, pi, ri, 0]
                mu, hw = mean_ci(total)
                qm, qhw = mean_ci(Q[:, ci, pi, ri, 0])
                drift, dhw = mean_ci(Q[:, ci, pi, ri, 2] - Q[:, ci, pi, ri, 1])
                row[p] = {
                    "total": mu,
                    "total_ci95": hw,
                    "queue": qm,
                    "queue_ci95": qhw,
                    "formation": form,
                    "ride": float(L[:, ci, pi].mean()),
                    "second_minus_first_queue": drift,
                    "drift_ci95": dhw,
                }
            rows.append(row)
        out.append({**case, "points": rows})
    # Same realization of every passenger's depot distance across distributions.
    controls = []
    alphas = [0.0, 0.5, 1.0]
    reps2 = 8
    n2 = 320000
    trim2 = 60000
    b.N = n2
    b.TRIM = trim2
    vals = np.zeros((reps2, 3, 2, 2))
    for rep in range(reps2):
        times, labels, u, v = e.stream(n2, 2026121500 + rep)
        rng = np.random.default_rng(2026121600 + rep)
        mix = rng.random(n2)
        radial = np.sqrt(9.4**2 + u * (10.6**2 - 9.4**2))
        theta_u = (2 * v - 1) * np.pi / 3
        theta_c = (2 * labels - 1) * np.deg2rad(35) + (2 * v - 1) * np.deg2rad(5)
        for ai, a in enumerate(alphas):
            theta = np.where(mix < a, theta_c, theta_u)
            x = radial * np.sin(theta)
            y = radial * np.cos(theta)
            assert np.max(abs(np.hypot(x, y) - radial)) < 1e-10
            for pi, groups in enumerate([[np.ones(n2, dtype=bool)], [x < 0, x >= 0]]):
                ready, weights, lengths = b.jobs(times, groups, x, y)
                tour = float(weights @ lengths / weights.sum())
                queue = b.queue_means(ready, weights, lengths, np.array([10.0]))[0]
                vals[rep, ai, pi] = [tour, tour + queue + (9 if pi == 0 else 18)]
    for ai, a in enumerate(alphas):
        rg = vals[:, ai, 0, 0] - vals[:, ai, 1, 0]
        tg = vals[:, ai, 0, 1] - vals[:, ai, 1, 1]
        exr = rg - (vals[:, 0, 0, 0] - vals[:, 0, 1, 0])
        ext = tg - (vals[:, 0, 0, 1] - vals[:, 0, 1, 1])
        controls.append(
            {
                "cluster_weight": a,
                "global_tour": float(vals[:, ai, 0, 0].mean()),
                "partition_tour": float(vals[:, ai, 1, 0].mean()),
                "route_gain": mean_ci(rg),
                "extra_route_gain": mean_ci(exr),
                "time_gain": mean_ci(tg),
                "extra_time_gain": mean_ci(ext),
            }
        )
    result = {
        "long_reps": reps,
        "long_n": n,
        "long_trim_each_end": trim,
        "capacity_calibration": "8 scrambled Sobol replicates, 131072 independent 4-stop batches each",
        "cases": out,
        "matched_radial_control": controls,
        "seconds": time.time() - start,
    }
    (OUT / "critical.json").write_text(json.dumps(result, separators=(",", ":")))
    np.savez_compressed(OUT / "critical-replicates.npz", queue=Q, tour=L, control=vals)
    print(
        json.dumps(
            {
                "seconds": result["seconds"],
                "uniform99_5": out[0]["points"][-1],
                "matched_radial_control": controls,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
