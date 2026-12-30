"""Small exact-routing experiments for locality versus batch-formation delay.

All geometry and demand assumptions are synthetic. No BHH/CA routing surrogate.
The simulator is separate from the manuscript's evaluation harness because this
experiment uses a common shared fleet and exact finite-stop TSP routes.
"""

from pathlib import Path
import csv
import heapq
import itertools
import json
import math
import os
import time

OUT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mpl-cache"))
import numpy as np
from scipy.stats import t as student_t
from scipy.stats import poisson
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

SPEED = 30.0  # miles per hour
BATCH = 4
FLEET = 4
DEPOT_RADIUS = 10.0
INTERVAL = 1 / 3  # hours
N = 40000
WARMUP = 4000
REPS = 8
COL = {
    "mixed": "#D96A27",
    "district": "#6046A5",
    "formation": "#B8C5D5",
    "queue": "#D6924D",
    "ride": "#476F9D",
}


def geometry(separation):
    offsets = np.array([[-0.6, -0.4], [-0.6, 0.4], [0.6, -0.4], [0.6, 0.4]])
    height = math.sqrt(DEPOT_RADIUS**2 - (separation / 2) ** 2)
    clusters = []
    for center in [np.array([-separation / 2, height]), np.array([separation / 2, height])]:
        radial = center / DEPOT_RADIUS
        tangent = np.array([radial[1], -radial[0]])
        clusters.append(center + offsets[:, 0, None] * radial + offsets[:, 1, None] * tangent)
    return np.vstack(clusters)


def exact_routes(points):
    """All depot-anchored shortest tours by Held-Karp; return drop-off distances."""
    n = len(points)
    depot = np.linalg.norm(points, axis=1)
    d = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=2)
    dp = np.full((1 << n, n), np.inf)
    parent = np.full((1 << n, n), -1, dtype=int)
    lengths = np.zeros(1 << n)
    drops = np.zeros((1 << n, n))
    for mask in range(1, 1 << n):
        active = [j for j in range(n) if mask >> j & 1]
        for j in active:
            prev = mask ^ (1 << j)
            if not prev:
                dp[mask, j] = depot[j]
            else:
                candidates = [i for i in active if i != j]
                i = min(candidates, key=lambda i: dp[prev, i] + d[i, j])
                dp[mask, j] = dp[prev, i] + d[i, j]
                parent[mask, j] = i
        end = min(active, key=lambda j: dp[mask, j] + depot[j])
        lengths[mask] = dp[mask, end] + depot[end]
        route = []
        remaining = mask
        j = end
        while j >= 0:
            route.append(j)
            nxt = parent[remaining, j]
            remaining ^= 1 << j
            j = nxt
        route.reverse()
        elapsed = depot[route[0]]
        for k, j in enumerate(route):
            if k:
                elapsed += d[route[k - 1], j]
            drops[mask, j] = elapsed
        assert abs(elapsed + depot[route[-1]] - lengths[mask]) < 1e-10
    return lengths, drops


def count_mask_prob(weights, b):
    p = np.zeros(1 << len(weights))
    p[0] = 1
    for _ in range(b):
        nxt = np.zeros_like(p)
        for mask in np.flatnonzero(p):
            for j, w in enumerate(weights):
                if w:
                    nxt[mask | (1 << j)] += p[mask] * w
        p = nxt
    assert abs(p.sum() - 1) < 1e-12
    return p


def interval_mask_moments(weights, mean_total):
    mu = mean_total * np.asarray(weights)
    occupied = -np.expm1(-mu)
    prob = np.ones(1 << len(weights))
    conditional_n = np.zeros_like(prob)
    for mask in range(len(prob)):
        for j in range(len(weights)):
            if mask >> j & 1:
                prob[mask] *= occupied[j]
                if occupied[j] > 0:
                    conditional_n[mask] += mu[j] / occupied[j]
            else:
                prob[mask] *= 1 - occupied[j]
    assert abs(prob.sum() - 1) < 1e-12
    assert abs(prob @ conditional_n - mean_total) < 1e-10
    return prob, conditional_n


def exact_metrics(lengths, lam, policy, q=0.5, b=BATCH, interval=INTERVAL, m=FLEET):
    weights = np.r_[np.full(4, q / 4), np.full(4, (1 - q) / 4)]
    partition = policy.startswith("district")
    groups = (
        [(q, np.r_[np.full(4, 0.25), np.zeros(4)]), (1 - q, np.r_[np.zeros(4), np.full(4, 0.25)])]
        if partition
        else [(1.0, weights)]
    )
    mileage = ride_hours = trips = 0.0
    for share, w in groups:
        if policy.endswith("count"):
            pr = count_mask_prob(w, b)
            mean_length = pr @ lengths
            mileage += lam * share / b * mean_length
            ride_hours += share * mean_length / (2 * SPEED)
            trips += lam * share / b
        else:
            pr, ncond = interval_mask_moments(w, lam * share * interval)
            mileage += pr @ lengths / interval
            ride_hours += (pr * ncond) @ lengths / (2 * SPEED * lam * interval)
            trips += (1 - pr[0]) / interval
    formation = len(groups) * (b - 1) / (2 * lam) if policy.endswith("count") else interval / 2
    return {
        "formation_min": 60 * formation,
        "ride_min": 60 * ride_hours,
        "no_queue_total_min": 60 * (formation + ride_hours),
        "miles_per_hour": mileage,
        "vehicle_hours_per_hour": mileage / SPEED,
        "rho": mileage / (SPEED * m),
        "trips_per_hour": trips,
        "mean_batch_size": lam / trips,
        "tour_minutes_per_trip": 60 * mileage / (SPEED * trips),
    }


def batches(times, nodes, policy, tie_rng, b=BATCH, interval=INTERVAL):
    groups = (
        [np.flatnonzero(nodes < 4), np.flatnonzero(nodes >= 4)]
        if policy.startswith("district")
        else [np.arange(len(times))]
    )
    jobs = []
    horizon = times[-1]
    for ids in groups:
        if policy.endswith("count"):
            pieces = [ids[i : i + b] for i in range(0, len(ids), b)]
            ready = [times[x[-1]] if len(x) == b else horizon for x in pieces]
        else:
            bucket = np.floor(times[ids] / interval).astype(int)
            split = np.flatnonzero(np.diff(bucket)) + 1
            pieces = np.split(ids, split)
            ready = [(math.floor(times[x[0]] / interval) + 1) * interval for x in pieces]
        for ids, r in zip(pieces, ready):
            mask = int(np.bitwise_or.reduce(np.left_shift(1, nodes[ids])))
            jobs.append((r, float(tie_rng.random()), ids, mask))
    jobs.sort(key=lambda job: (job[0], job[1]))
    assert sum(len(j[2]) for j in jobs) == len(times)
    return jobs


def simulate(times, nodes, lengths, drops, policy, seed, m=FLEET):
    rng = np.random.default_rng(seed)
    jobs = batches(times, nodes, policy, rng)
    free = [0.0] * m
    stats = np.zeros((len(times), 3))
    served = np.zeros(len(times), dtype=np.uint8)
    left, right = times[WARMUP], times[-WARMUP]
    mileage = trip_count = 0
    for ready, _, ids, mask in jobs:
        available = heapq.heappop(free)
        depart = max(ready, available)
        duration = lengths[mask] / SPEED
        heapq.heappush(free, depart + duration)
        ride = drops[mask, nodes[ids]].copy()
        if rng.random() < 0.5:
            ride = lengths[mask] - ride
        stats[ids, 0] = ready - times[ids]
        stats[ids, 1] = depart - ready
        stats[ids, 2] = ride / SPEED
        served[ids] += 1
        if left <= ready < right:
            mileage += lengths[mask]
            trip_count += 1
    assert np.all(served == 1) and np.all(stats >= -1e-12)
    interior = stats[WARMUP:-WARMUP] * 60
    result = dict(zip(["formation_min", "queue_min", "ride_min"], interior.mean(axis=0)))
    result.update(
        total_min=float(interior.sum(axis=1).mean()),
        miles_per_hour=mileage / (right - left),
        rho=mileage / (right - left) / SPEED / m,
        trips_per_hour=trip_count / (right - left),
        max_batch=max(len(j[2]) for j in jobs),
        passenger_count=len(interior),
    )
    return result


def ci95(values):
    a = np.asarray(values)
    return {
        "mean": float(a.mean()),
        "halfwidth95": float(student_t.ppf(0.975, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))),
    }


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def savefig(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=190, bbox_inches="tight")
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    started = time.time()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    designs = {d: exact_routes(geometry(d)) for d in [2.0, 12.0]}
    # Rotation holds every stop's depot distance and intra-district geometry fixed.
    assert np.allclose(np.linalg.norm(geometry(2), axis=1), np.linalg.norm(geometry(12), axis=1))
    assert np.allclose(designs[2.0][0][:16], designs[12.0][0][:16])
    # Independent brute-force check of every stop subset for both geometries.
    max_error = 0.0
    for d, (lengths, _) in designs.items():
        pts = geometry(d)
        for mask in range(1, 256):
            ids = [j for j in range(8) if mask >> j & 1]
            best = math.inf
            for route in itertools.permutations(ids):
                length = np.linalg.norm(pts[route[0]]) + np.linalg.norm(pts[route[-1]])
                length += sum(
                    np.linalg.norm(pts[a] - pts[b]) for a, b in zip(route[:-1], route[1:])
                )
                best = min(best, length)
            max_error = max(max_error, abs(best - lengths[mask]))
    assert max_error < 1e-10
    # For any same-window set, one unrestricted tour can concatenate local tours.
    for lengths, _ in designs.values():
        assert all(
            lengths[mask] <= lengths[mask & 15] + lengths[mask & 240] + 1e-10 for mask in range(256)
        )

    exact = []
    for d in [2.0, 12.0]:
        for lam in [4.0, 12.0]:
            for policy in ["mixed_count", "district_count", "mixed_interval", "district_interval"]:
                exact.append(
                    {
                        "separation_miles": d,
                        "arrival_per_hour": lam,
                        "policy": policy,
                        **exact_metrics(designs[d][0], lam, policy),
                    }
                )
    write_csv("exact-comparisons.csv", exact)

    # 1. Geometry and exact count-triggered decomposition before vehicle queues.
    fig = plt.figure(figsize=(12, 8.1), layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
    for i, d in enumerate([2.0, 12.0]):
        ax = fig.add_subplot(gs[0, i])
        pts = geometry(d)
        ax.scatter(pts[:4, 0], pts[:4, 1], s=50, c=COL["district"], label="District 1")
        ax.scatter(pts[4:, 0], pts[4:, 1], s=50, c=COL["mixed"], label="District 2")
        ax.scatter(0, 0, c="#24354B", marker="s", s=75, label="Common depot")
        ax.axvline(0, color="#B8C5D5", ls=":", lw=1)
        ax.set(
            xlabel="Miles",
            ylabel="Miles",
            title=f"Center separation = {d:g} miles; depot radius = 10",
            ylim=(-0.6, 12),
            xlim=(-10.5, 10.5),
        )
        ax.set_aspect("equal")
        ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center")
    ax = fig.add_subplot(gs[1, :])
    positions = []
    labels = []
    for i, (d, lam) in enumerate(itertools.product([2.0, 12.0], [4.0, 12.0])):
        for j, pol in enumerate(["mixed_count", "district_count"]):
            row = next(
                r
                for r in exact
                if r["separation_miles"] == d
                and r["arrival_per_hour"] == lam
                and r["policy"] == pol
            )
            x = i * 2.6 + j * 0.85
            positions.append(x)
            labels.append("Global" if j == 0 else "District")
            ax.bar(
                x,
                row["formation_min"],
                width=0.68,
                color=COL["formation"],
                label="Batch-formation wait" if i == j == 0 else None,
            )
            ax.bar(
                x,
                row["ride_min"],
                bottom=row["formation_min"],
                width=0.68,
                color=COL["ride"],
                label="Passenger ride" if i == j == 0 else None,
            )
            ax.text(
                x,
                row["no_queue_total_min"] + 1,
                f"{row['no_queue_total_min']:.1f}",
                ha="center",
                fontsize=10,
            )
        ax.text(
            i * 2.6 + 0.425, -11, f"d = {d:g} miles; λ = {lam:g}/hour", ha="center", fontsize=10
        )
    ax.set_xticks(positions, labels)
    ax.set(
        ylabel="Minutes per passenger",
        ylim=(0, 84),
        title="Fixed batch size b = 4: locality savings compete with slower batch formation",
    )
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.15)
    fig.suptitle("Experiment 1 · Exact finite-stop calculation, before vehicle queues", fontsize=15)
    savefig(fig, "01-count-tradeoff")

    # 2. Exact threshold map for the formation-versus-ride mechanism.
    ds = np.linspace(1.3, 18, 100)
    lams = np.linspace(1, 24, 110)
    delta = np.zeros((len(lams), len(ds)))
    rho = np.zeros_like(delta)
    threshold = []
    sweep = []
    for j, d in enumerate(ds):
        lengths, _ = exact_routes(geometry(d))
        g = exact_metrics(lengths, 1, "mixed_count")
        s = exact_metrics(lengths, 1, "district_count")
        saving = g["ride_min"] - s["ride_min"]
        threshold.append(90 / saving if saving > 0 else math.inf)
        for i, lam in enumerate(lams):
            delta[i, j] = 90 / lam - saving
            rho[i, j] = g["rho"] * lam
            sweep.append(
                {
                    "separation_miles": d,
                    "arrival_per_hour": lam,
                    "district_minus_global_no_queue_min": delta[i, j],
                    "global_rho_4vehicles": rho[i, j],
                }
            )
    write_csv("threshold-grid.csv", sweep)
    fig, ax = plt.subplots(figsize=(10.5, 6), layout="constrained")
    img = ax.pcolormesh(
        ds,
        lams,
        np.ma.masked_where(rho >= 1, delta),
        cmap="RdBu_r",
        norm=TwoSlopeNorm(vmin=-15, vcenter=0, vmax=45),
        shading="auto",
    )
    ax.set_facecolor("#DADDE2")
    ax.plot(ds, threshold, c="black", lw=1.7, label="Equal formation + ride time")
    ax.contour(ds, lams, rho, levels=[1], colors="#777777", linestyles="--")
    ax.set(
        xlim=(ds[0], ds[-1]),
        ylim=(lams[0], lams[-1]),
        xlabel="Distance between district centers (miles)",
        ylabel="Regional arrivals per hour",
        title="Experiment 2 · District minus global passenger time\nExact formation + ride; vehicle queue excluded",
    )
    ax.text(2, 13, "Red: local batches hurt", color="#8C2121", fontsize=11)
    ax.text(10, 12, "Blue: local batches help", color="#174F82", fontsize=11)
    ax.text(13.6, 22.5, "Gray: global ρ ≥ 1\nwith 4 vehicles", fontsize=9, color="#444444")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left")
    fig.colorbar(img, ax=ax, label="Time difference (minutes/passenger)")
    savefig(fig, "02-threshold-map")

    # 3. Realized arrivals and common shared-fleet queues; common demand per policy.
    simrows = []
    paired = []
    policies = ["mixed_count", "district_count", "mixed_interval", "district_interval"]
    for rep in range(REPS):
        rng = np.random.default_rng(2026120600 + rep)
        # Reuse unit-rate arrivals and marks for every rate and geometry.
        unit = np.cumsum(rng.exponential(size=N))
        nodes = rng.integers(0, 8, size=N)
        for d, lam in [(2.0, 12.0), (12.0, 4.0), (12.0, 12.0)]:
            selected = policies if (d, lam) == (12.0, 12.0) else policies[:2]
            local = {}
            for pi, policy in enumerate(selected):
                result = simulate(
                    unit / lam, nodes, *designs[d], policy, 2026120700 + rep * 10 + pi
                )
                local[policy] = result
                simrows.append(
                    {
                        "replicate": rep,
                        "separation_miles": d,
                        "arrival_per_hour": lam,
                        "policy": policy,
                        **result,
                    }
                )
            for mode in ["count", "interval"] if len(selected) == 4 else ["count"]:
                paired.append(
                    {
                        "replicate": rep,
                        "separation_miles": d,
                        "arrival_per_hour": lam,
                        "dispatch": mode,
                        "total_difference_min": local["district_" + mode]["total_min"]
                        - local["mixed_" + mode]["total_min"],
                        "mileage_difference_per_hour": local["district_" + mode]["miles_per_hour"]
                        - local["mixed_" + mode]["miles_per_hour"],
                    }
                )
        print(f"Replicate {rep + 1}/{REPS} finished", flush=True)
    write_csv("simulation-replicates.csv", simrows)
    write_csv("paired-differences.csv", paired)
    summary = []
    for d, lam, policy in sorted(
        set((r["separation_miles"], r["arrival_per_hour"], r["policy"]) for r in simrows)
    ):
        selected = [
            r
            for r in simrows
            if (r["separation_miles"], r["arrival_per_hour"], r["policy"]) == (d, lam, policy)
        ]
        row = {"separation_miles": d, "arrival_per_hour": lam, "policy": policy}
        for key in [
            "formation_min",
            "queue_min",
            "ride_min",
            "total_min",
            "miles_per_hour",
            "rho",
            "trips_per_hour",
        ]:
            stats = ci95([r[key] for r in selected])
            row[key] = stats["mean"]
            row[key + "_ci95"] = stats["halfwidth95"]
        summary.append(row)
        expected = exact_metrics(designs[d][0], lam, policy)
        # Independent law checks, with Monte Carlo tolerance rather than exact equality.
        for key in ["formation_min", "ride_min", "miles_per_hour"]:
            assert abs(row[key] - expected[key]) < max(5 * row[key + "_ci95"], 0.20), (
                d,
                lam,
                policy,
                key,
                row[key],
                expected[key],
            )
        assert expected["rho"] < 1
    write_csv("simulation-summary.csv", summary)
    paired_summary = []
    for d, lam, mode in sorted(
        set((r["separation_miles"], r["arrival_per_hour"], r["dispatch"]) for r in paired)
    ):
        sel = [
            r
            for r in paired
            if (r["separation_miles"], r["arrival_per_hour"], r["dispatch"]) == (d, lam, mode)
        ]
        paired_summary.append(
            {
                "separation_miles": d,
                "arrival_per_hour": lam,
                "dispatch": mode,
                "total_difference_min": ci95([r["total_difference_min"] for r in sel]),
                "mileage_difference_per_hour": ci95(
                    [r["mileage_difference_per_hour"] for r in sel]
                ),
            }
        )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.7), layout="constrained")
    x = np.arange(4)
    labels = ["Global\ncount", "District\ncount", "Global\n20-min", "District\n20-min"]
    shown = [
        next(
            r
            for r in summary
            if r["separation_miles"] == 12 and r["arrival_per_hour"] == 12 and r["policy"] == p
        )
        for p in policies
    ]
    bottom = np.zeros(4)
    for key, label in [
        ("formation_min", "Batch formation"),
        ("queue_min", "Waiting for vehicle"),
        ("ride_min", "Passenger ride"),
    ]:
        vals = np.array([r[key] for r in shown])
        axes[0].bar(x, vals, bottom=bottom, color=COL[key.split("_")[0]], label=label, width=0.65)
        bottom += vals
    axes[0].errorbar(
        x, bottom, yerr=[r["total_min_ci95"] for r in shown], fmt="none", ecolor="black", capsize=3
    )
    for i, total in enumerate(bottom):
        axes[0].text(i, total + 1, f"{total:.1f}", ha="center")
    axes[0].set(
        xticks=x,
        xticklabels=labels,
        ylabel="Minutes per passenger",
        ylim=(0, max(bottom) + 11),
        title="Passenger time = formation + vehicle queue + ride",
    )
    axes[0].legend(frameon=False, fontsize=9, loc="upper left")
    axes[0].grid(axis="y", alpha=0.15)
    vals = [r["miles_per_hour"] for r in shown]
    axes[1].bar(
        x,
        vals,
        yerr=[r["miles_per_hour_ci95"] for r in shown],
        capsize=3,
        width=0.65,
        color=[COL["mixed"], COL["district"]] * 2,
    )
    for i, r in enumerate(shown):
        axes[1].text(
            i, vals[i] + 1.5, f"{vals[i]:.1f}\nρ = {r['rho']:.2f}", ha="center", fontsize=10
        )
    axes[1].set(
        xticks=x,
        xticklabels=labels,
        ylabel="Total fleet miles per hour",
        ylim=(0, max(vals) + 22),
        title="Provider workload includes every depot return",
    )
    axes[1].grid(axis="y", alpha=0.15)
    fig.suptitle(
        "Experiment 3 · Same 4 shared vehicles, d = 12 miles, λ = 12/hour\nCount rule: b = 4; time rule: T = 20 minutes; 95% replication intervals",
        fontsize=14,
    )
    savefig(fig, "03-dispatch-and-fleet")

    # 4. Unequal cluster shares: averages can conceal minority-district waiting.
    qs = np.linspace(0.05, 0.5, 100)
    lam = 12.0
    rare = 60 * (BATCH - 1) / (2 * lam * qs)
    major = 60 * (BATCH - 1) / (2 * lam * (1 - qs))
    pop = qs * rare + (1 - qs) * major
    assert np.max(np.abs(pop - 15)) < 1e-10
    fig, ax = plt.subplots(figsize=(10, 5.2), layout="constrained")
    ax.plot(qs, rare, c=COL["district"], lw=2.5, label="Lower-demand district")
    ax.plot(qs, major, c="#268785", lw=2, label="Higher-demand district")
    ax.plot(qs, pop, c="#24354B", lw=2, ls="--", label="All-passenger mean, district batching")
    ax.axhline(7.5, c=COL["mixed"], lw=2, ls=":", label="Global batching: every passenger")
    ax.set(
        xlabel="Demand share of lower-demand district",
        ylabel="Mean batch-formation waiting (minutes)",
        title="Additional check · Equal batch sizes can hide unequal access delays\nExact Poisson waiting, b = 4 and λ = 12/hour",
    )
    ax.legend(frameon=False, fontsize=10)
    ax.grid(alpha=0.15)
    savefig(fig, "04-demand-imbalance")

    metrics = {
        "assumptions": {
            "stops": 8,
            "cluster_center_depot_distance_miles": DEPOT_RADIUS,
            "speed_mph": SPEED,
            "fleet": FLEET,
            "batch_size": BATCH,
            "interval_minutes": 60 * INTERVAL,
            "replicates": REPS,
            "passengers_per_rep": N,
            "warmup_and_end_trim_each": WARMUP,
            "replication_seeds": "2026120600..2026120607",
            "route_direction": "uniform random over a shortest cycle and its reverse",
            "capacity": "nonbinding",
            "stop_dwell": "zero",
        },
        "checks": {
            "all_subsets_bruteforce_max_error_miles": max_error,
            "depot_distances_and_intradistrict_tours_invariant": "passed",
            "same_window_concatenation_inequality": "passed for all 256 subsets in both geometries",
            "all_passengers_served_once": True,
            "simulation_vs_exact_moments": "passed",
            "all_simulated_policy_loads_below_one": True,
        },
        "exact": exact,
        "simulation": summary,
        "paired_differences": paired_summary,
        "threshold_lambda_per_hour": {},
        "imbalance": {},
        "elapsed_seconds": time.time() - started,
    }
    for d in [2.0, 12.0]:
        g = exact_metrics(designs[d][0], 1, "mixed_count")
        s = exact_metrics(designs[d][0], 1, "district_count")
        metrics["threshold_lambda_per_hour"][str(d)] = 90 / (g["ride_min"] - s["ride_min"])
    metrics["imbalance"] = {
        "minority_share": 0.1,
        "minority_formation_min": 75.0,
        "majority_formation_min": 60 * 3 / (2 * 12 * 0.9),
        "population_formation_min": 15.0,
        "global_formation_min": 7.5,
        "first_in_batch_filled_within_20min_global": float(poisson.sf(BATCH - 2, lam * INTERVAL)),
        "first_in_batch_filled_within_20min_minor_district": float(
            poisson.sf(BATCH - 2, lam * 0.1 * INTERVAL)
        ),
    }
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        json.dumps(
            {
                "thresholds": metrics["threshold_lambda_per_hour"],
                "paired": paired_summary,
                "seconds": metrics["elapsed_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
