"""Independent geometry factors, exact finite-stop routing, shared-fleet queues.

Extends ../partition-tradeoff-experiments without modifying its outputs.
Global batching uses no district labels in grouping or route optimization.
"""

from pathlib import Path
import importlib.util
import csv
import heapq
import itertools
import json
import math
import os
import time

OUT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(OUT / ".mpl-cache"))
spec = importlib.util.spec_from_file_location(
    "base", OUT.parent / "partition-tradeoff-experiments/run_experiments.py"
)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

R, H = 10.0, 0.6
B, M, V = 4, 4, 30.0
LAM = 12.0
N, TRIM, REPS = 80000, 8000, 8
COL = {"Global": "#D36429", "Partition": "#6550A1"}
POL = {"Global": "mixed_count", "Partition": "district_count"}
PG = base.count_mask_prob(np.full(8, 0.125), B)
PP = 0.5 * (
    base.count_mask_prob(np.r_[np.full(4, 0.25), np.zeros(4)], B)
    + base.count_mask_prob(np.r_[np.zeros(4), np.full(4, 0.25)], B)
)
CACHE = {}
FIGS = []


def geometry(d, w):
    """Exact centroid distance d and max within-cluster diameter w.

    Each cluster has two points at radius 9.4 and two at radius 10.6.
    Tightness changes angular spread; radial spread stays fixed.
    This retains genuine 2D configurations and fixes every depot distance.
    """
    alpha = min(
        np.arcsin(w / (2 * (R + H))),
        np.arcsin(np.sqrt((w * w - 4 * H * H) / (4 * (R * R - H * H)))),
    )
    phi = np.arcsin(d / (2 * R * np.cos(alpha)))
    return np.array(
        [
            [r * np.sin(c + t), r * np.cos(c + t)]
            for c in [-phi, phi]
            for r in [R - H, R + H]
            for t in [-alpha, alpha]
        ]
    )


def design(d, w):
    key = (round(float(d), 9), round(float(w), 9))
    if key not in CACHE:
        pts = geometry(d, w)
        lengths, drops = base.exact_routes(pts)
        assert np.allclose(np.linalg.norm(pts, axis=1), [9.4, 9.4, 10.6, 10.6] * 2)
        assert abs(np.linalg.norm(pts[:4].mean(0) - pts[4:].mean(0)) - d) < 1e-10
        assert abs(np.linalg.norm(pts[:4, None] - pts[None, :4], axis=-1).max() - w) < 1e-10
        CACHE[key] = (lengths, drops)
    return CACHE[key]


def metrics(d, w):
    lengths, _ = design(d, w)
    ans = {}
    for name, p, formation in [("Global", PG, 90 / LAM), ("Partition", PP, 180 / LAM)]:
        ell = float(p @ lengths)
        ans[name] = {
            "tour_miles": ell,
            "miles_per_hour": LAM * ell / B,
            "rho": LAM * ell / (B * M * V),
            "capacity_per_hour": B * M * V / ell,
            "ride_min": ell * 60 / (2 * V),
            "formation_min": formation,
            "no_queue_min": formation + ell * 60 / (2 * V),
        }
    return ans


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=180, bbox_inches="tight")
    fig.savefig(OUT / (name + ".pdf"), bbox_inches="tight")
    FIGS.append((name, fig))


def job_schedule(unit, nodes, policy):
    jobs = base.batches(unit, nodes, policy, np.random.default_rng(1))
    ready = np.array([j[0] for j in jobs])
    masks = np.array([j[3] for j in jobs])
    weights = np.array([np.sum((ids >= TRIM) & (ids < N - TRIM)) for _, _, ids, _ in jobs])
    form = sum(np.sum(r - unit[ids[(ids >= TRIM) & (ids < N - TRIM)]]) for r, _, ids, _ in jobs) / (
        N - 2 * TRIM
    )
    assert weights.sum() == N - 2 * TRIM
    # Disjoint batching plus a complete count rules out unserved/duplicate IDs.
    all_ids = np.concatenate([j[2] for j in jobs])
    assert np.array_equal(np.sort(all_ids), np.arange(N))
    return ready, masks, weights, form


def queue_sim(schedule, lengths, lam):
    unit, masks, weights, formation = schedule
    ready = unit / lam
    duration = lengths[masks] / V
    free = [0.0] * M
    qsum = 0.0
    first_q = last_q = 0.0
    first_n = last_n = 0
    for r, s, weight in zip(ready, duration, weights):
        avail = heapq.heappop(free)
        wait = max(0.0, avail - r)
        heapq.heappush(free, max(r, avail) + s)
        qsum += weight * wait
        if r < ready[len(ready) // 2]:
            first_q += weight * wait
            first_n += weight
        else:
            last_q += weight * wait
            last_n += weight
    # Integrate the 50/50 orientation exactly; queue is orientation independent.
    ride = float(np.dot(weights, duration) * 30 / (N - 2 * TRIM))
    f = formation * 60 / lam
    q = qsum * 60 / (N - 2 * TRIM)
    return {
        "formation_min": f,
        "ride_min": ride,
        "queue_min": q,
        "total_min": f + ride + q,
        "first_half_queue_min": 60 * first_q / first_n,
        "last_half_queue_min": 60 * last_q / last_n,
    }


def main():
    started = time.time()
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    ds = np.linspace(4, 18, 29)
    ws = np.linspace(1.25, 4, 23)
    rows = []
    grid = {p: {k: np.zeros((len(ws), len(ds))) for k in metrics(12, 1.5)[p]} for p in POL}
    for i, w in enumerate(ws):
        for j, d in enumerate(ds):
            met = metrics(d, w)
            for p in POL:
                rows.append(
                    {
                        "diameter_miles": float(w),
                        "separation_miles": float(d),
                        "policy": p,
                        **met[p],
                    }
                )
                for k, v in met[p].items():
                    grid[p][k][i, j] = v
    write_csv("exact-grid.csv", rows)
    print("Exact geometry grid complete:", len(rows), "policy cases", flush=True)

    # Independent enumeration of every possible four-passenger global batch.
    brute_error = expectation_error = 0.0
    for d, w in [(4, 1.25), (4, 4), (18, 1.25), (18, 4)]:
        pts = geometry(d, w)
        lengths, _ = design(d, w)
        active_masks = set(
            sum(1 << j for j in subset)
            for k in range(1, 5)
            for subset in itertools.combinations(range(8), k)
        )
        for mask in active_masks:
            ids = [j for j in range(8) if mask >> j & 1]
            best = min(
                np.linalg.norm(pts[r[0]])
                + np.linalg.norm(pts[r[-1]])
                + sum(np.linalg.norm(pts[a] - pts[b]) for a, b in zip(r[:-1], r[1:]))
                for r in itertools.permutations(ids)
            )
            brute_error = max(brute_error, abs(best - lengths[mask]))
        values = [
            lengths[sum(1 << j for j in set(draw))]
            for draw in itertools.product(range(8), repeat=4)
        ]
        expectation_error = max(expectation_error, abs(np.mean(values) - PG @ lengths))
        assert np.allclose(design(d, w)[0][:16], design(12, w)[0][:16])
    assert brute_error < 1e-10 and expectation_error < 1e-10

    # Two geometric factors shown as a factorial, with identical axes.
    fig, axs = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for ax, (d, w) in zip(axs.flat, [(4, 1.25), (16, 1.25), (4, 4), (16, 4)]):
        pts = geometry(d, w)
        for ids, color in [(slice(0, 4), COL["Partition"]), (slice(4, 8), COL["Global"])]:
            ax.scatter(pts[ids, 0], pts[ids, 1], s=45, c=color)
            c = pts[ids].mean(0)
            ax.plot([0, c[0]], [0, c[1]], c="#BAC1CA", lw=1)
        c1, c2 = pts[:4].mean(0), pts[4:].mean(0)
        ax.plot([c1[0], c2[0]], [c1[1], c2[1]], "k--", lw=0.8)
        ax.scatter(0, 0, marker="s", c="#233B53", s=60)
        ax.set(
            xlim=(-11, 11),
            ylim=(-0.8, 12),
            xlabel="Miles",
            ylabel="Miles",
            title=f"Center gap d = {d:g}; cluster diameter w = {w:g} miles",
        )
        ax.set_aspect("equal")
        ax.grid(alpha=0.12)
    fig.suptitle(
        "Two independent geometry factors\nEvery stop stays 9.4 or 10.6 miles from the common depot",
        fontsize=14,
    )
    save(fig, "01-geometry")

    # One-factor experiments: same colors and fixed rate throughout.
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.7), layout="constrained")
    cuts = []
    for row, (xs, label, fixed) in enumerate(
        [
            (ws, "Within-cluster diameter w (miles)", 12.0),
            (ds, "Distance between cluster centers d (miles)", 1.5),
        ]
    ):
        vals = [metrics(fixed, x) if row == 0 else metrics(x, fixed) for x in xs]
        for x, met in zip(xs, vals):
            for p in POL:
                cuts.append(
                    {
                        "factor": "diameter" if row == 0 else "separation",
                        "value": float(x),
                        "fixed_other": fixed,
                        "policy": p,
                        **met[p],
                    }
                )
        for col, (key, title, ylabel) in enumerate(
            [
                ("miles_per_hour", "Fleet workload", "Vehicle-miles / hour"),
                ("no_queue_min", "Passenger time: formation + ride", "Minutes / passenger"),
                ("capacity_per_hour", "Service capacity boundary", "Regional passengers / hour"),
            ]
        ):
            ax = axs[row, col]
            for p in POL:
                ax.plot(xs, [v[p][key] for v in vals], c=COL[p], lw=2.3, label=p)
            ax.set(
                xlabel=label,
                ylabel=ylabel,
                title=title + ("\n(d = 12 miles)" if row == 0 else "\n(w = 1.5 miles)"),
            )
            ax.grid(alpha=0.15)
            ax.legend(frameon=False)
            if col == 0:
                ax.axhline(M * V, c="#777777", ls=":", label="Fleet limit")
    fig.suptitle(
        "Separate the factors: both policies use b = 4 and the same four shared vehicles\nWorkload and passenger time at λ = 12/hour; passenger vehicle queues excluded here",
        fontsize=14,
    )
    save(fig, "02-factor-effects")
    write_csv("one-factor-cuts.csv", cuts)

    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
    for col, (key, title, unit) in enumerate(
        [
            ("miles_per_hour", "Fleet workload at λ = 12", "Vehicle-miles / hour"),
            ("no_queue_min", "Formation + ride at λ = 12", "Minutes / passenger"),
            ("capacity_per_hour", "Capacity boundary λ*", "Passengers / hour"),
        ]
    ):
        vmin = min(grid[p][key].min() for p in POL)
        vmax = max(grid[p][key].max() for p in POL)
        for row, p in enumerate(POL):
            ax = axs[row, col]
            img = ax.pcolormesh(
                ds, ws, grid[p][key], shading="auto", cmap="viridis", vmin=vmin, vmax=vmax
            )
            ax.set(
                xlabel="Center gap d (miles)",
                ylabel="Cluster diameter w (miles)",
                title=f"{p}: {title}",
            )
        fig.colorbar(img, ax=axs[:, col], label=unit, shrink=0.9)
    fig.suptitle(
        "Full factorial experiment: larger w = less compact\nSame color scale within each column; times exclude vehicle queues",
        fontsize=14,
    )
    save(fig, "03-factor-surfaces")

    # A boundary for EACH policy; do not gray out partition when global fails.
    lams = np.linspace(2, 28, 170)
    fig, axs = plt.subplots(1, 2, figsize=(13.5, 5.3), layout="constrained")
    for ax, w in zip(axs, [1.25, 4.0]):
        vals = [metrics(d, w) for d in ds]
        capg = np.array([a["Global"]["capacity_per_hour"] for a in vals])
        capp = np.array([a["Partition"]["capacity_per_hour"] for a in vals])
        saving = np.array([a["Global"]["ride_min"] - a["Partition"]["ride_min"] for a in vals])
        delta = 90 / lams[:, None] - saving
        common = lams[:, None] < np.minimum(capg, capp)
        img = ax.pcolormesh(
            ds,
            lams,
            np.ma.masked_where(~common, delta),
            shading="auto",
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-15, vcenter=0, vmax=40),
        )
        ax.fill_between(
            ds, capg, capp, color="#E6DFF2", hatch="///", edgecolor="#AD9CC8", lw=0, zorder=2
        )
        ax.fill_between(ds, np.maximum(capg, capp), 28, color="#D8DBDF", zorder=2)
        ax.plot(ds, capg, c=COL["Global"], lw=2.4, label="Global capacity λ*", zorder=4)
        ax.plot(ds, capp, c=COL["Partition"], lw=2.4, label="Partition capacity λ*", zorder=4)
        threshold = 90 / saving
        ax.plot(
            ds,
            np.where(threshold < np.minimum(capg, capp), threshold, np.nan),
            c="black",
            lw=1.5,
            label="Equal formation + ride",
        )
        ax.text(4.5, 26, "Neither policy has stable load", fontsize=10, color="#444444")
        ax.text(
            12,
            (capg[-1] + capp[-1]) / 2,
            "Partition only\nhas stable load",
            ha="center",
            fontsize=9,
            color="#55436F",
        )
        ax.set(
            xlim=(4, 18),
            ylim=(2, 28),
            xlabel="Center gap d (miles)",
            ylabel="Regional arrivals λ / hour",
            title=f"Cluster diameter w = {w:g} miles",
        )
        ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    fig.colorbar(
        img,
        ax=axs,
        label="Partition − global minutes/passenger (vehicle queue excluded)",
        shrink=0.85,
    )
    fig.suptitle(
        "Two capacity boundaries, plus the passenger-time tradeoff\nColors compare both stable loads; hatching means only partition is below capacity",
        fontsize=14,
    )
    save(fig, "04-both-capacity-boundaries")

    # Simulation at four geometric corners, over arrival rates below each limit.
    corners = [(4.0, 1.25), (16.0, 1.25), (4.0, 4.0), (16.0, 4.0)]
    simrows = []
    for rep in range(REPS):
        rng = np.random.default_rng(2026120700 + rep)
        unit = np.cumsum(rng.exponential(size=N))
        nodes = rng.integers(0, 8, size=N)
        schedules = {p: job_schedule(unit, nodes, POL[p]) for p in POL}
        for d, w in corners:
            met = metrics(d, w)
            lengths, _ = design(d, w)
            rates = sorted(
                set(
                    [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
                    + [round(f * met[p]["capacity_per_hour"], 6) for p in POL for f in [0.9, 0.95]]
                )
            )
            for p in POL:
                for lam in rates:
                    if lam / met[p]["capacity_per_hour"] > 0.950001:
                        continue
                    result = queue_sim(schedules[p], lengths, lam)
                    simrows.append(
                        {
                            "replicate": rep,
                            "separation_miles": d,
                            "diameter_miles": w,
                            "arrival_per_hour": lam,
                            "policy": p,
                            "rho": lam / met[p]["capacity_per_hour"],
                            **result,
                        }
                    )
        print(
            f"Simulation replicate {rep + 1}/{REPS} complete; elapsed {time.time() - started:.1f}s",
            flush=True,
        )
    write_csv("simulation-replicates.csv", simrows)
    groups = {}
    for row in simrows:
        key = tuple(
            row[k] for k in ["separation_miles", "diameter_miles", "arrival_per_hour", "policy"]
        )
        groups.setdefault(key, []).append(row)
    summaries = []
    max_form_rel = max_ride_rel = 0.0
    for key, group in groups.items():
        d, w, lam, p = key
        result = dict(
            zip(["separation_miles", "diameter_miles", "arrival_per_hour", "policy"], key)
        )
        result["rho"] = group[0]["rho"]
        for metric in [
            "formation_min",
            "ride_min",
            "queue_min",
            "total_min",
            "first_half_queue_min",
            "last_half_queue_min",
        ]:
            ci = base.ci95([r[metric] for r in group])
            result[metric] = ci["mean"]
            result[metric + "_ci95"] = ci["halfwidth95"]
        ef = (90 if p == "Global" else 180) / lam
        er = metrics(d, w)[p]["ride_min"]
        max_form_rel = max(max_form_rel, abs(result["formation_min"] / ef - 1))
        max_ride_rel = max(max_ride_rel, abs(result["ride_min"] / er - 1))
        summaries.append(result)
    assert max_form_rel < 0.015 and max_ride_rel < 0.01
    write_csv("simulation-summary.csv", summaries)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.5), layout="constrained")
    for ax, (d, w) in zip(axs.flat, corners):
        met = metrics(d, w)
        for p in POL:
            sub = sorted(
                [
                    r
                    for r in summaries
                    if r["separation_miles"] == d and r["diameter_miles"] == w and r["policy"] == p
                ],
                key=lambda r: r["arrival_per_hour"],
            )
            x = np.array([r["arrival_per_hour"] for r in sub])
            y = np.array([r["total_min"] for r in sub])
            err = np.array([r["total_min_ci95"] for r in sub])
            ax.errorbar(x, y, yerr=err, c=COL[p], lw=1.7, marker="o", ms=3, capsize=2, label=p)
            xx = np.linspace(2, 0.95 * met[p]["capacity_per_hour"], 150)
            ax.plot(
                xx,
                (90 if p == "Global" else 180) / xx + met[p]["ride_min"],
                c=COL[p],
                ls="--",
                alpha=0.75,
            )
            ax.axvline(met[p]["capacity_per_hour"], c=COL[p], ls=":", lw=1.8)
        ax.set(
            xlabel="Regional arrivals λ / hour",
            ylabel="Minutes / passenger",
            xlim=(1.5, 24),
            ylim=(20, 125),
            title=f"Center gap d = {d:g}; cluster diameter w = {w:g} miles",
        )
        ax.grid(alpha=0.15)
    handles = [Line2D([0], [0], color=COL[p], label=p) for p in POL] + [
        Line2D([0], [0], color="#555", marker="o", label="Total, with vehicle queue"),
        Line2D([0], [0], color="#555", ls="--", label="Formation + ride only"),
        Line2D([0], [0], color="#555", ls=":", label="Capacity boundary"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle(
        "Formation wait falls with demand; vehicle queues rise near capacity\n8 independent replications × 80,000 requests; 95% CIs; simulated only through 95% load",
        fontsize=14,
    )
    save(fig, "05-passenger-time-with-queues")

    with PdfPages(OUT / "geometry-workload-passenger-capacity.pdf") as pdf:
        for _, fig in FIGS:
            pdf.savefig(fig, bbox_inches="tight")
    selected = []
    for d, w in [(4.0, 1.25), (4.0, 4.0), (16.0, 1.25), (16.0, 4.0)]:
        for p in POL:
            s = next(
                r
                for r in summaries
                if r["separation_miles"] == d
                and r["diameter_miles"] == w
                and r["arrival_per_hour"] == 12
                and r["policy"] == p
            )
            selected.append(
                {
                    "d": d,
                    "w": w,
                    "policy": p,
                    **metrics(d, w)[p],
                    "sim_total_min": s["total_min"],
                    "sim_queue_min": s["queue_min"],
                    "sim_total_ci95": s["total_min_ci95"],
                }
            )
    checks = {
        "brute_force_max_error_miles": brute_error,
        "enumerated_batch_expectation_error_miles": expectation_error,
        "geometry_centroid_diameter_and_depot_distances": "passed for every design",
        "partition_route_invariance_to_d": "passed at all four checked corners",
        "every_simulated_passenger_served_once": True,
        "max_formation_relative_error": max_form_rel,
        "max_ride_relative_error": max_ride_rel,
        "maximum_simulated_rho": max(r["rho"] for r in simrows),
    }
    (OUT / "metrics.json").write_text(
        json.dumps(
            {
                "date": "2026-12-07",
                "fixed_batch_size": B,
                "shared_fleet": M,
                "speed_mph": V,
                "reference_arrival_rate": LAM,
                "replications": REPS,
                "passengers_per_replication": N,
                "trim_each_end": TRIM,
                "selected": selected,
                "checks": checks,
                "elapsed_seconds": time.time() - started,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {"selected": selected, "checks": checks, "seconds": time.time() - started}, indent=2
        ),
        flush=True,
    )
    plt.close("all")


if __name__ == "__main__":
    main()
