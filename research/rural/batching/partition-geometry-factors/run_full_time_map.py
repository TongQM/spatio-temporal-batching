"""Add shared-fleet vehicle queues to the existing two-capacity-boundary map."""

from pathlib import Path
import csv
import importlib.util
import json
import time
import numpy as np
from numba import njit
from scipy.stats import t

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("geometry_exp", OUT / "run_experiments.py")
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

REPS = 12
N = 160000
TRIM = 20000
RHO_MAX = 0.98
DS = np.linspace(4, 18, 29)
LAMS = np.linspace(2, 28, 170)
WS = [1.25, 4.0]


@njit(cache=True)
def queues(ready_unit, masks, weights, lengths, rates):
    ans = np.zeros(len(rates))
    for j in range(len(rates)):
        free = np.zeros(4)
        total = 0.0
        for i in range(len(ready_unit)):
            ready = ready_unit[i] / rates[j]
            k = 0
            for v in range(1, 4):
                if free[v] < free[k]:
                    k = v
            depart = max(ready, free[k])
            total += weights[i] * (depart - ready)
            free[k] = depart + lengths[masks[i]] / 30.0
        ans[j] = 60 * total / weights.sum()
    return ans


def crossing(vals, rates):
    good = np.isfinite(vals)
    y = vals[good]
    x = rates[good]
    ids = np.where((y[:-1] >= 0) & (y[1:] < 0))[0]
    assert len(ids) == 1, ("Expected one resolved crossing", ids)
    i = ids[0]
    return float(x[i] + y[i] / (y[i] - y[i + 1]) * (x[i + 1] - x[i]))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    start = time.time()
    e.N = N
    e.TRIM = TRIM
    met = [[e.metrics(d, w) for d in DS] for w in WS]
    routes = [[e.design(d, w)[0] for d in DS] for w in WS]
    capg = np.array([[m["Global"]["capacity_per_hour"] for m in panel] for panel in met])
    capp = np.array([[m["Partition"]["capacity_per_hour"] for m in panel] for panel in met])
    saving = np.array(
        [[m["Global"]["ride_min"] - m["Partition"]["ride_min"] for m in panel] for panel in met]
    )
    exact = 90 / LAMS[None, :, None] - saving[:, None, :]
    valid = LAMS[None, :, None] <= RHO_MAX * np.minimum(capg, capp)[:, None, :]
    qg = np.full((REPS, 2, len(LAMS), len(DS)), np.nan)
    qp = np.full_like(qg, np.nan)
    cross_error = 0.0
    for rep in range(REPS):
        rng = np.random.default_rng(2026120800 + rep)
        unit = np.cumsum(rng.exponential(size=N))
        nodes = rng.integers(0, 8, size=N)
        sg = e.job_schedule(unit, nodes, e.POL["Global"])
        sp = e.job_schedule(unit, nodes, e.POL["Partition"])
        for wi, w in enumerate(WS):
            # Partition's entire service process is invariant to d.
            prates = LAMS[LAMS <= RHO_MAX * capp[wi, 0]]
            pqueue = queues(*sp[:3], routes[wi][0], prates)
            for di, d in enumerate(DS):
                mask = valid[wi, :, di]
                rates = LAMS[mask]
                qg[rep, wi, mask, di] = queues(*sg[:3], routes[wi][di], rates)
                qp[rep, wi, mask, di] = pqueue[: len(rates)]
            if rep == 0:
                for sched in [sg, sp]:
                    compiled = queues(*sched[:3], routes[wi][-1], np.array([12.0]))[0]
                    original = e.queue_sim(sched, routes[wi][-1], 12.0)["queue_min"]
                    cross_error = max(cross_error, abs(compiled - original))
        print(f"Replication {rep + 1}/{REPS} done; {time.time() - start:.1f}s", flush=True)
    assert cross_error < 1e-8
    diff = qp - qg
    # Avoid warning-producing reductions on intentionally unsimulated cells.
    mean_qg = np.full(valid.shape, np.nan)
    mean_qp = np.full_like(mean_qg, np.nan)
    se = np.full_like(mean_qg, np.nan)
    mean_qg[valid] = qg[:, valid].mean(axis=0)
    mean_qp[valid] = qp[:, valid].mean(axis=0)
    se[valid] = diff[:, valid].std(axis=0, ddof=1) / np.sqrt(REPS)
    full = exact + mean_qp - mean_qg
    half = t.ppf(0.975, REPS - 1) * se
    grid_rows = []
    boundary = []
    for wi, w in enumerate(WS):
        for di, d in enumerate(DS):
            root = crossing(full[wi, :, di], LAMS)
            low = crossing(full[wi, :, di] - half[wi, :, di], LAMS)
            high = crossing(full[wi, :, di] + half[wi, :, di], LAMS)
            old = 90 / saving[wi, di]
            boundary.append(
                {
                    "diameter_miles": w,
                    "separation_miles": float(d),
                    "old_no_queue_threshold_per_hour": float(old),
                    "full_threshold_per_hour": root,
                    "pointwise95_lower": low,
                    "pointwise95_upper": high,
                    "global_capacity_per_hour": float(capg[wi, di]),
                    "partition_capacity_per_hour": float(capp[wi, di]),
                    "threshold_shift_per_hour": root - old,
                }
            )
            for li, lam in enumerate(LAMS):
                if not valid[wi, li, di]:
                    continue
                g = met[wi][di]["Global"]
                p = met[wi][di]["Partition"]
                grid_rows.append(
                    {
                        "diameter_miles": w,
                        "separation_miles": float(d),
                        "arrival_per_hour": float(lam),
                        "global_rho": float(lam / capg[wi, di]),
                        "partition_rho": float(lam / capp[wi, di]),
                        "global_queue_min": float(mean_qg[wi, li, di]),
                        "partition_queue_min": float(mean_qp[wi, li, di]),
                        "global_total_min": float(90 / lam + g["ride_min"] + mean_qg[wi, li, di]),
                        "partition_total_min": float(
                            180 / lam + p["ride_min"] + mean_qp[wi, li, di]
                        ),
                        "no_queue_difference_min": float(exact[wi, li, di]),
                        "full_difference_min": float(full[wi, li, di]),
                        "paired_difference_ci95_halfwidth": float(half[wi, li, di]),
                    }
                )
    write_csv("full-time-map-grid.csv", grid_rows)
    write_csv("full-time-boundary-shifts.csv", boundary)
    np.savez_compressed(
        OUT / "full-time-map-replicates.npz",
        global_queue=qg,
        partition_queue=qp,
        distances=DS,
        diameters=WS,
        arrival_rates=LAMS,
        valid=valid,
    )

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axs = plt.subplots(1, 2, figsize=(14, 6.1), layout="constrained")
    for wi, (ax, w) in enumerate(zip(axs, WS)):
        ax.set_facecolor("#F8F4E8")
        img = ax.pcolormesh(
            DS,
            LAMS,
            np.ma.masked_invalid(full[wi]),
            shading="auto",
            cmap="RdBu_r",
            norm=TwoSlopeNorm(vmin=-40, vcenter=0, vmax=40),
        )
        # Explicitly cover the small stable band that has not been simulated.
        ax.fill_between(DS, RHO_MAX * capg[wi], capg[wi], color="#F8F4E8", zorder=3)
        ax.fill_between(
            DS,
            capg[wi],
            capp[wi],
            color="#E6DFF2",
            hatch="///",
            edgecolor="#AD9CC8",
            lw=0,
            zorder=3,
        )
        ax.fill_between(DS, capp[wi], 28, color="#D8DBDF", zorder=3)
        ax.plot(DS, capg[wi], c=e.COL["Global"], lw=2.3, zorder=4)
        ax.plot(DS, capp[wi], c=e.COL["Partition"], lw=2.3, zorder=4)
        old = 90 / saving[wi]
        ax.plot(DS, np.where(old < capg[wi], old, np.nan), c="#444444", ls="--", lw=1.7, zorder=5)
        b = [x for x in boundary if x["diameter_miles"] == w]
        ax.fill_between(
            DS,
            [x["pointwise95_lower"] for x in b],
            [x["pointwise95_upper"] for x in b],
            color="black",
            alpha=0.16,
            zorder=5,
        )
        ax.plot(DS, [x["full_threshold_per_hour"] for x in b], c="black", lw=2.2, zorder=6)
        ax.text(4.5, 26, "Neither policy has stable load", color="#444444")
        ax.text(
            12,
            (capg[wi, -1] + capp[wi, -1]) / 2,
            "Partition only\nhas stable load",
            ha="center",
            color="#55436F",
        )
        ax.set(
            xlim=(4, 18),
            ylim=(2, 28),
            xlabel="Center gap d (miles)",
            ylabel="Regional arrivals λ / hour",
            title=f"Cluster diameter w = {w:g} miles",
        )
    handles = [
        Line2D([0], [0], color=e.COL["Global"], lw=2, label="Global capacity λ*"),
        Line2D([0], [0], color=e.COL["Partition"], lw=2, label="Partition capacity λ*"),
        Line2D([0], [0], color="black", lw=2, label="Equal TOTAL passenger time"),
        Line2D([0], [0], color="#444", ls="--", label="Equal formation + ride (previous)"),
        Patch(facecolor="#F8F4E8", edgecolor="#999", label="98–100% global load: not estimated"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.colorbar(
        img,
        ax=axs,
        extend="both",
        shrink=0.88,
        label="Partition − global TOTAL minutes/passenger\nFormation + wait for a vehicle + ride",
    )
    fig.suptitle(
        "Full passenger time, including the wait for an available vehicle\nSolid black: new equality boundary; dashed: previous boundary; capacity limits unchanged",
        fontsize=14,
    )
    fig.savefig(OUT / "06-full-passenger-time-boundaries.png", dpi=200, bbox_inches="tight")
    fig.savefig(OUT / "06-full-passenger-time-boundaries.pdf", bbox_inches="tight")
    plt.close(fig)
    selected = [r for r in boundary if r["separation_miles"] in [4.0, 6.0, 8.0, 12.0, 16.0, 18.0]]
    result = {
        "date": "2026-12-07",
        "replications": REPS,
        "requests_per_replication": N,
        "trim_each_end": TRIM,
        "seeds": "2026120800 through 2026120811",
        "maximum_simulated_load": RHO_MAX,
        "method": "Exact formation and expected ride plus simulated paired mean FCFS vehicle queue",
        "compiled_vs_original_queue_error_min": cross_error,
        "simulated_cells": len(grid_rows),
        "selected_boundaries": selected,
        "elapsed_seconds": time.time() - start,
    }
    (OUT / "full-time-map-metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
