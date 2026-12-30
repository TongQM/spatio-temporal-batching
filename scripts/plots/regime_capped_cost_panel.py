#!/usr/bin/env python3
"""System cost per rider against the arrival rate, by region and fleet cap.

Rows: no cap, then the same cap B for every service.  Columns: regions by area.
Each point is the system cost ($ per rider: vehicles at $54.13/h, km at $0.682,
rider time at $19.60/h) on the shared test batches of one design per service,
chosen on validation days only:

  no cap, or the cap does not bind   the system-cost choice (its fleet <= B);
  the cap binds                      the fleet-budget choice: shortest mean trip
                                     with at most B vehicles (regime_pilot.py).

Hollow markers: the design's mean trip exceeds 120 min (the service does not keep
up at that cap).  Costs above the axis are drawn at the top edge.

Usage: python scripts/plots/regime_capped_cost_panel.py [--caps 20 10 5]
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regime_data import load_cells  # noqa: E402

INK, MUTED, GRID = "#1d1d1f", "#6e6e73", "#e6e6e6"
SERVICES = [("ours", "Our design", "#0071e3", "o"), ("od", "Fully on-demand", "#48484a", "v"),
            ("fr", "Fixed routes", "#e8590c", "s")]
REGIONS = [("pittsburgh", "Pittsburgh", 24.5, ["results/regime_pilot/theta1_L*.json"]),
           ("beaver", "Beaver County", 47.8, ["results/regime_rural/beaver_theta1_L*.json",
                                              "results/regime_rural_low/beaver_theta1_L*.json"]),
           ("indiana", "Indiana", 162.8, ["results/regime_rural/indiana_theta1_L*.json",
                                          "results/regime_rural_low/indiana_theta1_L*.json"]),
           ("kiski", "Kiski Valley", 200.1, ["results/regime_rural/kiski_theta1_L*.json",
                                             "results/regime_rural_low/kiski_theta1_L*.json"])]
OVERLOAD_MIN = 120.0
YMIN, YMAX = 5.0, 100.0


def point(cell, k, cap):
    """Mean $ per rider and mean trip of service k's design under fleet cap `cap` (None: no cap)."""
    s = cell["system"][k]
    if cap is not None and s["batches"][0]["fleet"] > cap:
        s = cell["budget"][str(cap)][k]
    L = cell["Lambda"]
    return (np.mean([b["S_dollars_per_h"] for b in s["batches"]]) / L,
            np.mean([b["trip_min"] for b in s["batches"]]))


def style(ax):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [2, 5, 10, 20, 50, 100, 200, 400]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.set_yticks([5, 10, 20, 50, 100])
    ax.set_yticklabels(["$5", "$10", "$20", "$50", "$100+"])
    ax.minorticks_off()
    ax.set_xlim(1.6, 520)
    ax.set_ylim(YMIN, YMAX * 1.08)
    ax.grid(axis="y", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK, labelsize=10)


def main(a):
    caps = [None] + list(a.caps)
    fig, axes = plt.subplots(len(caps), len(REGIONS), figsize=(17, 3.3 * len(caps)), dpi=200,
                             sharex=True, sharey=True, gridspec_kw={"hspace": 0.18, "wspace": 0.08})
    data = {key: load_cells(key, a.theta) for key, _, _, _ in REGIONS}
    for i, cap in enumerate(caps):
        for j, (key, name, area, _) in enumerate(REGIONS):
            ax = axes[i, j]
            cells = data[key]
            if not cells:
                ax.axis("off")
                continue
            L = np.array(sorted(cells))
            for k, label, col, mk in SERVICES:
                cost, trip = np.array([point(cells[x], k, cap) for x in L]).T
                y = np.minimum(cost, YMAX)
                ax.plot(L, y, color=col, lw=2.2, zorder=2, label=label)
                bad = trip > OVERLOAD_MIN
                ax.scatter(L[~bad], y[~bad], marker=mk, s=40, color=col, edgecolor="white", lw=1.0, zorder=3)
                ax.scatter(L[bad], y[bad], marker=mk, s=40, color="white", edgecolor=col, lw=1.4, zorder=3)
            style(ax)
            if i == 0:
                ax.set_title(name, loc="left", fontsize=16, weight="bold", color=INK, pad=20)
                ax.text(0, 1.02, f"{area:.0f} km²", transform=ax.transAxes, fontsize=9.5, color=MUTED,
                        va="bottom")
            if j == 0:
                ax.set_ylabel(("No fleet cap" if cap is None else f"At most {cap} vehicles")
                              + "\n$ per rider (log)", fontsize=11.5, weight="bold", color=INK)
            if i == len(caps) - 1:
                ax.set_xlabel("Riders per hour  (log)", fontsize=11, color=INK)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=10.5)
    fig.suptitle("Demand as it is (population-weighted)" if a.theta == 1 else
                 "Dispersed demand (riders spread evenly per km²)" if a.theta == 0 else f"θ = {a.theta:g}",
                 x=0.12, ha="left", y=0.955, fontsize=13, color=MUTED)
    fig.text(0.1, 0.04, a.note, fontsize=8, color=MUTED)
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", type=int, nargs="+", default=[20, 10, 5])
    ap.add_argument("--theta", type=float, default=1.0, help="1 = demand as it is, 0 = even per km2")
    ap.add_argument("--out", default=None)
    ap.add_argument("--note", default=(
        "System cost = vehicles at $54.13/h + km at $0.682 + rider time at $19.60/h, per rider, on 20 shared test "
        "batches of 10 days (regime_pilot.py). Under a cap each service keeps its priced-fleet design if "
        "that fits;\notherwise its shortest-trip design with at most that many vehicles, both chosen on validation "
        "days. Hollow: mean trip > 120 min, the service does not keep up."))
    a = ap.parse_args()
    a.out = a.out or f"results/regime_fine/cost_by_region_capped_theta{a.theta:g}.png"
    main(a)
