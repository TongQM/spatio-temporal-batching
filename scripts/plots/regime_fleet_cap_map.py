#!/usr/bin/env python3
"""Which service gives the shortest trips when every service has the same fleet cap.

One panel per region (ordered by area).  Cell (arrival rate, fleet cap B): the
service with the lowest mean trip (wait + ride + walk) on the shared test batches,
each service choosing its own best design with at most B vehicles on validation
days (regime_pilot.py "budget" selection).  A paler cell is a tie: the paired 95%
interval of (runner-up - winner) over the 20 test batches reaches zero.  Cells
marked x: even the winner's mean trip exceeds 120 min, so no service keeps up.
Markers: the fleet each service picks when vehicles are priced at $54.13/h
(the system-cost selection), for comparison.

Usage: python scripts/plots/regime_fleet_cap_map.py [--out results/regime_rural/fleet_cap_map.png]
"""
import argparse
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

INK, MUTED = "#1d1d1f", "#6e6e73"
COL = {"ours": "#0071e3", "od": "#48484a", "fr": "#e8590c"}
NAME = {"ours": "Our design", "od": "Fully on-demand", "fr": "Fixed routes"}
MARK = {"ours": "o", "od": "v", "fr": "s"}
REGIONS = [("pittsburgh", "Pittsburgh", 24.5, ["results/regime_pilot/theta1_L*.json"]),
           ("beaver", "Beaver County", 47.8, ["results/regime_rural/beaver_theta1_L*.json",
                                              "results/regime_rural_low/beaver_theta1_L*.json"]),
           ("indiana", "Indiana", 162.8, ["results/regime_rural/indiana_theta1_L*.json",
                                          "results/regime_rural_low/indiana_theta1_L*.json"]),
           ("kiski", "Kiski Valley", 200.1, ["results/regime_rural/kiski_theta1_L*.json",
                                             "results/regime_rural_low/kiski_theta1_L*.json"])]
LAMBDAS = [2, 5, 10, 20, 50, 100, 200, 400]
OVERLOAD_MIN = 120.0
T975 = 2.093                                         # t quantile, 19 degrees of freedom


def pale(c, a):
    return tuple(1 - a * (1 - x) for x in to_rgb(c))


def load(patterns):
    cells = {}
    for p in patterns:
        for f in glob.glob(p):
            r = json.load(open(f))
            cells[int(r["Lambda"])] = r
    return cells


def winner(cell):
    t = {k: np.array([b["trip_min"] for b in cell[k]["batches"]]) for k in COL if k in cell}
    o = sorted(t, key=lambda k: t[k].mean())
    d = t[o[1]] - t[o[0]]
    tie = d.mean() - T975 * d.std(ddof=1) / np.sqrt(len(d)) <= 0
    return o[0], tie, t[o[0]].mean()


def main(a):
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.6), dpi=200, sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (key, name, area, pats) in zip(axes, REGIONS):
        cells = load(pats)
        budgets = cells[next(iter(cells))]["budgets"]
        for i, L in enumerate(LAMBDAS):
            if L not in cells:
                ax.add_patch(plt.Rectangle((i - 0.5, -0.5), 1, len(budgets), color="white", hatch="///",
                                           ec="#d0d0d0", lw=0))
                continue
            for j, B in enumerate(budgets):
                c = cells[L]["budget"].get(str(B))
                if not c:
                    continue
                w, tie, trip = winner(c)
                over = trip > OVERLOAD_MIN
                face = "white" if over else pale(COL[w], 0.45 if tie else 1.0)
                ax.add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1, fc=face, ec="#ececec" if over else "white",
                                           lw=1.2))
                if over:
                    ax.text(i, j, "×", ha="center", va="center", fontsize=11, color="#b0b0b0")
            # the fleet each service picks when vehicles are priced
            for k, dx in (("ours", -0.22), ("fr", 0.0), ("od", 0.22)):
                V = cells[L]["system"][k]["batches"][0]["fleet"]
                y = np.interp(V, budgets, np.arange(len(budgets)))
                ax.scatter([i + dx], [y], marker=MARK[k], s=34, color="white", edgecolor=INK, lw=1.0, zorder=4)
        ax.set_xlim(-0.5, len(LAMBDAS) - 0.5)
        ax.set_ylim(-0.5, len(budgets) - 0.5)
        ax.set_xticks(range(len(LAMBDAS)))
        ax.set_xticklabels([str(L) for L in LAMBDAS], fontsize=10)
        ax.set_yticks(range(len(budgets)))
        ax.set_yticklabels([str(b) for b in budgets], fontsize=10)
        ax.set_xlabel("Riders per hour", fontsize=11, color=INK)
        ax.set_title(name, loc="left", fontsize=16, weight="bold", color=INK, pad=20)
        ax.text(0, 1.015, f"{area:.0f} km²", transform=ax.transAxes, fontsize=9.5, color=MUTED, va="bottom")
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("Fleet cap  (vehicles, every service)", fontsize=12, weight="bold", color=INK)
    handles = [Patch(color=COL[k], label=f"{NAME[k]}: shortest trips") for k in ("fr", "ours", "od")]
    handles += [Patch(color=pale(COL["ours"], 0.45), label="Paler: tie with runner-up"),
                Patch(fc="white", ec="#b0b0b0", label=f"×: no service keeps up (mean trip > {OVERLOAD_MIN:.0f} min)")]
    handles += [Line2D([], [], marker=MARK[k], ls="", color="white", markeredgecolor=INK,
                       label=f"Fleet {NAME[k].lower()} picks when vehicles cost $54/h") for k in ("ours", "fr", "od")]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.13))
    fig.text(0.1, -0.17, a.note, fontsize=8, color=MUTED)
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/regime_rural/fleet_cap_map.png")
    ap.add_argument("--note", default=(
        "Each service picks its best design with at most B vehicles on 20 validation days and is measured on 20 "
        "shared test batches of 10 days (regime_pilot.py, θ = 1). Hatched: not run (rural regions stop at 200/h)."))
    main(ap.parse_args())
