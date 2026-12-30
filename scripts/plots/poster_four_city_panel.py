#!/usr/bin/env python3
"""The poster's four-panel figure: six service designs on the user/provider plane.

One panel per footprint, one regime cell (Lambda, w_r) of a baseline_cloud_sweep
regime run.  Points 1-6 are the six designs in the poster's order; "Ours" is
Joint-DRO (epsilon = 0.5).  Units are that sweep's: provider cost rate = km per
hour + fleet_cost_rate per vehicle-hour, user time = wait + ride + walk in hours
per rider.

Defaults reproduce the July 2026 poster from results/baseline_clouds/cities_road
(2026-05-04, Lambda = 150/h, w_r = 1), a HISTORICAL run that predates the August
2026 evaluation fixes and whose Multi-FR always chose a 3-hour headway.

Usage:
  python scripts/plots/poster_four_city_panel.py
  python scripts/plots/poster_four_city_panel.py --root results/baseline_clouds/cities_rural_L50 \
      --cities pittsburgh kiski indiana beaver --lambda 50 --wr 1
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

NAMES = {"pittsburgh": "Pittsburgh", "chicago": "Chicago", "manhattan": "Manhattan", "la": "Los Angeles",
         "kiski": "Kiski Valley", "indiana": "Indiana", "beaver": "Beaver County"}
# (label in the legend, rows that may hold it: old and current names of the same arm)
DESIGNS = [("Fixed routes", ("Multi-FR (Jacquillat)",)),
           ("Our design", ("Joint-DRO",)),
           ("Balanced partition", ("SP-Lit (Carlsson)", "Spatial-only (Carlsson)")),
           ("Dispatch waves", ("TP-Lit (Liu)", "Temporal-only (Liu)")),
           ("Coordination", ("VCC",)),
           ("Fully on-demand", ("OD",))]
STYLE = [("s", "#e8590c"), ("o", "#0071e3"), ("^", "#8e6cc6"), ("D", "#1baf7a"), ("P", "#a0673a"),
         ("v", "#48484a")]
LINE, INK, MUTED = "#d9d9d9", "#1d1d1f", "#6e6e73"


def cell(root, city, L, wr):
    rows = list(csv.DictReader(open(os.path.join(root, city, "aggregate_summary.csv"))))
    by = {r["baseline"]: r for r in rows if float(r["Lambda"]) == L and float(r["wr"]) == wr}
    out = []
    for label, keys in DESIGNS:
        r = next((by[k] for k in keys if k in by), None)
        bad = bool(r) and str(r.get("capacity_infeasible", "")).strip().lower() == "true"
        out.append((label, float(r["Provider cost"]), float(r["User Total (h)"]), bad) if r
                   else (label, None, None, False))
    return out


def frontier(pts):
    """Feasible designs no other feasible design beats on both axes, by provider cost."""
    have = sorted([p for p in pts if p[1] is not None and not p[3]], key=lambda p: (p[1], p[2]))
    out, best = [], float("inf")
    for p in have:
        if p[2] < best:
            out.append(p)
            best = p[2]
    return out


def main(a):
    fig = plt.figure(figsize=(14, 6.4), dpi=200)
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.62], wspace=0.18, hspace=0.38)
    axes = [fig.add_subplot(gs[k // 2, k % 2]) for k in range(len(a.cities))]
    ymax = 0.0
    for ax, c in zip(axes, a.cities):
        pts = [(lb, None if x is None else x * a.xscale, None if y is None else y * a.yscale, bad)
               for lb, x, y, bad in cell(a.root, c, a.L, a.wr)]
        # the line joins only the frontier; a design beaten on both axes sits off it
        fr = frontier(pts)
        ax.plot([p[1] for p in fr], [p[2] for p in fr], color=LINE, lw=2, zorder=1)
        for i, (label, x, y, bad) in enumerate(pts):
            if x is None:
                continue
            m, col = STYLE[i]
            ours = i == 1
            # an infeasible design (no combination keeps up) is drawn hollow and left off the line
            ax.scatter([x], [y], marker=m, s=150 if ours else 85, color="white" if bad else col,
                       edgecolor=col if bad else "white", lw=1.6 if bad else 1.2, zorder=3)
            if ours:
                ax.text(x * 0.86, y, "2  Ours", ha="right", va="center", color=col, fontsize=15, weight="bold")
            elif c == a.cities[0]:
                ax.text(x, y + 0.07 * max(1.0, ymax or 1.0), str(i + 1), ha="center", va="bottom", color="#555",
                        fontsize=13, weight="bold")
            ymax = max(ymax, y)
        ax.set_xscale("log")
        ax.set_title(NAMES.get(c, c), loc="left", fontsize=17, weight="bold", color=INK)
        ax.grid(axis="y", color="#e6e6e6")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    xs = [x for ax in axes for x in ax.get_xlim()]
    lo, hi = min(xs), max(xs)
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000, 10000) if lo <= t <= hi]
    for ax in axes:
        ax.set_ylim(-0.05 * ymax, 1.18 * ymax)
        ax.set_xlim(lo / 1.6, hi)               # room on the left for the "2  Ours" label
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{a.xprefix}{t:,g}" for t in ticks])
        ax.minorticks_off()
    for ax in axes[max(len(axes) - 2, 0):]:
        ax.set_xlabel(a.xlabel, fontsize=13, weight="bold")
    for ax in axes[0::2]:
        ax.set_ylabel(a.ylabel, fontsize=13, weight="bold")
    lg = fig.add_subplot(gs[:, 2])
    lg.axis("off")
    lg.text(0.02, 0.95, f"{a.L:g} riders per hour", fontsize=18, weight="bold", color=INK, va="top")
    lg.text(0.02, 0.78, "Service modes", fontsize=15, weight="bold", color=INK, va="top")
    handles = [Line2D([], [], marker=m, color=col, ls="", markersize=11, label=f"{i + 1}   {label}")
               for i, ((label, _), (m, col)) in enumerate(zip(DESIGNS, STYLE))]
    lg.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.72), frameon=False, fontsize=13,
              handletextpad=0.6, labelspacing=1.0)
    fig.text(0.02, 0.005, a.note, fontsize=7.5, color=MUTED)
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/baseline_clouds/cities_road")
    ap.add_argument("--cities", nargs="+", default=["pittsburgh", "chicago", "manhattan", "la"])
    ap.add_argument("--lambda", dest="L", type=float, default=150.0)
    ap.add_argument("--wr", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--note", default=None)
    ap.add_argument("--dollars_per_km", type=float, default=None,
                    help="show provider cost in $ per hour: the sweep's cost is in km of driving, so multiply by this")
    ap.add_argument("--minutes", action="store_true", help="show user time in minutes per rider")
    a = ap.parse_args()
    a.xscale = a.dollars_per_km or 1.0
    a.xprefix = "$" if a.dollars_per_km else ""
    a.xlabel = "Provider cost  ($ per hour, log)" if a.dollars_per_km else "Provider cost rate  (log)"
    a.yscale = 60.0 if a.minutes else 1.0
    a.ylabel = "User time  (min/rider)" if a.minutes else "User time  (h/rider)"
    a.out = a.out or os.path.join(a.root, f"poster_panel_L{a.L:g}_wr{a.wr:g}.png")
    a.note = a.note or (f"Regenerated from {a.root}, Λ = {a.L:g}/h, w_r = {a.wr:g}: six-design regime sweep "
                        "(baseline_cloud_sweep.py), units of that sweep.")
    main(a)
