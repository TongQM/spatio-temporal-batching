#!/usr/bin/env python3
"""The poster's four-panel trade-off, redrawn on current results and four footprints.

One panel per footprint (Pittsburgh, and the Kiski corridor, Indiana town plus
hinterland, Beaver County hubs of build_rural_footprints.py), at one arrival rate,
demand in proportion to population.  Each service is a point at the setting it
chose itself on validation days by the system score ($0.682/km + $54.13/vehicle-h
+ $19.60/rider-h); ours is highlighted.  Behind each point, faintly, the same
service with its fleet budget swept, only budgets that keep up: the last vehicle
is back within 2 hours of the scheduled 6-hour day (a rural day normally ends by
7.6 h; a fleet that cannot keep up runs far past 8 h with waits of an hour or more).

x: provider cost per scheduled hour, every vehicle paid until it is back from its
last trip (regime_pilot_overtime.py).  y: mean trip, wait + ride + walk, minutes.

Sources: results/regime_pilot/overtime/theta1_L<L>.json (Pittsburgh) and
results/regime_rural/overtime/<region>_theta1_L<L>.json.

Usage: python scripts/plots/footprint_tradeoff_panel.py --lambda 50 [--out PATH]
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PANELS = [("pittsburgh", "Pittsburgh", "compact"), ("kiski", "Kiski Valley", "corridor"),
          ("indiana", "Indiana", "town plus hinterland"), ("beaver", "Beaver County", "several hubs")]
SERV = [("fr", "Fixed routes"), ("ours", "Ours"), ("od", "On-demand")]
BLUE, GRAY, LINE, INK, MUTED = "#0071e3", "#8e8e93", "#d9d9d9", "#1d1d1f", "#6e6e73"
DAY_END_MAX = 8.0     # last vehicle back within 2 h of the scheduled end; rural days normally end by 7.6 h


def path(region, L):
    if region == "pittsburgh":
        return f"results/regime_pilot/overtime/theta1_L{L:g}.json"
    return f"results/regime_rural/overtime/{region}_theta1_L{L:g}.json"


def descr(region):
    if region == "pittsburgh":
        return "1,004 people/km², depot 2.0 km away on average"
    d = json.load(open("data/city_bg_lists/rural_footprints.json"))[region].get("descriptors", {})
    return f"{d['density_per_km2']:,.0f} people/km², depot {d['mean_depot_km']:.1f} km away on average"


def main(L, out):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=200, sharex=True, sharey=True)
    ymax = 0
    for ax, (region, name, shape) in zip(axes.ravel(), PANELS):
        p = path(region, L)
        if not os.path.exists(p):
            ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", color=MUTED)
            ax.set_title(name, loc="left", fontsize=16, weight="bold", color=INK)
            continue
        r = json.load(open(p))
        sys_pts = []
        for s, label in SERV:
            curve = []
            for B in r["budgets"]:
                e = r["budget"][str(B)].get(s)
                if e and e["test"]["day_end_mean_h"] <= DAY_END_MAX:
                    curve.append((e["test"]["provider_dollars_per_h"], e["test"]["trip_min"]))
            curve = sorted(set(curve))
            if curve:
                ax.plot([c[0] for c in curve], [c[1] for c in curve], color=BLUE if s == "ours" else GRAY,
                        alpha=0.3, lw=1.5, ls=(0, (4, 3)) if s == "fr" else "-", zorder=1)
            t = r["system"][s]["test"]
            sys_pts.append((t["provider_dollars_per_h"], t["trip_min"], s, label, int(round(t["fleet"]))))
        sp = sorted(sys_pts)
        ax.plot([x for x, *_ in sp], [y for _, y, *_ in sp], color=LINE, lw=2, zorder=2)
        for x, y, s, label, v in sys_pts:
            ours = s == "ours"
            ax.scatter([x], [y], s=170 if ours else 70, color=BLUE if ours else GRAY, edgecolor="white", lw=1.5,
                       zorder=4)
            ax.annotate(f"{label}\n{v} vehicles", (x, y), xytext=(-12, -8) if ours else (6, 6),
                        textcoords="offset points", ha="right" if ours else "left", va="top" if ours else "bottom",
                        fontsize=11 if ours else 9,
                        color=BLUE if ours else MUTED, weight="bold" if ours else "normal", zorder=5)
            ymax = max(ymax, y)
        ax.set_title(name, loc="left", fontsize=16, weight="bold", color=INK)
        ax.set_title(f"{shape}\n{descr(region)}", loc="right", fontsize=8.5, color=MUTED)
        ax.set_xscale("log")
        ax.set_xticks([100, 200, 500, 1000, 2000, 5000])
        ax.set_xticklabels(["$100", "$200", "$500", "$1,000", "$2,000", "$5,000"])
        ax.minorticks_off()
        ax.set_xlim(60, 6000)
        ax.grid(axis="y", color="#e6e6e6")
        for sp_ in ("top", "right"):
            ax.spines[sp_].set_visible(False)
    for ax in axes.ravel():
        ax.set_ylim(0, ymax * 1.25)
    for ax in axes[1]:
        ax.set_xlabel("Provider cost  ($ per hour, log)", fontsize=12, weight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean trip  (min per rider)", fontsize=12, weight="bold")
    fig.suptitle(f"{L:g} riders per hour, demand in proportion to population", fontsize=12, color=INK)
    fig.text(0.5, 0.005, "Large points: each service's own lowest-system-cost choice. Faint lines: the same service as its "
                         "fleet budget grows (blue ours, solid grey on-demand, dashed grey fixed routes),\nonly budgets "
                         "that keep up (last vehicle back by 8 h). Provider cost pays each vehicle until it is back from "
                         "its last trip.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.97))
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambda", dest="L", type=float, default=50.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    main(a.L, a.out or f"results/regime_rural/tradeoff_L{a.L:g}.png")
