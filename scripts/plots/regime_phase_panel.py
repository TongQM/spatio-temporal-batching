#!/usr/bin/env python3
"""System cost per rider against the arrival rate, one column per region.

Top row: system cost ($ per rider) of our design, fully on-demand and fixed routes.
Bottom row: each service's cost divided by ours, so a line crossing 1 is a change
of the cheapest service.  Columns are ordered by footprint area.  Bands are the
95% interval of the mean over the shared test batches.

Sources (regime_pilot.py, theta = 1):
  Pittsburgh  results/regime_pilot/theta1_L*.json
  rural       results/regime_rural/<region>_theta1_L*.json  (10-200/h)
              results/regime_rural_low/<region>_theta1_L*.json  (2, 5/h)

Usage: python scripts/plots/regime_phase_panel.py [--out results/regime_rural/phase_by_region.png]
"""
import argparse
import glob
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#1d1d1f", "#6e6e73", "#e6e6e6"
SERVICES = [("ours", "Our design", "#0071e3", "o"), ("od", "Fully on-demand", "#48484a", "v"),
            ("fr", "Fixed routes", "#e8590c", "s")]
REGIONS = [("pittsburgh", "Pittsburgh", ["results/regime_pilot/theta1_L*.json"]),
           ("beaver", "Beaver County", ["results/regime_rural/beaver_theta1_L*.json",
                                        "results/regime_rural_low/beaver_theta1_L*.json"]),
           ("indiana", "Indiana", ["results/regime_rural/indiana_theta1_L*.json",
                                   "results/regime_rural_low/indiana_theta1_L*.json"]),
           ("kiski", "Kiski Valley", ["results/regime_rural/kiski_theta1_L*.json",
                                      "results/regime_rural_low/kiski_theta1_L*.json"])]
AREA = {"pittsburgh": 24.5, "beaver": 47.8, "indiana": 162.8, "kiski": 200.1}   # km2
OD_KM = {}                                                                      # filled from the runs


def load(patterns):
    cells = {}
    for p in patterns:
        for f in glob.glob(p):
            r = json.load(open(f))
            cells[float(r["Lambda"])] = r["system"]
    L = np.array(sorted(cells))
    per = {}
    for k, *_ in SERVICES:
        v = np.array([[b["S_dollars_per_h"] / x for b in cells[x][k]["batches"]] for x in L])
        per[k] = v                                     # (Lambda, batch) $ per rider
    od_km = np.mean([np.mean([b["km_per_h"] for b in cells[x]["od"]["batches"]]) / x for x in L])
    return L, per, od_km


def band(ax, L, v, color, marker, label):
    m = v.mean(1)
    h = 1.96 * v.std(1, ddof=1) / np.sqrt(v.shape[1])
    ax.fill_between(L, m - h, m + h, color=color, alpha=0.15, lw=0)
    ax.plot(L, m, color=color, lw=2.2, marker=marker, ms=6, mec="white", mew=1.0, label=label)
    return m


def style(ax):
    ax.set_xscale("log")
    ticks = [2, 5, 10, 20, 50, 100, 200, 400]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(colors=INK, labelsize=10)


def main(a):
    fig, axes = plt.subplots(2, 4, figsize=(17, 7.6), dpi=200, sharex=True,
                             gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12, "wspace": 0.12})
    data = {key: load(pats) for key, _, pats in REGIONS}
    ymax = max(v.mean(1).max() for _, per, _ in data.values() for v in per.values())
    rmax = max((per[k].mean(1) / per["ours"].mean(1)).max()
               for _, per, _ in data.values() for k in ("od", "fr"))
    for j, (key, name, _) in enumerate(REGIONS):
        L, per, od_km = data[key]
        top, bot = axes[0, j], axes[1, j]
        for k, label, col, mk in SERVICES:
            band(top, L, per[k], col, mk, label)
        top.set_ylim(0, ymax * 1.05)
        top.set_title(name, loc="left", fontsize=16, weight="bold", color=INK, pad=22)
        top.text(0.0, 1.02, f"{AREA[key]:.0f} km²  ·  on-demand drives {od_km:.1f} km per rider",
                 transform=top.transAxes, fontsize=9.5, color=MUTED, va="bottom")
        bot.axhline(1.0, color="#0071e3", lw=2.2, label="Our design = 1")
        for k, label, col, mk in SERVICES[1:]:
            r = per[k] / per["ours"].mean(1, keepdims=True)
            band(bot, L, r, col, mk, label)
        bot.set_ylim(0.85, rmax * 1.05)
        for ax in (top, bot):
            style(ax)
            ax.set_xlim(1.6, 520)
        if j:
            top.set_yticklabels([])
            bot.set_yticklabels([])
        bot.set_xlabel("Riders per hour  (log)", fontsize=11, color=INK)
    axes[0, 0].set_ylabel("System cost  ($ per rider)", fontsize=12, weight="bold", color=INK)
    axes[1, 0].set_ylabel("Cost ÷ our cost", fontsize=12, weight="bold", color=INK)
    axes[1, 0].text(1.75, 0.9, "below 1: cheaper than ours", fontsize=9, color=MUTED, va="center")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=10.5)
    axes[1, 0].legend(loc="upper right", frameon=False, fontsize=10.5)
    fig.text(0.1, 0.0, a.note, fontsize=8, color=MUTED)
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/regime_rural/phase_by_region.png")
    ap.add_argument("--note", default=(
        "System cost = provider cost (vehicle-hours at $54.1, km at $0.682) + rider time at $19.60/h, per rider. "
        "\nEach service designed by its own procedure, chosen on 20 validation days, measured on 20 shared test "
        "batches of 10 days; bands: 95% interval of the batch mean. regime_pilot.py, θ = 1."))
    main(ap.parse_args())
