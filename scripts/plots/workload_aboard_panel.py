#!/usr/bin/env python3
"""Riders aboard, km per rider and district workload balance, poster style.

Three panels against the arrival rate.  Each line is the median over the four
footprints (Pittsburgh, Kiski Valley, Indiana, Beaver County); the band is their
range.  Designs are those chosen on validation in the regime runs (real unit costs).

  riders in a moving vehicle   passenger-hours aboard / vehicle-hours driving
  km per rider                 vehicle km / riders served
  busiest district / average   utilization (driving h / vehicle h) of the busiest
                               district over the average district; cells where our
                               design uses one district are left out

Sources: results/dispatch_metrics/metrics.json, results/district_balance/balance.json.

Usage: python scripts/plots/workload_aboard_panel.py [--out results/dispatch_metrics/workload_aboard.png]
"""
import argparse
import json
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#1d1d1f", "#6e6e73", "#e6e6e6"
OURS, OURS_LIGHT, FR, OD = "#0071e3", "#8fbdf0", "#e8590c", "#48484a"


def collect(rows, service, key, cond=lambda r: True):
    by = defaultdict(list)
    for r in rows:
        v = r.get(service)
        if v and cond(r) and v.get(key) is not None:
            by[r["Lambda"]].append(float(v[key]))
    L = sorted(by)
    return np.array(L), [np.array(by[x]) for x in L]


def line(ax, L, vals, color, label, ls="-", marker="o", lw=2.4, z=3):
    med = np.array([np.median(v) for v in vals])
    lo = np.array([v.min() for v in vals])
    hi = np.array([v.max() for v in vals])
    ax.fill_between(L, lo, hi, color=color, alpha=0.12, lw=0, zorder=1)
    ax.plot(L, med, ls=ls, color=color, lw=lw, marker=marker, ms=7, mec="white", mew=1.2, zorder=z, label=label)
    return med


def style(ax, title, ylabel):
    ax.set_xscale("log")
    ax.set_xticks([10, 20, 50, 100, 200])
    ax.set_xticklabels(["10", "20", "50", "100", "200"])
    ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=15, weight="bold", color=INK)
    ax.set_ylabel(ylabel, fontsize=12, color=INK)
    ax.set_xlabel("Riders per hour", fontsize=12, color=INK)
    ax.grid(axis="y", color=GRID)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def end_label(ax, L, med, text, color, dy=0.0):
    ax.text(L[-1] * 1.08, med[-1] + dy, text, color=color, fontsize=11, weight="bold", va="center")


def main(a):
    m = json.load(open(a.metrics))
    b = json.load(open(a.balance))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=200)
    plt.subplots_adjust(wspace=0.42)

    ax = axes[0]
    L, v = collect(m, "ours", "occupancy"); mo = line(ax, L, v, OURS, "Our design")
    L2, v2 = collect(m, "fr", "occupancy"); mf = line(ax, L2, v2, FR, "Fixed routes", marker="s")
    L3, v3 = collect(m, "od", "occupancy"); md = line(ax, L3, v3, OD, "Fully on-demand", marker="v")
    style(ax, "Riders aboard", "Riders in a moving vehicle")
    ax.set_ylim(0, None)
    end_label(ax, L, mo, "Ours", OURS, dy=0.12); end_label(ax, L2, mf, "Fixed\nroutes", FR, dy=-0.25)
    end_label(ax, L3, md, "On-demand", OD)

    ax = axes[1]
    L, v = collect(m, "ours", "km_per_rider"); mo = line(ax, L, v, OURS, "Our design")
    L1, v1 = collect(m, "ours_1", "km_per_rider"); m1 = line(ax, L1, v1, OURS_LIGHT, "One district", ls="--", marker="o", z=2)
    L2, v2 = collect(m, "fr", "km_per_rider"); mf = line(ax, L2, v2, FR, "Fixed routes", marker="s")
    L3, v3 = collect(m, "od", "km_per_rider"); md = line(ax, L3, v3, OD, "Fully on-demand", marker="v")
    style(ax, "Driving per rider", "Vehicle km per rider")
    ax.set_ylim(0, None)
    end_label(ax, L3, md, "On-demand", OD); end_label(ax, L1, m1, "One district", OURS_LIGHT, dy=0.35)
    end_label(ax, L, mo, "Ours", OURS, dy=-0.25); end_label(ax, L2, mf, "Fixed\nroutes", FR, dy=-0.9)

    ax = axes[2]
    multi = lambda r: r.get("k", 1) >= 2
    def bal(service):
        by = defaultdict(list)
        for r in b:
            if multi(r) and r.get(service):
                by[r["Lambda"]].append(r[service]["utilization"]["max_over_mean"])
        L = sorted(by)
        return np.array(L), [np.array(by[x]) for x in L]
    L, v = bal("ours"); mo = line(ax, L, v, OURS, "Headway per district (ours)")
    L1, v1 = bal("shared"); m1 = line(ax, L1, v1, OURS_LIGHT, "One shared headway", ls="--", z=2)
    style(ax, "Workload balance", "Busiest district / average")
    ax.axhline(1.0, color=MUTED, lw=1, ls=":", zorder=0)
    ax.set_ylim(0.95, None)
    end_label(ax, L, mo, "Ours", OURS, dy=-0.02); end_label(ax, L1, m1, "Shared\nheadway", OURS_LIGHT, dy=0.02)

    for ax in axes:
        x0, x1 = ax.get_xlim()
        ax.set_xlim(x0, x1 * 2.2)                 # room for end labels
    fig.text(0.01, -0.04, a.note, fontsize=8, color=MUTED)
    fig.savefig(a.out, bbox_inches="tight")
    print(a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/dispatch_metrics/metrics.json")
    ap.add_argument("--balance", default="results/district_balance/balance.json")
    ap.add_argument("--out", default="results/dispatch_metrics/workload_aboard.png")
    ap.add_argument("--note", default=(
        "Lines: median over Pittsburgh, Kiski Valley, Indiana and Beaver County; bands: their range. "
        "Each service's design chosen on validation days at real unit costs, measured on 20 test batches. "
        "Workload panel: cells where our design uses 2 or more districts; utilization = driving hours / vehicle hours."))
    main(ap.parse_args())
