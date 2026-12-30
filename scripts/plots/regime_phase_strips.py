#!/usr/bin/env python3
"""Which service is best on each measure, along the arrival rate: one strip per measure.

Panels: rows = fleet caps, columns = regions.  Inside a panel each strip is one
measure; its colour along the arrival-rate axis is the service with the lowest
mean on that measure (paler = tie with the runner-up, paired 95% interval over the
test batches; white with x = the winner's mean trip exceeds 120 min).  Designs
follow regime_data.design (priced-fleet choice, or the shortest-trip choice at a
binding cap), so every strip in a column describes the same designs.

Usage: python scripts/plots/regime_phase_strips.py --theta 1 [--caps 0 20 10 5]
       (cap 0 = no cap)
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from regime_data import REGIONS, SERVICES, OVERLOAD_MIN, load_cells, design, per_batch, best  # noqa: E402

INK, MUTED = "#1d1d1f", "#6e6e73"
COL = {"ours": "#0071e3", "od": "#48484a", "fr": "#e8590c"}
NAME = {"ours": "Our design", "od": "Fully on-demand", "fr": "Fixed routes"}
MEASURES = [("cost", "System cost"), ("provider", "Provider cost"), ("rider_cost", "Rider time cost"),
            ("worst", "Worst-off rider"), ("fleet", "Vehicles used")]
THETA_NAME = {0.0: "dispersed demand (riders spread evenly per km²)", 1.0: "demand as it is (population-weighted)"}


def pale(c, a):
    return tuple(1 - a * (1 - x) for x in to_rgb(c))


def edges(L):
    """Cell boundaries on a log axis: geometric midpoints between grid values."""
    L = np.asarray(L, float)
    mid = np.sqrt(L[1:] * L[:-1])
    return np.concatenate([[L[0] ** 2 / mid[0]], mid, [L[-1] ** 2 / mid[-1]]])


def main(a):
    caps = [None if c == 0 else c for c in a.caps]
    fig, axes = plt.subplots(len(caps), len(REGIONS), figsize=(17, 1.0 + 1.55 * len(caps)), dpi=200,
                             sharex=True, sharey=True, gridspec_kw={"hspace": 0.35, "wspace": 0.06})
    axes = np.atleast_2d(axes)
    for j, (key, name, area) in enumerate(REGIONS):
        cells = load_cells(key, a.theta)
        if not cells:
            continue
        Ls = list(cells)
        e = edges(Ls)
        for i, cap in enumerate(caps):
            ax = axes[i, j]
            for r, (m, _) in enumerate(MEASURES):
                for n, L in enumerate(Ls):
                    vals = {k: per_batch(design(cells[L], k, cap)[0], L) for k in SERVICES}
                    w, tie, _ = best(vals, m)
                    over = vals[w]["trip"].mean() > OVERLOAD_MIN
                    face = "white" if over else pale(COL[w], 0.42 if tie else 1.0)
                    ax.add_patch(plt.Rectangle((e[n], r - 0.42), e[n + 1] - e[n], 0.84, fc=face,
                                               ec="#e0e0e0" if over else face, lw=0.6))
                    if over:
                        ax.text(L, r, "×", ha="center", va="center", fontsize=7, color="#a0a0a0")
            ax.set_xscale("log")
            ax.set_xlim(1.6, 520)
            ax.set_ylim(len(MEASURES) - 0.5, -0.5)
            ax.set_yticks(range(len(MEASURES)))
            ax.set_yticklabels([lab for _, lab in MEASURES], fontsize=9.5)
            ticks = [2, 5, 10, 20, 50, 100, 200, 400]
            ax.set_xticks(ticks)
            ax.set_xticklabels([str(t) for t in ticks], fontsize=9)
            ax.minorticks_off()
            ax.tick_params(length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(name, loc="left", fontsize=15, weight="bold", color=INK, pad=16)
                ax.text(0, 1.04, f"{area:.0f} km²", transform=ax.transAxes, fontsize=9, color=MUTED)
            if j == 0:
                ax.text(-0.42, 0.5, "No fleet cap" if cap is None else f"At most\n{cap} vehicles",
                        transform=ax.transAxes, fontsize=11, weight="bold", color=INK, ha="right", va="center")
            if i == len(caps) - 1:
                ax.set_xlabel("Riders per hour  (log)", fontsize=10.5, color=INK)
    handles = [Patch(color=COL[k], label=f"{NAME[k]} best") for k in ("od", "ours", "fr")]
    handles += [Patch(color=pale(COL["ours"], 0.42), label="Paler: tie with runner-up"),
                Patch(fc="white", ec="#a0a0a0", label=f"×: winner's mean trip > {OVERLOAD_MIN:.0f} min")]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, -0.06 if len(caps) > 2 else -0.15))
    fig.suptitle(f"Best service by measure: {THETA_NAME.get(a.theta, f'θ = {a.theta:g}')}", x=0.12, ha="left",
                 y=1.03, fontsize=13, color=MUTED)
    out = a.out or f"results/regime_fine/phase_strips_theta{a.theta:g}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--theta", type=float, default=1.0)
    ap.add_argument("--caps", type=int, nargs="+", default=[0, 20, 10, 5])
    ap.add_argument("--out", default=None)
    main(ap.parse_args())
