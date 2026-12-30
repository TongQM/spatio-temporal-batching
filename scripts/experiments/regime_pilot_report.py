#!/usr/bin/env python3
"""Regime maps for the pilot (results/regime_pilot/theta*_L*.json).

A cell's winner is the service with the lowest test mean.  It is a tie when the
batch-paired 95% t interval of (runner-up minus winner) reaches zero, and the
cell names both.  Intervals are pointwise and descriptive.

Writes report.md, regime_system.png and regime_budget.png into the folder.

Usage: python scripts/experiments/regime_pilot_report.py results/regime_pilot
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

SERV = ("ours", "od", "fr")
NAMES = {"ours": "Ours", "od": "On-demand", "fr": "Fixed routes"}
COLORS = {"ours": "#0088FF", "od": "#FF8D28", "fr": "#6E6E73"}
MAP_BUDGETS = (2, 5, 10, 20)


def load(folder):
    recs = [json.load(open(p)) for p in glob.glob(os.path.join(folder, "theta*_L*.json"))]
    return sorted(recs, key=lambda r: (r["theta"], r["Lambda"]))


def paired_ci(a, b, key):
    from scipy.stats import t as tdist
    d = np.array([x[key] - y[key] for x, y in zip(a, b)])
    se = d.std(ddof=1) / np.sqrt(len(d))
    q = tdist.ppf(0.975, len(d) - 1)
    return float(d.mean()), float(d.mean() - q * se), float(d.mean() + q * se)


def verdict(entries, key):
    """Winner, the services tied with it, and the winner's margin over the runner-up."""
    have = [s for s in SERV if s in entries]
    mean = {s: float(np.mean([b[key] for b in entries[s]["batches"]])) for s in have}
    order = sorted(have, key=mean.get)
    w = order[0]
    tied = [s for s in order[1:] if paired_ci(entries[s]["batches"], entries[w]["batches"], key)[1] <= 0]
    margin = mean[order[1]] - mean[w] if len(order) > 1 else float("nan")
    return w, tied, margin, mean


def grid(recs):
    thetas = sorted({r["theta"] for r in recs})
    lams = sorted({r["Lambda"] for r in recs})
    cell = {(r["theta"], r["Lambda"]): r for r in recs}
    return thetas, lams, cell


def draw_map(ax, recs, pick, key, fmt):
    from matplotlib.patches import Rectangle
    thetas, lams, cell = grid(recs)
    for i, th in enumerate(thetas):
        for j, L in enumerate(lams):
            r = cell.get((th, L))
            if r is None:
                continue
            ent = pick(r)
            if not ent:
                continue
            w, tied, margin, mean = verdict(ent, key)
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=COLORS[w], alpha=0.85 if not tied else 0.45,
                                   edgecolor="white", lw=2, hatch="///" if tied else None))
            lab = NAMES[w] + ("\n= " + ", ".join(NAMES[t] for t in tied) if tied else "")
            ax.text(j + 0.5, i + 0.62, lab, ha="center", va="center", fontsize=6.6, color="white" if not tied
                    else "#1d1d1f")
            ax.text(j + 0.5, i + 0.25, fmt(mean[w], margin), ha="center", va="center", fontsize=6.2,
                    color="white" if not tied else "#1d1d1f")
    shares = {r["theta"]: r["share_densest_20pct_area"] for r in recs}
    ax.set_xlim(0, len(lams))
    ax.set_ylim(0, len(thetas))
    ax.set_xticks(np.arange(len(lams)) + 0.5)
    ax.set_xticklabels([f"{L:g}" for L in lams])
    ax.set_yticks(np.arange(len(thetas)) + 0.5)
    ax.set_yticklabels([f"{100 * shares[t]:.0f}%" + (" (as is)" if t == 1 else "") for t in thetas])
    ax.set_xlabel("Arrival rate Λ (riders per hour)")
    ax.set_ylabel("Riders in the densest 20% of the area")
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)


def figures(folder, recs):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=200)
    draw_map(ax, recs, lambda r: r["system"], "S_dollars_per_h",
             lambda m, d: f"${m / 1:.0f}/h, next +{d:.0f}")
    ax.set_title("Lowest system cost (provider + riders' time at $19.60/h); cell shows the winner's $/h "
                 "and the runner-up's extra", fontsize=9.5)
    ax.legend(handles=[Patch(color=COLORS[s], label=NAMES[s]) for s in SERV] +
              [Patch(facecolor="white", edgecolor="#999", hatch="///", label="tie (paired 95% CI reaches 0)")],
              frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "regime_system.png"))

    fig, axes = plt.subplots(len(MAP_BUDGETS), 1, figsize=(10, 3.0 * len(MAP_BUDGETS)), dpi=200)
    for ax, B in zip(axes, MAP_BUDGETS):
        draw_map(ax, recs, lambda r, B=B: r["budget"].get(str(B)), "trip_min",
                 lambda m, d: f"{m:.1f} min, next +{d:.1f}")
        ax.set_title(f"Fleet budget {B} vehicles: shortest mean trip (wait + ride + walk); cell shows the "
                     f"winner's minutes and the runner-up's extra", fontsize=9.5)
    axes[-1].legend(handles=[Patch(color=COLORS[s], label=NAMES[s]) for s in SERV] +
                    [Patch(facecolor="white", edgecolor="#999", hatch="///", label="tie")],
                    frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "regime_budget.png"))


def report(folder, recs):
    thetas, lams, cell = grid(recs)
    out = ["# Regime-map pilot", "",
           "Pittsburgh, 25 block groups. Demand share p_b ∝ area_b × density_b^θ; each row is labelled by the "
           "share of riders in the densest 20% of the area. Every service is designed by its own procedure, "
           "chosen on 20 validation days and reported on 20 test batches of 10 days that all services share. "
           "A tie means the batch-paired 95% interval of (runner-up − winner) reaches zero.", "",
           "Reproduction: in every cell one chosen design of ours was re-run through the shared "
           "`simulate_design`; largest relative error "
           f"{max(max(r['reproduction'].values()) for r in recs):.1e}.", "",
           "## Lowest system cost ($/h)", "",
           "| Concentration | Λ | Winner | Ours | On-demand | Fixed routes | Ours: k, headways, fleet | "
           "On-demand fleet | Fixed routes: lines, fleet |", "|---|---|---|---|---|---|---|---|---|"]
    for th in thetas:
        for L in lams:
            r = cell.get((th, L))
            if not r:
                continue
            e = r["system"]
            w, tied, _, mean = verdict(e, "S_dollars_per_h")
            o = e["ours"]["chosen"]
            out.append(f"| {100 * r['share_densest_20pct_area']:.0f}% | {L:g} | {NAMES[w]}"
                       f"{' = ' + ', '.join(NAMES[t] for t in tied) if tied else ''} | "
                       + " | ".join(f"{mean[s]:.0f}" for s in SERV) +
                       f" | {o['k']}, {', '.join(f'{c:g}' for c in o['c_min'])} min, {sum(o['V'])} | "
                       f"{e['od']['chosen']['V']} | {e['fr']['chosen']['lines']}, {e['fr']['chosen']['fleet']} |")
    for B in MAP_BUDGETS:
        out += ["", f"## Fleet budget {B}: mean trip (min), day-worst trip in brackets", "",
                "| Concentration | Λ | Winner | Ours | On-demand | Fixed routes | Ours: k, headways, fleet used |",
                "|---|---|---|---|---|---|---|"]
        for th in thetas:
            for L in lams:
                r = cell.get((th, L))
                e = (r or {}).get("budget", {}).get(str(B))
                if not e:
                    continue
                w, tied, _, mean = verdict(e, "trip_min")
                dw = {s: e[s]["test"]["day_worst_trip_min"] for s in SERV if s in e}
                o = e["ours"]["chosen"] if "ours" in e else None
                out.append(f"| {100 * r['share_densest_20pct_area']:.0f}% | {L:g} | {NAMES[w]}"
                           f"{' = ' + ', '.join(NAMES[t] for t in tied) if tied else ''} | "
                           + " | ".join(f"{mean[s]:.1f} ({dw[s]:.0f})" if s in mean else "–" for s in SERV) +
                           (f" | {o['k']}, {', '.join(f'{c:g}' for c in o['c_min'])} min, {sum(o['V'])} |"
                            if o else " | – |"))
    with open(os.path.join(folder, "report.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")


def main(folder):
    recs = load(folder)
    report(folder, recs)
    figures(folder, recs)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/regime_pilot")
