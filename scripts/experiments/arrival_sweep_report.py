#!/usr/bin/env python3
"""Table and figure for the arrival-rate sweep (results/arrival_sweep/<run>/L*.json).

Usage: python scripts/experiments/arrival_sweep_report.py results/arrival_sweep/full
Writes report.md and cost_per_rider.png into that folder.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

NAMES = {"ours": "Ours (districts + recurring dispatch)", "od": "Fully on-demand",
         "fr": "Fixed routes"}
COLORS = {"ours": "#0088FF", "od": "#FF8D28", "fr": "#6E6E73"}
MARKERS = {"ours": "o", "od": "s", "fr": "D"}


def load(folder):
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(folder, "L*.json"))]
    return sorted(recs, key=lambda r: r["Lambda"])


def setting(r, s):
    c = r["services"][s]["chosen"]
    if s == "ours":
        return f"k = {c['k']}, V = {sum(c['V'])}, C = {', '.join(str(round(60 * x)) for x in c['c_h'])} min"
    if s == "od":
        return f"V = {c['V']}"
    return f"{c['L']} lines, V = {c['fleet']}, headways {', '.join(str(round(h)) for h in c['headways_min'])} min"


def main(folder):
    recs = load(folder)
    lines = ["# Arrival-rate sweep: system cost per rider", "",
             "System cost per hour = $54.1 x vehicles + $0.68 x km driven + $19.60 x rider-hours "
             "(test days; 20 batches of 10 days; 95% t intervals). Cost per rider = that / Λ.", "",
             "| Λ (riders/h) | Ours $/rider | On-demand $/rider | Fixed routes $/rider | Cheapest | "
             "On-demand − ours [95% CI] | Fixed routes − ours [95% CI] |",
             "|---|---|---|---|---|---|---|"]
    for r in recs:
        L = r["Lambda"]
        S = {s: r["services"][s]["test"]["S_dollars_per_h"] / L for s in ("ours", "od", "fr")}
        ci = {s: [x / L for x in r["services"][s]["test"]["S_dollars_per_h_ci95"]] for s in S}
        best = min(S, key=S.get)
        pv = r["paired_vs_ours"]
        cell = lambda s: f"{S[s]:.2f} [{ci[s][0]:.2f}, {ci[s][1]:.2f}]"
        dif = lambda s: f"{pv[s]['mean'] / L:+.2f} [{pv[s]['lo'] / L:+.2f}, {pv[s]['hi'] / L:+.2f}]"
        lines.append(f"| {L:g} | {cell('ours')} | {cell('od')} | {cell('fr')} | {NAMES[best].split(' (')[0]} | "
                     f"{dif('od')} | {dif('fr')} |")
    lines += ["", "Positive differences mean the other service costs more than ours.", "",
              "| Λ | Service | Setting chosen on validation | Fleet | Wait | Ride | Walk | Provider $/h | Riders $/h |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        for s in ("ours", "od", "fr"):
            t = r["services"][s]["test"]
            lines.append(f"| {r['Lambda']:g} | {NAMES[s].split(' (')[0]} | {setting(r, s)} | {t['fleet']:.0f} | "
                         f"{t['wait_min']:.1f} | {t['ride_min']:.1f} | {t['walk_min']:.1f} | "
                         f"{t['provider_dollars_per_h']:.0f} | {t['rider_dollars_per_h']:.0f} |")
    wu = worst_user_section(folder, recs)
    lines += wu
    tf = tours_fleet_section(folder)
    lines += tf
    with open(os.path.join(folder, "report.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    Ls = np.array([r["Lambda"] for r in recs])
    for s in ("ours", "od", "fr"):
        y = np.array([r["services"][s]["test"]["S_dollars_per_h"] for r in recs]) / Ls
        lo = np.array([r["services"][s]["test"]["S_dollars_per_h_ci95"][0] for r in recs]) / Ls
        hi = np.array([r["services"][s]["test"]["S_dollars_per_h_ci95"][1] for r in recs]) / Ls
        axes[0].plot(Ls, y, marker=MARKERS[s], color=COLORS[s], lw=2, ms=6, label=NAMES[s])
        axes[0].fill_between(Ls, lo, hi, color=COLORS[s], alpha=0.15, lw=0)
        trip = np.array([r["services"][s]["test"]["trip_min"] for r in recs])
        axes[1].plot(Ls, trip, marker=MARKERS[s], color=COLORS[s], lw=2, ms=6, label=NAMES[s])
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels([f"{x:g}" for x in Ls])
        ax.set_xlabel("Arrival rate Λ (riders per hour)")
        ax.grid(True, color="#E5E5EA", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_yscale("log")
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    axes[0].yaxis.set_major_locator(FixedLocator([5, 7, 10, 15, 20, 30, 40, 60]))
    axes[0].yaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    axes[0].set_ylabel("System cost per rider ($)")
    axes[0].set_title("Provider + riders' time, per rider", fontsize=11)
    axes[1].set_ylabel("Mean trip time (min): wait + ride + walk")
    axes[1].set_title("What riders experience", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "cost_per_rider.png"))
    if wu:
        worst_user_figure(folder)
    if tf:
        tours_fleet_figure(folder)
    print("\n".join(lines))


def _worst(folder):
    p = os.path.join(folder, "worst_user.json")
    if not os.path.exists(p):
        return None
    return {r["Lambda"]: r for r in json.load(open(p))["by_lambda"]}


def worst_user_section(folder, recs):
    """Worst-off rider per service (worst_user.json, from arrival_sweep_worst_user.py)."""
    w = _worst(folder)
    if w is None:
        return []
    out = ["", "## Worst-off riders", "",
           "Day-worst trip: the longest trip (wait + ride + walk) of any rider on a test day, averaged over "
           "the 200 test days, with a 95% t interval over the 20 batches. p95 and p99 are over all test riders. "
           "The model fleet is the one ours runs; tours need is what its realized tours needed at 95%.", "",
           "| Λ | Service | Mean trip | p95 trip | p99 trip | Day-worst trip | Day-worst wait | Longest trip | "
           "Fleet (tours need) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        L = r["Lambda"]
        if L not in w:
            continue
        for s in ("ours", "od", "fr"):
            v, t = w[L]["services"][s], r["services"][s]["test"]
            need = t.get("fleet_needed_tours")
            fl = f"{t['fleet']:.0f}" + (f" ({need:.1f})" if s == "ours" and need is not None else "")
            ci = v["day_worst_trip_min_ci95"]
            out.append(f"| {L:g} | {NAMES[s].split(' (')[0]} | {v['mean_trip_min']:.1f} | {v['p95_trip_min']:.1f} | "
                       f"{v['p99_trip_min']:.1f} | {v['day_worst_trip_min']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | "
                       f"{v['day_worst_wait_min']:.1f} | {v['max_trip_min']:.1f} | {fl} |")
    out += ["", "| Λ | On-demand − ours, day-worst trip [95% CI] | Fixed routes − ours, day-worst trip [95% CI] |",
            "|---|---|---|"]
    for r in recs:
        L = r["Lambda"]
        if L in w:
            p = w[L]["paired_vs_ours_day_worst_trip_min"]
            f = lambda s: f"{p[s]['mean']:+.1f} [{p[s]['lo']:+.1f}, {p[s]['hi']:+.1f}]"
            out.append(f"| {L:g} | {f('od')} | {f('fr')} |")
    out += ["", "Negative differences mean the other service's worst-off rider fares better than ours."]
    return out


def worst_user_figure(folder):
    import matplotlib.pyplot as plt
    w = _worst(folder)
    Ls = np.array(sorted(w))
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=200)
    for s in ("ours", "od", "fr"):
        dw = np.array([w[L]["services"][s]["day_worst_trip_min"] for L in Ls])
        lo = np.array([w[L]["services"][s]["day_worst_trip_min_ci95"][0] for L in Ls])
        hi = np.array([w[L]["services"][s]["day_worst_trip_min_ci95"][1] for L in Ls])
        mean = np.array([w[L]["services"][s]["mean_trip_min"] for L in Ls])
        ax.plot(Ls, dw, marker=MARKERS[s], color=COLORS[s], lw=2, ms=6, label=f"{NAMES[s]}: day-worst")
        ax.fill_between(Ls, lo, hi, color=COLORS[s], alpha=0.15, lw=0)
        ax.plot(Ls, mean, marker=MARKERS[s], color=COLORS[s], lw=1.2, ms=4, ls="--", mfc="white",
                label=f"{NAMES[s].split(' (')[0]}: mean")
    ax.set_xscale("log")
    ax.set_xticks(Ls)
    ax.set_xticklabels([f"{x:g}" for x in Ls])
    ax.set_xlabel("Arrival rate Λ (riders per hour)")
    ax.set_ylabel("Trip time (min): wait + ride + walk")
    ax.set_title("Worst-off rider of each test day, against the mean rider", fontsize=11)
    ax.grid(True, color="#E5E5EA", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "worst_user.png"))


TF_ARMS = (("ours_model", "Ours, model fleet (the sweep)"), ("ours_same_design_tours", "Ours, same design, tour fleet"),
           ("ours_rechosen_tours", "Ours, tour fleet, re-chosen"), ("od", "Fully on-demand"), ("fr", "Fixed routes"))


def _tours(folder):
    paths = glob.glob(os.path.join(folder, "tours_fleet", "L*.json"))
    return sorted((json.load(open(p)) for p in paths), key=lambda r: r["Lambda"]) if paths else None


def tours_fleet_section(folder):
    """Ours with the fleet its validation-day tours need (arrival_sweep_tours_fleet.py)."""
    T = _tours(folder)
    if not T:
        return []
    out = ["", "## Check: our service with tour-sized fleets", "",
           "Each district gets the vehicles its validation-day tours needed (at most 5% of dispatches late), "
           "fixed before the test. 'Same design' keeps the sweep's districts and headways; 're-chosen' gives "
           "every model candidate its own tour fleet and lets validation choose again. On-demand and fixed "
           "routes are the sweep's designs on the same test batches. Every run reproduces the sweep's "
           "candidates, choice and test costs exactly.", "",
           "| Λ | Service | $/rider | Fleet | Mean trip | Day-worst trip | Day-worst wait | p99 trip |",
           "|---|---|---|---|---|---|---|---|"]
    for r in T:
        L = r["Lambda"]
        for a, name in TF_ARMS:
            t = r["arms"][a]["test"]
            c = r["arms"][a].get("chosen") or {}
            fl = f"{t['fleet']:.0f}" + (f" (k = {c['k']})" if c else "")
            out.append(f"| {L:g} | {name} | {t['S_dollars_per_h'] / L:.2f} | {fl} | {t['trip_min']:.1f} | "
                       f"{t['day_worst_trip_min']:.1f} | {t['day_worst_wait_min']:.1f} | "
                       f"{t['worst_user']['p99_trip_min']:.1f} |")
    out += ["", "| Λ | Cheapest with tour fleets | On-demand − ours (re-chosen), $/rider | Fixed routes − ours, $/rider | "
            "On-demand − ours, day-worst trip | Fixed routes − ours, day-worst trip |", "|---|---|---|---|---|---|"]
    for r in T:
        L = r["Lambda"]
        S = {a: r["arms"][a]["test"]["S_dollars_per_h"] / L for a in ("ours_rechosen_tours", "od", "fr")}
        best = {"ours_rechosen_tours": "Ours", "od": "Fully on-demand", "fr": "Fixed routes"}[min(S, key=S.get)]
        p = r["paired"]["ours_rechosen_tours"]
        c = lambda s: f"{p[s]['S_dollars_per_h']['mean'] / L:+.2f} [{p[s]['S_dollars_per_h']['lo'] / L:+.2f}, " \
                      f"{p[s]['S_dollars_per_h']['hi'] / L:+.2f}]"
        d = lambda s: f"{p[s]['day_worst_trip_min']['mean']:+.1f} [{p[s]['day_worst_trip_min']['lo']:+.1f}, " \
                      f"{p[s]['day_worst_trip_min']['hi']:+.1f}]"
        out.append(f"| {L:g} | {best} | {c('od')} | {c('fr')} | {d('od')} | {d('fr')} |")
    out += ["", "Positive differences mean the other service costs more, or its worst-off rider fares worse, than ours.",
            "", "Riders' time in minutes, kept apart from the provider's dollars (the $/rider above is only the "
            "validation score that chose each design). Provider cost = $54.13 per vehicle per hour of service, "
            "idle or not, plus $0.68 per km driven.", "",
            "| Λ | Service | Vehicles | Provider $/h | of which vehicles | km per hour | Mean wait | Mean trip | "
            "Day-worst trip |", "|---|---|---|---|---|---|---|---|---|"]
    for r in T:
        L = r["Lambda"]
        for a, name in TF_ARMS:
            if a == "ours_same_design_tours":
                continue
            t = r["arms"][a]["test"]
            out.append(f"| {L:g} | {name} | {t['fleet']:.0f} | {t['provider_dollars_per_h']:.0f} | "
                       f"{t['vehicle_dollars_per_h']:.0f} | {t['km_per_h']:.0f} | {t['wait_min']:.1f} | "
                       f"{t['trip_min']:.1f} | {t['day_worst_trip_min']:.1f} |")
    return out


def tours_fleet_figure(folder):
    import matplotlib.pyplot as plt
    T = _tours(folder)
    Ls = np.array([r["Lambda"] for r in T])
    style = {"ours_model": dict(color=COLORS["ours"], ls=":", marker="o", mfc="white", alpha=0.7),
             "ours_rechosen_tours": dict(color=COLORS["ours"], ls="-", marker="o"),
             "od": dict(color=COLORS["od"], ls="-", marker=MARKERS["od"]),
             "fr": dict(color=COLORS["fr"], ls="-", marker=MARKERS["fr"])}
    names = dict(TF_ARMS)
    # riders' time in minutes, provider cost in dollars, kept apart; the dollar
    # sum is only the validation score that chose each design
    panels = (("provider_dollars_per_h", "Provider cost ($ per hour of service)", "Vehicles + driving, total", True),
              ("trip_min", "Mean trip (min): wait + ride + walk", "Average rider", False),
              ("day_worst_trip_min", "Day-worst trip (min): wait + ride + walk", "Worst-off rider of each test day", False),
              ("fleet", "Vehicles in service", "Fleet", True))
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.4), dpi=200, sharex=True)
    axes = axes.ravel()
    for a, st in style.items():
        for ax, (key, _, _, per_L) in zip(axes, panels):
            y = np.array([r["arms"][a]["test"][key] for r in T])
            ax.plot(Ls, y, lw=2, ms=6, label=names[a], **st)
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    for ax, (key, ylab, title, logy) in zip(axes, panels):
        ax.set_ylabel(ylab)
        ax.set_title(title, fontsize=11)
        if logy:
            ax.set_yscale("log")
            ax.yaxis.set_minor_locator(NullLocator())
    axes[0].yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000]))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    axes[3].yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    axes[3].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels([f"{x:g}" for x in Ls])
        ax.grid(True, color="#E5E5EA", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes[2:]:
        ax.set_xlabel("Arrival rate Λ (riders per hour)")
    axes[1].legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(folder, "tours_fleet.png"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/arrival_sweep/full")
