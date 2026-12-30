#!/usr/bin/env python3
"""Tables and figure for the map-resolution experiment (results/map_resolution/<run>/L*.json).

Usage: python scripts/experiments/map_resolution_report.py results/map_resolution/main
Writes report.md and map_resolution.png into that folder.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy.stats import t as tdist

MAPS = ("coarse", "fine")
RULES = ("even", "carlsson", "ours")
FLEET_RULES = ("model", "tours")
FLEET_NAME = {"model": "fleet chosen by the model (the sweep's rule)",
              "tours": "fleet the validation-day tours needed (check)"}
RULE_NAME = {"one": "One district", "even": "Even", "carlsson": "Carlsson", "ours": "Ours"}
MAP_NAME = {"coarse": "block groups", "fine": "census blocks"}
COLORS = {"one": "#6E6E73", "even": "#FF8D28", "carlsson": "#8E44AD", "ours": "#0088FF"}
MARKERS = {"one": "s", "even": "^", "carlsson": "D", "ours": "o"}


def load(folder):
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(folder, "L*.json"))]
    return sorted(recs, key=lambda r: r["Lambda"])


def arm(m, rule, pol):
    return f"{m}|{rule}|{'-' if rule == 'one' else pol}"


def per_rider(r, fr, a):
    return r["arms"][fr][a]["test"]["S_dollars_per_h"] / r["Lambda"]


def diff(r, fr, a, b):
    """Batch-paired a - b in $/rider with a 95% t interval."""
    x = np.array(r["test_batch_S_dollars"][fr][a]) - np.array(r["test_batch_S_dollars"][fr][b])
    x = x / r["Lambda"]
    n = len(x)
    se = x.std(ddof=1) / np.sqrt(n)
    q = tdist.ppf(0.975, n - 1)
    return float(x.mean()), float(x.mean() - q * se), float(x.mean() + q * se)


def fmt_diff(d):
    m, lo, hi = d
    return f"{m:+.2f} [{lo:+.2f}, {hi:+.2f}]" + ("" if lo <= 0 <= hi else "*")


def best_partitioned(r, fr, m):
    arms = [arm(m, rule, pol) for rule in RULES for pol in ("C", "D") if arm(m, rule, pol) in r["arms"][fr]]
    return min(arms, key=lambda a: per_rider(r, fr, a))


def tables(recs, fr):
    out = [f"# Fleet rule: {FLEET_NAME[fr]}", ""]
    for m in MAPS:
        out += [f"## Designed on {MAP_NAME[m]}: cost per rider ($), (k) districts", "",
                "| Λ | One district | Even C | Even D | Carlsson C | Carlsson D | Ours C | Ours D |",
                "|---|---|---|---|---|---|---|---|"]
        for r in recs:
            cols = [arm(m, "one", "-")] + [arm(m, rule, pol) for rule in RULES for pol in ("C", "D")]
            vals = {a: per_rider(r, fr, a) for a in cols if a in r["arms"][fr]}
            best = min(vals, key=vals.get)
            cells = []
            for a in cols:
                if a not in vals:
                    cells.append("–")
                    continue
                s = f"{vals[a]:.2f} ({r['arms'][fr][a]['chosen']['k']})"
                cells.append(f"**{s}**" if a == best else s)
            out.append(f"| {r['Lambda']:g} | " + " | ".join(cells) + " |")
        out.append("")

    out += ["## Does per-district timing help? C − D ($/rider; positive: per-district headways are cheaper)", "",
            "| Λ | " + " | ".join(f"{RULE_NAME[rule]}, {MAP_NAME[m]}" for rule in RULES for m in MAPS) + " |",
            "|---|" + "---|" * (len(RULES) * len(MAPS))]
    for r in recs:
        out.append(f"| {r['Lambda']:g} | " + " | ".join(
            fmt_diff(diff(r, fr, arm(m, rule, "C"), arm(m, rule, "D"))) for rule in RULES for m in MAPS) + " |")
    out.append("")

    for pol in ("D", "C"):
        out += [f"## Partition rules against ours, timing {pol} ($/rider; positive: ours is cheaper)", "",
                "| Λ | Even − ours, block groups | Even − ours, census blocks | Carlsson − ours, block groups | "
                "Carlsson − ours, census blocks |", "|---|---|---|---|---|"]
        for r in recs:
            out.append(f"| {r['Lambda']:g} | " + " | ".join(
                fmt_diff(diff(r, fr, arm(m, rule, pol), arm(m, "ours", pol)))
                for rule in ("even", "carlsson") for m in MAPS) + " |")
        out.append("")

    out += ["## Map: block groups − census blocks ($/rider; positive: the census-block design is cheaper)", "",
            "| Λ | One district | " + " | ".join(f"{RULE_NAME[rule]} {pol}" for rule in RULES for pol in ("C", "D"))
            + " |", "|---|---|" + "---|" * (len(RULES) * 2)]
    for r in recs:
        cells = [fmt_diff(diff(r, fr, arm("coarse", "one", "-"), arm("fine", "one", "-")))]
        cells += [fmt_diff(diff(r, fr, arm("coarse", rule, pol), arm("fine", rule, pol)))
                  for rule in RULES for pol in ("C", "D")]
        out.append(f"| {r['Lambda']:g} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["## Do districts pay? One district − the best partitioned arm ($/rider; positive: districts are cheaper)",
            "", "| Λ | Block groups: best arm | One − best | Census blocks: best arm | One − best |",
            "|---|---|---|---|---|"]
    for r in recs:
        cells = []
        for m in MAPS:
            b = best_partitioned(r, fr, m)
            _, rule, pol = b.split("|")
            cells += [f"{RULE_NAME[rule]} {pol} (k = {r['arms'][fr][b]['chosen']['k']})",
                      fmt_diff(diff(r, fr, arm(m, "one", "-"), b))]
        out.append(f"| {r['Lambda']:g} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["## Settings chosen on validation days", "",
            "| Λ | Arm | k | Fleet | Tours need | Headways (min) | Wait | Ride | $/rider |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        for m in MAPS:
            for rule in ("one",) + RULES:
                for pol in (("D",) if rule == "one" else ("C", "D")):
                    a = arm(m, rule, pol)
                    if a not in r["arms"][fr]:
                        continue
                    c, t = r["arms"][fr][a]["chosen"], r["arms"][fr][a]["test"]
                    hw = sorted(round(60 * x) for x in c["c_h"])
                    hw_s = f"{hw[0]}" if hw[0] == hw[-1] else f"{hw[0]}–{hw[-1]}"
                    need = t.get("fleet_needed_tours")
                    out.append(f"| {r['Lambda']:g} | {MAP_NAME[m]}, {RULE_NAME[rule]}"
                               f"{'' if rule == 'one' else ' ' + pol} | {c['k']} | {t['fleet']:.0f} | "
                               f"{need if need is not None else '–'} | {hw_s} | {t['wait_min']:.1f} | "
                               f"{t['ride_min']:.1f} | {per_rider(r, fr, a):.2f} |")
    out.append("")
    return out


def figure(recs, path, l_min=20):
    """Row per fleet rule.  Left: cost per rider at every rate.  Middle and right:
    paired differences from l_min up, where districts can pay; below it one
    district wins and the differences are steps of whole vehicles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    Ls = np.array([r["Lambda"] for r in recs])
    hi = [r for r in recs if r["Lambda"] >= l_min]
    Lh = np.array([r["Lambda"] for r in hi])
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.4), dpi=180)
    for row, fr in enumerate(FLEET_RULES):
        ax = axes[row, 0]
        for rule in ("one",) + RULES:
            for m, ls in (("fine", "-"), ("coarse", "--")):
                y = np.array([per_rider(r, fr, arm(m, rule, "D")) for r in recs])
                ax.plot(Ls, y, ls=ls, marker=MARKERS[rule], color=COLORS[rule], lw=1.8, ms=5)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([5, 7, 10, 15, 20, 30, 40, 60, 100, 150]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
        ax.set_ylabel("System cost per rider ($)")
        ax.set_title(f"Cost per rider, a headway per district (D)\n{FLEET_NAME[fr]}", fontsize=10)
        ax.ticks_at = Ls
        for col, kind in ((1, "timing"), (2, "rule")):
            ax = axes[row, col]
            ax.axhline(0, color="#AEAEB2", lw=1)
            rules = RULES if kind == "timing" else ("even", "carlsson")
            for rule in rules:
                for m, ls in (("fine", "-"), ("coarse", "--")):
                    if kind == "timing":
                        d = np.array([diff(r, fr, arm(m, rule, "C"), arm(m, rule, "D")) for r in hi])
                    else:
                        d = np.array([diff(r, fr, arm(m, rule, "D"), arm(m, "ours", "D")) for r in hi])
                    ax.plot(Lh, d[:, 0], ls=ls, marker=MARKERS[rule], color=COLORS[rule], lw=1.8, ms=5)
                    ax.fill_between(Lh, d[:, 1], d[:, 2], color=COLORS[rule], alpha=0.12, lw=0)
            if kind == "timing":
                ax.set_title(f"Gain from a headway per district (C − D), Λ ≥ {l_min}\n{FLEET_NAME[fr]}",
                             fontsize=10)
                ax.set_ylabel("$ per rider (above 0: a headway per district is cheaper)")
            else:
                ax.set_title(f"Even and Carlsson minus ours, timing D, Λ ≥ {l_min}\n{FLEET_NAME[fr]}",
                             fontsize=10)
                ax.set_ylabel("$ per rider (above 0: ours is cheaper)")
            ax.ticks_at = Lh
    for ax in axes.ravel():
        ax.set_xscale("log")
        ax.set_xticks(ax.ticks_at)
        ax.set_xticklabels([f"{x:g}" for x in ax.ticks_at])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Arrival rate Λ (riders per hour)")
        ax.grid(True, color="#E5E5EA", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], color=COLORS[r], marker=MARKERS[r], lw=1.8, label=RULE_NAME[r])
               for r in ("one",) + RULES]
    handles += [Line2D([], [], color="#3A3A3C", ls="-", lw=1.8, label="designed on census blocks"),
                Line2D([], [], color="#3A3A3C", ls="--", lw=1.8, label="designed on block groups")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)


def main(folder):
    recs = load(folder)
    out = ["# Map resolution × partition rule × dispatch timing", "",
           "System cost per rider ($) on test days: $54.1 × vehicles + $0.68 × km + $19.60 × rider-hours, "
           "divided by riders. Riders are drawn from census blocks for every design. C: one common headway; "
           "D: a headway per district. (k) is the number of districts chosen on validation days. Differences "
           "are paired by test batch (20 batches of 10 days), 95% t intervals; * marks an interval that "
           "excludes zero.", ""]
    for fr in FLEET_RULES:
        out += tables(recs, fr)
    with open(os.path.join(folder, "report.md"), "w") as fh:
        fh.write("\n".join(out) + "\n")
    figure(recs, os.path.join(folder, "map_resolution.png"))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/map_resolution/main")
