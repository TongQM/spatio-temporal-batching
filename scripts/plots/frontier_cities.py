#!/usr/bin/env python3
"""The user/provider frontier, one panel per city.

x = provider cost (log), y = user wait. Log x because the modes span an order of
magnitude -- Multi-FR near 20 against OD near 200 -- and on a linear axis every
door-to-door mode collapses into one clump at the left while OD sets the scale.

COLOUR CARRIES THE FAMILY, SHAPE CARRIES THE MEMBER. A scatter compares every
pair of series at once, not just neighbours in a legend, and on that all-pairs
test the categorical palette clears its floors at four slots, not seven: adding a
fifth drops the worst normal-vision pair to 12.9 (floor 15) and the worst CVD
pair to 3.2 (target 8). Seven differently-coloured dots would be seven colours a
reader cannot reliably separate. So the four families the argument already uses
get the four validated hues, and the two members inside a family are told apart
by marker shape -- which also means identity never rests on colour alone.

Usage:
  python scripts/plots/frontier_cities.py [--root DIR] [--out-dir DIR]
"""
import argparse
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

CITIES = [("pittsburgh", "Pittsburgh"), ("chicago", "Chicago"),
          ("la", "Los Angeles"), ("manhattan", "Manhattan")]

# Validated all-pairs on the light surface (blue / orange / aqua / violet):
# worst CVD dE 8.9, worst normal-vision dE 19.0, both clear.
FAMILY = {
    "joint":     "#2a78d6",
    "one_sided": "#eb6834",
    "corner":    "#4a3aa7",
    "other":     "#1baf7a",
}
INK        = "#0b0b0b"
INK_MUTED  = "#52514e"
GRID       = "#e3e2df"
SURFACE    = "#fcfcfb"

# display name -> (family, marker, label)
STYLE = {
    "Joint-Nom":               ("joint",     "o", "Joint-Nom"),
    "Joint-DRO":               ("joint",     "s", "Joint-DRO"),
    "Spatial-only (Carlsson)": ("one_sided", "^", "Spatial-only"),
    "Temporal-only (Liu)":     ("one_sided", "v", "Temporal-only"),
    "Multi-FR (Jacquillat)":   ("corner",    "D", "Multi-FR"),
    "OD":                      ("corner",    "P", "Fully on-demand"),
    "VCC":                     ("other",     "X", "VCC"),
}
ORDER = ["Multi-FR (Jacquillat)", "Spatial-only (Carlsson)", "Temporal-only (Liu)",
         "Joint-Nom", "Joint-DRO", "VCC", "OD"]


def load(root, city):
    """One record per (service, regime cell). Infeasible rows are dropped."""
    out, dropped = [], 0
    pattern = os.path.join(root, city, "**", "setting_*.json")
    for path in sorted(glob.glob(pattern, recursive=True)):
        try:
            row = (json.load(open(path)) or {}).get("row") or {}
        except (json.JSONDecodeError, OSError):
            continue
        if not row:
            continue
        if row.get("capacity_infeasible"):
            # Not a service anyone could run: the screen rejected every combo.
            dropped += 1
            continue
        # Nor is a design the method failed to produce. FRDetour returns a
        # route-less ServiceDesign when Benders finds nothing, and evaluating
        # that gives zero fleet, zero travel and zero wait -- which plots as a
        # point at the origin, dominating every real design on the frontier.
        no_fleet = not (row.get("Raw fleet") or 0)
        no_travel = abs(row.get("Total travel") or 0.0) < 1e-12
        if row.get("design_failed") or (no_fleet and no_travel):
            dropped += 1
            continue
        if row.get("baseline") not in STYLE:
            continue
        out.append(row)
    return out, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/baseline_clouds/cities_v3")
    ap.add_argument("--out-dir", default="results/figures")
    ap.add_argument("--no-fleet-cost", action="store_true",
                    help=("Plot travel only, dropping the fleet_cost_rate term. "
                          "The fleet a method OWNS is not derived the same way "
                          "across methods -- Joint and Spatial-only size it from "
                          "the return-time constraint, while VCC, OD and "
                          "Temporal-only take it from a grid or an LP cap -- so "
                          "the fleet term can carry a method's provisioning "
                          "convention as much as its cost. This view removes "
                          "that term entirely."))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    data, drops = {}, 0
    for key, _ in CITIES:
        rows, d = load(args.root, key)
        data[key] = rows
        drops += d
    if not any(data.values()):
        sys.exit(f"no rows under {args.root}")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.0), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)

    # Explicit x limits with a multiplicative margin. Matplotlib's automatic
    # margins are computed in data units, which on a log axis leaves almost no
    # room at the low end -- Multi-FR sits at the far left of every panel and its
    # marker was being cut by the spine.
    def xcost(r):
        return r["Total travel"] if args.no_fleet_cost else r["Provider cost"]

    xs = [xcost(r) for rows in data.values() for r in rows if xcost(r) > 0]
    xlo, xhi = min(xs) / 1.45, max(xs) * 1.35

    # Marker area scales with Lambda so the demand regime is readable without a
    # third axis; the mapping is stated in the caption rather than a size legend,
    # which would cost more space than it returns.
    lam_size = {25.0: 34, 50.0: 62, 100.0: 104}

    for ax, (key, title) in zip(axes.ravel(), CITIES):
        ax.set_facecolor(SURFACE)
        ax.set_xscale("log")
        # Symlog on the wait axis. The data spans 0 to 1.51 h with six exact
        # zeros, so a plain log axis is unavailable; linear puts 85% of the
        # points -- every door-to-door mode, which is what the paper compares --
        # into the bottom fifth of the panel while Multi-FR's 1.5 h sets the
        # scale. linthresh 0.05 keeps the near-zero region linear and honest and
        # opens up the 0.05-0.5 h band where the comparison actually happens.
        ax.set_yscale("symlog", linthresh=0.05, linscale=0.45)
        ax.set_yticks([0, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5])
        ax.get_yaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylim(-0.004, 2.2)
        ax.set_xlim(xlo, xhi)
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xticks([t for t in (5, 10, 20, 50, 100, 200, 500, 1000)
                       if xlo <= t <= xhi])
        ax.grid(True, which="major", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)

        for name in ORDER:
            pts = [r for r in data[key] if r.get("baseline") == name]
            if not pts:
                continue
            fam, marker, _ = STYLE[name]
            ax.scatter([xcost(r) for r in pts],
                       [r["Wait (h)"] for r in pts],
                       s=[lam_size.get(r["Lambda"], 60) for r in pts],
                       marker=marker, c=FAMILY[fam],
                       # A 2px surface ring keeps overlapping marks separable.
                       edgecolors=SURFACE, linewidths=1.2,
                       alpha=0.92, zorder=3)
        ax.set_title(title, fontsize=11, color=INK, loc="left", pad=6)
        ax.tick_params(colors=INK_MUTED, labelsize=9)

    xlabel = ("provider cost  (travel only, log scale)" if args.no_fleet_cost
              else "provider cost  (travel + fleet, log scale)")
    for ax in axes[1, :]:
        ax.set_xlabel(xlabel, fontsize=10, color=INK_MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("user wait  (hours)", fontsize=10, color=INK_MUTED)

    handles = [Line2D([], [], marker=STYLE[n][1], color="none",
                      markerfacecolor=FAMILY[STYLE[n][0]],
                      markeredgecolor=SURFACE, markeredgewidth=1.0,
                      markersize=8, label=STYLE[n][2])
               for n in ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False,
               fontsize=9.5, labelcolor=INK, handletextpad=0.4,
               columnspacing=1.3, bbox_to_anchor=(0.5, -0.005))

    fig.suptitle("Where each service sits on the cost plane",
                 fontsize=13, color=INK, x=0.065, ha="left", y=0.985)
    fig.text(0.065, 0.945,
             ("Provider cost is vehicle-km per hour, with no charge for fleet size. "
              if args.no_fleet_cost else "")
             + "Marker size grows with demand rate Λ ∈ {25, 50, 100}. "
             "Each point is one design at one regime.",
             fontsize=9.5, color=INK_MUTED, ha="left")
    fig.tight_layout(rect=[0, 0.05, 1, 0.93])

    stem = "frontier_cities_travel" if args.no_fleet_cost else "frontier_cities"
    for ext in ("pdf", "png"):
        path = os.path.join(args.out_dir, f"{stem}.{ext}")
        fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
        print(f"wrote {path}")
    if drops:
        print(f"({drops} capacity-infeasible rows excluded)")


if __name__ == "__main__":
    main()
