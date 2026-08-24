#!/usr/bin/env python3
"""The introduction's key figure: HCT service modes on the user/provider plane.

Reads results/hct_service_modes/hct_modes_*.json (written by
scripts/experiments/hct_service_modes.py) and draws one point per service mode,
annotated with fleet size. Writes PDF for the manuscript and PNG for review.

Usage:
  python scripts/plots/hct_intro_figure.py [--input FILE] [--out-dir DIR]
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Colour by family so the frontier reads at a glance.
STYLE = {
    "Incumbent fixed route":       dict(c="#b2182b", m="s", z=5),
    "Optimized fixed route":       dict(c="#ef8a62", m="s", z=4),
    "Fixed route with detour":     dict(c="#fddbc7", m="s", z=3),
    "Space-only districting":      dict(c="#92c5de", m="^", z=3),
    "Virtual checkpoints":         dict(c="#4393c3", m="^", z=3),
    "Fully on-demand":             dict(c="#2166ac", m="o", z=4),
    "Joint, DRO":                  dict(c="#1a9850", m="*", z=6),
    "Joint (districts + interval)": dict(c="#66bd63", m="*", z=6),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=None)
    ap.add_argument("--out-dir", default="figures")
    args = ap.parse_args()

    path = args.input or sorted(glob.glob("results/hct_service_modes/hct_modes_*.json"))[-1]
    data = json.load(open(path))
    rows = [r for r in data["rows"] if "error" not in r and r.get("user_min") is not None]
    if not rows:
        sys.exit(f"no usable rows in {path}")

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for r in sorted(rows, key=lambda x: -x["user_min"]):
        st = STYLE.get(r["mode"], dict(c="0.5", m="o", z=2))
        ax.scatter(r["provider_kmph"], r["user_min"],
                   s=260 if st["m"] == "*" else 110,
                   c=st["c"], marker=st["m"], zorder=st["z"],
                   edgecolors="black", linewidths=0.7,
                   label=f"{r['mode']}  (fleet {r.get('fleet')})")

    ax.set_yscale("log")
    ax.set_xlabel("Provider cost  (amortized vehicle-km supplied per hour)")
    ax.set_ylabel("User cost  (mean walk + wait + in-vehicle, minutes, log scale)")
    lam = data.get("arrival_rate")
    ax.set_title(f"Heritage Community Transportation, $\\Lambda$ = {lam:g} users/hour",
                 fontsize=11)
    ax.grid(alpha=0.25, which="both", linewidth=0.5)
    ax.legend(fontsize=7.5, loc="upper right", framealpha=0.95)

    # Direction-of-improvement cue: down and to the left is better on both axes.
    ax.annotate("better", xy=(0.06, 0.10), xytext=(0.24, 0.28),
                xycoords="axes fraction", textcoords="axes fraction",
                fontsize=9, color="0.35",
                arrowprops=dict(arrowstyle="->", color="0.35", lw=1.2))

    fig.tight_layout()
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.join(args.out_dir, "hct_service_modes_plane")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=200)
    print(f"source: {path}")
    print(f"wrote  {stem}.pdf")
    print(f"wrote  {stem}.png")


if __name__ == "__main__":
    main()
