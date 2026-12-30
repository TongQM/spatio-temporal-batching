"""Reproduce the exact corridor figure; no Monte Carlo or routing approximation.

Run from any directory with NumPy and Matplotlib available. Outputs are written
beside this script. Distances are km and time is hours unless labeled otherwise.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    radius, speed, fleet, batch, headway = 10.0, 40.0, 1, 4, 1.0
    duration = np.linspace(0.0, 2.0 * radius / speed, 1001)
    z = duration * speed / (2.0 * radius)
    mixed_cdf = z**batch
    partition_cdf = 0.5 * np.minimum(2.0 * z, 1.0) ** batch
    partition_cdf += 0.5 * np.maximum(2.0 * z - 1.0, 0.0) ** batch
    lam = np.linspace(0.0, 8.0, 1001)
    mean_distance = radius / 2.0
    mixed_half_length = radius * batch / (batch + 1)
    partition_half_length = radius * (0.25 + batch / (2.0 * (batch + 1)))
    od = 2.0 * lam * mean_distance / (fleet * speed)
    mixed = 2.0 * lam * mixed_half_length / (fleet * speed * batch)
    partition = 2.0 * lam * partition_half_length / (fleet * speed * batch)
    fixed = 2.0 * radius / (fleet * speed * headway)

    # Check the plotted exact laws and the independently integrated CDF means.
    assert np.all(partition_cdf >= mixed_cdf - 1e-14)
    assert np.all(partition <= mixed + 1e-14)
    assert np.all(mixed <= od + 1e-14)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    assert abs(integrate(1.0 - mixed_cdf, duration) - 0.4) < 1e-6
    assert abs(integrate(1.0 - partition_cdf, duration) - 0.325) < 1e-6
    crossings = np.array([2.0, 5.0, 80.0 / 13.0]) / headway

    colors = {"mixed": "#D55E00", "partition": "#0072B2", "od": "#777777", "fr": "#009E73"}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.5), constrained_layout=True)
    ax = axes[0]
    ax.plot(
        60 * duration,
        partition_cdf,
        color=colors["partition"],
        lw=2.2,
        label="District batches (P)",
    )
    ax.plot(60 * duration, mixed_cdf, color=colors["mixed"], lw=2.2, label="Mixed batches (M)")
    ax.set(
        xlim=(0, 30),
        ylim=(0, 1.02),
        xlabel="Closed-tour duration (minutes)",
        ylabel="Cumulative probability",
        title="A. Tour-duration distribution",
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(alpha=0.16)

    ax = axes[1]
    ax.plot(lam, od, color=colors["od"], lw=2, label="Solo on-demand (OD)")
    ax.plot(lam, mixed, color=colors["mixed"], lw=2, label="Mixed batches (M)")
    ax.plot(lam, partition, color=colors["partition"], lw=2, label="District batches (P)")
    ax.axhline(fixed, color=colors["fr"], lw=2, label="Fixed route (FR)")
    ax.axhline(1.0, color="#333333", ls="--", lw=1)
    ax.text(7.85, 1.035, "Fleet workload boundary", ha="right", va="bottom", fontsize=8)
    for crossing in crossings:
        ax.scatter(crossing, fixed, color=colors["fr"], s=21, zorder=5)
        ax.vlines(crossing, 0, fixed, color="#BBBBBB", ls=":", lw=0.9, zorder=0)
    for crossing, label, offset in zip(
        crossings, ["2", "5", "80/13"], [(-5, 8), (-4, 8), (5, -17)]
    ):
        ax.annotate(label, (crossing, fixed), xytext=offset, textcoords="offset points", fontsize=8)
    ax.set(
        xlim=(0, 8),
        ylim=(0, 2.05),
        xlabel="Arrival rate (riders/hour)",
        ylabel="Offered vehicle workload ratio",
        title="B. Workload vs. arrival rate",
    )
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.grid(alpha=0.16)
    fig.savefig(root / "corridor-distribution-workload.pdf")
    fig.savefig(root / "corridor-distribution-workload.png", dpi=200)
    print("Exact corridor checks passed: means 24 and 19.5 minutes; workload reduction 18.75%.")
    plt.close(fig)


if __name__ == "__main__":
    main()
