"""Generate vector exhibits from checked data. Run check_routes.py first."""

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from math import comb
import csv

here = Path(__file__).resolve().parent
out = here
ink = "black"
grey = "0.2"
plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "font.family": "DejaVu Serif",
        "font.size": 9.4,
        "axes.linewidth": 0.65,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "0.5",
        "xtick.color": grey,
        "ytick.color": grey,
        "lines.solid_capstyle": "round",
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def dashboard():
    f = np.load(
        here.parents[1] / "batching/partition-overlap-interactive/controlled/replicates.npz"
    )
    cases = f["cases"]
    rates = f["rates"]
    tours = f["tour"]
    Q = f["combinedQueue"]
    lam8 = np.where(rates == 8)[0][0]
    T = Q + tours[:, :, :, None] + np.array([90.0, 180.0])[None, None, :, None] / rates
    B = T[:, :, 0] - T[:, :, 1]
    with open(out / "dashboard-extract.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "d",
                "alpha",
                "global_capacity",
                "partition_capacity",
                "crossing_linear",
                "ride_saving_8",
                "queue_saving_8",
                "global_time_8",
                "partition_time_8",
                "advantage_8",
                "paired_95_halfwidth_8",
                "advantage_9.5",
            ]
        )
        for d in (4, 10, 16):
            ids = [0] + list(
                np.where((cases[:, 1] == 2) & (cases[:, 2] == d) & (cases[:, 0] > 0))[0]
            )
            assert len(ids) == 41 and np.allclose(cases[ids, 0], np.arange(41) / 40)
            for i in ids:
                b = B[:, i].mean(0)
                (j,) = np.where(b[:-1] * b[1:] < 0)[0]
                root = rates[j] - 0.25 * b[j] / (b[j + 1] - b[j])
                assert np.all(np.isfinite(f["queue"][:, i, :, lam8]))
                w.writerow(
                    [
                        d,
                        cases[i, 0],
                        *(480 / tours[:, i].mean(0)),
                        root,
                        np.subtract(*tours[:, i].mean(0)),
                        np.subtract(*Q[:, i, :, lam8].mean(0)),
                        *T[:, i, :, lam8].mean(0),
                        b[lam8],
                        2.36462425 * B[:, i, lam8].std(ddof=1) / np.sqrt(8),
                        b[30],
                    ]
                )
    # Keep the full trajectories for exact replication of all three panels in this note.
    np.savez_compressed(
        out / "dashboard-slices.npz",
        rates=rates,
        alpha=np.arange(41) / 40,
        benefit=np.stack(
            [
                B[
                    :,
                    [0]
                    + list(
                        np.where((cases[:, 1] == 2) & (cases[:, 2] == d) & (cases[:, 0] > 0))[0]
                    ),
                ].mean(0)
                for d in (4, 10, 16)
            ]
        ),
    )


if (here.parents[1] / "batching/partition-overlap-interactive/controlled/replicates.npz").exists():
    dashboard()
x = np.genfromtxt(out / "dashboard-extract.csv", names=True, delimiter=",")
f = np.load(out / "dashboard-slices.npz")
rates = f["rates"]
alpha = f["alpha"]
b = f["benefit"]
fig, ax = plt.subplots(1, 3, figsize=(8.1, 3.35), sharey=True)
fig.subplots_adjust(left=0.07, right=0.992, top=0.88, bottom=0.30, wspace=0.18)
for idx, (d, axis) in enumerate(zip([4, 10, 16], ax)):
    s = x[x["d"] == d]
    gl = s["global_capacity"]
    pl = s["partition_capacity"]
    c = s["crossing_linear"]
    axis.set(
        xlim=(0, 1), ylim=(2, 23), yticks=[2, 6, 10, 14, 18, 22], xticks=[0, 0.25, 0.5, 0.75, 1.0]
    )
    axis.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axis.set_facecolor("0.76")
    axis.fill_between(alpha, gl, pl, facecolor="white", edgecolor="0.55", hatch="////", linewidth=0)
    axis.fill_between(alpha, c, gl, color="0.90")
    axis.fill_between(alpha, 0, c, color="1.0")
    axis.plot(alpha, gl, color=ink, lw=1.15, ls="--")
    axis.plot(alpha, pl, color=ink, lw=1.1, ls="-.")
    axis.plot(alpha, c, color=ink, lw=1.95)
    axis.axhline(8, ls=":", lw=1, color="0.27")
    axis.set_title(
        ["Near", "Intermediate", "Far"][idx] + "   /   " + str(d) + " miles",
        size=10.7,
        color=ink,
        fontweight="normal",
        pad=7,
    )
    axis.annotate(
        f"{c[-1]:.2f}",
        xy=(1, c[-1]),
        xytext=(-6, [-21, 7, -12][idx]),
        textcoords="offset points",
        ha="right",
        fontsize=9.1,
        color=ink,
        weight="bold",
    )
    axis.text(0.06, 4.05, "Global service", color=ink, fontsize=8.8)
    if idx == 2:
        axis.text(0.24, 9.5, "Partitioned service", color=ink, fontsize=8.4)
    if idx == 0:
        axis.set_ylabel("Arrivals per hour", labelpad=2)
        axis.text(0.035, 20.05, "Neither stable", color=grey, fontsize=8.8)
    if idx == 1:
        axis.set_xlabel("Share of passengers drawn from the two clusters", labelpad=4)
    # The fitted boundary should predict every recorded strictly stable grid point.
    for a in range(len(alpha)):
        mask = np.isfinite(b[idx, a]) & (rates < min(gl[a], pl[a]))
        assert np.all((b[idx, a, mask] > 0) == (rates[mask] > c[a]))
handles = [
    Line2D([0], [0], color=ink, lw=2, label="Equal time"),
    Line2D([0], [0], color=ink, lw=1.15, ls="--", label="Global service capacity"),
    Line2D([0], [0], color=ink, lw=1.1, ls="-.", label="Partitioned service capacity"),
    Patch(
        facecolor="white",
        edgecolor="0.55",
        hatch="////",
        linewidth=0,
        label="Only partitioned service stable",
    ),
]
fig.legend(
    handles=handles,
    ncol=4,
    loc="lower center",
    bbox_to_anchor=(0.518, 0.005),
    frameon=False,
    fontsize=8.2,
    columnspacing=1.2,
    handlelength=2,
)
fig.savefig(out / "boundaries.pdf", bbox_inches="tight", pad_inches=0.055)
plt.close(fig)

t = np.genfromtxt(out / "selection.csv", names=True, delimiter=",")
fig, ax = plt.subplots(figsize=(7.95, 2.85))
fig.subplots_adjust(left=0.066, right=0.98, top=0.964, bottom=0.195)
ax.set(
    xlim=(0, 1), ylim=(0, 26), xticks=[0, 0.2, 0.4, 0.5, 0.6, 0.8, 1], yticks=[0, 5, 10, 15, 20, 25]
)
ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis="y", color="0.85", linewidth=0.55)
ax.set_ylabel("Round trip (miles)")
ax.set_xlabel("Share of requests served, $p$", labelpad=3)
ax.axvline(0.5, ls=":", color=grey, lw=1)
for style, name, lbl, x0, off in [
    ("--", "iid", "Random selection (iid)", 0.135, -3.4),
    ("-", "district_lottery", "District lottery", 0.145, 3.65),
    (":", "selective", "TSP-N (shortest route)", 0.065, 1.65),
]:
    col = ink
    ax.plot(t["share"], t[name], color=col, ls=style, lw=1.7)
    val = t[name][49]
    ax.text(x0, t[name][int(x0 * 100) - 1] + off, lbl, color=col, fontsize=9.8, weight="bold")
    ax.scatter(0.5, val, s=29, c="black", ec="white", lw=0.9, zorder=5)
    ax.annotate(
        f"{val:.2f}",
        (0.5, val),
        xytext=(5, 9 if name == "district_lottery" else 4 if name == "selective" else -12),
        textcoords="offset points",
        color=col,
        size=9.2,
        weight="bold",
    )
fig.savefig(out / "selection.pdf", bbox_inches="tight", pad_inches=0.06)
plt.close(fig)
