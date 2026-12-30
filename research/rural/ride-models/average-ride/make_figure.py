from ride_kernel import ROOT, rectangles
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

z = np.genfromtxt(ROOT / "rectangles_nn.csv", names=True, delimiter=",")
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#a3aab3",
        "xtick.color": "#364456",
        "ytick.color": "#364456",
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(figsize=(7.0, 2.58))
fig.subplots_adjust(left=0.089, bottom=0.23, right=0.86, top=0.93)
xx = np.linspace(0, 1, 101)
for d, c in zip([17, 15, 11, 7, 3], ["#762a63", "#a5503c", "#405373", "#166a87", "#00826f"]):
    m = z[z["separation"] == d]
    ys = [rectangles(a, d) for a in xx]
    ax.plot(xx, ys, c=c, lw=1.45)
    ax.scatter(
        m["alpha"], m["independent_mean_min"], facecolor="white", s=19, edgecolor=c, lw=1, zorder=3
    )
    ax.text(1.014, ys[-1], f"{d} mi", va="center", color=c, fontsize=8.5)
ax.set_xlim(-0.01, 1.015)
ax.set_ylim(21.8, 41)
ax.set_yticks([24, 28, 32, 36, 40])
ax.set_xticks(np.arange(0, 1.01, 0.2))
ax.grid(axis="y", color="#e0e2e7", lw=0.55)
ax.set_axisbelow(True)
ax.set_ylabel("Mean ride (min)")
ax.set_xlabel("Share drawn from the two squares")
ax.plot([], [], color="#304052", lw=1.45, label="Approximation")
ax.scatter([], [], s=18, facecolor="white", edgecolor="#304052", label="Independent simulation")
ax.legend(frameon=False, loc="lower left", fontsize=8.5)
fig.savefig(ROOT / "ride-accuracy.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig(ROOT / "ride-accuracy.png", dpi=200, bbox_inches="tight", pad_inches=0.03)
