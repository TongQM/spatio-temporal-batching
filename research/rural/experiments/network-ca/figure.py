from continuous import *
from cpp import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, ScalarFormatter
from matplotlib.collections import LineCollection
import csv

pos = np.array([[i, j] for i in range(3) for j in range(3)])
d = abs(pos[:, None, :] - pos[None, :, :]).sum(2)
edges = np.array([(i, j) for i, j in combinations(range(9), 2) if d[i, j] == 1])
L = np.ones(len(edges))
cuts = np.c_[np.zeros(255), incidence(8)[1:]]
flips = balanced_signs(edges, cuts, L)
cp = postman(edges, L)
assert cp == 16
bs = np.unique(np.r_[np.arange(1, 257), np.rint(np.geomspace(257, 10000, 45)).astype(int)])
a = cuts[:, edges[:, 0]]
c = cuts[:, edges[:, 1]]
x0 = ((a * c + abs(a - c) * flips) @ L) / L.sum()
x1 = ((a * c + abs(a - c) * (1 - flips)) @ L) / L.sum()
rows = []
for b in bs:
    hit = np.zeros_like(x0)
    same = np.isclose(x0, x1)
    hit[same] = 1.0 - (1.0 - x0[same]) ** b
    z = x1[~same]
    x = x0[~same]
    hit[~same] = 1.0 - ((1.0 - x) ** (b + 1) - (1.0 - z) ** (b + 1)) / ((z - x) * (b + 1))
    res = linprog(-hit, A_ub=abs(a - c).T, b_ub=L, method="highs")
    assert res.success
    rows.append((b, -2 * res.fun, cp - 24 * gap_fraction(1.0 / 12, b), cp))
with (ROOT / "grid_bounds.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["batch", "cut_lb", "cpp_gap_lb", "cpp"])
    w.writerows(rows)
b, cut, gap, cp = np.array(rows).T
print("Crossover first", b[gap > cut][0])
for i in (1, 2, 4, 8, 16, 32, 64, 128, 256, 10000):
    print(rows[list(bs).index(i)])
fig = plt.figure(figsize=(8, 3.08))
ax = fig.add_axes([0.091, 0.195, 0.88, 0.754])
ax.spines[["right", "top"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#8c969f")
ax.tick_params(axis="both", length=3, color="#798388", labelsize=9)
ax.set_xscale("log")
ax.set_xlim(1, 10000)
ax.set_ylim(-0.4, 17.4)
ax.xaxis.set_major_locator(FixedLocator([1, 4, 10, 40, 100, 400, 1000, 4000, 10000]))
ax.xaxis.set_major_formatter(ScalarFormatter())
ax.minorticks_off()
ax.set_yticks([0, 4, 8, 12, 16])
ax.grid(axis="y", color="#e1e6ea", zorder=0)
ax.set_ylabel("Tour length", fontsize=10)
ax.set_xlabel("Riders per batch (log scale)", fontsize=10)
ax.plot(b, cp, "--", c="#29394c", lw=1.5)
ax.plot(b, cut, c="#126d88", lw=2.3)
ax.plot(b, gap, c="#c45525", lw=2.3)
ax.text(1.18, 16.38, "Full coverage   16", color="#29394c", fontsize=9, weight="bold")
ax.text(9, 10.6, "Cut lower bound", color="#126d88", fontsize=9, weight="bold")
ax.text(140, 4.2, "CPP minus gap allowance", color="#c45525", fontsize=9, weight="bold", rotation=0)
ax.annotate(
    "", xy=(75, 6.68), xytext=(136, 4.78), arrowprops=dict(arrowstyle="-", color="#c45525", lw=0.9)
)
ax.errorbar(
    [4],
    [7.042257970325391],
    yerr=2 / 24,
    fmt="o",
    markersize=5.5,
    color="#1b2638",
    capsize=3,
    elinewidth=1.3,
    markeredgecolor="white",
    markeredgewidth=0.6,
    zorder=5,
)
ax.annotate(
    "4 riders\n6.96–7.13",
    xy=(4, 7.04),
    xytext=(4.5, 2.1),
    arrowprops=dict(arrowstyle="-", color="#1b2638"),
    fontsize=8.5,
    color="#1b2638",
)
ax.text(300, 8.55, "Cut ceiling   10", color="#126d88", fontsize=9)
ax2 = fig.add_axes([0.157, 0.605, 0.109, 0.246])
ax2.set_aspect("equal")
ax2.add_collection(LineCollection(pos[edges], color="#596977", lw=1.65))
ax2.set_xlim(-0.13, 2.13)
ax2.set_ylim(-0.13, 2.13)
ax2.axis("off")
ax2.scatter([0], [0], s=27, marker="s", color="#1b2638")
fig.savefig(ROOT / "bounds.pdf")
fig.savefig(ROOT / "bounds.png", dpi=180)
