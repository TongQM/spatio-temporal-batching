"""Paired decomposition of existing simulations; no new sampling or queue model."""

from pathlib import Path
import json
import numpy as np
from scipy.stats import t
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
A = np.load(ROOT / "replicates.npz")
D = json.loads((ROOT / "data.json").read_text())
widths = A["widths"]
gaps = A["distances"]
rates = A["rates"]
lengths = A["lengths"]
benefit = A["benefit"]
extra = A["incremental"]
ride_gain = lengths[:, :, :, 0] - lengths[:, :, :, 1]  # minutes, since speed=30 mph
ride = ride_gain - ride_gain[:, -1, 0, None, None]
queue = extra - ride[:, :, :, None]
assert np.nanmax(abs(ride[:, :, :, None] + queue - extra)) < 1e-10
assert np.max(abs(ride[:, -1])) == 0
assert np.nanmax(abs(queue[:, -1])) == 0
crit = t.ppf(0.975, len(lengths) - 1)


def stats(a):
    return a.mean(0), crit * a.std(0, ddof=1) / np.sqrt(a.shape[0])


rm, rc = stats(ride)
qm, qc = stats(queue)
im, ic = stats(extra)


def clean(x, n=4):
    if isinstance(x, np.ndarray):
        return clean(x.tolist(), n)
    if isinstance(x, list):
        return [clean(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), n) if np.isfinite(x) else None
    return x


out = {
    "ride_extra": clean(rm),
    "ride_extra_ci": clean(rc),
    "queue_extra": clean(qm),
    "queue_extra_ci": clean(qc),
    "formation_extra": 0,
    "identity_max_error": float(np.nanmax(abs(ride[:, :, :, None] + queue - extra))),
}
(ROOT / "decomposition.json").write_text(json.dumps(out, separators=(",", ":")))
selected = []
for width, dist, rate in [
    (2, 4, 10),
    (2, 10, 5),
    (2, 10, 10),
    (2, 16, 10),
    (2, 12, 10),
    (8, 12, 10),
    (12, 12, 10),
    (20, 12, 10),
    (32, 12, 10),
]:
    w = list(widths).index(width)
    d = list(gaps).index(dist)
    r = list(rates).index(rate)
    selected.append(
        {
            "D": width,
            "d": dist,
            "lambda": rate,
            "ride_extra": rm[w, d],
            "ride_ci": rc[w, d],
            "queue_extra": qm[w, d, r],
            "queue_ci": qc[w, d, r],
            "total_extra": im[w, d, r],
            "total_ci": ic[w, d, r],
            "queue_gain_current": float(
                (benefit[:, w, d, r] - ride_gain[:, w, d] + 90 / rate).mean()
            ),
            "queue_gain_uniform": float(
                (benefit[:, -1, 0, r] - ride_gain[:, -1, 0] + 90 / rate).mean()
            ),
        }
    )
coverage = {}
cap = np.array(D["capacity"])
capU = cap[-1, 0]
for rate in [5, 10, 11.5, 12, 18.5]:
    r = list(rates).index(rate)
    stable = (rate < cap[:, :, 0]) & (rate < cap[:, :, 1]) & (rate < capU.min())
    estimated = np.isfinite(im[:, :, r])
    unknown = stable & ~estimated
    coverage[str(rate)] = {
        "all_four_stable": int(stable.sum()),
        "estimated": int(estimated.sum()),
        "stable_but_unestimated": int(unknown.sum()),
    }
result = {
    "selected": selected,
    "coverage": coverage,
    "identity_max_error": out["identity_max_error"],
}
(ROOT / "decomposition-checks.json").write_text(json.dumps(result, indent=2))

plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
norm = TwoSlopeNorm(vmin=-15, vcenter=0, vmax=15)
fig, axes = plt.subplots(2, 3, figsize=(14, 8.6), sharex=True, sharey=True, layout="constrained")
for row, rate in enumerate([5, 10]):
    r = list(rates).index(rate)
    for col, (field, ci, title) in enumerate(
        [
            (rm, rc, "Extra ride-time saving"),
            (qm[:, :, r], qc[:, :, r], "Extra vehicle-queue saving"),
            (im[:, :, r], ic[:, :, r], "Extra total-time saving"),
        ]
    ):
        ax = axes[row, col]
        ax.set_facecolor("#dddfe3")
        mesh = ax.pcolormesh(
            gaps, widths, field, cmap="RdBu", norm=norm, shading="nearest", rasterized=True
        )
        mask = np.isfinite(field) & (abs(field) > 1e-9)
        if np.any(field[mask] < 0) and np.any(field[mask] > 0):
            ax.contour(
                gaps,
                widths,
                np.ma.masked_where(~mask, field),
                levels=[0],
                colors=["#262626"],
                linewidths=1,
            )
        undecided = mask & (abs(field) <= ci)
        yy, xx = np.where(undecided)
        ax.scatter(gaps[xx], widths[yy], s=3, c="#555555", alpha=0.5)
        if col:  # distinguish undefined steady-state contrast from unsimulated stable cells
            stable = (rate < cap[:, :, 0]) & (rate < cap[:, :, 1]) & (rate < capU.min())
            missing = stable & ~np.isfinite(field)
            if missing.any():
                ax.contourf(
                    gaps,
                    widths,
                    missing.astype(float),
                    levels=[0.5, 1.5],
                    colors=["#fff4c7"],
                    hatches=["..."],
                )
        ax.set_title(f"{title}\n" + r"$\lambda$" + f" = {rate} passengers/hour")
        ax.set_xticks([2, 6, 10, 14, 18])
        ax.set_yticks([2, 12, 24, 36, 48, 56])
        if row == 1:
            ax.set_xlabel("Generating-center separation d (miles)")
        if col == 0:
            ax.set_ylabel("Demand scale D (unclipped diagonal, miles)")
fig.suptitle(
    "Clustering changes partition advantage through two separate channels\nFixed geographic boundary x = 0; same 4 shared vehicles and batch size 4",
    fontsize=15,
)
fig.colorbar(
    mesh,
    ax=axes,
    location="right",
    label="Extra saving versus uniform (min/passenger); blue = positive",
    extend="both",
    shrink=0.82,
)
fig.supxlabel(
    "Formation-wait contrast = 0. Gray: no finite steady-state contrast. Dots: pointwise 95% CI includes zero.\nWhite near zero is an estimated small effect, not missing data.",
    fontsize=10,
)
for ext in ["png", "pdf"]:
    fig.savefig(ROOT / f"decomposition-geometry.{ext}", dpi=180)
plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
w = 0
for ax, rate in zip(axes, [5, 10, 11.5]):
    r = list(rates).index(rate)
    for y, ci, label, color in [
        (rm[w], rc[w], "Ride", "#2678a8"),
        (qm[w, :, r], qc[w, :, r], "Vehicle queue", "#cf762c"),
        (im[w, :, r], ic[w, :, r], "Total", "#292929"),
    ]:
        ax.plot(gaps, y, label=label, color=color, lw=2)
        ax.fill_between(gaps, y - ci, y + ci, color=color, alpha=0.13)
    ax.axhline(0, color="#777777", lw=0.7)
    ax.set_title(r"$\lambda$" + f" = {rate}/hour")
    ax.set_xlabel("Center separation d (miles)")
    ax.set_xticks([2, 6, 10, 14, 18])
axes[0].set_ylabel("Extra partition saving vs uniform (min/person)")
axes[0].legend(frameon=False)
fig.suptitle(
    "Compact clusters (D = 2): geometry is fixed as load changes; queue sensitivity is not",
    fontsize=14,
)
for ext in ["png", "pdf"]:
    fig.savefig(ROOT / f"decomposition-slices.{ext}", dpi=180)
plt.close(fig)
print(json.dumps(result, indent=2))
