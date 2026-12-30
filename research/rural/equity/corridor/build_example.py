"""Exact finite-batch routing example; all approximations are parameter-free.

Run with the project's optimization Python environment. Uses NumPy, SciPy,
Matplotlib. Closed tours on a ray start and finish at zero. No real county data.
"""

from pathlib import Path
import csv
import json
import math
import itertools

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.stats import beta, binom
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUT = Path(__file__).resolve().parent
N, Q, SEED = 100, 0.8, 20261204
K = np.arange(1, N + 1)
P = K / N


def quantile(u):
    u = np.asarray(u)
    return np.where(u <= Q, 1 + u / Q, 11 + (u - Q) / (1 - Q))


def cdf(x):
    if x <= 1:
        return 0.0
    if x <= 2:
        return Q * (x - 1)
    if x <= 11:
        return Q
    if x <= 12:
        return Q + (1 - Q) * (x - 11)
    return 1.0


def exact_select(k):
    """2 E[X_(k:N)], evaluated using incomplete-beta moments."""
    k = np.asarray(k, dtype=float)
    mu = k / (N + 1)
    tail = beta.sf(Q, k, N + 1 - k)
    excess = mu * beta.sf(Q, k + 1, N + 1 - k) - Q * tail
    return 2 * (1 + mu / Q + 9 * tail + 3.75 * excess)


def exact_iid(k):
    """Exact for integer k>=1; continuous interpolation for real k>0."""
    k = np.asarray(k, dtype=float)
    return 2 * (12 - 9 * Q**k - (5 - 3 * Q**k) / (k + 1))


def normal_select(k):
    """Normal approximation of Beta(k,N+1-k), retaining the branch jump."""
    k = np.asarray(k, dtype=float)
    mu = k / (N + 1)
    sigma = np.sqrt(mu * (1 - mu) / (N + 2))
    z = (mu - Q) / sigma
    activation = ndtr(z)
    excess = (mu - Q) * activation + sigma * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
    return 2 * (1 + mu / Q + 9 * activation + 3.75 * excess)


def poisson_iid(k):
    """Poissonized occupancy: 2 int_0^12 [1-exp(-k(1-F(x)))] dx.

    This changes fixed count k to a Poisson count with mean k; it is an
    approximation, not the same service-count experiment.
    """
    k = np.asarray(k, dtype=float)
    e0, e2 = np.exp(-k), np.exp(-0.2 * k)
    return 2 * (12 - e0 - 9 * e2 - (e2 - e0) / (0.8 * k) - (1 - e2) / (0.2 * k))


def integrate_segments(fun):
    return sum(
        quad(fun, a, b, epsabs=1e-10, epsrel=1e-10)[0]
        for a, b in [(0, 1), (1, 2), (2, 11), (11, 12)]
    )


select = exact_select(K)
iid = exact_iid(K)
select_ca = normal_select(K)
iid_poisson = poisson_iid(K)
gap = iid - select
gap_ca = iid - select_ca
gap_poisson = iid_poisson - select_ca

# Independent deterministic validation: integrate survival probabilities.
quad_select = np.array([2 * integrate_segments(lambda x: binom.cdf(k - 1, N, cdf(x))) for k in K])
quad_iid = np.array([2 * integrate_segments(lambda x: 1 - cdf(x) ** k) for k in K])
assert np.max(np.abs(select - quad_select)) < 1e-8
assert np.max(np.abs(iid - quad_iid)) < 1e-8
assert np.all(gap >= -1e-10)
assert abs(gap[-1]) < 1e-10
assert np.all(np.diff(select) >= -1e-10)
assert np.all(np.diff(iid) >= -1e-10)

# Exhaustive finite-pool comparison independently verifies the selection rule.
small = np.array([1.05, 1.4, 1.8, 1.95, 11.2, 11.8])
for k in range(1, len(small) + 1):
    tours = [2 * max(subset) for subset in itertools.combinations(small, k)]
    assert abs(min(tours) - 2 * small[k - 1]) < 1e-12
    weighted = sum(
        2 * small[j - 1] * math.comb(j - 1, k - 1) / math.comb(len(small), k)
        for j in range(k, len(small) + 1)
    )
    assert abs(np.mean(tours) - weighted) < 1e-12

# Monte Carlo is a cross-check only; the plotted exact values are analytic.
rng = np.random.default_rng(SEED)
reps = 100_000
sums = {s: np.zeros(N) for s in ["select", "iid", "gap"]}
sq = {s: np.zeros(N) for s in sums}
for _ in range(reps // 5000):
    x = quantile(rng.random((5000, N)))
    a = 2 * np.sort(x, axis=1)
    b = 2 * np.maximum.accumulate(x, axis=1)
    for name, values in [("select", a), ("iid", b), ("gap", b - a)]:
        sums[name] += values.sum(axis=0)
        sq[name] += (values**2).sum(axis=0)
mc = {}
for name, theoretical in [("select", select), ("iid", iid), ("gap", gap)]:
    mean = sums[name] / reps
    se = np.sqrt(np.maximum(0, (sq[name] - reps * mean**2) / (reps - 1)) / reps)
    z = np.abs(mean - theoretical) / np.maximum(se, 1e-10)
    mc[name] = {
        "max_standard_errors": float(np.max(z)),
        "max_abs_error_miles": float(np.max(np.abs(mean - theoretical))),
    }
    assert np.max(z) < 5


def error(a, b):
    return {
        "rmse_miles": float(np.sqrt(np.mean((a - b) ** 2))),
        "max_abs_error_miles": float(np.max(np.abs(a - b))),
    }


metrics = {
    "assumptions": {
        "N": N,
        "near_probability": Q,
        "near_interval_miles": [1, 2],
        "far_interval_miles": [11, 12],
        "depot_miles": 0,
        "reach_miles": 0,
        "coverage": "exactly k of N requests explicitly served; p=k/N",
        "fit_parameters": 0,
        "seed": SEED,
    },
    "errors_all_k_1_to_100": {
        "greedy_normal_CA": error(select, select_ca),
        "iid_continuum_formula_exact": error(iid, exact_iid(K)),
        "gap_exact_iid_minus_normal_greedy": error(gap, gap_ca),
        "iid_poisson_CA": error(iid, iid_poisson),
        "gap_poisson_iid_minus_normal_greedy": error(gap, gap_poisson),
    },
    "errors_k_at_least_10": {"iid_poisson_CA": error(iid[9:], iid_poisson[9:])},
    "quadrature_max_abs_error": {
        "select": float(np.max(abs(select - quad_select))),
        "iid": float(np.max(abs(iid - quad_iid))),
    },
    "monte_carlo": {"repetitions": reps, "checks": mc},
    "peak_gap": {
        "k": int(K[np.argmax(gap)]),
        "p": float(P[np.argmax(gap)]),
        "miles": float(max(gap)),
    },
    "endpoint_gap_CA_miles": float(gap_ca[-1]),
    "endpoint_gap_poisson_CA_miles": float(gap_poisson[-1]),
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
with (OUT / "curves.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "k",
            "p",
            "greedy_exact",
            "iid_exact",
            "greedy_normal_ca",
            "iid_poisson_ca",
            "gap_exact",
            "gap_normal_ca",
            "gap_poisson_ca",
        ]
    )
    w.writerows(zip(K, P, select, iid, select_ca, iid_poisson, gap, gap_ca, gap_poisson))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)
purple, orange, ink, muted = "#6046A5", "#D96A27", "#1D2A3B", "#66717E"
fig = plt.figure(figsize=(14, 8.2), layout="constrained")
gs = fig.add_gridspec(3, 2, height_ratios=[0.58, 2.15, 0.17])
road = fig.add_subplot(gs[0, :])
road.plot([0, 12], [0, 0], color="#A3ACB9", lw=4, zorder=1)
road.plot([1, 2], [0, 0], color=purple, lw=10, solid_capstyle="butt")
road.plot([11, 12], [0, 0], color=orange, lw=10, solid_capstyle="butt")
road.scatter([0], [0], marker="s", s=85, color=ink, zorder=3)
road.text(0, -0.30, "Depot 0", ha="center", color=ink)
road.text(1.5, 0.43, "Near village: 80%\nUniform on [1, 2] miles", ha="center", color=purple)
road.text(11.5, 0.43, "Far village: 20%\nUniform on [11, 12] miles", ha="center", color=orange)
road.annotate("", xy=(2, 0.12), xytext=(11, 0.12), arrowprops={"arrowstyle": "<->", "color": muted})
road.text(6.5, 0.25, "9-mile gap with no demand", ha="center", color=muted)
road.set(xlim=(-0.6, 12.8), ylim=(-0.55, 1.0))
road.axis("off")
ax = fig.add_subplot(gs[1, 0])
ag = fig.add_subplot(gs[1, 1])
dense_k = np.linspace(1, 100, 1200)
dense_p = dense_k / N
for a in [ax, ag]:
    a.set_xlabel("Share of requests served  p = k / 100")
    a.set_xlim(0, 1.01)
    a.set_xticks(np.linspace(0, 1, 6))
    a.grid(alpha=0.16)
    a.axvline(0.8, color=muted, lw=1, ls=":")
    a.tick_params(colors=ink)
ax.plot(dense_p, normal_select(dense_k), color=purple, lw=2.2, label="Greedy: normal CA")
ax.scatter(
    P,
    select,
    s=15,
    facecolors="white",
    edgecolors=purple,
    lw=0.8,
    zorder=4,
    label="Greedy: exact values",
)
ax.plot(dense_p, exact_iid(dense_k), color=orange, lw=2.2, label="iid: exact continuum formula")
ax.scatter(P, iid, s=11, color=orange, zorder=4, label="iid: exact values")
ax.plot(
    dense_p,
    poisson_iid(dense_k),
    color=orange,
    lw=1.4,
    ls="--",
    alpha=0.7,
    label="iid: Poisson CA (coarser)",
)
ax.set(title="A  Expected tour length", ylabel="Round-trip distance (miles)", ylim=(0, 26))
ax.legend(loc="center left", fontsize=9, frameon=False)
ax.text(0.815, 5.3, "Remote cluster\nstarts entering\ngreedy batches", fontsize=9, color=purple)
ag.plot(
    dense_p,
    exact_iid(dense_k) - normal_select(dense_k),
    color=ink,
    lw=2.2,
    label="Exact iid formula - greedy CA",
)
ag.scatter(
    P, gap, s=15, facecolors="white", edgecolors=ink, lw=0.8, zorder=4, label="Exact expected gap"
)
ag.plot(
    dense_p,
    poisson_iid(dense_k) - normal_select(dense_k),
    color=muted,
    lw=1.4,
    ls="--",
    label="Poisson iid CA - greedy CA",
)
ag.set(
    title="B  Cost of location-blind iid service",
    ylabel="iid tour - greedy tour (miles)",
    ylim=(-0.6, 23),
)
ag.legend(loc="lower left", fontsize=9, frameon=False)
ag.annotate(
    "50% served: 20.57 extra miles",
    xy=(0.5, gap[49]),
    xytext=(0.16, 15.6),
    arrowprops={"arrowstyle": "->", "color": muted},
    fontsize=10,
    color=ink,
)
ag.text(
    0.08,
    8,
    "Derived gap: RMSE 0.081 mile\nMaximum error 0.357 mile\nNo fitted coefficients",
    fontsize=10,
    color=ink,
)
foot = fig.add_subplot(gs[2, :])
foot.axis("off")
foot.text(
    0,
    0.2,
    "100 iid candidate requests; both policies serve exactly k. Curves average over candidate locations.\n"
    "Toy corridor, reach r = 0. Fairness here means uniform selection independent of location; it is not the optimal fair policy.",
    fontsize=9,
    color=muted,
    va="center",
)
fig.suptitle(
    "Selective service versus iid service on a rural corridor",
    fontsize=17,
    fontweight="bold",
    color=ink,
)
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"tour-length-and-fairness-gap.{ext}", dpi=180, bbox_inches="tight")
plt.close(fig)

# Show a literal finite-pool jump and exact conditional random-subset mean.
# These fixed quantile locations are illustrative, not claimed to be iid draws.
fixed = quantile((np.arange(N) + 0.5) / N)
fixed_greedy = 2 * fixed
fixed_random = np.array(
    [
        sum(
            2 * fixed[j - 1] * math.comb(j - 1, int(k) - 1) / math.comb(N, int(k))
            for j in range(int(k), N + 1)
        )
        for k in K
    ]
)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
axs[0].step(P, fixed_greedy, where="post", color=purple, lw=2, label="Greedy: exact")
axs[0].plot(P, fixed_random, color=orange, lw=2, label="Uniform k-subset: exact expectation")
axs[0].set_title("One fixed pool: 80 near + 20 far")
axs[0].annotate(
    f"Adding request 81 costs {fixed_greedy[80] - fixed_greedy[79]:.3f} miles",
    xy=(0.81, fixed_greedy[80]),
    xytext=(0.07, 14),
    fontsize=9,
    arrowprops={"arrowstyle": "->", "color": muted},
)
axs[1].plot(P, select, color=purple, lw=2, label="Greedy: exact expectation")
axs[1].plot(P, iid, color=orange, lw=2, label="iid: exact expectation")
axs[1].set_title("Average over iid candidate pools")
for a in axs:
    a.set(xlabel="Share served p", ylabel="Round-trip distance (miles)", xlim=(0, 1), ylim=(0, 26))
    a.axvline(0.8, color=muted, ls=":", lw=1)
    a.grid(alpha=0.16)
    a.legend(loc="lower right", fontsize=9, frameon=False)
fig.suptitle(
    "A jump in a realized pool versus a steep transition in expectation",
    fontsize=14,
    fontweight="bold",
)
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"realization-versus-expectation.{ext}", dpi=180, bbox_inches="tight")
plt.close(fig)

print(json.dumps(metrics, indent=2))
