"""Exact subset TSP in 2D versus a slide-based local+backbone surrogate.

No routing heuristics and no coefficient fitting. r=0 is an explicit restriction.
The candidate pool is one iid realization; random-subset means are conditional
on that pool and evaluated by enumerating every subset, not by Monte Carlo.
"""

from pathlib import Path
import csv
import itertools
import json
import math
import time

import numpy as np
from numba import njit
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

OUT = Path(__file__).resolve().parent
N = 20
SEED = 20261204
CENTERS = np.array([[1.5, 1.5], [1.5, 8.5], [8.5, 1.5]])
RADII = np.full(3, 0.85)
WEIGHTS = np.array([0.5, 0.3, 0.2])
ALPHA = 0.821 / 1.104
rng = np.random.default_rng(SEED)
labels = rng.choice(3, N, p=WEIGHTS)
angle = rng.uniform(0, 2 * np.pi, N)
radius = RADII[labels] * np.sqrt(rng.random(N))
points = CENTERS[labels] + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
counts = np.bincount(labels, minlength=3)
areas = np.pi * RADII**2
dist = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))


@njit
def bit_index(bit):
    j = 0
    while bit > 1:
        bit >>= 1
        j += 1
    return j


@njit
def all_subset_tours(d):
    """Held-Karp for each canonical smallest vertex, covering all 2**N subsets."""
    n = len(d)
    cost = np.zeros(1 << n)
    for start in range(n - 1):
        m = n - start - 1
        dp = np.full((1 << m, m), np.inf)
        for mask in range(1, 1 << m):
            remaining = mask
            closed = np.inf
            while remaining:
                bit = remaining & -remaining
                j = bit_index(bit)
                prev = mask ^ bit
                if prev == 0:
                    best = d[start, start + 1 + j]
                else:
                    best = np.inf
                    candidates = prev
                    while candidates:
                        ibit = candidates & -candidates
                        i = bit_index(ibit)
                        value = dp[prev, i] + d[start + 1 + i, start + 1 + j]
                        if value < best:
                            best = value
                        candidates ^= ibit
                dp[mask, j] = best
                value = best + d[start + 1 + j, start]
                if value < closed:
                    closed = value
                remaining ^= bit
            cost[(mask << (start + 1)) | (1 << start)] = closed
    return cost


@njit
def sizes_for_masks(n):
    size = np.zeros(1 << n, np.int8)
    for mask in range(1, 1 << n):
        size[mask] = size[mask >> 1] + (mask & 1)
    return size


@njit
def route_order(d):
    """Exact tour order for a single given subset, anchored at its vertex 0."""
    n = len(d)
    if n <= 1:
        return np.array([0], np.int64)
    m = n - 1
    dp = np.full((1 << m, m), np.inf)
    parent = np.full((1 << m, m), -1, np.int16)
    for mask in range(1, 1 << m):
        js = mask
        while js:
            bit = js & -js
            j = bit_index(bit)
            prev = mask ^ bit
            if not prev:
                dp[mask, j] = d[0, j + 1]
            else:
                ii = prev
                while ii:
                    ibit = ii & -ii
                    i = bit_index(ibit)
                    value = dp[prev, i] + d[i + 1, j + 1]
                    if value < dp[mask, j]:
                        dp[mask, j] = value
                        parent[mask, j] = i
                    ii ^= ibit
            js ^= bit
    mask = (1 << m) - 1
    j = np.argmin(dp[mask, :] + d[1:, 0])
    order = np.empty(n, np.int64)
    order[0] = 0
    for pos in range(n - 1, 0, -1):
        order[pos] = j + 1
        prevj = parent[mask, j]
        mask ^= 1 << j
        j = prevj
    return order


def center_circuit(active):
    if len(active) <= 1:
        return 0.0
    best = np.inf
    for order in itertools.permutations(active):
        c = sum(
            np.linalg.norm(CENTERS[order[i]] - CENTERS[order[(i + 1) % len(order)]])
            for i in range(len(order))
        )
        best = min(best, c)
    return float(best)


def surrogate(m, selective):
    """The r=0 local integral and slide 25's center-circuit correction.

    Selective coverage m_j occupies area A_j*m_j/n_j at unchanged density.
    Random targets occupy the whole disk, with m_j as the point count.
    The latter is our extension, not a formula attributed to the speaker.
    """
    m = np.asarray(m)
    active = np.flatnonzero(m > 0)
    if not len(active):
        return 0.0, 0.0
    if selective:
        local = ALPHA * np.sum(m * np.sqrt(areas / counts))
        rho = RADII * np.sqrt(m / counts)
    else:
        local = ALPHA * np.sum(np.sqrt(m * areas))
        rho = RADII
    backbone = 0.0 if len(active) == 1 else max(0.0, center_circuit(active) - 2 * sum(rho[active]))
    return float(local), float(backbone)


t0 = time.time()
tour = all_subset_tours(dist)
size = sizes_for_masks(N)
print(
    f"Exact TSP solved for every one of {len(tour) - 1:,} nonempty subsets in {time.time() - t0:.2f}s",
    flush=True,
)
number = np.bincount(size, minlength=N + 1)
total = np.bincount(size, weights=tour, minlength=N + 1)
random_exact = total / number
select_exact = np.full(N + 1, np.inf)
best_masks = np.zeros(N + 1, dtype=np.int64)
for k in range(N + 1):
    masks = np.flatnonzero(size == k)
    best_masks[k] = masks[np.argmin(tour[masks])]
    select_exact[k] = tour[best_masks[k]]
    assert len(masks) == math.comb(N, k)

# Independent brute-force validation on all subsets of the first seven points.
max_brute_error = 0.0
for mask in range(1, 1 << 7):
    ids = [i for i in range(7) if mask >> i & 1]
    if len(ids) == 1:
        optimum = 0.0
    else:
        anchor = ids[0]
        optimum = min(
            sum(dist[a, b] for a, b in zip([anchor] + list(perm), list(perm) + [anchor]))
            for perm in itertools.permutations(ids[1:])
        )
    max_brute_error = max(max_brute_error, abs(tour[mask] - optimum))
assert max_brute_error < 1e-10
assert np.all(np.diff(select_exact) > -1e-10)
assert np.all(random_exact >= select_exact - 1e-10)
assert abs(random_exact[-1] - select_exact[-1]) < 1e-10

# Discretize slide 22's covered regions into per-cluster selected counts.
# Choose the cheapest allocation under the slide-based surrogate; this is our
# explicit implementation because the original selection code is unavailable.
select_ca = np.full(N + 1, np.inf)
select_local = np.zeros(N + 1)
select_backbone = np.zeros(N + 1)
select_alloc = np.zeros((N + 1, 3), dtype=int)
random_ca = np.zeros(N + 1)
random_local = np.zeros(N + 1)
random_backbone = np.zeros(N + 1)
prob_sum = np.zeros(N + 1)
for m_tuple in itertools.product(*(range(int(n) + 1) for n in counts)):
    m = np.array(m_tuple)
    k = sum(m_tuple)
    loc, back = surrogate(m, True)
    if loc + back < select_ca[k]:
        select_ca[k] = loc + back
        select_local[k] = loc
        select_backbone[k] = back
        select_alloc[k] = m
    loc, back = surrogate(m, False)
    weight = math.prod(math.comb(int(n), int(v)) for n, v in zip(counts, m)) / math.comb(N, k)
    prob_sum[k] += weight
    random_ca[k] += weight * (loc + back)
    random_local[k] += weight * loc
    random_backbone[k] += weight * back
assert np.max(abs(prob_sum - 1)) < 1e-12
assert abs(random_ca[-1] - select_ca[-1]) < 1e-10

# Exact independent check of the random-policy backbone by subset enumeration.
cluster_bits = np.array([sum(1 << int(i) for i in np.flatnonzero(labels == j)) for j in range(3)])
all_masks = np.arange(1 << N, dtype=np.int64)
active_code = sum(
    ((all_masks & bit) > 0).astype(np.int8) * (1 << j) for j, bit in enumerate(cluster_bits)
)
back_by_code = np.zeros(8)
for code in range(1, 8):
    active = np.array([j for j in range(3) if code >> j & 1])
    if len(active) > 1:
        back_by_code[code] = max(0.0, center_circuit(active) - 2 * sum(RADII[active]))
back_check = np.bincount(size, weights=back_by_code[active_code], minlength=N + 1) / number
assert np.max(abs(back_check - random_backbone)) < 1e-8


def errors(exact, approx):
    return {
        "rmse_miles": float(np.sqrt(np.mean((exact[1:] - approx[1:]) ** 2))),
        "max_abs_error_miles": float(np.max(abs(exact[1:] - approx[1:]))),
    }


gap = random_exact - select_exact
gap_ca = random_ca - select_ca
metrics = {
    "N": N,
    "seed": SEED,
    "mixture_weights": WEIGHTS.tolist(),
    "realized_cluster_counts": counts.tolist(),
    "centers": CENTERS.tolist(),
    "cluster_radii": RADII.tolist(),
    "reach": 0,
    "depot": "none; free closed cycle, like the planar slides",
    "coefficient_source": "slide 20 a=.821 b=1.104; alpha=a/b; not refitted",
    "exact_nonempty_subsets": int((1 << N) - 1),
    "brute_force_check_max_abs_error": max_brute_error,
    "random_mean": "exact uniform-k-subset average conditional on this iid candidate pool",
    "ca_density": "piecewise uniform disks with realized masses n_j/N",
    "errors": {
        "selective": errors(select_exact, select_ca),
        "random": errors(random_exact, random_ca),
        "gap": errors(gap, gap_ca),
    },
    "gap_at_half": {"exact_miles": float(gap[N // 2]), "CA_miles": float(gap_ca[N // 2])},
    "exact_at_half": {
        "selective": float(select_exact[N // 2]),
        "random": float(random_exact[N // 2]),
    },
    "CA_monotonic": bool(np.all(np.diff(select_ca) >= -1e-10)),
    "selected_CA_counts": select_alloc.tolist(),
    "wall_seconds": time.time() - t0,
}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
np.savez(
    OUT / "all_subset_exact.npz",
    tour=tour,
    size=size,
    points=points,
    labels=labels,
    best_masks=best_masks,
)
with (OUT / "curves.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "k",
            "p",
            "select_exact",
            "random_exact",
            "gap_exact",
            "select_CA",
            "random_CA",
            "gap_CA",
            "select_local_CA",
            "select_backbone_CA",
            "random_local_CA",
            "random_backbone_CA",
        ]
    )
    writer.writerows(
        zip(
            range(N + 1),
            np.arange(N + 1) / N,
            select_exact,
            random_exact,
            gap,
            select_ca,
            random_ca,
            gap_ca,
            select_local,
            select_backbone,
            random_local,
            random_backbone,
        )
    )
with (OUT / "candidate_points.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["id", "cluster", "x_miles", "y_miles"])
    writer.writerows((i, int(labels[i]), *points[i]) for i in range(N))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
purple, orange, ink, gray = "#6046A5", "#D96A27", "#223348", "#738091"
colors = [purple, "#268785", orange]
fig, axs = plt.subplots(2, 2, figsize=(13, 10))
fig.subplots_adjust(left=0.075, right=0.98, bottom=0.11, top=0.89, wspace=0.24, hspace=0.36)
k_show = N // 2
random_ids = rng.choice(N, k_show, replace=False)
random_mask = sum(1 << int(i) for i in random_ids)
for ax, mask, name, color in [
    (axs[0, 0], int(best_masks[k_show]), "Cheapest 50% of requests", purple),
    (axs[0, 1], random_mask, "One location-blind 50% sample", orange),
]:
    for j in range(3):
        ax.add_patch(
            Circle(CENTERS[j], RADII[j], facecolor=colors[j], edgecolor=colors[j], alpha=0.09)
        )
        ax.text(
            CENTERS[j, 0],
            CENTERS[j, 1] + 1.2,
            f"Cluster {j + 1}: {counts[j]} requests",
            ha="center",
            color=colors[j],
            fontsize=9,
        )
    ax.scatter(points[:, 0], points[:, 1], color="#BDC4CC", s=26, zorder=3, label="Unselected")
    ids = np.array([i for i in range(N) if mask >> i & 1])
    order = route_order(dist[np.ix_(ids, ids)])
    route = ids[np.r_[order, order[0]]]
    route_length = sum(dist[a, b] for a, b in zip(route[:-1], route[1:]))
    assert abs(route_length - tour[mask]) < 1e-10
    ax.plot(points[route, 0], points[route, 1], color=color, lw=1.5, zorder=2)
    ax.scatter(points[ids, 0], points[ids, 1], color=color, s=30, zorder=4, label="Selected")
    ax.set(
        title=f"{name}\nExact tour: {tour[mask]:.2f} miles",
        xlim=(0, 10),
        ylim=(0, 10),
        xlabel="x (miles)",
        ylabel="y (miles)",
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.1)

p = np.arange(N + 1) / N
ax = axs[1, 0]
ax.plot(p, select_exact, "o-", color=purple, lw=1.6, ms=4, label="Selective: exact minimum")
ax.plot(p, random_exact, "o-", color=orange, lw=1.6, ms=4, label="Random subset: exact mean")
ax.plot(p, select_ca, "--", color=purple, lw=1.7, label="Selective: slide-based CA")
ax.plot(p, random_ca, "--", color=orange, lw=1.7, label="Random: CA extension")
ax.set(
    title="Exact tours and local + backbone forecasts",
    ylabel="Closed-tour length (miles)",
    xlabel="Share of requests served p",
    xlim=(0, 1),
)
ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(0.99, 0.13))
ax.grid(alpha=0.15)
ax = axs[1, 1]
ax.plot(p, gap, "o-", color=ink, lw=1.8, ms=4, label="Exact gap")
ax.plot(p, gap_ca, "--", color=ink, lw=1.8, label="Difference of the two CAs")
ax.plot(
    p,
    random_backbone - select_backbone,
    ":",
    color=gray,
    lw=1.7,
    label="Backbone contribution to CA gap",
)
ax.set(
    title="Cost of location-blind selection",
    ylabel="Random mean - selective minimum (miles)",
    xlabel="Share of requests served p",
    xlim=(0, 1),
)
ax.legend(frameon=False, fontsize=9, loc="lower left", bbox_to_anchor=(0.18, 0.015))
ax.grid(alpha=0.15)
fig.suptitle(
    "2D clustered demand: exact tours versus slide-based approximations",
    y=0.975,
    fontsize=15,
    fontweight="bold",
    color=ink,
)
fig.text(
    0.03,
    0.025,
    "20 iid candidate points; every one of 1,048,575 nonempty subsets solved exactly. r = 0; no fixed depot.\n"
    f"Gap CA: RMSE {metrics['errors']['gap']['rmse_miles']:.2f} miles; no coefficients refitted. Random means average all subsets, not the one map shown.\n"
    "Dashed curves adapt the planar local + backbone framework, not the road-network formula C + 0.58Q.",
    fontsize=9,
    color=gray,
)
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"2d-exact-versus-carlsson-ca.{ext}", dpi=180, bbox_inches="tight")
plt.close(fig)
print(json.dumps(metrics, indent=2))
