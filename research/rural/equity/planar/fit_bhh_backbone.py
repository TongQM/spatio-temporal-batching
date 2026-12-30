"""Fit a DIRECT BHH local term + geometric backbone to the frozen 2D case.

The main calibration changes just one shared boundary-discount coefficient.
No exact-tour residual is used as a predictor. New pools validate transfer to
different locations on the same disk geometry; they are never used for fitting.
"""

from pathlib import Path
import ast
import csv
import itertools
import json
import math

import numpy as np
from numba import njit
from scipy.optimize import minimize_scalar, least_squares
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "bhh-backbone-fit"
OUT.mkdir(exist_ok=True)
metadata = json.loads((ROOT / "metrics.json").read_text())
cached = np.load(ROOT / "all_subset_exact.npz")
N = metadata["N"]
CENTERS = np.array(metadata["centers"])
RADII = np.array(metadata["cluster_radii"])
AREAS = np.pi * RADII**2
BETA0 = 0.821 / 1.104
K = np.arange(N + 1)

# Reuse only the already-validated solver function definitions. Importing the
# entire original figure script would overwrite its outputs as a side effect.
tree = ast.parse((ROOT / "build_case.py").read_text())
names = {"bit_index", "all_subset_tours", "sizes_for_masks"}
nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
namespace = {"np": np, "njit": njit}
exec(
    compile(
        ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])),
        str(ROOT / "build_case.py"),
        "exec",
    ),
    namespace,
)
solve = namespace["all_subset_tours"]
size = namespace["sizes_for_masks"](N)
assert np.array_equal(size, cached["size"])


def exact_curves(tour):
    numbers = np.bincount(size, minlength=N + 1)
    iid = np.bincount(size, weights=tour, minlength=N + 1) / numbers
    sel = np.array([np.min(tour[size == k]) for k in K])
    assert np.all(iid >= sel - 1e-10)
    assert np.all(np.diff(sel) >= -1e-10)
    assert abs(iid[-1] - sel[-1]) < 1e-10
    return sel, iid


def features(labels):
    counts = np.bincount(labels, minlength=3)
    positive = counts > 0
    coefficient = np.zeros(3)
    coefficient[positive] = np.sqrt(AREAS[positive] / counts[positive])
    integral = float(np.sum(np.sqrt(AREAS * counts / N)))
    feats = {k: [] for k in K}
    allocations = {k: [] for k in K}
    cbar = np.zeros(N + 1)
    dbar = np.zeros(N + 1)
    prob = np.zeros(N + 1)
    for tup in itertools.product(*(range(int(n) + 1) for n in counts)):
        m = np.array(tup)
        k = sum(tup)
        active = np.flatnonzero(m)
        c, ds, di = 0.0, 0.0, 0.0
        if len(active) > 1:
            c = min(
                sum(
                    np.linalg.norm(CENTERS[a] - CENTERS[b])
                    for a, b in zip(order, order[1:] + order[:1])
                )
                for order in itertools.permutations(active)
            )
            ds = 2 * sum(RADII[active] * np.sqrt(m[active] / counts[active]))
            di = 2 * sum(RADII[active])
        feats[k].append([sum(m * coefficient), c, ds])
        allocations[k].append(m.tolist())
        weight = math.prod(math.comb(int(n), int(j)) for n, j in zip(counts, m)) / math.comb(N, k)
        prob[k] += weight
        cbar[k] += weight * c
        dbar[k] += weight * di
    assert max(abs(prob - 1)) < 1e-12
    feats = {k: np.array(v) for k, v in feats.items()}
    return {
        "counts": counts,
        "integral": integral,
        "select": feats,
        "allocations": allocations,
        "iid_local_basis": np.sqrt(K) * integral,
        "iid_center": cbar,
        "iid_discount": dbar,
    }


def predict(feat, beta, eta):
    sel = np.zeros(N + 1)
    local = np.zeros(N + 1)
    backbone = np.zeros(N + 1)
    alloc = []
    for k in K:
        f = feat["select"][k]
        # All multi-cluster center circuits remain greater than their boundary
        # discounts over the fitted parameter bounds; no clipping is needed.
        vals = beta * f[:, 0] + f[:, 1] - eta * f[:, 2]
        best = int(np.argmin(vals))
        sel[k] = vals[best]
        local[k] = beta * f[best, 0]
        backbone[k] = f[best, 1] - eta * f[best, 2]
        alloc.append(feat["allocations"][k][best])
    iid_local = beta * feat["iid_local_basis"]
    iid_backbone = feat["iid_center"] - eta * feat["iid_discount"]
    iid = iid_local + iid_backbone
    assert np.max(abs(sel - local - backbone)) < 1e-10
    assert abs(iid[-1] - sel[-1]) < 1e-10
    return {
        "select": sel,
        "iid": iid,
        "gap": iid - sel,
        "select_local": local,
        "select_backbone": backbone,
        "iid_local": iid_local,
        "iid_backbone": iid_backbone,
        "allocation": alloc,
    }


def loss(feat, ys, yi, beta, eta, indices):
    pred = predict(feat, beta, eta)
    return float(
        sum(
            np.sum((pred[name][indices] - y[indices]) ** 2)
            for name, y in [("select", ys), ("iid", yi)]
        )
    )


def fit_eta(feat, ys, yi, indices):
    objective = lambda eta: loss(feat, ys, yi, BETA0, float(eta), indices)
    # Check a dense 1D grid and refine each detected basin, rather than assuming
    # a smooth unimodal objective when the optimal allocation can change.
    grid = np.linspace(0, 1, 1001)
    scores = np.array([objective(x) for x in grid])
    candidates = [(float(scores[0]), 0.0), (float(scores[-1]), 1.0)]
    for j in range(1, len(grid) - 1):
        if scores[j] <= scores[j - 1] and scores[j] <= scores[j + 1]:
            result = minimize_scalar(
                objective,
                bounds=(grid[j - 1], grid[j + 1]),
                method="bounded",
                options={"xatol": 1e-12},
            )
            candidates.append((float(result.fun), float(result.x)))
    score, eta = min(candidates)
    return eta, score


def errors(y, yp, indices=None):
    if indices is None:
        indices = K[1:]
    e = yp[indices] - y[indices]
    return {
        "rmse_miles": float(np.sqrt(np.mean(e**2))),
        "max_abs_error_miles": float(np.max(abs(e))),
        "mean_signed_error_miles": float(np.mean(e)),
    }


def score_model(ys, yi, pred, indices=None):
    return {
        key: errors(y, pred[key], indices)
        for key, y in [("select", ys), ("iid", yi), ("gap", yi - ys)]
    }


ys, yi = exact_curves(cached["tour"])
feat = features(cached["labels"])
baseline = predict(feat, BETA0, 1.0)
eta, training_loss = fit_eta(feat, ys, yi, K[1:])
joint = predict(feat, BETA0, eta)
eta_even, _ = fit_eta(feat, ys, yi, K[2::2])
evenfit = predict(feat, BETA0, eta_even)


# A secondary two-parameter sensitivity, not the primary reported model.
def residual2(x):
    pred = predict(feat, float(x[0]), float(x[1]))
    return np.r_[pred["select"][1:] - ys[1:], pred["iid"][1:] - yi[1:]]


solutions = [
    least_squares(residual2, start, bounds=([0.1, 0], [2, 1]))
    for start in [[0.74, 1.0], [0.7, 0.5], [0.5, 0.1], [1.0, 0.8]]
]
two = min(solutions, key=lambda x: sum(x.fun**2))
twofit = predict(feat, float(two.x[0]), float(two.x[1]))

# An independent integration checks the direct BHH density functional: each disk
# contributes area*sqrt(n_j/(N*area)).
assert abs(feat["integral"] - sum(AREAS * np.sqrt(feat["counts"] / (N * AREAS)))) < 1e-12
assert np.allclose(
    baseline["select"], np.genfromtxt(ROOT / "curves.csv", delimiter=",", names=True)["select_CA"]
)

metrics = {
    "fixed_case": {
        "N": N,
        "counts": feat["counts"].tolist(),
        "I_f": feat["integral"],
        "r": 0,
        "depot": None,
        "exact_source": "../all_subset_exact.npz",
    },
    "model": {
        "iid": "beta sqrt(k) I(f_hat) + E[T(J)-eta D_I(J)]",
        "select": "min_m {beta sum_j m_j sqrt(A_j/n_j) + T(J)-eta D_S(m)}",
        "density": "uniform within disks, masses given by fixed-pool counts / N",
        "random_cluster_activation": "exact hypergeometric probabilities conditional on fixed pool",
    },
    "baseline": {"beta": BETA0, "eta": 1.0, "errors": score_model(ys, yi, baseline)},
    "one_parameter_fit": {
        "beta": BETA0,
        "eta": eta,
        "fit_target": "both absolute length curves, equally weighted; gap NOT fitted",
        "training_k": list(map(int, K[1:])),
        "loss_sum_squares": training_loss,
        "errors": score_model(ys, yi, joint),
    },
    "leave_coverage_points_out": {
        "fit_even_k_eta": eta_even,
        "test_odd_k": list(map(int, K[1::2])),
        "test_errors": score_model(ys, yi, evenfit, K[1::2]),
        "scope": "interpolation within one pool; not an independent geometry test",
    },
    "two_parameter_sensitivity": {
        "beta": float(two.x[0]),
        "eta": float(two.x[1]),
        "errors": score_model(ys, yi, twofit),
        "scope": "finite-case effective coefficients, not estimates of a universal BHH constant",
    },
}

# Unused-in-fit iid pools on the SAME three disks test limited transfer.
validation = []
validation_err = {
    name: {key: [] for key in ["select", "iid", "gap"]} for name in ["baseline", "calibrated"]
}
validation_seeds = [2026120501, 2026120502, 2026120503, 2026120504, 2026120505, 2026120506]
for seed in validation_seeds:
    gen = np.random.default_rng(seed)
    labels = gen.choice(3, N, p=np.array(metadata["mixture_weights"]))
    angle = gen.uniform(0, 2 * np.pi, N)
    radius = RADII[labels] * np.sqrt(gen.random(N))
    points = CENTERS[labels] + radius[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
    d = np.sqrt(((points[:, None, :] - points[None, :, :]) ** 2).sum(axis=2))
    t = solve(d)
    sv, iv = exact_curves(t)
    fv = features(labels)
    ps = {"baseline": predict(fv, BETA0, 1.0), "calibrated": predict(fv, BETA0, eta)}
    checks = {name: score_model(sv, iv, p) for name, p in ps.items()}
    for name, p in ps.items():
        for key, y in [("select", sv), ("iid", iv), ("gap", iv - sv)]:
            validation_err[name][key].extend((p[key][1:] - y[1:]).tolist())
    validation.append({"seed": seed, "cluster_counts": fv["counts"].tolist(), "errors": checks})
    np.savez(
        OUT / f"validation-{seed}.npz",
        points=points,
        labels=labels,
        select_exact=sv,
        iid_exact=iv,
        select_baseline=ps["baseline"]["select"],
        iid_baseline=ps["baseline"]["iid"],
        select_calibrated=ps["calibrated"]["select"],
        iid_calibrated=ps["calibrated"]["iid"],
    )
    print(
        f"Held-out pool {seed}: gap RMSE {checks['baseline']['gap']['rmse_miles']:.3f} -> {checks['calibrated']['gap']['rmse_miles']:.3f}",
        flush=True,
    )
metrics["independent_pools"] = {
    "count": len(validation),
    "N_each": N,
    "coefficients_frozen_from_original_pool": True,
    "geometry": "same disk centers/radii and generating mixture; new iid locations and counts",
    "results": validation,
    "pooled_errors": {},
}
for name, results in validation_err.items():
    metrics["independent_pools"]["pooled_errors"][name] = {}
    for key, values in results.items():
        e = np.array(values)
        metrics["independent_pools"]["pooled_errors"][name][key] = {
            "rmse_miles": float(np.sqrt(np.mean(e**2))),
            "max_abs_error_miles": float(max(abs(e))),
            "mean_signed_error_miles": float(np.mean(e)),
        }

metrics["at_p_half"] = {
    "exact": {"select": float(ys[10]), "iid": float(yi[10]), "gap": float(yi[10] - ys[10])},
    **{
        name: {key: float(p[key][10]) for key in ["select", "iid", "gap"]}
        for name, p in [("baseline", baseline), ("calibrated", joint)]
    },
}
metrics["full_service"] = {
    "exact_miles": float(ys[-1]),
    "baseline_miles": float(baseline["select"][-1]),
    "calibrated_miles": float(joint["select"][-1]),
    "gap_baseline": float(baseline["gap"][-1]),
    "gap_calibrated": float(joint["gap"][-1]),
}
metrics["limitations"] = [
    "Twenty-point finite instance; local BHH asymptotics are not exact.",
    "Random exact curve is conditional uniform-subset mean, not unconditional iid expectation.",
    "Same geometry only for validation; no claim about other rural regions or r>0.",
    "Single-request tour is exactly zero but raw BHH-based model stays positive; not corrected.",
    "Backbone boundary-discount fit is an extension, not an original Carlsson coefficient.",
]
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
with (OUT / "curves.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "k",
            "p",
            "select_exact",
            "iid_exact",
            "gap_exact",
            "select_baseline",
            "iid_baseline",
            "gap_baseline",
            "select_fitted",
            "iid_fitted",
            "gap_fitted",
            "select_local_fitted",
            "select_backbone_fitted",
            "iid_local_fitted",
            "iid_backbone_fitted",
            "select_two_parameter",
            "iid_two_parameter",
            "gap_two_parameter",
        ]
    )
    w.writerows(
        zip(
            K,
            K / N,
            ys,
            yi,
            yi - ys,
            baseline["select"],
            baseline["iid"],
            baseline["gap"],
            joint["select"],
            joint["iid"],
            joint["gap"],
            joint["select_local"],
            joint["select_backbone"],
            joint["iid_local"],
            joint["iid_backbone"],
            twofit["select"],
            twofit["iid"],
            twofit["gap"],
        )
    )

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
    }
)
purple, orange, ink, gray = "#6046A5", "#D96A27", "#223348", "#7B8491"
fig, axes = plt.subplots(1, 3, figsize=(15.7, 5.2))
fig.subplots_adjust(left=0.055, right=0.985, bottom=0.23, top=0.79, wspace=0.25)
pp = K / N
for ax, name, y, color, title in zip(
    axes,
    ["select", "iid", "gap"],
    [ys, yi, yi - ys],
    [purple, orange, ink],
    [
        "Selective: Carlsson CA + backbone",
        "Random: direct BHH + backbone",
        "Gap: random minus selective",
    ],
):
    ax.plot(pp, baseline[name], ls="--", lw=1.8, color=gray, label="Original coefficients")
    ax.plot(pp, joint[name], lw=2, color=color, label="One shared coefficient fitted")
    ax.scatter(
        pp, y, s=30, facecolors="white", edgecolors=color, lw=1.3, zorder=4, label="Exact values"
    )
    ax.set(title=title, xlim=(0, 1), xlabel="Share served p", ylabel="Miles")
    ax.grid(alpha=0.15)
    r0 = metrics["baseline"]["errors"][name]["rmse_miles"]
    r1 = metrics["one_parameter_fit"]["errors"][name]["rmse_miles"]
    ax.text(
        0.04,
        0.96,
        f"RMSE: {r0:.2f} -> {r1:.2f} miles",
        va="top",
        transform=ax.transAxes,
        fontsize=10,
        color=gray,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9, "pad": 3},
    )
axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.02, 0.88))
fig.suptitle(
    "Can BHH and Carlsson's CA explain both 2D curves and their gap?",
    fontsize=16,
    fontweight="bold",
    color=ink,
    y=0.97,
)
fig.text(
    0.5,
    0.865,
    f"Frozen 20-point case  |  r = 0  |  beta = 0.821/1.104 = {BETA0:.4f}  |  shared boundary discount eta: 1 -> {eta:.4f}",
    ha="center",
    fontsize=11,
    color=gray,
)
fig.text(
    0.055,
    0.075,
    "Points: exact minimum or exact mean over every subset. Solid lines: fit ONE shared parameter to the two length curves; the gap is not fitted.\n"
    "Dashed lines: original local + backbone coefficients. A single-request tour has zero exact length; its small-sample approximation error remains visible.",
    color=gray,
    fontsize=9.5,
)
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"bhh-ca-backbone-fit.{ext}", dpi=180, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 4.8))
fig.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.80, wspace=0.25)
for ax, name, title in zip(
    axs,
    ["baseline", "calibrated"],
    ["Original coefficients", "Shared eta fitted on the original pool"],
):
    for j, result in enumerate(validation):
        seed = result["seed"]
        data = np.load(OUT / f"validation-{seed}.npz")
        true = data["iid_exact"] - data["select_exact"]
        pred = data[f"iid_{name}"] - data[f"select_{name}"]
        ax.scatter(
            true[1:], pred[1:], s=20, alpha=0.65, color=plt.cm.tab10(j), label=f"Pool {j + 1}"
        )
    ax.plot([0, 25], [0, 25], color=gray, lw=1, ls="--")
    rmse = metrics["independent_pools"]["pooled_errors"][name]["gap"]["rmse_miles"]
    ax.set(
        title=f"{title}\nGap RMSE: {rmse:.2f} miles",
        xlabel="Exact gap (miles)",
        ylabel="Predicted gap (miles)",
        xlim=(-0.6, 25),
        ylim=(-0.6, 25),
    )
    ax.grid(alpha=0.15)
axs[0].legend(fontsize=8, frameon=False, ncol=2, loc="upper left")
fig.suptitle("Six new iid candidate pools: no refitting", fontsize=15, fontweight="bold", y=0.98)
fig.text(
    0.08,
    0.055,
    "Same three disks and sample size; independently drawn locations and cluster counts. This checks transfer within the toy geometry, not to new regions.",
    fontsize=9,
    color=gray,
)
for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"held-out-pools.{ext}", dpi=180, bbox_inches="tight")
plt.close(fig)
print(
    json.dumps(
        {
            key: metrics[key]
            for key in [
                "baseline",
                "one_parameter_fit",
                "leave_coverage_points_out",
                "two_parameter_sensitivity",
                "at_p_half",
                "full_service",
            ]
        },
        indent=2,
    )
)
print(
    "New-pool pooled errors:", json.dumps(metrics["independent_pools"]["pooled_errors"], indent=2)
)
