"""Audit the three observed trends without changing or rerunning the experiment."""

from pathlib import Path
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parent
data = json.loads((ROOT / "data.json").read_text())
rep = np.load(ROOT / "replicates.npz")
widths = rep["widths"]
gaps = rep["distances"]
rates = rep["rates"]
benefit = np.array(data["benefit"], float)
half = np.array(data["benefit_ci"], float)
critical_t7 = 2.364624251


def index(arr, value):
    return int(np.flatnonzero(arr == value)[0])


def total_replicates(D, d, rate):
    w = index(widths, D)
    j = index(gaps, d)
    r = index(rates, rate)
    # All reported paired contrasts are below the grid's main/tail switch.
    assert rate <= 0.95 * data["capacity_lo"][w][j][0]
    result = rep["lengths"][:, w, j] + rep["queue_main"][:, w, j, :, r] + np.array([90, 180]) / rate
    assert np.max(abs(result.mean(0) - np.array(data["total"])[w, j, :, r].astype(float))) < 0.0001
    return result


def bounds(D, d):
    side = D / math.sqrt(2)
    return [
        [
            max(-10, c - side / 2),
            min(10, c + side / 2),
            max(4, 10 - side / 2),
            min(16, 10 + side / 2),
        ]
        for c in [-d / 2, d / 2]
    ]


def density_summary(D, d):
    b = bounds(D, d)
    area = [(v[1] - v[0]) * (v[3] - v[2]) for v in b]
    overlap = max(0, min(b[0][1], b[1][1]) - max(b[0][0], b[1][0])) * max(
        0, min(b[0][3], b[1][3]) - max(b[0][2], b[1][2])
    )
    integral = sum((v - overlap) * math.sqrt(0.5 / v) for v in area) + overlap * math.sqrt(
        0.5 / area[0] + 0.5 / area[1]
    )
    return {
        "D": D,
        "d": d,
        "component_bounds": b,
        "component_areas": area,
        "overlap_area": overlap,
        "integral_sqrt_density": integral,
    }


contrasts = []
for rate, d, Da, Db in [
    (8, 18, 56, 40),
    (8, 18, 40, 2),
    (8, 18, 56, 2),
    (8, 18, 44, 26),
    (8, 18, 4, 2),
    (10, 18, 56, 2),
]:
    diff = total_replicates(Db, d, rate) - total_replicates(Da, d, rate)
    contrasts.append(
        {
            "lambda": rate,
            "d": d,
            "from_D": Da,
            "to_D": Db,
            "time_change_global_partition": diff.mean(0).tolist(),
            "paired_ci95_halfwidth": (critical_t7 * diff.std(0, ddof=1) / math.sqrt(8)).tolist(),
        }
    )

thresholds = []
for rate in [5, 8, 9, 9.5, 10, 11]:
    r = index(rates, rate)
    wins = benefit[:, :, r] - half[:, :, r] > 0
    cols = np.flatnonzero(wins.any(0))
    thresholds.append(
        {
            "lambda": rate,
            "uniform_benefit": float(benefit[-1, 0, r]),
            "first_grid_d_with_any_pointwise_supported_partition_win": float(gaps[cols[0]])
            if len(cols)
            else None,
            "meaning": "exploratory grid summary, not a simultaneous bound or universal separation threshold",
        }
    )

curve = []
for D in [56, 40, 26, 16, 14, 4, 2]:
    w = index(widths, D)
    j = index(gaps, 18)
    r = index(rates, 8)
    curve.append(
        {
            "D": D,
            "totals": [data["total"][w][j][p][r] for p in [0, 1]],
            "benefit": data["benefit"][w][j][r],
            "benefit_ci95_halfwidth": data["benefit_ci"][w][j][r],
        }
    )

geometry = [density_summary(D, 18) for D in [56, 40, math.sqrt(2) * 18, 18, 2]]
assert geometry[2]["component_bounds"] == [[-10, 0.0, 4, 16], [0.0, 10, 4, 16]]
assert all(abs(a - 120) < 1e-10 for a in geometry[2]["component_areas"])
assert abs(geometry[2]["integral_sqrt_density"] - math.sqrt(240)) < 1e-10
totals = np.array(data["total"], float)
end_change = totals[0, :, 1] - totals[-1, 0, 1]
end_valid = np.isfinite(end_change)
steps = totals[:-1, :, 1] - totals[1:, :, 1]  # D decreases; positive means worse
step_valid = np.isfinite(steps)
disjoint = (widths[1:, None] <= math.sqrt(2) * gaps[None, :])[:, :, None] & step_valid
partition_check = {
    "compact_vs_uniform_valid_pairs": int(end_valid.sum()),
    "compact_vs_uniform_worse_pairs": int(np.sum(end_change[end_valid] > 0)),
    "disjoint_adjacent_valid_comparisons": int(disjoint.sum()),
    "disjoint_adjacent_worse_comparisons": int(np.sum(steps[disjoint] > 0)),
    "largest_disjoint_time_change": float(np.max(steps[disjoint])),
    "scope": "point estimates on supported steady-state grid; no general monotonicity theorem",
}
result = {
    "fixed_parameters": {"fleet": 4, "batch": 4, "rate_for_curve": 8, "distance_for_curve": 18},
    "curve": curve,
    "paired_contrasts": contrasts,
    "rate_dependence": thresholds,
    "density_path": geometry,
    "partition_monotonicity_check": partition_check,
    "method": "existing eight independent simulation replications; pointwise paired t intervals; no new simulation",
}
(ROOT / "observation-verification.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
