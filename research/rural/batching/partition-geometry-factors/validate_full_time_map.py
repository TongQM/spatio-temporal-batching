"""Independent longer-run spot checks of the queue-inclusive map."""

import csv
import json
import numpy as np
from scipy.stats import t
import run_full_time_map as m


def main():
    e = m.e
    e.N = 640000
    e.TRIM = 80000
    roots = list(csv.DictReader((m.OUT / "full-time-boundary-shifts.csv").open()))
    grid = list(csv.DictReader((m.OUT / "full-time-map-grid.csv").open()))
    cases = []
    for w in m.WS:
        for d in [4.0, 12.0, 18.0]:
            r = next(
                r
                for r in roots
                if float(r["diameter_miles"]) == w and float(r["separation_miles"]) == d
            )
            top = max(
                (
                    r
                    for r in grid
                    if float(r["diameter_miles"]) == w and float(r["separation_miles"]) == d
                ),
                key=lambda r: float(r["arrival_per_hour"]),
            )
            root = float(r["full_threshold_per_hour"])
            cases.append(
                {
                    "w": w,
                    "d": d,
                    "rates": np.array(
                        [root - 0.08, root, root + 0.08, float(top["arrival_per_hour"])]
                    ),
                    "top": top,
                    "samples": [],
                }
            )
    for rep in range(4):
        rng = np.random.default_rng(2026120900 + rep)
        unit = np.cumsum(rng.exponential(size=e.N))
        nodes = rng.integers(0, 8, size=e.N)
        sched = {p: e.job_schedule(unit, nodes, e.POL[p]) for p in e.POL}
        for case in cases:
            lengths, _ = e.design(case["d"], case["w"])
            met = e.metrics(case["d"], case["w"])
            q = {p: m.queues(*sched[p][:3], lengths, case["rates"]) for p in e.POL}
            saving = met["Global"]["ride_min"] - met["Partition"]["ride_min"]
            delta = 90 / case["rates"] - saving + q["Partition"] - q["Global"]
            case["samples"].append(delta)
        print(f"Long-run validation {rep + 1}/4 complete", flush=True)
    result = []
    for case in cases:
        a = np.array(case["samples"])
        mean = a.mean(axis=0)
        se = a.std(axis=0, ddof=1) / 2
        half = t.ppf(0.975, 3) * se
        slope = (mean[2] - mean[0]) / 0.16
        shift = -mean[1] / slope
        top = case["top"]
        oldse = float(top["paired_difference_ci95_halfwidth"]) / t.ppf(0.975, 11)
        topdiff = mean[3] - float(top["full_difference_min"])
        z = topdiff / np.sqrt(se[3] ** 2 + oldse**2)
        result.append(
            {
                "diameter_miles": case["w"],
                "separation_miles": case["d"],
                "map_root": float(case["rates"][1]),
                "long_run_delta_at_map_root_min": float(mean[1]),
                "long_run_delta_ci95_halfwidth_min": float(half[1]),
                "estimated_root_shift_per_hour": float(shift),
                "top_grid_rate": float(case["rates"][3]),
                "top_grid_global_rho": float(top["global_rho"]),
                "original_top_delta_min": float(top["full_difference_min"]),
                "long_run_top_delta_min": float(mean[3]),
                "long_run_top_ci95_halfwidth_min": float(half[3]),
                "top_difference_combined_standard_errors": float(z),
            }
        )
    out = {
        "replications": 4,
        "requests_per_replication": e.N,
        "trim_each_end": e.TRIM,
        "seeds": "2026120900 through 2026120903",
        "checks": result,
    }
    (m.OUT / "full-time-map-long-run-check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
