"""Double-horizon validation at the two highest loads, using independent streams."""

import json
import numpy as np
from scipy.stats import t
import critical as c


def main():
    base = json.loads((c.OUT / "critical.json").read_text())
    n = 4000000
    trim = 1000000
    reps = 8
    c.b.N = n
    c.b.TRIM = trim
    values = np.zeros((reps, 3, 2, 2, 3))
    lengths = np.zeros((reps, 3, 2))
    for rep in range(reps):
        times, labels, u, v = c.e.stream(n, 2026121700 + rep)
        for ci, case in enumerate(base["cases"]):
            x, y = c.e.samples(case["D"], case["d"], labels, u, v)
            for pi, groups in enumerate([[np.ones(n, dtype=bool)], [x < 0, x >= 0]]):
                ready, weights, L = c.b.jobs(times, groups, x, y)
                values[rep, ci, pi] = c.qdiag(ready, weights, L, np.array(case["rates"][-2:]))
                lengths[rep, ci, pi] = weights @ L / weights.sum()
        print(f"Double-horizon check {rep + 1}/{reps}", flush=True)
    rows = []
    for ci, case in enumerate(base["cases"]):
        for ri in range(2):
            p = case["points"][ri + 4]
            row = {"case": case["case"], "rho": p["target_rho"], "rate": p["rate"]}
            for pi, name in enumerate(["global", "partition"]):
                a = values[:, ci, pi, ri, 0]
                se = a.std(ddof=1) / np.sqrt(reps)
                hw = t.ppf(0.975, 7) * se
                orig = p[name]
                ose = orig["queue_ci95"] / t.ppf(0.975, 11)
                z = (a.mean() - orig["queue"]) / np.sqrt(se * se + ose * ose)
                row[name] = {
                    "queue": float(a.mean()),
                    "ci95": float(hw),
                    "difference_in_combined_standard_errors": float(z),
                }
            rows.append(row)
    result = {
        "replications": reps,
        "requests": n,
        "trim_each_end": trim,
        "seeds": "2026121700..2026121707",
        "checks": rows,
    }
    (c.OUT / "critical-validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
