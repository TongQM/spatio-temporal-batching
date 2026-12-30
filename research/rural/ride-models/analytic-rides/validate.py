"""Compare against stored exact expectations, without generating batches."""

from pathlib import Path
import csv, time
import numpy as np
from analytic_rides import AnalyticRide

root = Path(__file__).resolve().parent


def input_folder():
    for path in (root / "reference", root.parent / "average-ride"):
        if (path / "roads_b4.csv").is_file():
            return path
    raise FileNotFoundError("Run build_roads.py and check_roads.py in ../average-ride first.")


base = input_folder()


def run():
    rows = []
    with (base / "roads_b4.csv").open() as f:
        source = list(csv.DictReader(f))
    for code in "ABCDE":
        data = np.load(base / "inputs" / f"{code}.npz")
        cnt = data["count"]
        county = str(data["county"])
        d = data["minutes"]
        z = np.array([np.ones(len(cnt)), cnt, np.sqrt(cnt)])
        values = [r for r in source if r["county"] == county]
        weights = np.array(
            [z[int(r["law"])] * ((int(r["mask"]) >> np.arange(len(cnt))) & 1) for r in values]
        )
        p = np.repeat(weights, 16, axis=1)
        fixed = AnalyticRide(d, False, tol=1.0e-11)
        adapt = AnalyticRide(d, True, tol=1.0e-11)
        for m in (fixed, adapt):
            m(p[0], 4)
        t = time.perf_counter()
        A = [adapt(x, 4) for x in p]
        sec = time.perf_counter() - t
        F = [fixed(x, 4) for x in p]
        for r, (a, s), (v, _) in zip(values, A, F):
            rows.append([county, r["mask"], r["law"], float(r["exact_min"]), v, a, s])
        print(
            county, len(p[0]), adapt.nnz, "nonzero terms", round(1e6 * sec / len(p), 2), "us/lookup"
        )
    with (root / "comparison.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow("county mask law exact_nn_min fixed_min pivot_min pivot_cycle_min".split())
        w.writerows(rows)
    for county in list(dict.fromkeys(r[0] for r in rows)) + ["All"]:
        q = np.array([r[3:] for r in rows if county == "All" or r[0] == county])
        for col in [1, 2]:
            err = abs(q[:, col] - q[:, 0])
            print(
                county,
                ("fixed" if col == 1 else "pivot"),
                len(err),
                *[
                    round(x, 5)
                    for x in (
                        np.mean(err),
                        np.quantile(err, 0.95),
                        err.max(),
                        100 * np.mean(err / q[:, 0]),
                        (q[:, col] - q[:, 0]).mean(),
                    )
                ],
            )


if __name__ == "__main__":
    run()
