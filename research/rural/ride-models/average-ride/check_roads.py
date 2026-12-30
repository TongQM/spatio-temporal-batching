import numpy as np
from numba import njit
from ride_kernel import ROOT, load_road
import csv
from time import perf_counter


@njit(cache=True)
def independent(M, samples):
    # Implement the route and average cumulative drop-off times directly.
    n, b = samples.shape
    a = np.zeros(n)
    cycle = np.zeros(n)
    for s in range(n):
        row = samples[s]
        clock = 0.0
        last = 0
        for i in range(b):
            nearest = i
            for j in range(i + 1, b):
                if M[last, row[j]] < M[last, row[nearest]]:
                    nearest = j
            row[nearest], row[i] = row[i], row[nearest]
            clock += M[last, row[i]]
            a[s] += clock / b
            last = row[i]
        cycle[s] = (clock + M[last, 0]) / 2
    return np.mean(a), np.std(a) / np.sqrt(n), np.mean(cycle)


def main():
    rng = np.random.default_rng(29911)
    rows = []
    rows8 = []
    for code in "ABCDE":
        x = np.load(ROOT / "inputs" / f"{code}.npz")
        m = len(x["names"])
        D = x["minutes"]
        name = str(x["county"])
        near = load_road(code, 4)
        exact = load_road(code, 4, True)
        diff = np.abs(near.coeff - exact.coeff)
        # All nonempty subsets, three weight patterns, on 16-point panels
        p0 = x["count"] / x["count"].sum()
        scenarios = np.vstack([np.ones(m) / m, p0, np.sqrt(p0) / np.sqrt(p0).sum()])
        e = []
        start = perf_counter()
        for mask in range(1, 2**m):
            idx = (mask >> np.arange(m)) & 1
            for j, s in enumerate(scenarios):
                mass = s * idx
                ref = exact(mass)
                pred = near(mass)
                rows.append((name, mask, j, pred, ref, abs(ref - pred), abs(ref - pred) / ref))
                e.append(abs(ref - pred))
        print(
            name,
            len(e),
            "MAE / max subset / uniform bound",
            np.mean(e),
            max(e),
            max(diff),
            "full-table calls",
            1e6 * (perf_counter() - start) / (len(e) * 2),
            "us",
            flush=True,
        )
        # Check continuous derivatives, including the mass normalization term.
        v, g = near.value_gradient(p0)
        assert abs(g @ p0) < 1e-7
        for j in range(m):
            d = np.eye(m)[j] * 1e-6
            assert np.isclose(g[j], (near(p0 + d) - near(p0 - d)) / 2e-6, atol=1e-6)
        for b in [2, 4, 6, 8]:
            k = load_road(code, b)
            for j, p in enumerate(scenarios):
                indices = (
                    1
                    + rng.choice(m, size=(262144, b), p=p) * 16
                    + rng.integers(0, 16, size=(262144, b))
                )
                ref, se, half = independent(D, indices)
                rows8.append((name, b, j, k(p), ref, se, abs(k(p) - ref), half))
    for fn, headers, ra in [
        ("roads_b4.csv", "county,mask,law,estimate_min,exact_min,abs_error_min,rel_error", rows),
        (
            "roads_check.csv",
            "county,b,law,estimate_min,sample_mean_min,sample_se,abs_difference_min,half_trip_min",
            rows8,
        ),
    ]:
        with (ROOT / fn).open("w") as f:
            wr = csv.writer(f)
            wr.writerow(headers.split(","))
            wr.writerows(ra)
    for arr in ([r[-2] for r in rows], [r[-2] for r in rows8], [r[-3] for r in rows8]):
        print(len(arr), np.mean(arr), np.quantile(arr, 0.95), np.max(arr))


if __name__ == "__main__":
    main()
