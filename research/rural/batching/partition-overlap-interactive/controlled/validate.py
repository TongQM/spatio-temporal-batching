"""Independent geometry/routing checks and doubled-horizon selected queue checks."""

import json, itertools, time
from pathlib import Path
import numpy as np
from scipy.stats import t
import compute as e
from model import samples, bounds

ROOT = Path(__file__).resolve().parent


def main():
    data = json.loads((ROOT / "data.json").read_text())
    r = np.array(data["rates"])
    cases = data["cases"]
    raw = np.load(ROOT / "replicates.npz")
    # Regression: the old procedure moved means at fixed nominal d.
    old = e.b.bounds(18, 18)
    old_gap = (old[1, 0] + old[1, 1] - old[0, 0] - old[0, 1]) / 2
    assert abs(old_gap - 18) > 5
    rng = np.random.default_rng(981)
    u = rng.random((40000, 4))
    point_error = 0
    for w, d in [(2, 18), (8, 10), (0.5, 2), (10, 10)]:
        box = bounds(w, d)
        np.testing.assert_allclose((box[:, 0] + box[:, 1]) / 2, [-d / 2, d / 2])
        x = samples(1, w, d, u)
        assert np.all((x[:, 0] >= -10) & (x[:, 0] <= 10) & (x[:, 1] >= 4) & (x[:, 1] <= 16))
    # Compare exact routing against all 24 permutations on independent points.
    x = samples(0.6, 2, 14, u[:40])
    ids = np.arange(40).reshape(-1, 4)
    got = e.b.tour_lengths(ids, *x.T)
    for j, ix in enumerate(ids):
        brute = min(
            np.linalg.norm(x[p[0]])
            + sum(np.linalg.norm(x[a] - x[b]) for a, b in zip(p[:-1], p[1:]))
            + np.linalg.norm(x[p[-1]])
            for p in itertools.permutations(ix)
        )
        point_error = max(point_error, abs(brute - got[j]))
    assert point_error < 1e-10
    assert len(set(data["grid"]["mixture"][0])) == 1
    finite = 0
    for c in cases:
        np.testing.assert_allclose(c["capacity"], 480 / np.array(c["tour"]), atol=0.00015, rtol=0)
        for p in range(2):
            q = np.array([np.nan if v is None else v for v in c["queue"][p]])
            assert np.all(q[np.isfinite(q)] >= 0)
            assert np.all(r[np.isfinite(q)] <= c["tailRates"][p][-1] + 0.0001)
            assert np.all(r[np.isfinite(q)] < c["capacityLo"][p])
            finite += np.isfinite(q).sum()
    # Independent longer simulations at each selected case's conservative 99% global load.
    chosen = [
        ("Uniform", 0, 2, 10),
        ("Compact, d=4", 1, 2, 4),
        ("Compact, d=18", 1, 2, 18),
        ("Wide, d=10", 1, 8, 10),
    ]
    n = 640000
    trim = 120000
    e.b.N = n
    e.b.TRIM = trim
    reps = 8
    Q = np.zeros((reps, len(chosen), 2))
    L = Q.copy()
    rows = []
    start = time.time()
    indices = [
        next(i for i, c in enumerate(cases) if (c["alpha"], c["width"], c["distance"]) == (a, w, d))
        for _, a, w, d in chosen
    ]
    for rep in range(reps):
        times, u = e.stream(n, 2026121000 + rep)
        for j, (_, a, w, d) in enumerate(chosen):
            pts = samples(a, w, d, u)
            ci = indices[j]
            rate = raw["tailRates"][ci, 0, -1]
            for p in range(2):
                ready, weights, l = e.jobs(times, pts, p)
                L[rep, j, p] = weights @ l / weights.sum()
                Q[rep, j, p] = e.b.queue_means(ready, weights, l, np.array([rate]))[0]
        print(
            f"Independent longer-run validation {rep + 1}/8 ({time.time() - start:.1f}s)",
            flush=True,
        )
    for j, (name, _, _, _) in enumerate(chosen):
        ci = indices[j]
        old = raw["tailQueue"][:, ci, 0, -1]
        new = Q[:, j, 0]
        se = np.sqrt(old.var(ddof=1) / 8 + new.var(ddof=1) / 8)
        z = abs(old.mean() - new.mean()) / se
        rows.append(
            dict(
                case=name,
                rate=float(raw["tailRates"][ci, 0, -1]),
                oldGlobalQueue=float(old.mean()),
                newGlobalQueue=float(new.mean()),
                newCI=float(t.ppf(0.975, 7) * new.std(ddof=1) / np.sqrt(8)),
                combinedSEs=float(z),
            )
        )
    maxz = max(x["combinedSEs"] for x in rows)
    result = dict(
        geometryChecks="passed",
        tourBruteForceError=point_error,
        uniformInvariance="exact shared case",
        finitePolicyGridCells=int(finite),
        oldNominal18ActualGap=float(old_gap),
        longerRunReps=8,
        longerRunRequests=n,
        longerRunTrim=trim,
        nearCapacityChecks=rows,
        summary=f"Geometry and independent exact-route checks passed. Four selected 99%-load global queues were checked with eight independent doubled-horizon runs (640,000 requests each). Largest difference: {maxz:.2f} combined standard errors. Finite-horizon bias is not ruled out for every grid point.",
    )
    (ROOT / "validation.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(ROOT / "validation-replicates.npz", queue=Q, tour=L)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
