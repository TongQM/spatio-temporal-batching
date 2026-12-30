"""Geographic partition only; refined geometry/rate grid and long near-capacity runs."""

from pathlib import Path
import importlib.util
import json
import time
import numpy as np
from scipy.stats import t

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("overlap_base", OUT.parent / "compute.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
WIDTHS = np.arange(2.0, 56.01, 2.0)
GAPS = np.arange(2.0, 18.01, 0.5)
RATES = np.arange(2.0, 28.01, 0.25)
REPS = 8
N = 48000
TRIM = 6000
TAIL_N = 320000
TAIL_TRIM = 60000
TAIL_RHOS = np.array([0.95, 0.975, 0.99])


def samples(w, d, labels, u, v):
    bounds = b.bounds(w, d)
    box = bounds[labels]
    return box[:, 0] + u * (box[:, 1] - box[:, 0]), box[:, 2] + v * (box[:, 3] - box[:, 2])


def stream(n, seed):
    rng = np.random.default_rng(seed)
    return (
        np.cumsum(rng.exponential(size=n)),
        rng.integers(0, 2, size=n),
        rng.random(n),
        rng.random(n),
    )


def serial(x):
    if isinstance(x, np.ndarray):
        return serial(x.tolist())
    if isinstance(x, list):
        return [serial(y) for y in x]
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4) if np.isfinite(x) else None
    return x


def main():
    start = time.time()
    shape = (REPS, len(WIDTHS), len(GAPS), 2)
    lengths = np.zeros(shape)
    q = np.full(shape + (len(RATES),), np.nan)
    depot = np.zeros(shape[:3])
    b.N = N
    b.TRIM = TRIM
    for rep in range(REPS):
        times, labels, u, v = stream(N, 2026121100 + rep)
        cache = {}
        for wi, w in enumerate(WIDTHS):
            for di, d in enumerate(GAPS):
                key = tuple(b.bounds(w, d).ravel())
                if key not in cache:
                    x, y = samples(w, d, labels, u, v)
                    out = []
                    for groups in [[np.ones(N, dtype=bool)], [x < 0, x >= 0]]:
                        ready, weights, L = b.jobs(times, groups, x, y)
                        mean = float(weights @ L / weights.sum())
                        mask = RATES < 0.97 * 480 / mean
                        Q = np.full(len(RATES), np.nan)
                        Q[mask] = b.queue_means(ready, weights, L, RATES[mask])
                        out.append((mean, Q))
                    cache[key] = (out, float(np.hypot(x, y).mean()))
                result, dep = cache[key]
                for pi, (mean, Q) in enumerate(result):
                    lengths[rep, wi, di, pi] = mean
                    q[rep, wi, di, pi] = Q
                depot[rep, wi, di] = dep
        print(f"Main grid replicate {rep + 1}/{REPS}; {time.time() - start:.1f}s", flush=True)
    crit = t.ppf(0.975, REPS - 1)
    meanL = lengths.mean(0)
    halfL = crit * lengths.std(0, ddof=1) / np.sqrt(REPS)
    cap = 480 / meanL
    caplo = 480 / (meanL + halfL)
    caphi = 480 / (meanL - halfL)
    # Tail rates are fixed across replications and use the conservative estimate
    # of global capacity. Both policies see exactly the same arrival rate.
    tailrates = caplo[:, :, 0, None] * TAIL_RHOS
    tailq = np.zeros(shape + (len(TAIL_RHOS),))
    tailL = np.zeros(shape)
    b.N = TAIL_N
    b.TRIM = TAIL_TRIM
    for rep in range(REPS):
        times, labels, u, v = stream(TAIL_N, 2026121200 + rep)
        cache = {}
        for wi, w in enumerate(WIDTHS):
            for di, d in enumerate(GAPS):
                key = tuple(b.bounds(w, d).ravel())
                if key not in cache:
                    x, y = samples(w, d, labels, u, v)
                    out = []
                    for groups in [[np.ones(TAIL_N, dtype=bool)], [x < 0, x >= 0]]:
                        ready, weights, L = b.jobs(times, groups, x, y)
                        out.append(
                            (
                                float(weights @ L / weights.sum()),
                                b.queue_means(ready, weights, L, tailrates[wi, di]),
                            )
                        )
                    cache[key] = out
                for pi, (mean, Q) in enumerate(cache[key]):
                    tailL[rep, wi, di, pi] = mean
                    tailq[rep, wi, di, pi] = Q
        print(f"Near-capacity replicate {rep + 1}/{REPS}; {time.time() - start:.1f}s", flush=True)
    assert np.all(cap[:, :, 1] > cap[:, :, 0])
    # Interpolate only between measured queue means, never beyond the tail.
    # Publish means and paired CIs; all requests have the same demand intensity.
    combined = np.full_like(q, np.nan)
    for wi in range(len(WIDTHS)):
        for di in range(len(GAPS)):
            for pi in range(2):
                mask = (RATES <= 0.95 * caplo[wi, di, 0]) & np.all(
                    np.isfinite(q[:, wi, di, pi]), axis=0
                )
                xs = np.r_[RATES[mask], tailrates[wi, di]]
                valid = RATES <= tailrates[wi, di, -1]
                for rep in range(REPS):
                    ys = np.r_[q[rep, wi, di, pi, mask], tailq[rep, wi, di, pi]]
                    combined[rep, wi, di, pi, valid] = np.interp(RATES[valid], xs, ys)
    formation = np.array([90, 180])[None, None, None, :, None] / RATES
    totals = combined + lengths[:, :, :, :, None] + formation
    benefits = totals[:, :, :, 0] - totals[:, :, :, 1]  # positive means partition helps
    uniform = benefits[:, -1, 0, :]
    incremental = benefits - uniform[:, None, None, :]
    route_benefit = lengths[:, :, :, 0] - lengths[:, :, :, 1]
    extra_route = route_benefit - route_benefit[:, -1, 0, None, None]

    def mean_ci(a):
        good = np.all(np.isfinite(a), axis=0)
        mu = np.full(good.shape, np.nan)
        ci = np.full_like(mu, np.nan)
        mu[good] = a[:, good].mean(0)
        ci[good] = crit * a[:, good].std(0, ddof=1) / np.sqrt(REPS)
        return mu, ci

    avgQ, ciQ = mean_ci(combined)
    avgT, ciT = mean_ci(totals)
    avgB, ciB = mean_ci(benefits)
    avgI, ciI = mean_ci(incremental)
    tailtotal = (
        tailq
        + tailL[:, :, :, :, None]
        + np.array([90, 180])[None, None, None, :, None] / tailrates[None, :, :, None, :]
    )
    tailmean, tailci = mean_ci(tailtotal)
    tailbenefit, tailbenefitci = mean_ci(tailtotal[:, :, :, 0] - tailtotal[:, :, :, 1])
    data = {
        "widths": WIDTHS.tolist(),
        "distances": GAPS.tolist(),
        "rates": RATES.tolist(),
        "capacity": serial(cap),
        "capacity_lo": serial(caplo),
        "capacity_hi": serial(caphi),
        "tour": serial(meanL),
        "tour_ci": serial(halfL),
        "queue": serial(avgQ),
        "queue_ci": serial(ciQ),
        "total": serial(avgT),
        "total_ci": serial(ciT),
        "benefit": serial(avgB),
        "benefit_ci": serial(ciB),
        "incremental": serial(avgI),
        "incremental_ci": serial(ciI),
        "depot": serial(depot.mean(0)),
        "tail_rates": serial(tailrates),
        "tail_total": serial(tailmean),
        "tail_total_ci": serial(tailci),
        "tail_benefit": serial(tailbenefit),
        "tail_benefit_ci": serial(tailbenefitci),
        "route_gain": serial(route_benefit.mean(0)),
        "extra_route_gain": serial(extra_route.mean(0)),
        "metadata": {
            "main_n": N,
            "main_trim": TRIM,
            "tail_n": TAIL_N,
            "tail_trim": TAIL_TRIM,
            "reps": REPS,
            "main_seeds": "2026121100..2026121107",
            "tail_seeds": "2026121200..2026121207",
            "tail_rhos": TAIL_RHOS.tolist(),
            "partition": "fixed x<0 / x>=0; no generating labels",
        },
    }
    (OUT / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    np.savez_compressed(
        OUT / "replicates.npz",
        lengths=lengths,
        queue_main=q,
        queue_tail=tailq,
        lengths_tail=tailL,
        tail_rates=tailrates,
        benefit=benefits,
        incremental=incremental,
        widths=WIDTHS,
        distances=GAPS,
        rates=RATES,
    )
    selected = []
    for w, d in [(2.0, 10.0), (2.0, 16.0), (4.0, 12.0), (56.0, 10.0)]:
        wi = int(np.flatnonzero(WIDTHS == w)[0])
        di = int(np.flatnonzero(GAPS == d)[0])
        ri = int(np.flatnonzero(RATES == 10)[0])
        selected.append(
            {
                "D": w,
                "d": d,
                "lambda": 10.0,
                "capacity": serial(cap[wi, di]),
                "route_gain_miles": float(route_benefit[:, wi, di].mean()),
                "extra_route_gain_miles": float(extra_route[:, wi, di].mean()),
                "total_min": serial(avgT[wi, di, :, ri]),
                "benefit_min": float(avgB[wi, di, ri]),
                "benefit_ci": float(ciB[wi, di, ri]),
                "incremental_benefit_min": float(avgI[wi, di, ri]),
                "incremental_ci": float(ciI[wi, di, ri]),
            }
        )
    result = {
        "seconds": time.time() - start,
        "geometry_count": len(WIDTHS) * len(GAPS),
        "rate_count": len(RATES),
        "uniform_invariance_error": float(np.max(abs(meanL[-1] - meanL[-1, 0]))),
        "selected": selected,
    }
    (OUT / "checks.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
