"""Reproducible corrected experiment; original exact-route and FCFS kernels."""

from pathlib import Path
import importlib.util, json, time
import numpy as np
from scipy.stats import t
from numba import njit
from model import samples, experiment_grid

OUT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("overlap_base", OUT.parent / "compute.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)
# Dynamically loaded kernels cannot reliably restore Numba's on-disk module cache.
# Recompile the same functions once per process; the numerical algorithms are unchanged.
b.tour_lengths = njit(cache=False)(b.tour_lengths.py_func)
b.queue_means = njit(cache=False)(b.queue_means.py_func)
RATES = np.arange(2, 28.001, 0.25)
REPS = 8
N = 48000
TRIM = 6000
TAIL_N = 320000
TAIL_TRIM = 60000
RHOS = np.array([0.95, 0.975, 0.99])
CRIT = float(t.ppf(0.975, REPS - 1))


def stream(n, seed):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(size=n)), rng.random((n, 4))


def jobs(times, points, pi):
    x, y = points.T
    groups = [np.ones(len(x), dtype=bool)] if pi == 0 else [x < 0, x >= 0]
    return b.jobs(times, groups, x, y)


def mean_ci(a):
    return a.mean(0), CRIT * a.std(0, ddof=1) / np.sqrt(REPS)


def serial(x):
    if isinstance(x, np.ndarray):
        return serial(x.tolist())
    if isinstance(x, (list, tuple)):
        return [serial(y) for y in x]
    if isinstance(x, dict):
        return {k: serial(v) for k, v in x.items()}
    if isinstance(x, (float, np.floating)):
        return round(float(x), 4) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x


def main():
    started = time.time()
    cases, grid = experiment_grid()
    nc = len(cases)
    L = np.zeros((REPS, nc, 2))
    Q = np.full((REPS, nc, 2, len(RATES)), np.nan)
    radius = np.zeros((REPS, nc))
    b.N = N
    b.TRIM = TRIM
    print(f"{nc} unique geometries; {len(RATES)} rates", flush=True)
    for rep in range(REPS):
        times, raw = stream(N, 2026120800 + rep)
        for ci, (a, w, d) in enumerate(cases):
            pts = samples(a, w, d, raw)
            radius[rep, ci] = np.linalg.norm(pts, axis=1).mean()
            for pi in range(2):
                ready, weights, lengths = jobs(times, pts, pi)
                ell = np.dot(weights, lengths) / weights.sum()
                L[rep, ci, pi] = ell
                valid = RATES <= 0.95 * 480 / ell
                Q[rep, ci, pi, valid] = b.queue_means(ready, weights, lengths, RATES[valid])
        print(f"Main {rep + 1}/{REPS}: {time.time() - started:.1f}s", flush=True)
    ml, cil = mean_ci(L)
    cap = 480 / ml
    caplo = 480 / (ml + cil)
    caphi = 480 / (ml - cil)
    trates = caplo[:, :, None] * RHOS
    TQ = np.zeros((REPS, nc, 2, 3))
    TL = np.zeros((REPS, nc, 2))
    b.N = TAIL_N
    b.TRIM = TAIL_TRIM
    for rep in range(REPS):
        times, raw = stream(TAIL_N, 2026120900 + rep)
        for ci, (a, w, d) in enumerate(cases):
            pts = samples(a, w, d, raw)
            for pi in range(2):
                ready, weights, lengths = jobs(times, pts, pi)
                TL[rep, ci, pi] = weights @ lengths / weights.sum()
                TQ[rep, ci, pi] = b.queue_means(ready, weights, lengths, trates[ci, pi])
        print(f"Tail {rep + 1}/{REPS}: {time.time() - started:.1f}s", flush=True)
    comb = np.full_like(Q, np.nan)
    for ci in range(nc):
        for pi in range(2):
            measured = (RATES < trates[ci, pi, 0]) & np.all(np.isfinite(Q[:, ci, pi]), axis=0)
            xs = np.r_[RATES[measured], trates[ci, pi]]
            valid = (RATES >= xs[0]) & (RATES <= xs[-1])
            for rep in range(REPS):
                ys = np.r_[Q[rep, ci, pi, measured], TQ[rep, ci, pi]]
                comb[rep, ci, pi, valid] = np.interp(RATES[valid], xs, ys)
    formation = np.array([90, 180])[None, None, :, None] / RATES
    totals = comb + L[:, :, :, None] + formation
    B = totals[:, :, 0] - totals[:, :, 1]
    mq, ciq = mean_ci(comb)
    mt, cit = mean_ci(totals)
    mb, cib = mean_ci(B)
    tq, tcq = mean_ci(TQ)
    ttotal = TQ + TL[:, :, :, None] + np.array([90, 180])[None, None, :, None] / trates[None]
    tmu, tci = mean_ci(ttotal)
    result = []
    for ci, (a, w, d) in enumerate(cases):
        result.append(
            dict(
                alpha=a,
                width=w,
                distance=d,
                tour=ml[ci],
                tourCI=cil[ci],
                capacity=cap[ci],
                capacityLo=caplo[ci],
                capacityHi=caphi[ci],
                radius=radius[:, ci].mean(),
                districtMeanGap=(1 - a) * 10 + a * d,
                queue=mq[ci],
                queueCI=ciq[ci],
                totalCI=cit[ci],
                benefitCI=cib[ci],
                tailRates=trates[ci],
                tailQueue=tq[ci],
                tailQueueCI=tcq[ci],
                tailTotal=tmu[ci],
                tailTotalCI=tci[ci],
            )
        )
    data = {
        "version": 5,
        "grid": grid,
        "rates": RATES,
        "cases": result,
        "metadata": dict(
            region=[-10, 10, 4, 16],
            depot=[0, 0],
            batch=4,
            fleet=4,
            speed=30,
            reps=REPS,
            mainN=N,
            mainTrim=TRIM,
            tailN=TAIL_N,
            tailTrim=TAIL_TRIM,
            tailRhos=RHOS,
            mainSeeds=list(range(2026120800, 2026120808)),
            tailSeeds=list(range(2026120900, 2026120908)),
            seconds=time.time() - started,
        ),
    }
    (OUT / "data.json").write_text(json.dumps(serial(data), separators=(",", ":"), allow_nan=False))
    np.savez_compressed(
        OUT / "replicates.npz",
        tour=L,
        queue=Q,
        combinedQueue=comb,
        tailTour=TL,
        tailQueue=TQ,
        tailRates=trates,
        rates=RATES,
        cases=np.array(cases),
        radius=radius,
    )
    print(
        json.dumps(
            {
                "seconds": time.time() - started,
                "cases": nc,
                "bytes": (OUT / "data.json").stat().st_size,
                "uniform": serial(result[0]),
            }
        )[:1200],
        flush=True,
    )


if __name__ == "__main__":
    main()
