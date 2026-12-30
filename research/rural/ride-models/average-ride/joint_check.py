"""Small robust set-partitioning experiment. Uses a frozen queue sample per option.
The finite problem is exact conditional on these samples, not in steady state.
"""

import numpy as np, csv, time
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from ride_kernel import ROOT, load_road, RideKernel
from build_roads import product_grid

V = 4
BATCHES = 4096
WARM = 512


@njit(cache=True)
def vehicle_clock(M, ids):
    last = 0
    duration = 0.0
    for j in range(len(ids)):
        k = j
        for h in range(j + 1, len(ids)):
            if M[last, ids[h]] < M[last, ids[k]]:
                k = h
        duration += M[last, ids[k]]
        last = ids[k]
        ids[k], ids[j] = ids[j], ids[k]
    return duration + M[last, 0]


@njit(cache=True)
def service_coeff(M, labels, grid):
    means = np.zeros(len(labels))
    ids = np.zeros(labels.shape[1], np.int64)
    for j in range(len(labels)):
        for k in range(len(grid)):
            for h in range(len(ids)):
                ids[h] = 1 + 16 * labels[j, h] + grid[k, h]
            means[j] += vehicle_clock(M, ids)
    return means / len(grid)


def service_tables(code, M, ride):
    path = ROOT / "tables" / ("service_" + code + ".npz")
    if not path.exists():
        np.savez_compressed(
            path, **{str(b): service_coeff(M, ride[b].labels, product_grid(b)) for b in ride}
        )
    with np.load(path) as z:
        return {b: RideKernel(k.m, k.labels, z[str(b)]) for b, k in ride.items()}


@njit(cache=True)
def simulated_delay(M, cdf, lam, v, b, uniforms, gaps):
    # Use the same random sample for all v at a given b. Arrival times in minutes.
    free = np.zeros(v)
    delay = 0.0
    t = 0.0
    ids = np.zeros(b, np.int64)
    for ix in range(len(gaps)):
        t += gaps[ix] / lam
        for j in range(b):
            ids[j] = np.searchsorted(cdf, uniforms[ix, j], side="right") + 1
        k = 0
        for w in range(1, v):
            if free[w] < free[k]:
                k = w
        start = max(t, free[k])
        if ix >= WARM:
            delay += start - t
        free[k] = start + vehicle_clock(M, ids)
    return delay / (len(gaps) - WARM)


def connected(data):
    z = data["ctr_minutes"][1:, 1:]
    m = len(z)
    d = (z + z.T) / 2
    edge = minimum_spanning_tree(d).toarray() > 0
    for j in range(m):
        order = np.argsort(d[j])
        for k in order[order != j][:2]:
            edge[j, k] = True
    edge = edge | edge.T
    for mask in range(1, 2**m):
        seen = mask & -mask
        while True:
            new = seen
            for x in range(m):
                if (seen >> x) & 1:
                    for y in np.flatnonzero(edge[x]):
                        new |= (1 << int(y)) & mask
            if new == seen:
                break
            seen = new
        if seen == mask:
            yield mask


@njit(cache=True)
def dp(cost, V):
    # D[mask,v] = minimum worst time for exactly v dedicated vehicles.
    n, k, l = cost.shape
    val = np.full((n, V + 1), np.inf)
    ch = np.zeros((n, V + 1, 3), np.int64)
    val[0, 0] = 0.0
    for mask in range(1, n):
        first = mask & -mask
        sub = mask
        while sub:
            if sub & first:
                rem = mask ^ sub
                for v in range(1, V + 1):
                    local = np.inf
                    best = 0
                    for b in range(1, l):
                        if cost[sub, v, b] < local:
                            best = b
                            local = cost[sub, v, b]
                    if local < np.inf:
                        for h in range(v, V + 1):
                            cand = max(local, val[rem, h - v])
                            if cand < val[mask, h]:
                                val[mask, h] = cand
                                ch[mask, h, 0] = sub
                                ch[mask, h, 1] = v
                                ch[mask, h, 2] = best
            sub = (sub - 1) & mask
    mask = n - 1
    h = np.argmin(val[mask])
    ans = val[mask, h]
    picks = np.zeros((V, 3), np.int64)
    ix = 0
    while mask and ans < np.inf:
        picks[ix, :] = ch[mask, h]
        mask ^= picks[ix, 0]
        h -= picks[ix, 1]
        ix += 1
    return ans, picks[:ix]


def solve(code, load=0.65):
    prep_start = time.perf_counter()
    data = np.load(ROOT / "inputs" / f"{code}.npz")
    M = data["minutes"]
    cnt = data["count"]
    m = len(cnt)
    probs = np.array([np.ones(m), cnt, np.sqrt(cnt)])
    probs /= probs.sum(1, keepdims=True)
    ride = {b: load_road(code, b, True) for b in range(1, 5)}
    approx = load_road(code, 4)
    emax = max(abs(approx.coeff - ride[4].coeff))
    service = service_tables(code, M, ride)
    lam = load * 4 * V / max(service[4](p) for p in probs)
    masks = list(connected(data))
    radial = M[0, 1:]
    excess = radial[:, None] + M[1:, 1:] - radial[None, :]
    assert excess.min() > -1e-7
    # A directed metric can favor either direction. The later rider incurs
    # at least min(excess_xy,excess_yx). Average this over all unordered pairs.
    pair_penalty = 0.5 * np.minimum(excess, excess.T)
    params = {}
    lo = np.full((2**m, V + 1, 5), np.inf)
    weaker = lo.copy()
    pair = lo.copy()
    samples = {}
    for b in range(1, 5):
        rng = np.random.default_rng(241 + ord(code) * 10 + b)
        samples[b] = (rng.random((WARM + BATCHES, b)), rng.gamma(b, size=WARM + BATCHES))
    for d in masks:
        shares = probs * ((d >> np.arange(m)) & 1)
        rates = shares.sum(axis=1) * lam
        cdfs = np.cumsum(np.repeat(shares / shares.sum(axis=1)[:, None], 16, axis=1) / 16, axis=1)
        cdfs[:, -1] = 1.0
        mass = np.repeat(shares / shares.sum(axis=1)[:, None], 16, axis=1) / 16
        direct = mass @ radial
        pair_min = direct + np.sum((mass @ pair_penalty) * mass, axis=1)
        for b in range(1, 5):
            workload = np.array([service[b](p) for p in shares]) * rates / b
            form = (b - 1) / (2 * rates)
            est = np.array([(approx if b == 4 else ride[b])(p) for p in shares])
            base = est + form
            low = base - (emax if b == 4 else 0)
            for v in range(1, V + 1):
                if workload.max() >= v:
                    continue
                key = d, v, b
                lo[key] = low.max()
                params[key] = (base, rates, cdfs, shares)
                if b == 1:
                    simpler = base
                    pairbase = base
                else:
                    simpler = form + direct
                    pairbase = form + pair_min
                weaker[key] = simpler.max()
                pair[key] = pairbase.max()

    def evaluate(key):
        d, v, b = key
        est, rates, cdfs, shares = params[key]
        q = np.array([simulated_delay(M, cdf, r, v, b, *samples[b]) for cdf, r in zip(cdfs, rates)])
        if b == 4:
            actual = np.array([ride[b](p) for p in shares]) + 3 / (2 * rates)
        else:
            actual = est
        return (actual + q).max(), (est + q).max()

    # JIT warm-up; exclude compilation from timings.
    dp(lo, V)
    evaluate(next(iter(params)))
    prep = time.perf_counter() - prep_start

    def refine(lb):
        t = time.perf_counter()
        partial = lb.copy()
        seen = set()
        passes = 0
        while True:
            passes += 1
            L, opt = dp(partial, V)
            assert np.isfinite(L)
            new = [tuple(row) for row in opt if tuple(row) not in seen]
            if not new:
                break
            for key in new:
                value, _ = evaluate(key)
                assert value >= lb[key] - 1.0e-8
                partial[key] = value
                seen.add(key)
        return L, opt, seen, passes, time.perf_counter() - t

    L, opt, seen, passes, lazy_sec = refine(lo)
    L0, _, plain, _, psec = refine(weaker)
    L1, _, two, _, tsec = refine(pair)
    t = time.perf_counter()
    exact = lo.copy()
    rough = lo.copy()
    for key in params:
        exact[key], rough[key] = evaluate(key)
    ref, decision = dp(exact, V)
    ap, sel = dp(rough, V)
    full_sec = time.perf_counter() - t
    assert max(abs(ref - L), abs(ref - L0), abs(ref - L1)) < 1e-9
    assert abs(max(exact[tuple(r)] for r in opt) - ref) < 1e-9
    gap = max(exact[tuple(r)] for r in sel) - ref
    show = lambda choices: "|".join(
        "+".join(str(j + 1) for j in range(m) if row[0] >> j & 1) + f"/v{row[1]}/b{row[2]}"
        for row in choices
    )
    return [
        str(data["county"]),
        lam * 60,
        len(masks),
        len(params),
        len(seen),
        passes,
        L,
        ref,
        len(opt),
        show(opt),
        show(decision),
        ap,
        gap,
        lazy_sec,
        full_sec,
        show(sel),
        load,
        len(plain),
        len(two),
        psec,
        tsec,
        prep,
    ]


if __name__ == "__main__":
    with (ROOT / "joint_check.csv").open("w") as out:
        wr = csv.writer(out)
        wr.writerow(
            "county,rate_per_hour,masks,feasible_options,refined_options,passes,lazy_min,full_min,K,lazy_design,full_design,approx_min,approx_regret_min,lazy_s,full_s,approx_design,load,refined_direct,refined_pair,direct_s,pair_s,shared_setup_s".split(
                ","
            )
        )
        for code in "ABCDE":
            for load in [0.40, 0.65, 0.90]:
                row = solve(code, load)
                print(row, flush=True)
                wr.writerow(row)
                out.flush()
