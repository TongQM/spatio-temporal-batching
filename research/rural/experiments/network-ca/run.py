"""Five county validation. No sampled trips. Only the exact check uses subset tables."""

from model import *
from functools import lru_cache
from scipy.sparse.csgraph import minimum_spanning_tree
from numba import njit
import csv


def summary(rows, name):
    with (ROOT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def connected(d):
    m = len(d)
    g = minimum_spanning_tree(d).toarray() > 0
    for j in range(m):
        ids = np.argsort(d[j])
        g[j, ids[ids != j][:2]] = True
    g = g | g.T
    for mask in range(1, 2**m):
        seen = mask & -mask
        while True:
            new = seen
            for x in range(m):
                if seen >> x & 1:
                    for y in np.flatnonzero(g[x]):
                        new |= (1 << int(y)) & mask
            if new == seen:
                break
            seen = new
        if new == mask:
            yield mask


@njit(cache=True)
def dp(cost, V):
    n, k, l = cost.shape
    val = np.full((n, V + 1), np.inf)
    ch = np.zeros((n, V + 1, 3), np.int64)
    val[0, :] = 0.0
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


def describe(rows):
    return "|".join(f"{a}/v{v}/b{b}" for a, v, b in rows)


def tactical(case, d, pop, local_e, ca, ex, chosen):
    V = 4
    n = len(pop)
    B = 8
    scen = np.stack([np.ones(n), np.sqrt(pop), pop])
    scen = scen / scen.sum(1, keepdims=True)
    masks = np.array(list(connected(d[1:, 1:])))
    reg = incidence(n)[masks]
    shares = reg @ scen.T

    @lru_cache(None)
    def local_truth(mask, b):
        # Independent local reference, restricted to this one candidate. Travel only.
        ids = np.array([i for i in range(n) if (mask >> i) & 1])
        Z = scen[:, ids]
        Z /= Z.sum(1)[:, None]
        idx = np.r_[0, ids + 1]
        D = d[np.ix_(idx, idx)]
        if b <= 2:
            return local(Z, b, local_e[ids]) + first_two(D, Z)[b - 1]
        return evaluate(Z, b, local_e[ids], reference(D))

    # Use the exact regional mean at b=4 once to normalize the test arrival rates.
    typical = max(ex[:, -1, 4])
    for util in [0.40, 0.65, 0.90]:
        lam = util * V * 4 * 30 / typical
        rates = shares * lam

        def build(vals):
            cost = np.full((1 << n, V + 1, B + 1), np.inf)
            for b in range(1, B + 1):
                lengths = vals[:, masks - 1, b].T
                workload = (rates * lengths / (30 * b)).max(1)
                worst = (30.0 * (b - 1) / rates + lengths).max(1)  # miles = ride minutes at 30 mph
                for v in range(1, V + 1):
                    cost[masks, v, b] = np.where(workload < v * 0.85, worst, np.inf)
            return cost

        low = build(ca)
        real = build(ex)
        assert np.all(low <= real + 1e-7)
        benchmark, picks = dp(real, V)
        assert np.isfinite(benchmark)
        best, raw = dp(low, V)
        truecost = max(real[tuple(r)] for r in raw)
        # Refine only for the selected district-batch pairs, all vehicle counts.
        seen = set()
        cycles = 0
        while True:
            cycles += 1
            value, choices = dp(low, V)
            more = {(a, b) for a, v, b in choices} - seen
            if not more:
                break
            for a, b in more:
                length = local_truth(a, b)
                rate = rates[np.searchsorted(masks, a)]
                work = np.max(rate * length / (30 * b))
                val = np.max(30.0 * (b - 1) / rate + length)
                for v in range(1, V + 1):
                    low[a, v, b] = val if work < v * 0.85 else np.inf
                assert np.allclose(low[a, :, b], real[a, :, b])
            seen.update(more)
        assert abs(value - benchmark) < 1e-7
        chosen.append(
            dict(
                county=case["county"],
                normalized_load=util,
                lambda_h=lam,
                lower_minutes=best,
                exact_minutes=benchmark,
                unrefined_true_minutes=truecost,
                unrefined_feasible=int(np.isfinite(truecost)),
                verified_optimal=int(abs(truecost - benchmark) < 1e-7),
                full_K=len(picks),
                full_design=describe(picks),
                relaxed_design=describe(raw),
                refined_min=value,
                refined_design=describe(choices),
                possible_local_options=len(masks) * B,
                refined_options=len(seen),
                nontrivial_exact=sum(int(b > 2) for a, b in seen),
                iterations=cycles,
            )
        )


def run():
    output = []
    choices = []
    countdata = []
    summaryrows = []
    for case in panels():
        name = case["county"]
        d, ell, cnt = make_arrays(case)
        n = len(cnt)
        A, w = fit(d)
        ia, ie = reference(d)
        pr = cases(n, cnt)
        ref = pr @ ia.T
        hits = pr @ A.T
        keep = (pr > 0).sum(1) >= 2
        ex = np.zeros((3, 2**n - 1, 9))
        ca = ex.copy()
        countdata.append(
            dict(
                county=name,
                n=n,
                candidate_cuts=len(ballfamily(d)),
                positive_cuts=len(w),
                subsets=len(ie) - 1,
                signed_negative=int((ie < -1.0e-7).sum()),
            )
        )
        a1, a2 = first_two(d, pr)
        for b in range(1, 9):
            t = local(pr, b, ell)
            E = t + occ(ref, b) @ ie
            L = t + occ(hits, b) @ w
            assert (E >= L - 1.0e-7).all()
            if b <= 2:
                assert np.max(abs(E - t - [a1, a2][b - 1])) < 1e-7
                L = t + [a1, a2][b - 1]  # use cheap exact expression for one or two riders
            ex[:, :, b] = E.reshape(3, -1)
            ca[:, :, b] = L.reshape(3, -1)
            if b > 2:
                for i in np.flatnonzero(keep):
                    output.append(
                        dict(
                            county=name,
                            b=b,
                            subset=1 + int(i % (2**n - 1)),
                            law=["equal", "sqrt", "count"][i // (2**n - 1)],
                            exact_miles=E[i],
                            lower_miles=L[i],
                            gap_percent=100 * (E[i] - L[i]) / E[i],
                        )
                    )
        tactical(case, d, cnt, ell, ca, ex, choices)
    for name in [r["county"] for r in countdata] + ["All"]:
        data = [r for r in output if r["county"] == name or name == "All"]
        z = np.array([r["gap_percent"] for r in data])
        summaryrows.append(
            dict(
                county=name,
                tests=len(data),
                mean_percent=z.mean(),
                p95_percent=np.quantile(z, 0.95),
                max_percent=z.max(),
                mean_miles=np.mean([r["exact_miles"] - r["lower_miles"] for r in data]),
            )
        )
    summary(output, "distances.csv")
    summary(choices, "designs.csv")
    summary(countdata, "counts.csv")
    summary(summaryrows, "errors.csv")
    for r in countdata + summaryrows:
        print(r)
    for r in choices:
        print(
            r["county"],
            r["normalized_load"],
            r["verified_optimal"],
            r["unrefined_feasible"],
            r["full_K"],
            r["refined_options"],
            r["possible_local_options"],
        )
    print(
        {
            j: sum(r[j] for r in choices)
            for j in [
                "verified_optimal",
                "unrefined_feasible",
                "refined_options",
                "possible_local_options",
            ]
        }
    )
    print(max(output, key=lambda r: r["gap_percent"]))


if __name__ == "__main__":
    run()
