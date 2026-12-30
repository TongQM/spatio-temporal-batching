"""Compute cheap upper bounds using a few orders. No order constrains the actual policy."""

from compare import *
from itertools import product, permutations, combinations


def orders(d):
    # One nearest-neighbor tour per seed. Canonicalize reversals.
    def canonical(seq):
        x = list(seq)
        k = x.index(0)
        y = tuple(x[k + 1 :] + x[:k])
        return min(y, y[::-1])

    def length(x):
        return sum(d[i, j] for i, j in zip((0,) + x, x + (0,)))

    res = set()
    for seed in range(len(d)):
        seq = [seed]
        pool = set(range(len(d))) - {seed}
        while pool:
            j = min(pool, key=lambda j: (d[seq[-1], j], j))
            seq.append(j)
            pool.remove(j)
        x = canonical(seq)
        res.add(x)
        # At most n strict 2-opt improvements. Preserve initial and final orders.
        for _ in range(len(d)):
            nb = [x[:i] + x[i:j][::-1] + x[j:] for i, j in combinations(range(len(x) + 1), 2)]
            y = min(nb, key=length)
            if length(y) >= length(x) - 1.0e-10:
                break
            x = y
        res.add(canonical((0,) + x))
    return sorted(res)


def order_cost(d, order, P, b):
    # Depot is always active. For i<j, require both endpoints active and
    # no active road strictly between them in the candidate order.
    P = np.atleast_2d(P)
    ids = np.array((0,) + tuple(order) + (0,))
    p = P[:, ids[1:-1] - 1]
    pref = np.column_stack([np.zeros(len(P)), np.cumsum(p, axis=1)])
    total = np.zeros(len(P))
    for i, j in combinations(range(len(ids)), 2):
        if i == 0 and j == len(ids) - 1:
            continue
        x = 1 - (pref[:, j - 1] - pref[:, i])
        pr = x**b
        if i > 0:
            pr -= (x - p[:, i - 1]) ** b
        if j < len(ids) - 1:
            pr -= (x - p[:, j - 1]) ** b
        if i > 0 and j < len(ids) - 1:
            pr += (x - p[:, i - 1] - p[:, j - 1]) ** b
        total += d[ids[i], ids[j]] * pr
    return total


def test(d):
    k = min(len(d) - 1, 4)
    d = d[: k + 1, : k + 1]
    P = np.array([[1.0, 0.0, 2.0, 3.0], [3.0, 4.0, 1.0, 2.0]])
    P = P / P.sum(axis=1, keepdims=True)
    for perm in permutations(range(1, k + 1)):
        for b in (1, 2, 4):
            actual = np.zeros(len(P))
            for v in product(range(k), repeat=b):
                ids = [0] + [i for i in perm if i - 1 in v] + [0]
                actual += P[:, v].prod(axis=1) * sum(d[i, j] for i, j in zip(ids, ids[1:]))
            np.testing.assert_allclose(order_cost(d, perm, P, b), actual, atol=1.0e-9)


def run():
    with open(HERE / "per_query.csv") as f:
        rows = list(csv.DictReader(f))
    cursor = 0
    details = []
    for case in m.panels():
        d, ell, cnt = m.make_arrays(case)
        test(d)
        P = m.cases(len(cnt), cnt)
        idx = np.flatnonzero((P > 0).sum(1) >= 2)
        P = P[idx]
        O = orders(d)
        print(case["county"], len(O), flush=True)
        for b in range(3, 9):
            ub = m.local(P, b, ell) + np.minimum.reduce([order_cost(d, x, P, b) for x in O])
            for j, k in enumerate(idx):
                r = rows[cursor]
                cursor += 1
                assert (
                    r["county"] == case["county"]
                    and int(r["b"]) == b
                    and int(r["subset"]) == 1 + k % (2 ** len(cnt) - 1)
                )
                U = ub[j]
                assert float(r["exact"]) <= U + 1.0e-7
                # A small numerical buffer avoids false positives at ties.
                fixed = max(0.0, 100 * (1 - (float(r["fixed"]) - 1.0e-8) / (U + 1.0e-8)))
                refit = max(0.0, 100 * (1 - (float(r["refit"]) - 1.0e-8) / (U + 1.0e-8)))
                assert fixed + 1.0e-8 >= float(r["fixed_pct"]) and refit + 1.0e-8 >= float(
                    r["refit_pct"]
                )
                details.append(
                    dict(
                        county=r["county"],
                        b=b,
                        subset=r["subset"],
                        law=r["law"],
                        connected=r["connected"],
                        order_count=len(O),
                        upper_miles=U,
                        fixed_limit_pct=fixed,
                        refit_limit_pct=refit,
                    )
                )
    assert len(details) == len(rows) == 59616
    results = []
    for name in ["all", "connected"] + [c["county"] for c in m.panels()]:
        subset = [
            t
            for t in details
            if name == "all" or (name == "connected" and int(t["connected"])) or t["county"] == name
        ]
        for tol in (0.5, 1, 2, 3, 5):
            easy = sum(t["fixed_limit_pct"] <= tol for t in subset)
            passed = sum(t["refit_limit_pct"] <= tol for t in subset)
            n = len(subset)
            results.append(
                dict(
                    group=name,
                    tolerance_pct=tol,
                    n=n,
                    fixed_pass=easy,
                    fixed_pass_pct=100 * easy / n,
                    need_lp=n - easy,
                    extra_pass_after_lp=passed - easy,
                    passed_pct=100 * passed / n,
                    unresolved=n - passed,
                )
            )
    for filename, data in [("upper.csv", details), ("screen.csv", results)]:
        with (HERE / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    run()
