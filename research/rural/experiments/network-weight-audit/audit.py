"""Certify fixed cut vectors on small terminal-road panels and check batch sensitivity."""

from compare import *
from collections import defaultdict


def scale_feasible(x, M, dist):
    w = np.maximum(x, 0.0)
    return w / max(1.0, np.max((M @ w) / dist))


def fitted(h, M, dist):
    res = linprog(-h, A_ub=M, b_ub=dist, method="highs")
    assert res.success, res.message
    return scale_feasible(res.x, M, dist)


def uniform_weights(M, dist, G, T, h):
    """Maximize the minimum fraction of tour length recovered over every nonempty subset.
    Among ties, maximize the original nominal objective (with tiny downward slack).
    """
    A = np.vstack([np.c_[M, np.zeros(len(M))], np.c_[-G, T]])
    rhs = np.r_[dist, np.zeros(len(T))]
    res = linprog(np.r_[np.zeros(M.shape[1]), -1.0], A_ub=A, b_ub=rhs, method="highs")
    assert res.success, res.message
    gamma = max(0.0, min(1.0, -res.fun) - 1e-8)
    res2 = linprog(-h, A_ub=np.vstack([M, -G]), b_ub=np.r_[dist, -gamma * T], method="highs")
    assert res2.success, res2.message
    w = scale_feasible(res2.x, M, dist)
    assert (G @ w / T).min() >= gamma - 1e-7
    return w


def report():
    groups = defaultdict(list)
    with open(HERE / "per_query.csv") as f:
        for row in csv.DictReader(f):
            groups[row["county"]].append(row)
    details = []
    cert = []
    weights = []
    for case in m.panels():
        name = case["county"]
        d, ell, cnt = m.make_arrays(case)
        n = len(ell)
        S = m.incidence(n)[1:]
        T = m.exact_table(d)[1:]
        A = m.ballfamily(d)
        M, dist = cuts_metric(d, A)
        G = 2.0 * (S @ A.T > 0.0)
        nom = m.occ(A @ np.repeat(1 / n, n), 4)
        w0 = fitted(nom, M, dist)
        wr = uniform_weights(M, dist, G, T, nom)
        for w in (w0, wr):
            assert np.max(M @ w - dist) < 1e-8 and w.min() >= 0
            assert max(G @ w - T) < 1e-7
        for i in range(len(A)):
            weights.append(
                dict(
                    county=name,
                    cut_mask=sum(2**j for j in range(n) if A[i, j]),
                    fixed=w0[i],
                    uniform_guard=wr[i],
                )
            )
        cert.append(
            dict(
                county=name,
                sets=len(T),
                fixed_worst_pct=100 * max(0.0, 1 - (G @ w0 / T).min()),
                fixed_witness_mask=int(1 + (G @ w0 / T).argmin()),
                uniform_worst_pct=100 * max(0.0, 1 - (G @ wr / T).min()),
                uniform_witness_mask=int(1 + (G @ wr / T).argmin()),
            )
        )
        print(cert[-1], flush=True)
        P = m.cases(n, cnt)
        idx = np.flatnonzero((P > 0).sum(1) >= 2)
        P = P[idx]
        mass = P @ A.T
        from4 = np.array([fitted(h, M, dist) for h in m.occ(mass, 4)])
        for b in range(3, 9):
            h = m.occ(mass, b)
            local = m.local(P, b, ell)
            adapt_b = local + 2 * h @ fitted(m.occ(A @ np.repeat(1 / n, n), b), M, dist)
            adapt_p = local + 2 * (h * from4).sum(1)
            guarded = local + 2 * h @ wr
            fixed = local + 2 * h @ w0
            for j, k in enumerate(idx):
                r = groups[name][(b - 3) * len(P) + j].copy()
                assert int(r["b"]) == b and int(r["subset"]) == 1 + k % (2**n - 1)
                ex = float(r["exact"])
                refit = float(r["refit"])
                assert abs(float(r["fixed"]) - fixed[j]) < 1e-7
                assert max(adapt_b[j], adapt_p[j], guarded[j]) <= refit + 1.0e-7
                assert (
                    min(guarded[j], fixed[j])
                    >= ex
                    * (1 - max(cert[-1]["fixed_worst_pct"], cert[-1]["uniform_worst_pct"]) / 100)
                    - 1e-7
                )
                assert guarded[j] >= ex * (1 - cert[-1]["uniform_worst_pct"] / 100) - 1e-7
                if b == 4:
                    assert abs(adapt_p[j] - refit) < 1e-7
                r.update(
                    b_only_pct=100 * (ex - adapt_b[j]) / ex,
                    law_only_pct=100 * (ex - adapt_p[j]) / ex,
                    guard_pct=100 * (ex - guarded[j]) / ex,
                    pair_pct=100 * (ex - max(fixed[j], guarded[j])) / ex,
                    b4_reuse_loss_pp=100 * (refit - adapt_p[j]) / ex,
                )
                details.append(r)
    assert len(details) == 59616

    def save(path, rows):
        with (HERE / path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    save("certificates.csv", cert)
    save("weights.csv", weights)
    save("diagnostics.csv", details)
    out = []
    for category, rows in [
        ("all", details),
        ("connected", [r for r in details if int(r["connected"])]),
    ] + [(k, [r for r in details if r["county"] == k]) for k in groups]:
        for measure in [
            "fixed_pct",
            "b_only_pct",
            "law_only_pct",
            "refit_pct",
            "guard_pct",
            "pair_pct",
            "loss_freezing_pp",
            "b4_reuse_loss_pp",
        ]:
            vals = np.maximum([float(r[measure]) for r in rows], 0.0)
            wst = rows[np.argmax(vals)]
            out.append(
                dict(
                    group=category,
                    metric=measure,
                    n=len(vals),
                    mean=vals.mean(),
                    p95=np.quantile(vals, 0.95),
                    maximum=vals.max(),
                    above_1=int((vals > 1).sum()),
                    witness_county=wst["county"],
                    witness_mask=wst["subset"],
                    witness_law=wst["law"],
                    witness_b=wst["b"],
                )
            )
    save("summary.csv", out)


if __name__ == "__main__":
    report()
