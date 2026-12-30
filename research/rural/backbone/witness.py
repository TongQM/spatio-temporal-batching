"""All displayed costs re-evaluated directly from distances and gateway sets.
Synthetic masses, with both endpoints and midpoint strictly inside the simplex."""

from check import np, it, json, ROOT, tsp, mobius, incidence, pois


def value4(c, p):
    # Direct ordered draw enumeration for b=4
    ids = 1 << np.arange(len(p))
    s = ids[:, None] | ids[None, :]
    prob = p[:, None] * p[None, :]
    return np.sum(
        prob[:, :, None, None]
        * prob[None, None, :, :]
        * c[s[:, :, None, None] | s[None, None, :, :]]
    )


def evaluate(D):
    c = tsp(D)
    w = mobius(c)
    n = len(D) - 1
    project = np.eye(n) - np.ones((n, n)) / n
    A = incidence(n)
    G = A @ project
    records = {}
    for mode in ["periodic", "count"]:
        best = None
        for eta in [0.08, 0.25, 0.5]:
            # Each step of a one-dimensional mean-preserving shift starts at a strictly positive mass vector
            ps = (1 - eta) * (A[1:] / A[1:].sum(1)[:, None]) + eta / n
            X = ps @ A.T
            W = -w[None, :] * (16 * np.exp(-4 * X) if mode == "periodic" else 12 * (1 - X) ** 2)
            H = (W @ (G[:, :, None] * G[:, None, :]).reshape(len(w), -1)).reshape(-1, n, n)
            lam, v = np.linalg.eigh(H)
            U = v[:, :, -1] @ project
            for i in np.where(lam[:, -1] > 1e-7)[0]:
                p = ps[i]
                delta = 0.85 * np.min(p / (abs(U[i]) + 1e-15)) * U[i]
                zs = np.array([p - delta, p, p + delta])
                costs = (
                    1 - np.exp(-4 * (A @ zs.T)) if mode == "periodic" else 1 - (1 - A @ zs.T) ** 4
                ).T @ w
                gap = (costs[0] + costs[-1]) / 2 - costs[1]
                if gap > 1e-8 and (best is None or gap > best[0]):
                    best = (gap, zs)
        if best:
            gap, zs = best
            assert (
                np.all(zs > 0)
                and np.allclose(zs.sum(1), 1.0)
                and np.allclose(zs[1], (zs[0] + zs[2]) / 2)
            )
            values = [float(pois(c, 4 * p) if mode == "periodic" else value4(c, p)) for p in zs]
            exactgap = (values[0] + values[2]) / 2 - values[1]
            assert abs(gap - exactgap) < 1e-9 and exactgap > 0
            records[mode] = {
                "demand_shares": zs.tolist(),
                "tour_miles": values,
                "gap_miles": exactgap,
            }
        else:
            records[mode] = None
    return records


if __name__ == "__main__":
    out = {}
    for case in json.load(open(ROOT / "matrices.json")):
        district = case["county"]
        r = evaluate(np.array(case["dist_mi"]))
        print(district, [(k, v["gap_miles"] if v else None) for k, v in r.items()])
        out[district] = r
    (ROOT / "witnesses.json").write_text(json.dumps(out, indent=2))
