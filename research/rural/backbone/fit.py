"""Offline lower and upper bounds for every demand law and batch size.
Requires numpy and scipy. Costs in miles. Subset mask convention in check.py.
"""

from check import ROOT, np, json, tsp, incidence, mobius, TOL
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack


def fit(d):
    c = tsp(d)
    n = len(d) - 1
    a = incidence(n)[1:]
    y = csr_matrix((a @ a.T == 0).astype(float))
    w = mobius(c)[1:]
    c = c[1:]
    k = len(c)
    if w.min() < -TOL:
        # m_A >=0, W=sum m_A, rho in [0,1]
        one = np.ones((k, 1))
        zero = np.zeros((k, 1))
        upper = hstack([-y, one, zero])
        lower = hstack([y, -one, c[:, None]])
        res = linprog(
            np.r_[np.zeros(k + 1), -1.0],
            A_ub=vstack([upper, lower]),
            b_ub=np.r_[c, np.zeros(k)],
            A_eq=np.r_[np.ones(k), -1.0, 0.0][None, :],
            b_eq=[0.0],
            bounds=[(0, None)] * (k + 1) + [(0, 1)],
            method="highs",
            options=dict(primal_feasibility_tolerance=1.0e-9, dual_feasibility_tolerance=1.0e-9),
        )
        assert res.success, res.message
        w = res.x[:k]
        optimum = -res.fun
    else:
        optimum = 1.0
    w = np.where(w < 1.0e-10, 0.0, w)
    w /= max(1.0, np.max((w.sum() - y @ w) / c))
    ratios = ((a @ a.T > 0) @ w) / c
    rho = float(np.min(ratios))
    assert abs(rho - optimum) < 1.0e-7 and np.max(ratios) < 1.0 + 1e-10
    return {
        "rho": rho,
        "upper_excess": 1 / rho - 1,
        "lower_shortfall": 1.0 - rho,
        "weights_by_subset_mask_mi": {str(i + 1): float(x) for i, x in enumerate(w) if x > 0},
    }


if __name__ == "__main__":
    out = {}
    for case in json.loads((ROOT / "matrices.json").read_text()):
        d = np.array(case["dist_mi"])
        r = fit(d)
        out[case["county"]] = r
        print(
            case["county"],
            r["rho"],
            r["lower_shortfall"],
            r["upper_excess"],
            len(r["weights_by_subset_mask_mi"]),
            flush=True,
        )
    (ROOT / "bounds.json").write_text(json.dumps(out, indent=2))
