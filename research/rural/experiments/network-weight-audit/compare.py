"""Compare fixed and query-optimal cut weights on the original county queries."""

from pathlib import Path
import sys, csv
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "network-ca"
sys.path.insert(0, str(SRC))
import model as m
from run import connected


def cuts_metric(d, A):
    M = np.vstack((np.zeros(len(A)), A.T))
    i, j = np.triu_indices(len(d), 1)
    return abs(M[i] - M[j]), d[i, j]


def maximum(hits, M, dist):
    sol = linprog(
        -hits,
        A_ub=M,
        b_ub=dist,
        bounds=(0, None),
        method="highs",
        options={"primal_feasibility_tolerance": 1.0e-9, "dual_feasibility_tolerance": 1.0e-9},
    )
    assert sol.success, sol.message
    return -2 * sol.fun


def main():
    with open(SRC / "distances.csv") as file, open(HERE / "per_query.csv", "w", newline="") as dest:
        queries = iter(csv.DictReader(file))
        w = csv.writer(dest)
        w.writerow(
            [
                "county",
                "b",
                "subset",
                "law",
                "connected",
                "exact",
                "fixed",
                "refit",
                "fixed_pct",
                "refit_pct",
                "loss_freezing_pp",
            ]
        )
        for case in m.panels():
            d, ell, cnt = m.make_arrays(case)
            n = len(ell)
            A = m.ballfamily(d)
            M, dist = cuts_metric(d, A)
            M = csc_matrix(M)
            ok = set(connected(d[1:, 1:]))
            P = m.cases(n, cnt)
            keep = np.flatnonzero((P > 0).sum(1) >= 2)
            P = P[keep]
            ref = m.fit(d)
            mass = P @ A.T
            for b in range(3, 9):
                H = m.occ(mass, b)
                extras = m.local(P, b, ell)
                fixed = m.evaluate(P, b, ell, ref)
                for j, k in enumerate(keep):
                    orig = next(queries)
                    mask = 1 + k % (2**n - 1)
                    assert (
                        case["county"],
                        str(b),
                        str(mask),
                        ["equal", "sqrt", "count"][k // (2**n - 1)],
                    ) == tuple(orig[key] for key in ["county", "b", "subset", "law"])
                    F = float(orig["lower_miles"])
                    assert abs(fixed[j] - F) < 1.0e-7
                    E = float(orig["exact_miles"])
                    R = extras[j] + maximum(H[j], M, dist)
                    assert F - 1.0e-7 <= R <= E + 1.0e-7, (F, R, E)
                    R = max(F, min(R, E))
                    w.writerow(
                        [
                            case["county"],
                            b,
                            mask,
                            orig["law"],
                            int(mask in ok),
                            E,
                            F,
                            R,
                            100 * (E - F) / E,
                            100 * (E - R) / E,
                            100 * (R - F) / E,
                        ]
                    )
                dest.flush()
                print(case["county"], b, len(P), flush=True)
        assert next(queries, None) is None


if __name__ == "__main__":
    main()
