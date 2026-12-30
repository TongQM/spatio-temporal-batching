"""Independent checks on stored candidate distributions and exact tour samples.
No optimizer required to run this verification. Uses the preceding network validation package."""

from pathlib import Path
import sys, csv, json
import numpy as np
from scipy.sparse.csgraph import dijkstra

root = Path(__file__).resolve().parent
src = root.parent / "general-road-cut-validation"
sys.path.insert(0, str(src))
from common import get, farthest
from reference import tours, brute


def run(tag):
    E, L, xy, G, p, d, meta = get(tag)
    case = f"{tag}-b4-eps1"
    data = np.load(root / (case + "-flow.npz"))
    m = data["masses"]
    mu = data["nominal"]
    f = data["flow"]
    rr = data["roads"]
    stat = json.loads((root / (case + ".json")).read_text())
    assert np.min(m) >= -1.0e-9 and abs(m.sum() - 1) < 1e-8
    delta = np.zeros(len(E))
    delta[rr] = m - mu
    u, v = f - delta / 2, f + delta / 2
    residual = np.abs(
        np.bincount(E[:, 0], weights=u, minlength=len(xy))
        - np.bincount(E[:, 1], weights=v, minlength=len(xy))
    ).max()
    cost = np.sum(
        L
        * np.where(
            u * v >= 0, (abs(u) + abs(v)) / 2, (u * u + v * v) / (2 * np.maximum(abs(u - v), 1e-25))
        )
    )
    assert residual < 1.0e-7 and cost <= 1.0 + 1e-7
    q = np.zeros(len(L))
    q[rr] = np.maximum(m, 0)
    q /= q.sum()
    nodes = np.unique(np.r_[0, E[q > 0].ravel()])
    F = np.full(len(xy), -1, np.int64)
    F[nodes] = np.arange(len(nodes))
    D = np.empty((len(nodes), len(nodes)))
    for k in range(0, len(nodes), 128):
        D[k : k + 128] = dijkstra(G, indices=nodes[k : k + 128])[:, nodes]
    r = farthest(E, L, d, q[None])[4][0]
    n = 65536
    rng = np.random.default_rng(53184 + ord(tag))
    e = rng.choice(len(E), (n, 4), p=q)
    t = rng.random((n, 4))
    vals = tours(E, L, F, D, d[nodes], e, t)
    for j in range(4):
        assert abs(vals[j, 0] - brute(e[j], t[j], L, F[E], D)) < 1.0e-7
    a = vals[:, 0] - vals[:, 1]
    val = r + a.mean()
    se = a.std(ddof=1) / n**0.5
    # A single-county audit only needs the matching nominal reference.
    with (src / f"{tag}-ref.csv").open(newline="") as f:
        source = next(row for row in csv.DictReader(f) if row["b"] == "4" and row["law"] == "Sites")
    assert source["county"] == stat["county"]
    stat.update(
        max_node_imbalance=residual,
        nominal_TSP_est=float(source["reference"]),
        nominal_se=float(source["se"]),
        candidate_TSP_est=val,
        candidate_se=se,
        candidate_cut_shortfall_pct=100 * (1 - stat["lower"] / val),
        n_audit=n,
    )
    assert stat["gap"] < 0.0011
    print(tag, stat["county"], round(val, 3), round(se, 3), residual, cost, flush=True)
    (root / (case + "-audit.json")).write_text(json.dumps(stat, indent=2))


if __name__ == "__main__":
    for tag in sys.argv[1] if len(sys.argv) > 1 else "ABCDE":
        run(tag)
