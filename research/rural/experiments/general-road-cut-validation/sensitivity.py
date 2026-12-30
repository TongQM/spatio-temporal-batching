"""Equal-site demand for batch four, on the road skeleton when one-way links are made undirected."""

from cuts import *
from reference import tours, brute, farthest


def run(code):
    tag = "union-" + code.upper()
    E, L, xy, G, mass, dist, meta = get(tag)
    p = mass[0]
    n = 65536
    b = 4
    nodes = np.unique(np.r_[0, E[p > 0].ravel()])
    F = np.full(len(xy), -1, np.int64)
    F[nodes] = np.arange(len(nodes))
    D = np.empty((len(nodes), len(nodes)))
    for k in range(0, len(nodes), 128):
        D[k : k + 128] = dijkstra(G, indices=nodes[k : k + 128])[:, nodes]
    rng = np.random.default_rng(808 + ord(code.lower()))
    ed = rng.choice(len(E), (n, b), p=p)
    u = rng.random((n, b))
    R = tours(E, L, F, D, dist[nodes], ed, u)
    assert abs(brute(ed[0], u[0], L, F[E], D) - R[0, 0]) < 1e-7
    d = R[:, 0] - R[:, 1]
    ref = farthest(E, L, dist, mass)[b][0] + d.mean()
    generate(tag, 6)
    B, cap, a, c, _ = load(tag, 6)
    h = evaluate(a[0], c[0], 4)
    w, dt = fit(B, cap, h, "highs-ipm")
    out = dict(
        county=meta["county"],
        reference=ref,
        se=d.std(ddof=1) / np.sqrt(n),
        lower=w @ h,
        pct=100 * (1 - w @ h / ref),
        sites=meta["accepted"],
    )
    print(out, flush=True)
    pd.DataFrame([out]).to_csv(root / f"{code.lower()}-physical.csv", index=False)


if __name__ == "__main__":
    for tag in sys.argv[1] if len(sys.argv) > 1 else "edbac":
        run(tag)
