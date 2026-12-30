from study import *


def test(r):
    g = Net(r)
    key = r["type"]
    p = pd.read_csv(T / "all-pairs.csv").query("code==@key").copy()
    C = pd.read_csv(T / f"{key}-clusters.csv")
    idx = {u: z for z, u in enumerate(g.ids)}
    ids = np.array([idx[v] for v in C.osm_node])
    h = np.flatnonzero(C.is_hub)[0]
    dis = np.linalg.norm(g.xy - g.xy[ids[h]], axis=1) / mi
    a, b = g.ij.T
    v = g.xy[b] - g.xy[a]
    w = g.xy[a] - g.xy[ids[h]]
    tau = np.clip(-np.sum(v * w, axis=1) / np.maximum(np.sum(v * v, axis=1), 1e-12), 0, 1)
    seg = np.linalg.norm(w + tau[:, None] * v, axis=1) / mi
    for rad in [0.5, 1, 2]:
        keep = dis > rad
        use = seg > rad
        Md = csr_matrix((miles(g.ll[a[use]], g.ll[b[use]]), (a[use], b[use])), shape=g.M.shape)
        fw = dijkstra(Md, indices=ids)
        bw = dijkstra(Md.T.tocsr(), indices=ids)
        bound = g.bound(fw, bw)
        q = fw[:, ids]
        d = (q + q.T) / 2
        lower = np.minimum(q, bound)
        lower = (lower + lower.T) / 2
        i, j = p.i.to_numpy() - 1, p.j.to_numpy() - 1
        strict = (i != h) & (j != h) & keep[ids[i]] & keep[ids[j]]
        dist = np.where(strict, d[i, j], np.nan)
        ratio = dist / p.road_mi.to_numpy()
        assert (ratio[strict] > 0.99998).all()
        tag = {0.5: "half", 1: "one", 2: "two"}[rad]
        p["avoid_" + tag + "_mile_hub_mi"] = dist
        p["bound_check_" + tag] = np.where(strict, lower[i, j] >= d[i, j] - 1e-6, np.nan)
        assert (
            (lower[i, j][strict] / p.road_mi.to_numpy()[strict] >= 1.1) == (ratio[strict] >= 1.1)
        ).all()
        p["sensitive_" + tag] = np.where(strict, ratio >= 1.1, np.nan)
        p["disconnected_" + tag] = np.where(strict, ~np.isfinite(dist), np.nan)
        print(
            key,
            rad,
            "eligible",
            sum(strict),
            "disconnected",
            sum(np.isinf(dist)),
            ">=10%",
            sum(ratio >= 1.1),
            "max finite",
            np.max(ratio[np.isfinite(ratio)], initial=0),
        )
    return p


if __name__ == "__main__":
    pd.concat([test(r) for r in rows]).to_csv(
        T / "route-comparison.csv", index=False, float_format="%.6f"
    )
