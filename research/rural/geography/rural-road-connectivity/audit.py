from study import *


def one(r):
    key = r["type"]
    f = r["fips"]
    g = Net(r)
    C = pd.read_csv(T / f"{key}-clusters.csv")
    p = pd.read_csv(T / f"{key}-pairs.csv")
    rev = {v: i for i, v in enumerate(g.ids)}
    ids = np.array([rev[x] for x in C.osm_node])
    n = len(ids)
    h = np.flatnonzero(C.is_hub)[0]
    A = g.air(ids)
    Dij = dijkstra(g.M, indices=ids)[:, ids]
    D = (Dij + Dij.T) * 0.5
    i, j = np.triu_indices(n, 1)
    assert np.max(abs(D[i, j] - p.road_mi.values)) < 1e-6
    assert np.max(abs(A[i, j] - p.air_mi.values)) < 1e-6 and min(p.boundary_ok) == 1
    assert not any(p.extra_mi < 0)
    u = np.array([i for i in range(n) if i != h])
    sat = p.query("hub_pair==0")
    # Confirm each plotted path by an independent WGS84 geodesic sum.
    feats = json.loads((T / f"{key}-routes.geojson").read_text())["features"]
    for feat, record in zip(feats, p.to_dict("records")):
        for geom, field in zip(feat["geometry"]["coordinates"], ["forward_mi", "reverse_mi"]):
            v = np.array(geom)
            assert abs(abs(geod.line_length(*v.T)) / mi - record[field]) < 1e-5
        assert record["origin"] == feat["properties"]["origin"]
    # Sensitivity to road surface. A routing penalty affects path selection only.
    toavoid = csr_matrix(
        (1 + np.isin(g.surface, list(dry)).astype(float), (g.ij[:, 0], g.ij[:, 1])), shape=g.M.shape
    )
    penalty = g.M.multiply(toavoid).tocsr()
    _, pr = dijkstra(penalty, indices=ids, return_predecessors=True)
    R = np.zeros((n, n))
    for z, node in enumerate(ids):
        for b, y in enumerate(ids):
            if z == b:
                continue
            seq = path(pr, z, y)
            v = g.ll[seq]
            R[z, b] = abs(geod.line_length(*v.T)) / mi
    R = (R + R.T) / 2
    assert (R >= D - 1e-6).all()
    p["road_mi_penalized_loose"] = R[i, j]
    # Verify fitted grouping, and compare all possible hubs on the same OD set.
    cuts = []
    for anchor in range(n):
        stat, L = radial(D, anchor)
        Q = np.where(L[i] == L[j], np.abs(D[i, anchor] - D[j, anchor]), D[i, anchor] + D[j, anchor])
        err = np.abs(Q - D[i, j]).sum()
        cuts.append(
            dict(
                code=key,
                hub=C.iloc[anchor].place,
                main=anchor == h,
                arm_count=stat["rays"],
                err_total_miles=err,
                fixed_panel_error=err / D[i, j].sum(),
                nonhub_error=stat["starerror"],
            )
        )
    del pr
    S = pd.DataFrame(cuts)
    pick0 = S.loc[S.fixed_panel_error.idxmin()]
    inarm = sat[sat.fit_same_arm == 1]
    across = sat[sat.fit_same_arm == 0]
    check = dict(
        code=key,
        county=r["county"],
        across_pairs=len(across),
        same_pairs=len(inarm),
        mean_cross_saving=across.shortcut_mi.mean(),
        mean_same_overrun=inarm.fit_abs_error.mean(),
        cross_share_road_via=across.road_mi.sum() / across.via_hub_mi.sum(),
        same_fit_ratio=inarm.fit_mi.sum() / inarm.road_mi.sum(),
        cross90=across.star90.mean(),
        mean_star_overpay=sat.shortcut_mi.mean(),
        best_same_panel=pick0.hub,
        best_same_err=pick0.fixed_panel_error,
        ref_same_err=S.loc[h, "fixed_panel_error"],
        loosefactor_median=np.median(R[i, j] / A[i, j]),
        loosefactor_extra=np.median(R[i, j] - A[i, j]),
        loosefactor_maxchange=(R - D).max(),
        loosefactor_meanchange=(R - D)[i, j].mean(),
        n_audit=len(p),
    )
    print(key, check, flush=True)
    return p, check, S


if __name__ == "__main__":
    agg = [one(r) for r in rows]
    for name, df in zip(
        ["all-pairs", "audit", "fixed-panel-hubs"],
        [
            pd.concat([a[0] for a in agg]),
            pd.DataFrame([a[1] for a in agg]),
            pd.concat([a[2] for a in agg]),
        ],
    ):
        df.to_csv(T / (name + ".csv"), index=False, float_format="%.6f")
