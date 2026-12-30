from network import *
from functools import lru_cache
import itertools, sys
import networkx as nx

T = P / "results"
T.mkdir(exist_ok=True)
hubname = {
    "A": "Woodward",
    "B": "Montgomery City",
    "C": "Sandusky",
    "D": "Tillamook",
    "E": "Goldfield",
}


@lru_cache(None)
def models(n):
    def partitions(a, m):
        if len(a) == n:
            yield a
        else:
            for z in range(m + 2):
                yield from partitions(a + [z], max(z, m))

    L = np.array(list(partitions([0], 0)), np.int8)
    i, j = np.triu_indices(n, 1)
    return L, L.max(1) + 1, (L[:, i] == L[:, j]).astype(float)


def radial(D, h):
    ix = np.delete(np.arange(len(D)), h)
    u, v = np.triu_indices(len(ix), 1)
    i = ix[u]
    j = ix[v]
    d = D[i, j]
    via = D[i, h] + D[j, h]
    same = np.abs(D[i, h] - D[j, h])
    L, k, match = models(len(ix))
    a = np.abs(d - via)
    b = np.abs(d - same)
    loss = (a.sum() + np.sum(match * (b - a)[None, :], axis=1)) / d.sum()
    ix0 = np.lexsort((k, loss.round(10)))[0]
    lab = np.full(len(D), -1)
    lab[ix] = L[ix0]
    fit = np.where(lab[i] == lab[j], same, via)
    stats = dict(
        hidx=h,
        satpairs=len(d),
        rays=int(k[ix0]),
        starerror=loss[ix0],
        corridor=loss[k <= 2].min(),
        pure=a.sum() / d.sum(),
        hubratio=d.sum() / via.sum(),
        via90=np.mean(d / via >= 0.9),
        via95=np.mean(d / via >= 0.95),
        via85=np.mean(d / via >= 0.85),
        mean_ratio=np.mean(d / via),
        mae=np.abs(fit - d).mean(),
        overlap=np.median((via - d) / (via - same)),
        paired90=int((d / via >= 0.9).sum()),
    )
    return stats, lab


def label(z, r, idx):
    key = r["type"]
    rename = {
        "A": {2: "Woodward S", 4: "Woodward W", 6: "Woodward SE", 8: "Woodward E"},
        "C": {0: "Lexington coast", 1: "Port Sanilac S"},
        "E": {2: "Dyer area", 3: "South site", 4: "Tonopah fringe"},
    }
    return rename.get(key, {}).get(idx, z["place"])


def conn_data(r, g, sel):
    xy = np.array([z["xy"] for z in sel])
    ids, ds = g.snap(xy)
    fw, bw, pr = g.matrix(ids)
    rawD = fw[:, ids]
    D = (rawD + rawD.T) / 2
    A = g.air(ids)
    assert (np.abs(rawD - bw[:, ids].T) < 1e-6).all()
    assert (D - A >= -1e-5).all()
    bound = g.bound(fw, bw)
    return ids, ds, fw, bw, pr, rawD, D, A, bound


def describe(D, A, h):
    i, j = np.triu_indices(len(D), 1)
    d = D[i, j]
    a = A[i, j]
    return dict(
        npair=len(d),
        median_air=np.median(a),
        median_road=np.median(d),
        median_extra=np.median(d - a),
        mean_extra=np.mean(d - a),
        median_ratio=np.median(d / a),
        p90_ratio=np.quantile(d / a, 0.9),
        mean_ratio_air=np.mean(d / a),
        p90_extra=np.quantile(d - a, 0.9),
        max_extra=(d - a).max(),
        max_ratio=(d / a).max(),
        ratio_sums=d.sum() / a.sum(),
    )


def check_sites(g, sel, h, ids, lab):
    rng = np.random.default_rng(32026)
    test = []
    err = []
    for z, orig in zip(sel, ids):
        x = z["pts"]
        v = np.argsort(rng.random(len(x)))
        ix, d = g.snap(x[v])
        ok = (d < 500) & (ix != orig)
        if not ok.any():
            print("no valid site!", z["place"])
            return {}
        test.append(ix[ok][:12])
        err.extend(d[ok][:12])
    if min(map(len, test)) < 12:
        print("sample sparse", list(map(len, test)))
    K = np.cumsum([0] + list(map(len, test)))
    allid = np.concatenate(test + [[ids[h]]])
    vec, inv = np.unique(allid, return_inverse=True)
    # Retain only the requested vertices in memory.
    H = np.vstack(
        [dijkstra(g.M, indices=a)[:, vec] for a in np.array_split(vec, int(len(vec) / 8) + 1)]
    )
    R = (H + H.T)[np.ix_(inv, inv)] / 2
    A = g.air(allid)
    m = []
    w = []
    for i, j in itertools.combinations(range(len(ids)), 2):
        I = np.arange(K[i], K[i + 1])
        J = np.arange(K[j], K[j + 1])
        d = R[np.ix_(I, J)]
        a = A[np.ix_(I, J)]
        m.append([np.median(d / a), np.median(d - a)])
        if h in [i, j]:
            continue
        u = R[I, -1][:, None]
        v = R[J, -1][None, :]
        fit = np.abs(u - v) if lab[i] == lab[j] else u + v
        w.append([np.abs(fit - d).mean(), d.mean(), np.mean(d / (u + v) >= 0.9), np.mean(u + v)])
    w = np.array(w)
    m = np.array(m)
    return dict(
        check_sites=int(K[-1]),
        check_maxsnap=max(err),
        check_fit=w[:, 0].sum() / w[:, 1].sum(),
        check_via90=w[:, 2].mean(),
        check_ratio=w[:, 1].sum() / w[:, 3].sum(),
        check_med_airratio=np.median(m[:, 0]),
        check_med_extra=np.median(m[:, 1]),
    )


def run(r):
    f = r["fips"]
    key = r["type"]
    g = Net(r)
    pts, sel = pick(r)
    n = len(sel)
    names = [label(z, r, j) for j, z in enumerate(sel)]
    h = names.index(hubname[key])
    ids, ds, fw, bw, pr, rawD, D, A, bound = conn_data(r, g, sel)

    def fix(s):
        return dict(county=r["county"], code=key, **s)

    st, lab = radial(D, h)
    info = fix(
        dict(
            hub=names[h],
            n=n,
            layer=r["point_source"],
            N=len(pts),
            mapped=sum(z["n"] for z in sel),
            snap_max=ds.max(),
            stamp=g.stamp,
            nodes=len(g.ll),
            core=len(g.pool),
            ways=g.ways,
            used=g.kept,
            uncert=int(np.sum(bound + 1e-7 < rawD)),
            **st,
            **describe(D, A, h),
        )
    )
    alt = []
    sens = []
    for a in range(n):
        s, l = radial(D, a)
        alt.append(fix(dict(anchor=names[a], main=int(a == h), **s)))
    H = (fw + bw) / 2
    use = np.delete(np.arange(n), h)
    sums = H[use].sum(0)
    best = int(np.argmin(sums))
    info["best_fixed_arms"] = np.triu(D[np.ix_(use, use)], 1).sum() / ((len(use) - 1) * sums[best])
    info["optimal_hub_lon"], info["optimal_hub_lat"] = g.ll[best]
    info["medoid_mi"] = D[h].sum()
    info["best_hub_shift"] = H[h, best]
    info["best_ref"] = max(alt, key=lambda z: z["hubratio"])["anchor"]
    info["best_ref_eta"] = max(z["hubratio"] for z in alt)
    info["min_fit"] = min(z["starerror"] for z in alt)
    info["best_fit_hub"] = min(alt, key=lambda z: z["starerror"])["anchor"]
    W = np.array([z["n"] for z in sel], float)
    ix, jx = np.triu_indices(n, 1)
    sat = (ix != h) & (jx != h)
    i = ix[sat]
    j = jx[sat]
    weights = W[i] * W[j]
    info["weighted_ratio"] = np.average(D[i, j], weights=weights) / np.average(
        D[i, h] + D[j, h], weights=weights
    )
    info["weighted_via90"] = np.average(D[i, j] / (D[i, h] + D[j, h]) >= 0.9, weights=weights)
    # Exact shortest or tied shortest passing within a one-mile disk of the hub.
    near = np.flatnonzero(np.linalg.norm(g.xy - g.xy[ids[h]], axis=1) <= mi)
    tab = []
    tracks = []
    edges = {}
    cs = []
    letters = "ABCDEFGHIJKLMN"
    for i, z in enumerate(sel):
        ll = g.ll[ids[i]]
        cs.append(
            fix(
                dict(
                    id=i + 1,
                    place=names[i],
                    count=z["n"],
                    is_hub=int(i == h),
                    spoke="H" if i == h else letters[lab[i]],
                    radius_mi=D[i, h],
                    snap_m=ds[i],
                    lon=ll[0],
                    lat=ll[1],
                    osm_node=g.ids[ids[i]],
                )
            )
        )
    for i, j in zip(ix, jx):
        a, d = A[i, j], D[i, j]
        v = D[i, h] + D[j, h]
        paths = [path(pr, m, ids[k]) for m, k in [(i, j), (j, i)]]
        directional = []
        surf = []
        off = []
        roads = []
        for seq in paths:
            uv = list(zip(seq, seq[1:]))
            ll = g.ll[seq]
            cost = miles(ll[1:], ll[:-1])
            assert (
                abs(cost.sum() - rawD[i if seq[0] == ids[i] else j, j if seq[0] == ids[i] else i])
                < 1e-5
            )
            surf.append(sum(dist for dist, p in zip(cost, uv) if g.surflookup[p] in dry))
            off.append(sum(dist for dist, p in zip(cost, uv) if g.surflookup[p] == "?"))
            rd = collections.Counter()
            for p, t in zip(uv, cost):
                rd[g.roadlookup[p]] += t
            roads.append(" / ".join([k for k, t in rd.most_common() if k][:4]))
        for m, k in [(i, j), (j, i)]:
            bestvia = np.min(fw[m, near] + bw[k, near])
            directional.append(int(bestvia - rawD[m, k] < 1e-6))
        fit = v if lab[i] != lab[j] else abs(D[i, h] - D[j, h])
        hubpair = h in (i, j)
        rec = fix(
            dict(
                i=i + 1,
                j=j + 1,
                origin=names[i],
                destination=names[j],
                hub_pair=int(hubpair),
                air_mi=a,
                road_mi=d,
                extra_mi=d - a,
                stretch=d / a,
                forward_mi=rawD[i, j],
                reverse_mi=rawD[j, i],
                via_hub_mi=v,
                shortcut_mi=v - d,
                road_over_via=d / v if not hubpair else None,
                star90=int(d / v >= 0.9) if not hubpair else None,
                hub_disk_both=min(directional) if not hubpair else None,
                fit_mi=fit,
                fit_same_arm=int(lab[i] == lab[j]),
                fit_abs_error=abs(d - fit),
                boundary_ok=int(
                    bound[i, j] + 1e-7 >= rawD[i, j] and bound[j, i] + 1e-7 >= rawD[j, i]
                ),
                known_loose_mi=np.mean(surf),
                unclassified_surface_mi=np.mean(off),
                roads=roads[0],
            )
        )
        tab.append(rec)
        tracks.append(
            dict(
                type="Feature",
                properties=dict(
                    code=key, i=int(i + 1), j=int(j + 1), origin=names[i], destination=names[j]
                ),
                geometry=dict(
                    type="MultiLineString", coordinates=[g.ll[seq].tolist() for seq in paths]
                ),
            )
        )
    (T / f"{key}-routes.geojson").write_text(
        json.dumps(dict(type="FeatureCollection", features=tracks), separators=(",", ":"))
    )
    info["near_hub"] = np.mean([z["hub_disk_both"] for z in tab if not z["hub_pair"]])
    info["loose_pairs"] = sum(z["known_loose_mi"] > 0 for z in tab)
    info["unreported_share"] = sum(z["unclassified_surface_mi"] for z in tab) / sum(
        z["road_mi"] for z in tab
    )
    info["arm_names"] = " | ".join(
        " + ".join(names[i] for i in sorted(range(n), key=lambda k: D[k, h]) if lab[i] == k0)
        for k0 in range(st["rays"])
    )
    print(
        key,
        {
            k: round(float(info[k]), 3)
            for k in [
                "n",
                "uncert",
                "snap_max",
                "median_extra",
                "median_ratio",
                "via90",
                "hubratio",
                "near_hub",
                "best_fixed_arms",
                "starerror",
                "corridor",
                "min_fit",
                "weighted_ratio",
                "loose_pairs",
            ]
        },
        info["arm_names"],
        flush=True,
    )
    # Hold the operational hub fixed for cluster-definition checks.
    for eps, c, cap in [(350, 25, 10), (600, 15, 10), (450, 20, 7)]:
        _, extra = pick(r, eps, c, 40, 5000, cap)
        xy = np.array([z["xy"] for z in extra])
        close = np.linalg.norm(xy - sel[h]["xy"], axis=1) < 5000
        nid, snap = g.snap(xy[~close])
        nid = np.r_[ids[h], nid]
        m = dijkstra(g.M, indices=nid)[:, nid]
        dd = (m + m.T) / 2
        if len(dd) >= 4 and len(dd) <= 10:
            res, _ = radial(dd, 0)
            sens.append(
                fix(
                    dict(
                        eps=eps,
                        min_samples=c,
                        cap=cap,
                        n=len(dd),
                        snap_max=max(snap),
                        **res,
                        **describe(dd, g.air(nid), 0),
                    )
                )
            )
        else:
            sens.append(fix(dict(eps=eps, min_samples=c, cap=cap, n=len(dd))))
    info.update(check_sites(g, sel, h, ids, lab))
    del g, fw, bw, pr, H
    # Surface sensitivity. Keep original endpoints, flag inaccessible ones.
    g = Net(r, hard=True)
    assert np.array_equal(g.ids[0:0], ids[0:0])
    idx = {int(npid): i for i, npid in enumerate(g.ids)}
    pool = set(g.pool)
    hid = np.array([idx.get(int(z["osm_node"]), -1) for z in cs])
    valid = np.array([u in pool for u in hid])
    R = np.full((n, n), np.nan)
    if valid.any():
        m = dijkstra(g.M, indices=hid[valid])[:, hid[valid]]
        R[np.ix_(valid, valid)] = (m + m.T) * 0.5
    for z in tab:
        z["avoid_tagged_loose_mi"] = R[z["i"] - 1, z["j"] - 1]
    info["hard_n"] = np.isfinite(R[ix, jx]).sum()
    info["hard_med"] = np.nanmedian(R[ix, jx] / A[ix, jx])
    for k, x in [
        ("clusters", cs),
        ("pairs", tab),
        ("summary", [info]),
        ("hubs", alt),
        ("sensitivity", sens),
    ]:
        pd.DataFrame(x).to_csv(T / f"{key}-{k}.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    for r in rows:
        if len(sys.argv) > 1 and r["type"] not in sys.argv[1:]:
            continue
        if (raw / (r["fips"] + ".json.gz")).exists():
            run(r)
    for k in ["clusters", "pairs", "summary", "hubs", "sensitivity"]:
        tables = [pd.read_csv(p) for p in sorted(T.glob("?-" + k + ".csv"))]
        if tables:
            pd.concat(tables, ignore_index=True).to_csv(
                T / (k + ".csv"), index=False, float_format="%.7f"
            )
