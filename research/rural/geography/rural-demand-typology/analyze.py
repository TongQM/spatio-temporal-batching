from pathlib import Path
import json, numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from pyproj import CRS, Transformer
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score

P = Path(__file__).resolve().parent
sample = pd.read_csv(P / "sample.csv", dtype={"FIPS": str})
FEATURES = [
    "dominant_core_share",
    "dispersed_share",
    "log_effective_cores",
    "elongation",
    "log_radius90",
]


def load(fips, weight="POP100"):
    d = pd.DataFrame(json.loads((P / "raw" / f"{fips}_blocks.json").read_text())["records"])
    lon = d.INTPTLON.astype(float).to_numpy()
    lat = d.INTPTLAT.astype(float).to_numpy()
    crs = CRS.from_proj4(
        f"+proj=aeqd +lat_0={lat.mean()} +lon_0={lon.mean()} +datum=WGS84 +units=m"
    )
    tr = Transformer.from_crs(4326, crs, always_xy=True)
    x, y = tr.transform(lon, lat)
    return np.column_stack([x, y]) / 1000, d[weight].to_numpy(), d, crs


def features(fips, eps=1, weight="POP100"):
    xy, w, d, crs = load(fips, weight)
    keep = w > 0
    xy = xy[keep]
    w = w[keep]
    N = w.sum()
    p = w / N
    tree = cKDTree(xy)
    near = tree.query_ball_point(xy, 3)
    largest = max(w[js].sum() for js in near) / N
    # Common local density threshold, adjusted for housing-unit sensitivity only.
    minmass = 200 * eps**2 * (0.45 if weight == "HU100" else 1)
    labels = DBSCAN(eps=eps, min_samples=max(1, round(minmass))).fit_predict(xy, sample_weight=w)
    masses = np.array([w[labels == l].sum() for l in sorted(set(labels) - {-1})])
    assigned = masses.sum()
    eff = assigned**2 / (masses @ masses) if assigned else 1
    mean = p @ xy
    cov = ((xy - mean) * p[:, None]).T @ (xy - mean)
    eig = np.linalg.eigvalsh(cov)
    elong = 1 - np.sqrt(eig[0] / eig[1])
    rad = np.linalg.norm(xy - mean, axis=1)
    idx = np.argsort(rad)
    r90 = rad[idx][np.searchsorted(np.cumsum(p[idx]), 0.9)]
    major = sum(masses / N >= 0.05)
    return dict(
        FIPS=fips,
        dominant_core_share=largest,
        dispersed_share=1 - assigned / N,
        log_effective_cores=np.log1p(eff),
        effective_cores=eff,
        major_cores=major,
        elongation=elong,
        log_radius90=np.log(r90),
        radius90_km=r90,
        n_blocks=len(d),
        pop_total=int(d.POP100.sum()),
        housing_total=int(d.HU100.sum()),
    )


if __name__ == "__main__":
    f = pd.DataFrame([features(x) for x in sample.FIPS])
    allf = sample.merge(f, on="FIPS")
    allf.to_csv(P / "features.csv", index=False)
    X = StandardScaler().fit_transform(f[FEATURES])
    scores = []
    models = {}
    for k in range(2, 8):
        km = KMeans(k, n_init=100, random_state=20261202).fit(X)
        models[k] = km
        scores.append(
            {
                "k": k,
                "silhouette": silhouette_score(X, km.labels_),
                "smallest_group": int(np.bincount(km.labels_).min()),
                "sizes": np.bincount(km.labels_).tolist(),
            }
        )
    print(pd.DataFrame(scores).to_string(index=False), flush=True)
    k = max(scores, key=lambda x: x["silhouette"])["k"]
    km = models[k]
    allf["cluster"] = km.labels_ + 1
    reps = []
    for c in range(k):
        inds = np.flatnonzero(km.labels_ == c)
        rep = inds[np.argmin(cdist(X[inds], X[inds]).sum(axis=1))]
        reps.append(allf.iloc[rep].to_dict())
        print(
            "\nCLUSTER", c + 1, "REP", allf.iloc[rep].County_Name, allf.iloc[rep].State, flush=True
        )
        print(
            allf.iloc[inds][
                [
                    "County_Name",
                    "State",
                    "dominant_core_share",
                    "dispersed_share",
                    "effective_cores",
                    "elongation",
                    "radius90_km",
                ]
            ]
            .round(3)
            .to_string(index=False),
            flush=True,
        )
    allf.to_csv(P / "classified-counties.csv", index=False)
    # Sampling stability: refit on 80% of counties; compare predictions on all counties.
    rng = np.random.default_rng(8)
    aris = []
    for i in range(150):
        inds = rng.choice(len(X), size=40, replace=False)
        mod = KMeans(k, n_init=20, random_state=i).fit(X[inds])
        aris.append(adjusted_rand_score(km.labels_, mod.predict(X)))
    sens = []
    for eps, weight in [(0.75, "POP100"), (1.5, "POP100"), (1, "HU100")]:
        ff = pd.DataFrame([features(x, eps, weight) for x in sample.FIPS])
        xx = StandardScaler().fit_transform(ff[FEATURES])
        mod = KMeans(k, n_init=100, random_state=20261202).fit(xx)
        sens.append(
            {"eps_km": eps, "weight": weight, "ARI": adjusted_rand_score(km.labels_, mod.labels_)}
        )
    out = {
        "chosen_k": k,
        "features": FEATURES,
        "scores": scores,
        "representatives": reps,
        "subsample_ARI_median": float(np.median(aris)),
        "subsample_ARI_p10": float(np.quantile(aris, 0.1)),
        "sensitivity": sens,
        "sample_population": int(allf.pop_total.sum()),
        "sample_blocks": int(allf.n_blocks.sum()),
    }
    (P / "analysis-summary.json").write_text(json.dumps(out, indent=2))
    print("\nSTABILITY", out["subsample_ARI_median"], out["subsample_ARI_p10"], sens, flush=True)
