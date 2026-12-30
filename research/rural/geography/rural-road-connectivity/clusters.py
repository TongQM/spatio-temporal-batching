from pathlib import Path
import os
import json, numpy as np, pandas as pd, geopandas as gp
from sklearn.cluster import DBSCAN
from pyproj import Transformer
from scipy.spatial import cKDTree

P = Path(__file__).resolve().parent
prior = P.parent / "rural-address-road-maps"
prev = P.parent / "rural-demand-typology/raw"
raw = P / "raw"
rows = json.loads((prior / "map-data-summary.json").read_text())


def data(r):
    f = r["fips"]
    crs = r["crs"]
    points = gp.read_file(prior / f"points-{r['type']}-{f}.geojson").to_crs(crs)
    pts = np.column_stack([points.geometry.x, points.geometry.y])
    places = gp.read_file(prev / f"places_{f[:2]}.zip").to_crs(crs)
    pc = places.geometry.representative_point()
    xy = np.c_[pc.x, pc.y]
    return pts, places, xy


def groups(r, eps=450, n=20, minsize=50):
    pts, places, xy = data(r)
    lab = DBSCAN(eps=eps, min_samples=n, algorithm="kd_tree").fit_predict(pts)
    out = []
    for i in np.unique(lab[lab >= 0]):
        p = pts[lab == i]
        if len(p) < minsize:
            continue
        center = np.median(p, axis=0)
        idx = np.argmin(np.linalg.norm(p - center, axis=1))
        cp = p[idx]
        k = np.argmin(np.linalg.norm(xy - cp, axis=1))
        distance = np.linalg.norm(xy[k] - cp)
        out.append(dict(lab=i, n=len(p), xy=cp, place=places.iloc[k].NAME, dist=distance, pts=p))
    return pts, sorted(out, key=lambda z: -z["n"])


if __name__ == "__main__":
    for r in rows:
        for args in [(450, 20, 40), (600, 15, 35), (350, 25, 40)]:
            pts, g = groups(r, *args)
            print(r["county"], args, len(g), sum(z["n"] for z in g), len(pts))
            print(
                " ".join(f"{z['place']}({z['dist'] / 1000:.1f}) {z['n']}" for z in g[:17]),
                flush=True,
            )
