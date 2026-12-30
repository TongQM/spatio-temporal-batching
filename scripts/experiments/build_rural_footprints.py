#!/usr/bin/env python3
"""Footprints of 25 block groups for the small-town and rural regions, with descriptors.

Three Pennsylvania regions, each a different spatial shape, beside the Pittsburgh
footprint already in data/city_bg_lists:

  kiski     corridor: towns along the Kiskiminetas River, Saltsburg to Freeport
  indiana   town core plus hinterland: Indiana borough and the townships around it
  beaver    several hubs: Beaver County river towns (Beaver, Rochester, Monaca, Aliquippa)

Selection: start from the land block groups containing the towns, then add one
neighbouring land block group at a time (shared edge or corner), always the one
whose centroid is closest to the polyline through the towns (a single point for
indiana), until there are 25.  Only block groups in the listed counties qualify.
Each town must fall in its expected county or the script stops.

The depot is the centroid of the block group holding the region's main town:
Vandergrift, Indiana, Beaver.

Writes data/city_bg_lists/<region>.txt.  With --populations (an ACS 2023 table
B01003 .dat file) it also writes data/city_bg_populations/<region>.json and prints
area, population, density, mean distance to the depot, elongation and the share of
riders in the densest 20% of the area.  --map draws the four footprints.

Usage:
  python scripts/experiments/build_rural_footprints.py [--populations FILE] [--map PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SHAPEFILE = os.path.join(ROOT, "data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp")
N_BG = 25
CRS = "EPSG:2163"                 # the harness's coordinates (arrival_sweep.load_pittsburgh)

# (name, lat, lon, expected county FIPS); the first town holds the depot
REGIONS = {
    # Saltsburg (upstream) to Freeport (the river mouth): with only Apollo-Leechburg (5 km)
    # the footprint filled in around them (elongation 1.15); along the whole valley it is 7.4.
    "kiski": {"shape": "corridor", "counties": ("005", "063", "129"),
              "towns": [("Vandergrift", 40.6028, -79.5650, "129"), ("Saltsburg", 40.4859, -79.4517, "063"),
                        ("Apollo", 40.5814, -79.5664, "005"), ("Leechburg", 40.6273, -79.6056, "005"),
                        ("Freeport", 40.6737, -79.6848, "005")],
              "path": ["Saltsburg", "Apollo", "Vandergrift", "Leechburg", "Freeport"]},
    "indiana": {"shape": "core plus hinterland", "counties": ("063",),
                "towns": [("Indiana", 40.6215, -79.1525, "063")], "path": ["Indiana"]},
    "beaver": {"shape": "several hubs", "counties": ("007",),
               "towns": [("Beaver", 40.6953, -80.3048, "007"), ("Rochester", 40.7023, -80.2864, "007"),
                         ("Monaca", 40.6873, -80.2715, "007"), ("Aliquippa", 40.6187, -80.2551, "007")],
               "path": ["Beaver", "Rochester", "Monaca", "Aliquippa"]},
}


def load_bgs():
    import geopandas as gpd
    g = gpd.read_file(SHAPEFILE)
    g = g[g["ALAND"].astype(float) > 0].to_crs(CRS).reset_index(drop=True)
    g["cx"], g["cy"] = g.geometry.centroid.x, g.geometry.centroid.y
    return g


def town_points(spec):
    import geopandas as gpd
    from shapely.geometry import Point
    pts = gpd.GeoSeries([Point(lon, lat) for _, lat, lon, _ in spec["towns"]], crs="EPSG:4326").to_crs(CRS)
    return {t[0]: (p, t[3]) for t, p in zip(spec["towns"], pts)}


def grow(g, spec):
    from shapely.geometry import LineString
    import networkx as nx
    pts = town_points(spec)
    pool = g[g["COUNTYFP"].isin(spec["counties"])]
    seed = {}
    for name, (p, county) in pts.items():
        hit = pool[pool.contains(p)]
        if hit.empty:
            hit = g[g.contains(p)]
            got = hit["COUNTYFP"].iloc[0] if len(hit) else "none"
            raise RuntimeError(f"{name}: not inside a land block group of counties {spec['counties']} "
                               f"(found county {got})")
        if hit["COUNTYFP"].iloc[0] != county:
            raise RuntimeError(f"{name}: in county {hit['COUNTYFP'].iloc[0]}, expected {county}")
        seed[name] = int(hit.index[0])
    line = pts[spec["path"][0]][0] if len(spec["path"]) == 1 else \
        LineString([pts[n][0] for n in spec["path"]])
    dist = pool.geometry.centroid.distance(line)
    # Join consecutive towns by the chain of neighbouring block groups that stays near the
    # line (each step costs 1 + its distance from the line in 2 km units), so the footprint
    # is one piece; then fill from neighbours only, which keeps it one piece.
    G = nx.Graph()
    for i, j in _neighbour_pairs(pool):
        for a, b in ((i, j), (j, i)):
            G.add_edge(a, b)
    for u, v in G.edges:
        G[u][v]["w"] = 1.0 + (dist.loc[u] + dist.loc[v]) / 4000.0
    chosen = [seed[spec["towns"][0][0]]]
    for a, b in zip(spec["path"], spec["path"][1:]):
        for n in nx.shortest_path(G, seed[a], seed[b], weight="w"):
            if n not in chosen:
                chosen.append(int(n))
    for name in seed:
        if seed[name] not in chosen:
            chosen.append(seed[name])
    if len(chosen) > N_BG:
        raise RuntimeError(f"joining the towns already takes {len(chosen)} block groups (> {N_BG})")
    while len(chosen) < N_BG:
        cur = g.loc[chosen].geometry.union_all()
        cand = pool[~pool.index.isin(chosen) & pool.geometry.touches(cur)]
        if cand.empty:
            raise RuntimeError("no neighbouring block group left to add")
        chosen.append(int(dist.loc[cand.index].idxmin()))
    depot_idx = chosen[0]
    return chosen, depot_idx


def _neighbour_pairs(pool):
    """Block groups sharing an edge or a corner, as index pairs."""
    import geopandas as gpd
    j = gpd.sjoin(pool[["geometry"]], pool[["geometry"]], predicate="touches")
    return [(int(a), int(b)) for a, b in zip(j.index, j["index_right"]) if a < b]


def read_b01003(path, geoids):
    """Total population per block group from an ACS table-based summary file (pipe-delimited)."""
    want = {"1500000US" + x for x in geoids}
    out = {}
    with open(path) as fh:
        head = fh.readline().rstrip("\n").split("|")
        gi, vi = head.index("GEO_ID"), head.index("B01003_E001")
        for line in fh:
            parts = line.split("|", vi + 1)
            if parts[gi] in want:
                out[parts[gi]] = int(float(parts[vi]))
    missing = want - set(out)
    if missing:
        raise RuntimeError(f"{len(missing)} block groups missing from {path}, e.g. {sorted(missing)[:3]}")
    return out


def descriptors(sub, pop, depot_xy):
    a = sub.geometry.area.to_numpy() / 1e6
    p = np.array([pop["1500000US" + x] for x in sub["GEOID"]], float)
    xy = np.c_[sub["cx"], sub["cy"]] / 1000.0
    w = p / p.sum()
    r = np.linalg.norm(xy - np.asarray(depot_xy) / 1000.0, axis=1)
    cov = np.cov(xy.T, aweights=a)
    ev = np.sort(np.linalg.eigvalsh(cov))
    o = np.argsort(-(p / a))
    share = float(np.interp(0.2, np.cumsum(a[o]) / a.sum(), np.cumsum(w[o])))
    return {"block_groups": int(len(sub)), "area_km2": float(a.sum()), "population": int(p.sum()),
            "density_per_km2": float(p.sum() / a.sum()), "mean_depot_km": float(w @ r),
            "max_depot_km": float(r.max()), "elongation": float(np.sqrt(ev[1] / ev[0])),
            "share_densest_20pct_area": share, "zero_population_bgs": int((p == 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--populations", default=None, help="ACS 2023 B01003 table-based summary file (.dat)")
    ap.add_argument("--map", default=None)
    a = ap.parse_args()
    os.chdir(ROOT)
    g = load_bgs()
    out = {}
    for name, spec in REGIONS.items():
        chosen, depot = grow(g, spec)
        sub = g.loc[chosen]
        geoids = sub["GEOID"].tolist()
        with open(f"data/city_bg_lists/{name}.txt", "w") as fh:
            fh.write("\n".join("1500000US" + x for x in geoids) + "\n")
        out[name] = {"shape": spec["shape"], "geoids": geoids, "depot_geoid": g.loc[depot, "GEOID"],
                     "depot_xy": (float(g.loc[depot, "cx"]), float(g.loc[depot, "cy"])),
                     "counties": sorted(set(sub["COUNTYFP"]))}
        print(f"{name}: {len(geoids)} block groups in counties {out[name]['counties']}, depot in "
              f"{out[name]['depot_geoid']}, land area {sub.geometry.area.sum() / 1e6:.1f} km2")
    if a.populations:
        for name, o in out.items():
            pop = read_b01003(a.populations, o["geoids"])
            with open(f"data/city_bg_populations/{name}.json", "w") as fh:
                json.dump(pop, fh, indent=2)
            o["descriptors"] = descriptors(g[g["GEOID"].isin(o["geoids"])], pop, o["depot_xy"])
            print(name, json.dumps({k: round(v, 2) if isinstance(v, float) else v
                                    for k, v in o["descriptors"].items()}))
    with open("data/city_bg_lists/rural_footprints.json", "w") as fh:
        json.dump({k: {kk: vv for kk, vv in v.items()} for k, v in out.items()}, fh, indent=1, default=float)
    if a.map:
        draw(g, out, a.map)


def draw(g, out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pgh = [x.strip().replace("1500000US", "") for x in open("data/city_bg_lists/pittsburgh.txt") if x.strip()]
    panels = [("pittsburgh", "Pittsburgh (compact)", pgh, None)] + \
             [(k, f"{k.capitalize()} ({v['shape']})", v["geoids"], v["depot_geoid"]) for k, v in out.items()]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.8), dpi=180)
    for ax, (k, title, ids, dep) in zip(axes, panels):
        sub = g[g["GEOID"].isin(ids)]
        sub.plot(ax=ax, color="#dbe8f7", edgecolor="white", lw=0.8)
        if dep is not None:
            d = g[g["GEOID"] == dep]
            ax.scatter(d["cx"], d["cy"], marker="*", s=220, color="#1d1d1f", zorder=3)
        if k in REGIONS:
            for nm, (p, _) in town_points(REGIONS[k]).items():
                ax.scatter([p.x], [p.y], s=14, color="#e34948", zorder=4)
                ax.annotate(nm, (p.x, p.y), xytext=(4, 4), textcoords="offset points", fontsize=7.5)
        x0, y0, x1, y1 = sub.total_bounds
        ax.set_title(f"{title}\n{(x1 - x0) / 1000:.0f} × {(y1 - y0) / 1000:.0f} km", fontsize=10)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    print(path)


if __name__ == "__main__":
    main()
