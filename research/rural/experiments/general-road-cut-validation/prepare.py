"""Extract an equivalent metric graph and continuous road demand scenarios.
Uses the workspace's original OSM graph, site layers, county polygons and depot."""

from pathlib import Path
import csv, sys, json
import numpy as np
import geopandas as gp
import shapely as sh
from scipy.sparse.csgraph import connected_components
from scipy.sparse import triu

root = Path(__file__).resolve().parent
src = root.parents[1] / "geography/rural-road-connectivity"
sys.path.insert(0, str(src))
from network import Net, rows, prior, prev


def prepare(r, county, both=True):
    g = Net(r)
    M = (g.M.minimum(g.M.T) if both else g.M.maximum(g.M.T)).tocsr()
    M.eliminate_zeros()
    tag = r["type"]
    record = next(
        x for x in csv.DictReader(open(src / "results" / f"{tag}-clusters.csv")) if int(x["is_hub"])
    )
    o = int(np.flatnonzero(g.ids == int(record["osm_node"]))[0])
    _, lab = connected_components(M, directed=False)
    mask = lab == lab[o]
    # Keep all transit links on the hub component in the original padded extract.
    a, b = triu(M).nonzero()
    a, b = a[mask[a]], b[mask[b]]
    w = np.asarray(M[a, b]).ravel()
    lines = sh.linestrings(np.stack([g.xy[a], g.xy[b]], axis=1))
    centers = (g.xy[a] + g.xy[b]) / 2
    region = county[county.GEOID == r["fips"]].to_crs(r["crs"]).geometry.iloc[0]
    sh.prepare(region)
    inside = sh.contains_xy(region, centers[:, 0], centers[:, 1])
    sites = gp.read_file(prior / f"points-{tag}-{r['fips']}.geojson").to_crs(r["crs"])
    p = sites.geometry.values
    sidx = np.flatnonzero(inside)
    target = sidx[sh.STRtree(lines[inside]).nearest(p)]
    dist = sh.distance(p, lines[target])
    loccounts = np.bincount(target[dist <= 500], minlength=len(a))
    # Compress degree-2 chains. Split at demand region transitions and preserve the depot.
    edgeids = {}
    adj = {}
    for k, (i, j) in enumerate(zip(a, b)):
        adj.setdefault(i, []).append((k, j))
        adj.setdefault(j, []).append((k, i))
    terminals = {i for i, nb in adj.items() if len(nb) != 2 or inside[nb[0][0]] != inside[nb[1][0]]}
    terminals.add(o)
    ids = [o] + sorted(terminals - {o})
    idx = {i: k for k, i in enumerate(ids)}
    ends = []
    L = []
    allowed = []
    midxy = []
    nc = []
    trail = []
    used = np.zeros(len(a), bool)
    for i in ids:
        for k, j in adj[i]:
            if used[k]:
                continue
            path = [k]
            while j not in terminals:
                k, j = adj[j][int(adj[j][0][0] == k)]
                path.append(k)
            assert not used[path].any()
            used[path] = True
            trail.append(path)
            ends.append((idx[i], idx[j]))
            L.append(w[path].sum())
            allowed.append(inside[path[0]])
            assert (inside[path] == allowed[-1]).all()
            midxy.append(np.average(centers[path], axis=0, weights=w[path]))
            nc.append(loccounts[path].sum())
    assert used.all()
    e = np.array(ends)
    L = np.array(L)
    xy = np.array(midxy)
    valid = np.array(allowed)
    hits = np.array(nc)
    assert hits.sum() == (dist <= 500).sum()
    # Assign whole chains to the two sides of a weighted median in the longer county dimension.
    dim = int(np.argmax(np.subtract(region.bounds[2:], region.bounds[:2])))
    ii = xy[:, dim].argsort()
    split = xy[ii[np.searchsorted(np.cumsum(hits[ii]), hits.sum() / 2)], dim]
    side = xy[:, dim] <= split
    meta = dict(
        county=r["county"],
        state=r["state"],
        site_layer=r["point_source"],
        source_sites=len(p),
        accepted=int(hits.sum()),
        n_nodes=len(ids),
        chains=len(L),
        road_miles=float(L[valid].sum()),
        county_chains=int(valid.sum()),
        with_sites=int((hits > 0).sum()),
        cycle_rank=len(L) - len(ids) + 1,
        median_snap_m=float(np.median(dist)),
        hub=int(g.ids[o]),
        timestamp=g.stamp,
        axis="xy"[dim],
        median_side_share=float(hits[side].sum() / hits.sum()),
    )
    print(tag, meta, flush=True)
    if not both:
        tag = "union-" + tag
    np.savez_compressed(
        root / f"{tag}.npz",
        e=e,
        L=L,
        valid=valid,
        hits=hits,
        side=side,
        xy=g.xy[ids],
        metadata=json.dumps(meta),
    )


if __name__ == "__main__":
    county = gp.read_file(prev / "counties.zip")
    for row in rows:
        if len(sys.argv) == 1 or row["type"] in sys.argv[1:]:
            prepare(row, county, "--undirected" not in sys.argv)
