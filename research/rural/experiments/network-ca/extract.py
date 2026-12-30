"""Extract symmetric terminal-road test cases from existing OpenStreetMap caches."""

from pathlib import Path
import sys, csv, json
from collections import Counter
import numpy as np
from scipy.sparse.csgraph import dijkstra

root = Path(__file__).resolve().parent
src = root.parents[1] / "geography/rural-road-connectivity"
sys.path.insert(0, str(src))
from network import Net, rows


def build(r):
    g = Net(r)
    M = g.M.minimum(g.M.T).tocsr()
    M.eliminate_zeros()
    code = r["type"]
    with (src / "results" / f"{code}-clusters.csv").open() as f:
        clusters = list(csv.DictReader(f))
    lookup = {node: k for k, node in enumerate(g.ids)}
    centers = np.array([lookup[int(row["osm_node"])] for row in clusters])
    hub = centers[[i for i, a in enumerate(clusters) if int(a["is_hub"])][0]]
    degrees = np.diff(M.indptr)
    leaves = np.flatnonzero(degrees == 1)
    roads = []
    for leaf in leaves:
        prev = -1
        v = leaf
        chain = [int(v)]
        length = 0.0
        while degrees[v] <= 2:
            k = next((k for k in range(M.indptr[v], M.indptr[v + 1]) if M.indices[k] != prev), None)
            if k is None:
                break
            length += M.data[k]
            prev, v = v, M.indices[k]
            chain.append(int(v))
        if v != hub and hub not in chain and degrees[v] >= 3 and length > 0:
            roads.append((v, leaf, length, chain[::-1]))
    A = dijkstra(M, indices=centers)
    print(
        code, r["county"], len(roads), "deg", degrees[centers], "connected", np.isfinite(A[:, hub])
    )
    choice = []
    sel = set()
    for j, row in enumerate(clusters):
        good = [
            (float(A[j, v]), k)
            for k, (v, l, L, path) in enumerate(roads)
            if v not in sel and np.isfinite(A[j, v]) and np.isfinite(A[:, hub][j])
        ]
        if not good:
            continue
        u, idx = min(good, key=lambda z: (z[0], -roads[z[1]][2], z[1]))
        v, leaf, L, path = roads[idx]
        sel.add(v)
        choice.append(
            dict(
                near=row["place"],
                n_sites=int(row["count"]),
                distance_from_center_mi=u,
                length_mi=float(L),
                path_osm_nodes=[int(g.ids[k]) for k in path],
            )
        )
    print(
        len(choice),
        [(round(z["distance_from_center_mi"], 2), round(z["length_mi"], 3)) for z in choice],
    )
    loc = [hub] + [lookup[z["path_osm_nodes"][0]] for z in choice]
    D = dijkstra(M, indices=loc)[:, loc]
    D = (D + D.T) / 2
    assert np.isfinite(D).all() and np.all((D + np.eye(len(D))) > 0)
    return dict(
        code=code,
        county=r["county"],
        stamp=g.stamp,
        hub_osm_node=int(g.ids[hub]),
        roads=choice,
        dist_mi=D.tolist(),
    )


if __name__ == "__main__":
    cases = [build(r) for r in rows]
    (root / "panels.json").write_text(json.dumps(cases, indent=2))
