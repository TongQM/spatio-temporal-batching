"""Build travel-time matrices from the existing project caches (offline)."""

from pathlib import Path
import os, sys
import numpy as np
import csv

base = Path(__file__).resolve().parent
src = base.parents[1] / "geography/rural-road-connectivity"
sys.path.insert(0, str(src))
sys.dont_write_bytecode = True
from network import Net, pick, rows, dijkstra


def main():
    folder = base / "inputs"
    folder.mkdir(exist_ok=True)
    for row in rows:
        code = row["type"]
        outpath = folder / (code + ".npz")
        if outpath.exists():
            continue
        rng = np.random.default_rng(45630 + ord(code))
        clusters = list(csv.DictReader((src / "results" / f"{code}-clusters.csv").open()))
        print(code, row["county"], flush=True)
        g = Net(row)
        _, groups = pick(row)
        assert len(groups) == len(clusters)
        hub = next(i for i, c in enumerate(clusters) if int(c["is_hub"]))
        centers = g.snap(np.array([z["xy"] for z in groups]))[0]
        assert [int(c["osm_node"]) for c in clusters] == list(g.ids[centers])
        ids = []
        snap = []
        for j, grp in enumerate(groups):
            loc, ds = g.snap(grp["pts"])
            keep = np.flatnonzero(ds <= 500)
            assert len(keep) >= 16
            select = rng.choice(keep, size=16, replace=False)
            # Sort locally for numerical integration over the discrete block.
            select = select[np.argsort(loc[select])]
            ids.extend(loc[select])
            snap.extend(ds[select])
        u, idx = np.unique([centers[hub], *ids, *centers], return_inverse=True)
        print("Shortest paths", len(u), "distinct nodes", flush=True)
        sub = np.vstack(
            [dijkstra(g.M, indices=part)[:, u] for part in np.array_split(u, max(1, len(u) // 8))]
        )
        M = sub[np.ix_(idx, idx)] * 2.0
        assert np.isfinite(M).all()
        np.savez_compressed(
            outpath,
            county=row["county"],
            names=[c["place"] for c in clusters],
            minutes=M[: 1 + len(ids), : 1 + len(ids)],
            count=[int(c["count"]) for c in clusters],
            coordinates=g.xy[centers],
            hub=hub,
            site_snap=snap,
            ctr_minutes=M[
                np.ix_(
                    [0] + list(range(1 + len(ids), len(M))), [0] + list(range(1 + len(ids), len(M)))
                )
            ],
        )
        print("done", outpath, flush=True)


if __name__ == "__main__":
    main()
