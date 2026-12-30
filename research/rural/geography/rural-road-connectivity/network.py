from clusters import *
import re, gzip, collections
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra, connected_components
from scipy.spatial.distance import cdist
from pyproj import Geod

mi = 1609.344
geod = Geod(ellps="WGS84")


def miles(a, b):
    return geod.inv(a[..., 0], a[..., 1], b[..., 0], b[..., 1])[-1] / mi


dry = {
    "gravel",
    "unpaved",
    "dirt",
    "ground",
    "fine_gravel",
    "compacted",
    "earth",
    "sand",
    "mud",
    "rock",
    "grass",
    "gravel;dirt",
}


def permitted(tags, hard):
    mode = next(
        (tags[k] for k in ["motorcar", "motor_vehicle", "vehicle", "access"] if k in tags), "yes"
    )
    if (
        mode
        in {
            "private",
            "no",
            "destination",
            "agricultural",
            "forestry",
            "customers",
            "delivery",
            "permit",
            "emergency",
            "restricted",
            "military",
        }
        or tags.get("area") == "yes"
    ):
        return False
    if hard and tags.get("surface", "") in dry:
        return False
    return True


class Net:
    def __init__(self, r, hard=False):
        f = r["fips"]
        self.r = r
        j = json.loads(gzip.decompress((raw / f"{f}.json.gz").read_bytes()))
        self.stamp = j["osm3s"]["timestamp_osm_base"]
        q = (raw / f"{f}.query.txt").read_text()
        self.box = tuple(map(float, re.search(r"\]\(([-.,0-9]+)\);out", q)[1].split(",")))
        self.ways = len(j["elements"])
        nodes = {}
        edges = {}
        kept = 0
        for w in j["elements"]:
            t = w["tags"]
            if not permitted(t, hard):
                continue
            flag = t.get(
                "oneway:motor_vehicle",
                t.get(
                    "oneway",
                    "yes"
                    if t.get("junction") == "roundabout" or t["highway"] == "motorway"
                    else "no",
                ),
            )
            seq = w["nodes"]
            kept += 1
            for i, a in zip(seq, w["geometry"]):
                nodes[i] = (a["lon"], a["lat"])
            tag = (t["highway"], str(t.get("surface", "?")), t.get("ref", t.get("name", "")))
            for a, b in zip(seq, seq[1:]):
                if a == b:
                    continue
                if flag not in ("-1", "reverse"):
                    edges[a, b] = tag
                if flag not in ("1", "true", "yes"):
                    edges[b, a] = tag
        self.kept = kept
        self.ids = np.array(list(nodes))
        ind = {a: i for i, a in enumerate(self.ids)}
        self.ll = np.array(list(nodes.values()))
        self.xy = np.array(
            Transformer.from_crs(4326, r["crs"], always_xy=True).transform(*self.ll.T)
        ).T
        ij = np.array([(ind[a], ind[b]) for a, b in edges], int)
        self.ij = ij
        self.road = np.array([i[0] for i in edges.values()])
        self.surface = np.array([i[1] for i in edges.values()])
        a, b = ij.T
        self.M = csr_matrix((miles(self.ll[a], self.ll[b]), (a, b)), shape=(len(nodes), len(nodes)))
        nc, comp = connected_components(self.M, directed=True, connection="strong")
        self.pool = np.where(comp == np.bincount(comp).argmax())[0]
        self.tree = cKDTree(self.xy[self.pool])
        self.surflookup = {(a, b): v[1] for (a, b), v in zip(ij, edges.values())}
        self.roadlookup = {(a, b): v[2] for (a, b), v in zip(ij, edges.values())}

    def snap(self, xy):
        ds, i = self.tree.query(xy)
        return self.pool[i], ds

    def matrix(self, ids, prev=True):
        if prev:
            fw, pr = dijkstra(self.M, indices=ids, return_predecessors=True)
        else:
            fw = dijkstra(self.M, indices=ids)
            pr = None
        bw = dijkstra(self.M.T.tocsr(), indices=ids)
        return fw, bw, pr

    def air(self, ids):
        pos = self.ll[ids]
        return np.array([miles(np.tile(v, (len(ids), 1)), pos) for v in pos])

    def bound(self, fw, bw):
        # A trip leaving the queried box must visit exterior nodes. Use a lower
        # bound from costs to first / last exterior plus straight distance between.
        s, w, n, e = self.box
        xx, yy = self.ll.T
        outside = (xx <= w) | (xx >= e) | (yy <= s) | (yy >= n)
        a, b = self.ij.T
        exits = np.unique(b[(~outside[a]) & outside[b]])
        ent = np.unique(a[outside[a] & (~outside[b])])
        if not len(ent) or not len(exits):
            return np.full((len(fw), len(fw)), np.inf)
        direct = np.array(
            [miles(np.tile(row, (len(ent), 1)), self.ll[ent]) for row in self.ll[exits]]
        )
        out = []
        for v in fw[:, exits]:
            lower = (v[:, None] + direct).min(0)
            out.append((lower[None, :] + bw[:, ent]).min(1))
        return np.array(out)


def path(pr, i, j):
    x = [j]
    while pr[i, x[-1]] >= 0:
        x.append(int(pr[i, x[-1]]))
    return x[::-1]


def pick(r, eps=450, n=20, cut=40, sep=5000, limit=10):
    pts, g = groups(r, eps, n, cut)
    keep = []
    for z in g:
        if any(np.linalg.norm(z["xy"] - w["xy"]) < sep for w in keep):
            continue
        keep.append(z)
        if len(keep) == limit:
            break
    return pts, keep


if __name__ == "__main__":
    for r in rows:
        if not (raw / (r["fips"] + ".json.gz")).exists():
            continue
        g = Net(r)
        pts, sel = pick(r)
        ids, ds = g.snap(np.array([z["xy"] for z in sel]))
        fw, bw, pr = g.matrix(ids)
        D = fw[:, ids]
        bound = g.bound(fw, bw)
        print(
            r["county"],
            len(g.pool),
            len(g.ll),
            ds.round().astype(int),
            np.sum(bound < D),
            flush=True,
        )
        print(((D + D.T) / 2).round(1))
        print(collections.Counter(g.surface).most_common(12))
