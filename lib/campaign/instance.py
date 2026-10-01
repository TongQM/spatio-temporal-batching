"""Service-region instances with explicit units and true adjacency.

Units: kilometres, square kilometres, hours.  Distances between blocks and to
the depot are Euclidean between centroids, in BOTH the design layer and the
simulator (validation note B1: ``GeoData.get_dist`` is a path through
centroids, up to 2.07x the straight line on Pittsburgh, while the simulator
drives straight lines).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

SYNTHETIC_PROFILES = ("uniform", "near", "far")


@dataclass
class Instance:
    name: str
    block_ids: List[str]
    pos_km: np.ndarray                 # (N, 2) block centroids
    area_km2: np.ndarray               # (N,)
    neighbors: List[List[int]]         # shared-edge (or Queen) adjacency
    prob: np.ndarray                   # (N,) nominal demand mass, sums to 1
    depot_km: np.ndarray               # (2,)
    depot_block: int                   # block whose centroid is the depot
    omega: Optional[np.ndarray] = None  # (N,) binary ODD exposure
    odd_scale: float = 0.0             # s in F_i = s * max_{b in P_i} omega_b
    full_ids: Optional[List[str]] = None
    gdf: object = None                 # polygons (EPSG:2163 m) for sampling
    meta: Dict = field(default_factory=dict)

    def __post_init__(self):
        self.pos_km = np.asarray(self.pos_km, dtype=float)
        self.area_km2 = np.asarray(self.area_km2, dtype=float)
        self.prob = np.asarray(self.prob, dtype=float)
        self.depot_km = np.asarray(self.depot_km, dtype=float)
        if self.omega is None:
            self.omega = np.zeros(len(self.block_ids))
        self.omega = np.asarray(self.omega, dtype=float)
        n = len(self.block_ids)
        if self.pos_km.shape != (n, 2) or self.area_km2.shape != (n,) \
                or self.prob.shape != (n,) or len(self.neighbors) != n:
            raise ValueError("instance arrays disagree on the number of blocks")
        if np.any(self.prob < 0) or abs(self.prob.sum() - 1.0) > 1e-9:
            raise ValueError(f"demand masses must be nonnegative and sum to 1, "
                             f"got sum {self.prob.sum()!r}")
        if np.any(self.area_km2 <= 0):
            raise ValueError("every block needs a positive area")
        for i, nb in enumerate(self.neighbors):
            for j in nb:
                if i not in self.neighbors[j]:
                    raise ValueError(f"adjacency is not symmetric at {i},{j}")
        self.depot_dist = np.linalg.norm(self.pos_km - self.depot_km, axis=1)

    @property
    def n(self) -> int:
        return len(self.block_ids)

    def odd_cost(self, members) -> float:
        """F_i in vehicle-km equivalents per dispatch."""
        if self.odd_scale == 0.0 or len(members) == 0:
            return 0.0
        return float(self.odd_scale * np.max(self.omega[list(members)]))

    def with_odd(self, omega: Sequence[float], scale: float, tag: str) -> "Instance":
        return Instance(name=f"{self.name}|odd={tag}|s={scale:g}",
                        block_ids=list(self.block_ids), pos_km=self.pos_km,
                        area_km2=self.area_km2, neighbors=self.neighbors,
                        prob=self.prob, depot_km=self.depot_km,
                        depot_block=self.depot_block,
                        omega=np.asarray(omega, dtype=float), odd_scale=float(scale),
                        full_ids=self.full_ids, gdf=self.gdf,
                        meta=dict(self.meta, odd_map=tag, odd_scale=float(scale)))

    def with_depot(self, block: int, tag: str) -> "Instance":
        return Instance(name=f"{self.name}|depot={tag}", block_ids=list(self.block_ids),
                        pos_km=self.pos_km, area_km2=self.area_km2,
                        neighbors=self.neighbors, prob=self.prob,
                        depot_km=self.pos_km[block], depot_block=int(block),
                        omega=self.omega, odd_scale=self.odd_scale,
                        full_ids=self.full_ids, gdf=self.gdf,
                        meta=dict(self.meta, depot=tag))

    def with_prob(self, prob: Sequence[float], tag: str) -> "Instance":
        """Same footprint and depot, other demand masses (plan v4 section 5.2)."""
        p = np.asarray(prob, dtype=float)
        return Instance(name=f"{self.name}|demand={tag}", block_ids=list(self.block_ids),
                        pos_km=self.pos_km, area_km2=self.area_km2,
                        neighbors=self.neighbors, prob=p / p.sum(),
                        depot_km=self.depot_km, depot_block=self.depot_block,
                        omega=self.omega, odd_scale=self.odd_scale,
                        full_ids=self.full_ids, gdf=self.gdf,
                        meta=dict(self.meta, demand=tag))

    def geometry_hash(self) -> str:
        """Hash of everything the design and the simulator read."""
        h = hashlib.sha256()
        h.update(json.dumps(self.block_ids).encode())
        for arr in (self.pos_km, self.area_km2, self.prob, self.depot_km, self.omega):
            h.update(np.ascontiguousarray(np.round(arr, 12)).tobytes())
        h.update(json.dumps([sorted(nb) for nb in self.neighbors]).encode())
        h.update(repr(float(self.odd_scale)).encode())
        return h.hexdigest()[:16]

    def describe(self) -> Dict:
        return {"name": self.name, "n_blocks": self.n,
                "geometry_hash": self.geometry_hash(),
                "depot_block": self.block_ids[self.depot_block],
                "depot_km": self.depot_km.tolist(),
                "total_area_km2": float(self.area_km2.sum()),
                "distance": "euclidean_centroid_km", **self.meta}

    def sampler_geodata(self):
        """Adapter for lib.crn.sample_demand_scenarios (positions in metres)."""
        return _SamplerGeo(self)


class _SamplerGeo:
    def __init__(self, inst: Instance):
        self.short_geoid_list = list(inst.block_ids)
        self.pos = {b: (float(x) * 1000.0, float(y) * 1000.0)
                    for b, (x, y) in zip(inst.block_ids, inst.pos_km)}
        self._area = dict(zip(inst.block_ids, inst.area_km2.tolist()))
        self.gdf = inst.gdf

    def get_area(self, b):
        return self._area[b]


# --------------------------------------------------------------------------
# Synthetic grids
# --------------------------------------------------------------------------

def grid_profile(n: int, profile: str) -> np.ndarray:
    """20% uniform + 80% spread over a corner 2x2 hotspot (or all uniform).

    Block index = row * n + col, row 0 is the south edge, col 0 the west edge.
    """
    N = n * n
    if profile == "uniform":
        return np.full(N, 1.0 / N)
    if profile == "near":
        hot = [(r, c) for r in (0, 1) for c in (0, 1)]
    elif profile == "far":
        hot = [(r, c) for r in (n - 2, n - 1) for c in (n - 2, n - 1)]
    else:
        raise ValueError(f"unknown profile {profile!r}; use one of {SYNTHETIC_PROFILES}")
    p = np.full(N, 0.2 / N)
    for r, c in hot:
        p[r * n + c] += 0.8 / 4.0
    return p / p.sum()


def synthetic_grid(n: int = 5, profile: str = "uniform", depot: str = "sw") -> Instance:
    """n x n grid of one-kilometre-square blocks with rook adjacency."""
    ids, pos, nbrs = [], [], []
    for r in range(n):
        for c in range(n):
            ids.append(f"r{r}c{c}")
            pos.append((c + 0.5, r + 0.5))
    for r in range(n):
        for c in range(n):
            nb = []
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < n and 0 <= cc < n:
                    nb.append(rr * n + cc)
            nbrs.append(sorted(nb))
    if depot == "sw":
        d = 0
    elif depot == "center":
        d = (n // 2) * n + n // 2
    else:
        raise ValueError(f"unknown depot {depot!r}")
    return Instance(name=f"grid{n}_{profile}_depot-{depot}", block_ids=ids,
                    pos_km=np.array(pos), area_km2=np.ones(n * n), neighbors=nbrs,
                    prob=grid_profile(n, profile), depot_km=np.array(pos[d]),
                    depot_block=d,
                    meta={"kind": "synthetic", "grid": n, "profile": profile,
                          "depot": depot, "block_side_km": 1.0})


# --------------------------------------------------------------------------
# Real footprint with strict population mapping
# --------------------------------------------------------------------------

class PopulationMappingError(ValueError):
    pass


def strict_population(full_geoids: Sequence[str], pops: Dict[str, float]) -> np.ndarray:
    """Population per block, matched on FULL Census identifiers only.

    Accepts keys with or without the '1500000US' summary-level prefix, but never
    a suffix.  Any block without exactly one match, or with a nonpositive
    population, stops the run: the old loaders fell back to 1.0 per block and
    produced equal-block demand while printing "population-weighted".
    """
    table: Dict[str, List[float]] = {}
    for k, v in pops.items():
        key = k[len("1500000US"):] if k.startswith("1500000US") else k
        table.setdefault(key, []).append(float(v))
    out, missing, ambiguous, bad = [], [], [], []
    for g in full_geoids:
        key = g[len("1500000US"):] if g.startswith("1500000US") else g
        hits = table.get(key, [])
        if len(hits) == 0:
            missing.append(g)
        elif len(hits) > 1 and len(set(hits)) > 1:
            ambiguous.append(g)
        elif hits[0] <= 0:
            bad.append(g)
        else:
            out.append(hits[0])
    if missing or ambiguous or bad:
        raise PopulationMappingError(
            f"population mapping failed: {len(missing)} missing {missing[:3]}, "
            f"{len(ambiguous)} ambiguous {ambiguous[:3]}, {len(bad)} nonpositive {bad[:3]}")
    return np.asarray(out, dtype=float)


def real_footprint(name: str, shapefile: str, geoid_list: str, population_json: str) -> Instance:
    """Block-group footprint; depot at the block nearest the population centroid."""
    from lib.data import GeoData
    with open(geoid_list) as fh:
        geoids = [x.strip() for x in fh if x.strip()]
    with open(population_json) as fh:
        pops = json.load(fh)
    g = GeoData(shapefile, geoids, level="block_group")
    # GeoData projects to EPSG:2163 (equal-area), which bends distances by about
    # +-1% with bearing at Pittsburgh.  Distances drive every tour and ride, so
    # use a local conformal projection instead (UTM zone from the centroid).
    lon, lat = g.gdf.to_crs(epsg=4326).geometry.union_all().centroid.coords[0]
    utm = 32600 + int((lon + 180) // 6) + 1 if lat >= 0 else 32700 + int((lon + 180) // 6) + 1
    g.gdf = g.gdf.to_crs(epsg=utm)
    g.gdf["area"] = g.gdf.geometry.area / 1e6
    g.pos = {b: (geom.centroid.x, geom.centroid.y) for b, geom in g.gdf.geometry.items()}
    ids = list(g.short_geoid_list)
    full = [str(x) for x in g.gdf["GEOID"].tolist()]
    requested = {x[len("1500000US"):] if x.startswith("1500000US") else x for x in geoids}
    if set(full) != requested:
        raise PopulationMappingError(
            f"shapefile returned {len(full)} of {len(requested)} requested block groups")
    pop = strict_population(full, pops)
    prob = pop / pop.sum()
    pos = np.array([g.pos[b] for b in ids], dtype=float) / 1000.0
    area = np.array([float(g.get_area(b)) for b in ids])
    idx = {b: i for i, b in enumerate(ids)}
    nbrs = [sorted(idx[m] for m in g.G.neighbors(b)) for b in ids]
    centroid = (prob[:, None] * pos).sum(axis=0)
    d = int(np.argmin(np.linalg.norm(pos - centroid, axis=1)))
    src = {"shapefile": shapefile, "geoid_list": geoid_list,
           "population_json": population_json}
    with open(population_json, "rb") as fh:
        src["population_sha256"] = hashlib.sha256(fh.read()).hexdigest()[:16]
    return Instance(name=name, block_ids=ids, pos_km=pos, area_km2=area,
                    neighbors=nbrs, prob=prob, depot_km=pos[d], depot_block=d,
                    full_ids=["1500000US" + f for f in full], gdf=g.gdf,
                    meta={"kind": "real", "adjacency": "queen", "crs": f"EPSG:{utm}",
                          "depot_rule": "block nearest population-weighted centroid",
                          "population": dict(zip(full, pop.tolist())), **src})


PITTSBURGH = dict(
    shapefile="data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp",
    geoid_list="data/city_bg_lists/pittsburgh.txt",
    population_json="data/city_bg_populations/pittsburgh.json")


def pittsburgh() -> Instance:
    return real_footprint("pittsburgh25", **PITTSBURGH)


# ODD exposure maps for the 5x5 constraint-compensation extension (note B6).
def odd_map(n: int, kind: str) -> np.ndarray:
    if n != 5:
        raise ValueError("the declared ODD maps are defined on the 5x5 grid")
    cells = {"contiguous": [(1, 3), (1, 4), (2, 3), (2, 4)],     # (row, col)
             "dispersed": [(0, 4), (4, 0), (2, 2), (3, 3)]}[kind]
    w = np.zeros(n * n)
    for r, c in cells:
        w[r * n + c] = 1.0
    return w
