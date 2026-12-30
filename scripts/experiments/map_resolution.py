#!/usr/bin/env python3
"""Map resolution x partition rule x dispatch timing (plan map_resolution_v1).

Plan: partition/experiment-design-map-resolution.md.  Question: do the earlier
findings ("per-district timing adds little once districts are drawn well";
"districts pay only from about 50 riders per hour") come from designing on a
coarse map?  The Pittsburgh footprint of the arrival-rate sweep is designed on
two maps of the same ground:

  coarse   the 25 block groups (the sweep's map)
  fine     the 791 census blocks inside them

with three partition rules, each followed by the model's dispatch timing:

  even      contiguous districts with equal demand; compactness breaks ties
  carlsson  Carlsson et al. (2024), "Provably good region partitioning for
            on-time last-mile delivery": every district gets an equal share of
            the in-district tour measure (integral of sqrt f) and of the
            line-haul measure (integral of 2 |x - x0| f), by their ham-sandwich
            and three-fan cuts (lib.baselines.carlsson)
  ours      districts searched jointly with the timing under the manuscript
            objective (lib.campaign.model)

and two timing rules, both chosen by the model with fleets from its chance
constraints: one common headway (C) or a headway per district (D).

The riders are always drawn from the census blocks (2020 population, uniform
inside each block), whichever map a design was made on.  A coarse design is run
by giving every block its block group's district, so the evaluation never sees
the design's map.  Nothing is resized after optimization; costs and pipeline are
those of the arrival-rate sweep (scripts/experiments/arrival_sweep.py).

Usage (from the repository root):
    python scripts/experiments/map_resolution.py partitions --out results/map_resolution/main
    python scripts/experiments/map_resolution.py run --lambdas 50 --out results/map_resolution/main
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

from arrival_sweep import (DOLLARS_PER_KM, DOLLARS_PER_VEH_H, EPS, HORIZON_H, L_MODEL,  # noqa: E402
                           Q, SEEDS, SPEED, TEST_BATCH_SEED0, VOT, WR_MODEL, _zero_J, metrics,
                           paired, score, summarize_batches)

BLOCKS = "data/2023_shape_files/census_shape_block/tl_2023_42_tabblock20.shp"
GEOIDS = "data/city_bg_lists/pittsburgh.txt"
MAPS = ("coarse", "fine")
RULES = ("even", "carlsson", "ours")
POLICIES = ("C", "D")
K_RANGE = tuple(range(2, 11))
SEARCH_SEEDS = (11, 29, 47)
W_COMPACT = 1e-4          # even rule: weight of compactness against squared imbalance
CARLSSON_RES = 250        # grid side for Carlsson's continuous cuts (about 30 m cells)


# ---------------------------------------------------------------- the two maps
def geodata_from_gdf(gdf, ids):
    """A GeoData with the attributes the evaluator and the samplers read.

    gdf is in EPSG:2163 metres and in the order of ids.  The constructor of
    lib.data.GeoData reads a shapefile by GEOID level; this builds the same
    object from polygons already in memory.
    """
    import networkx as nx
    from libpysal.weights import Queen
    from lib.data import GeoData
    g = GeoData.__new__(GeoData)
    g.filepath, g.geoid_list, g.level = None, list(ids), "custom"
    gdf = gdf.copy()
    gdf.index = list(ids)
    gdf["area"] = gdf.geometry.area / 1e6
    g.gdf = gdf
    g.short_geoid_list = list(ids)
    w = Queen.from_dataframe(gdf, use_index=True, silence_warnings=True)
    g.G = nx.Graph()
    g.G.add_nodes_from(ids)
    for node, nbs in w.neighbors.items():
        for nb in nbs:
            g.G.add_edge(node, nb)
    g.pos = {b: (geom.centroid.x, geom.centroid.y) for b, geom in gdf.geometry.items()}
    g.road_dist_matrix = None
    g.road_dist_lookup = None
    # Read only by the evaluator's legacy model fleet, which fleet_by_root then
    # replaces; straight lines, like every distance in this experiment.
    g.shortest_distance_dict = _StraightLine(g.pos)
    return g


class _StraightLine(dict):
    """Centroid-to-centroid straight-line km, computed on first use."""

    def __init__(self, pos):
        super().__init__()
        self._pos = pos

    def __missing__(self, key):
        (x1, y1), (x2, y2) = self._pos[key[0]], self._pos[key[1]]
        d = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5 / 1000.0
        self[key] = d
        return d


class Maps:
    """Both maps of the same footprint, one depot, one rider distribution."""

    def __init__(self):
        import geopandas as gpd
        from lib.campaign.instance import Instance
        with open(GEOIDS) as fh:
            bgs = [x.strip()[-12:] for x in fh if x.strip()]
        blk = gpd.read_file(BLOCKS, where="COUNTYFP20 = '003'")
        blk = blk[blk["GEOID20"].str[:12].isin(bgs)].to_crs(epsg=2163)
        blk = blk.sort_values("GEOID20").reset_index(drop=True)
        blk["BG"] = blk["GEOID20"].str[:12]
        bg = blk.dissolve(by="BG", aggfunc={"POP20": "sum"}).reset_index().sort_values("BG")
        bg = bg.reset_index(drop=True)
        self.gdf = {"fine": blk[["GEOID20", "POP20", "geometry"]].copy(),
                    "coarse": bg[["BG", "POP20", "geometry"]].copy()}
        self.ids = {"fine": list(blk["GEOID20"]), "coarse": list(bg["BG"])}
        self.geo = {m: geodata_from_gdf(self.gdf[m], self.ids[m]) for m in MAPS}
        pop = {m: self.gdf[m]["POP20"].to_numpy(float) for m in MAPS}
        self.prob = {m: pop[m] / pop[m].sum() for m in MAPS}
        pos = {m: np.array([self.geo[m].pos[b] for b in self.ids[m]]) / 1000.0 for m in MAPS}
        # one depot for every design: the block nearest the population-weighted centroid
        c = (self.prob["fine"][:, None] * pos["fine"]).sum(axis=0)
        d = int(np.argmin(np.linalg.norm(pos["fine"] - c, axis=1)))
        self.depot_km = pos["fine"][d]
        self.depot_id = self.ids["fine"][d]
        bg_index = {b: i for i, b in enumerate(self.ids["coarse"])}
        self.bg_of_block = np.array([bg_index[g[:12]] for g in self.ids["fine"]])
        self.inst = {}
        for m in MAPS:
            idx = {b: i for i, b in enumerate(self.ids[m])}
            nbrs = [sorted(idx[x] for x in self.geo[m].G.neighbors(b)) for b in self.ids[m]]
            area = np.array([float(self.geo[m].get_area(b)) for b in self.ids[m]])
            dblock = d if m == "fine" else int(self.bg_of_block[d])
            self.inst[m] = Instance(name=f"pittsburgh-{m}", block_ids=list(self.ids[m]), pos_km=pos[m],
                                    area_km2=area, neighbors=nbrs, prob=self.prob[m],
                                    depot_km=self.depot_km, depot_block=dblock,
                                    meta={"kind": "real", "crs": "EPSG:2163", "map": m,
                                          "population": "2020 census (POP20), census blocks",
                                          "depot_rule": "census block nearest the population-weighted centroid"})
        self.prob_dict_fine = dict(zip(self.ids["fine"], self.prob["fine"].tolist()))

    def to_fine(self, map_name, labels):
        lab = np.asarray(labels, dtype=int)
        return lab if map_name == "fine" else lab[self.bg_of_block]

    def describe(self):
        return {m: {"units": self.inst[m].n, "geometry_hash": self.inst[m].geometry_hash()} for m in MAPS} | {
            "depot_block": self.depot_id, "depot_km": self.depot_km.tolist(),
            "residents_2020": int(self.gdf["fine"]["POP20"].sum()),
            "empty_blocks": int((self.gdf["fine"]["POP20"] == 0).sum())}


# ---------------------------------------------------------------- partition rules
def even_partition(inst, k, seeds=SEARCH_SEEDS, restarts=100, time_cap=120.0, warm=()):
    """Contiguous k-partition with equal demand; compactness only breaks near-ties.

    score = k * sum_i (mass_i - 1/k)^2 + W_COMPACT * inertia / inertia(one district),
    inertia = sum_b p_b |x_b - centre of its district|^2 (Hess et al. 1965).
    """
    from lib.campaign.search import budgeted_search
    p, x = inst.prob, inst.pos_km
    centre = (p[:, None] * x).sum(axis=0)
    I1 = float((p * ((x - centre) ** 2).sum(axis=1)).sum())

    def f(lab):
        lab = np.asarray(lab)
        m = np.bincount(lab, weights=p, minlength=k)
        cx = np.bincount(lab, weights=p * x[:, 0], minlength=k) / np.maximum(m, 1e-15)
        cy = np.bincount(lab, weights=p * x[:, 1], minlength=k) / np.maximum(m, 1e-15)
        inertia = float((p * ((x[:, 0] - cx[lab]) ** 2 + (x[:, 1] - cy[lab]) ** 2)).sum())
        return float(k * ((m - 1.0 / k) ** 2).sum() + W_COMPACT * inertia / I1), None

    best = None
    for s in seeds:
        res = budgeted_search(f, inst.n, inst.neighbors, k, np.random.default_rng(s), warm_starts=warm,
                              max_restarts=restarts, time_cap=time_cap, keep_top=1)
        if res.best is not None and (best is None or res.best.score < best[0]):
            best = (res.best.score, list(res.best.labels), s, res.n_restarts, round(res.runtime_s, 1))
    masses = np.bincount(np.asarray(best[1]), weights=p, minlength=k)
    return {"labels": best[1], "score": best[0], "seed": best[2], "restarts": best[3],
            "runtime_s": best[4], "mass_min": float(masses.min()), "mass_max": float(masses.max())}


def carlsson_partition(gdf, prob, depot_km, k, neighbors, resolution=CARLSSON_RES, n_angles=360):
    """Carlsson et al. (2024) cuts on this map's density, rounded to its units.

    The density is p_u / A_u inside unit u and zero outside the region.  (The
    bounding-box grid of lib.baselines.carlsson.CarlssonPartition gives cells
    outside the region the density of the nearest block centroid, which puts
    demand where there is none.)  A unit goes to the district holding most of
    its grid cells; a unit smaller than a cell goes with the cell nearest its
    centroid.
    """
    import geopandas as gpd
    from lib.baselines.carlsson import _recursive_partition
    from lib.campaign.partition import canonical
    xmin, ymin, xmax, ymax = gdf.total_bounds
    xs = np.linspace(xmin, xmax, resolution)
    ys = np.linspace(ymin, ymax, resolution)
    dA = (xs[1] - xs[0]) * (ys[1] - ys[0]) / 1e6                       # km^2
    xx, yy = np.meshgrid(xs, ys)
    cells = gpd.GeoDataFrame(geometry=gpd.points_from_xy(xx.ravel(), yy.ravel()), crs=gdf.crs)
    units = gpd.GeoDataFrame({"u": np.arange(len(gdf))}, geometry=gdf.geometry.values, crs=gdf.crs)
    hit = gpd.sjoin(cells, units, how="left", predicate="within")
    hit = hit[~hit.index.duplicated(keep="first")]
    unit_of_cell = hit["u"].to_numpy()
    inside = ~np.isnan(unit_of_cell)
    u = np.where(inside, unit_of_cell, 0).astype(int)
    area = gdf.geometry.area.to_numpy() / 1e6
    f = np.where(inside, prob[u] / area[u], 0.0)                         # per km^2
    grid_km = np.column_stack([xx.ravel(), yy.ravel()]) / 1000.0
    g1 = np.sqrt(f) * dA
    g2 = 2.0 * np.linalg.norm(grid_km - depot_km, axis=1) * f * dA
    masks = [mk for mk in _recursive_partition(grid_km, g1, g2, inside.copy(), k, n_angles) if mk.any()]
    cell_label = np.full(len(f), -1)
    for j, mk in enumerate(masks):
        cell_label[mk] = j
    labels = np.full(len(gdf), -1)
    for i in range(len(gdf)):
        c = cell_label[inside & (u == i)]
        c = c[c >= 0]
        if len(c):
            labels[i] = int(np.bincount(c).argmax())
    cent = np.column_stack([gdf.geometry.centroid.x, gdf.geometry.centroid.y]) / 1000.0
    lab_cells = np.nonzero(cell_label >= 0)[0]
    for i in np.nonzero(labels < 0)[0]:
        labels[i] = cell_label[lab_cells[np.argmin(np.linalg.norm(grid_km[lab_cells] - cent[i], axis=1))]]
    rounded = canonical(labels)
    lab, moved = make_contiguous(rounded, neighbors)
    mu1 = [float(g1[mk].sum()) for mk in masks]
    mu2 = [float(g2[mk].sum()) for mk in masks]
    return {"labels": list(lab), "k_requested": int(k), "k": int(max(lab) + 1),
            "units_moved_for_contiguity": int(moved),
            "continuous_mu1_share": [m / sum(mu1) for m in mu1],
            "continuous_mu2_share": [m / sum(mu2) for m in mu2], "resolution": int(resolution)}


def make_contiguous(labels, neighbors):
    """Give every stray piece of a district to the neighbouring district it touches most.

    A district keeps its largest connected piece (by number of units).  Rounding
    straight cuts to irregular blocks leaves such pieces; the continuous
    districts they come from are connected.  Returns (labels, units moved).
    """
    from lib.campaign.partition import canonical
    lab = np.asarray(labels, dtype=int).copy()
    moved = 0
    while True:
        stray = None
        for d in np.unique(lab):
            members = set(np.nonzero(lab == d)[0].tolist())
            pieces = []
            while members:
                start = members.pop()
                piece, todo = {start}, [start]
                while todo:
                    u = todo.pop()
                    for v in neighbors[u]:
                        if v in members:
                            members.remove(v)
                            piece.add(v)
                            todo.append(v)
                pieces.append(piece)
            if len(pieces) > 1:
                pieces.sort(key=len, reverse=True)
                stray = pieces[-1]
                break
        if stray is None:
            break
        touch = {}
        for u in stray:
            for v in neighbors[u]:
                if v not in stray:
                    touch[int(lab[v])] = touch.get(int(lab[v]), 0) + 1
        own = int(lab[next(iter(stray))])
        touch.pop(own, None)
        if not touch:          # an island of the map itself: leave it
            break
        lab[list(stray)] = max(sorted(touch), key=lambda t: touch[t])
        moved += len(stray)
    return canonical(lab), moved


def _partitions_for_k(k, fine_cap):
    from lib.campaign.partition import valid_partition
    os.chdir(ROOT)
    maps = Maps()
    t0 = time.time()
    ev_c = even_partition(maps.inst["coarse"], k, restarts=100, time_cap=120.0)
    warm = [tuple(maps.to_fine("coarse", ev_c["labels"]).tolist())]
    ev_f = even_partition(maps.inst["fine"], k, restarts=100, time_cap=fine_cap, warm=warm)
    ca = {}
    for m in MAPS:
        ca[m] = carlsson_partition(maps.gdf[m], maps.prob[m], maps.depot_km, k, maps.inst[m].neighbors)
        ca[m]["contiguous"] = bool(valid_partition(ca[m]["labels"], maps.inst[m].neighbors, ca[m]["k"]))
    return k, {"coarse": ev_c, "fine": ev_f}, ca, time.time() - t0


def build_partitions(maps, out_dir, fine_cap=60.0, log=print):
    """Even and Carlsson partitions for both maps and every k (one process per k).

    Neither depends on Lambda: even balances demand shares, and Carlsson's
    measures scale with the arrival rate as a whole.
    """
    from concurrent.futures import ProcessPoolExecutor
    out = {"maps": maps.describe(), "even": {m: {} for m in MAPS}, "carlsson": {m: {} for m in MAPS},
           "settings": {"w_compact": W_COMPACT, "carlsson_resolution": CARLSSON_RES,
                        "even_search": {"seeds": SEARCH_SEEDS, "coarse_cap_s": 120.0, "fine_cap_s": fine_cap,
                                        "fine_warm_start": "coarse even partition"}}}
    with ProcessPoolExecutor(max_workers=len(K_RANGE)) as ex:
        for k, ev, ca, dt in ex.map(_partitions_for_k, K_RANGE, [fine_cap] * len(K_RANGE)):
            for m in MAPS:
                out["even"][m][k] = ev[m]
                out["carlsson"][m][k] = ca[m]
            log(f"partitions k={k}: even masses coarse {ev['coarse']['mass_min']:.3f}-{ev['coarse']['mass_max']:.3f}, "
                f"fine {ev['fine']['mass_min']:.3f}-{ev['fine']['mass_max']:.3f}; carlsson districts coarse "
                f"{ca['coarse']['k']} (moved {ca['coarse']['units_moved_for_contiguity']}), fine {ca['fine']['k']} "
                f"(moved {ca['fine']['units_moved_for_contiguity']}) ({dt:.0f}s)")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "partitions.json"), "w") as fh:
        json.dump(out, fh, default=float)
    return out


def load_partitions(out_dir):
    with open(os.path.join(out_dir, "partitions.json")) as fh:
        raw = json.load(fh)
    for rule in ("even", "carlsson"):
        for m in MAPS:
            raw[rule][m] = {int(k): v for k, v in raw[rule][m].items()}
    return raw


# ---------------------------------------------------------------- the model's timing
def model_for(inst, Lambda, max_cached=20000):
    from lib.campaign.model import MModel, Params

    class BoundedMModel(MModel):
        """MModel whose district-curve cache is emptied once it holds max_cached districts.

        On 791 blocks a search scores about 1,600 new districts per second, so an
        unbounded cache grows by gigabytes over a run.  Emptying it only costs
        recomputing the districts a move leaves unchanged.
        """

        def curves(self, members):
            if len(self._cache) >= max_cached:
                self._cache.clear()
            return super().curves(members)

    P = Params(Lambda=float(Lambda), wr=float(WR_MODEL), ell=float(L_MODEL), Q=Q, eps=EPS,
               speed=SPEED, fleet_cap=10 ** 4, vmax=200)
    return BoundedMModel(inst, P)


def scheduled(model, labels, policy):
    from lib.campaign.partition import canonical, districts
    lab = canonical(labels)
    s = model.schedule(districts(lab), policy)
    if not s.feasible:
        return None
    return {"labels": list(lab), "k": int(max(lab) + 1), "J_model": float(s.J),
            "c_h": [float(model.P.menu_h[c]) for c in s.c_idx], "V": [int(v) for v in s.V]}


def ours_search(model, k, policy, seeds, restarts, time_cap, warm=(), keep_top=5):
    from lib.campaign.partition import districts
    from lib.campaign.search import budgeted_search

    def f(lab):
        s = model.schedule(districts(lab), policy)
        return (s.J if s.feasible else np.inf), None
    out, meta = [], []
    for seed in seeds:
        res = budgeted_search(f, model.inst.n, model.inst.neighbors, k, np.random.default_rng(seed),
                              warm_starts=warm, max_restarts=restarts, time_cap=time_cap, keep_top=keep_top)
        meta.append({"seed": seed, "restarts": res.n_restarts, "evals": res.n_evals,
                     "runtime_s": round(res.runtime_s, 1), "status": res.status,
                     "best": (float(res.best.score) if res.best else None)})
        for c in res.top:
            cand = scheduled(model, c.labels, policy)
            if cand is not None:
                out.append(dict(cand, seed=seed))
    return out, meta


# ---------------------------------------------------------------- evaluation
def to_design(maps, cand, V=None):
    """ServiceDesign on the census blocks; the fleet is the design's own unless V is given."""
    from lib.baselines.base import ServiceDesign
    ids = maps.ids["fine"]
    lab = maps.to_fine(cand["map"], cand["labels"])
    N = len(ids)
    A = np.zeros((N, N))
    roots, intervals, fleet = [], {}, {}
    for j, (c, v) in enumerate(zip(cand["c_h"], cand["V"] if V is None else V)):
        members = np.nonzero(lab == j)[0]
        r = int(members[0])
        A[members, r] = 1.0
        roots.append(ids[r])
        intervals[ids[r]] = float(c)
        fleet[ids[r]] = int(v)
    return ServiceDesign(name=f"{cand['map']}-{cand['rule']}-{cand['policy']}", assignment=A,
                         depot_id=maps.depot_id, district_roots=roots, dispatch_intervals=intervals), fleet


def scenarios(maps, Lambda, seed, n_days):
    from lib.crn import sample_demand_scenarios
    return sample_demand_scenarios(maps.geo["fine"], maps.prob_dict_fine, Lambda=float(Lambda),
                                   horizon_h=HORIZON_H, n_scenarios=int(n_days), seed=int(seed))


def simulate(maps, cand, Lambda, scen, V=None):
    from lib.baselines.base import simulate_design
    d, fleet = to_design(maps, cand, V)
    return simulate_design(d, maps.geo["fine"], maps.prob_dict_fine, {}, _zero_J, Lambda, WR_MODEL, 1.0,
                           fleet_cost_rate=L_MODEL, queueing=True, horizon_h=HORIZON_H,
                           n_scenarios=len(scen), demand_scenarios=scen, chance_eps=EPS,
                           vehicle_capacity=float(Q), speed_kmh=SPEED, fleet_by_root=fleet)


def need_fleet(maps, cand, r):
    """Vehicles each district's tours needed on these days (at most 5% late), in district order.

    The evaluator's diagnostic: the return-time chance constraint applied to the
    realised tours instead of BHH.  It depends on the districts and headways
    only, not on the fleet that ran.
    """
    lab = maps.to_fine(cand["map"], cand["labels"])
    out = []
    for j in range(len(cand["c_h"])):
        root = maps.ids["fine"][int(np.nonzero(lab == j)[0][0])]
        need = (r.district_costs or {}).get(str(root), {}).get("fleet_needed_tours")
        out.append(max(1, int(need)) if need is not None else int(cand["V"][j]))
    return out


def arm_name(m, rule, policy):
    return f"{m}|{rule}|{policy}"


# ---------------------------------------------------------------- one arrival rate
def run_lambda(Lambda, out_dir, n_val=20, n_test=200, n_batches=20, coarse_restarts=100,
               coarse_cap=300.0, fine_restarts=1000, fine_cap=60.0, log=print):
    from lib.campaign.partition import valid_partition
    t0 = time.time()
    maps = Maps()
    parts = load_partitions(out_dir)
    model = {m: model_for(maps.inst[m], Lambda) for m in MAPS}
    rec = {"Lambda": Lambda, "maps": maps.describe(), "n_validation_days": n_val, "n_test_days": n_test,
           "search": {"coarse": {"seeds": SEARCH_SEEDS, "restarts": coarse_restarts, "time_cap_s": coarse_cap},
                      "fine": {"seeds": SEARCH_SEEDS, "restarts": fine_restarts, "time_cap_s": fine_cap,
                               "warm_starts": "coarse ours (same k and timing) projected; fine even; fine carlsson if contiguous"}},
           "units": {"dollars_per_km": DOLLARS_PER_KM, "dollars_per_vehicle_hour": DOLLARS_PER_VEH_H,
                     "vot_dollars_per_rider_hour": VOT, "l_model": L_MODEL, "wr_model": WR_MODEL},
           "search_log": [], "arms": {}}

    cands = []
    for m in MAPS:   # one district: no partition, the model's headway and fleet
        c = scheduled(model[m], [0] * maps.inst[m].n, "D")
        if c is not None:
            cands.append(dict(c, map=m, rule="one", policy="D", seed=None))
    for m in MAPS:   # fixed partitions, then the model's timing
        for rule in ("even", "carlsson"):
            for k in K_RANGE:
                for pol in POLICIES:
                    c = scheduled(model[m], parts[rule][m][k]["labels"], pol)
                    if c is not None:
                        cands.append(dict(c, map=m, rule=rule, policy=pol, seed=None, k_requested=k))
    best_coarse = {}
    for pol in POLICIES:   # ours on the coarse map, then on the fine map from good starts
        for k in K_RANGE:
            found, meta = ours_search(model["coarse"], k, pol, SEARCH_SEEDS, coarse_restarts, coarse_cap)
            rec["search_log"].append({"map": "coarse", "policy": pol, "k": k, "seeds": meta})
            for c in found:
                cands.append(dict(c, map="coarse", rule="ours", policy=pol, k_requested=k))
            if found:
                best_coarse[(pol, k)] = min(found, key=lambda x: x["J_model"])
        log(f"L={Lambda}: coarse ours {pol} searched ({time.time() - t0:.0f}s)")
        for k in K_RANGE:
            warm = []
            if (pol, k) in best_coarse:
                warm.append(tuple(maps.to_fine("coarse", best_coarse[(pol, k)]["labels"]).tolist()))
            warm.append(tuple(parts["even"]["fine"][k]["labels"]))
            ca = parts["carlsson"]["fine"][k]
            if ca["contiguous"] and ca["k"] == k:
                warm.append(tuple(ca["labels"]))
            warm = [w for w in warm if valid_partition(w, maps.inst["fine"].neighbors, k)]
            # one design per seed: a fine search's next-best designs differ from its best by a block
            found, meta = ours_search(model["fine"], k, pol, SEARCH_SEEDS, fine_restarts, fine_cap, warm=warm,
                                      keep_top=1)
            rec["search_log"].append({"map": "fine", "policy": pol, "k": k, "warm_starts": len(warm), "seeds": meta})
            for c in found:
                cands.append(dict(c, map="fine", rule="ours", policy=pol, k_requested=k))
        log(f"L={Lambda}: fine ours {pol} searched ({time.time() - t0:.0f}s)")

    # validation: every distinct candidate on the same 20 days, under both fleet rules
    uniq, seen = [], set()
    for c in cands:
        key = (c["map"], c["rule"], c["policy"], tuple(c["labels"]), tuple(c["c_h"]), tuple(c["V"]))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    sc_val = scenarios(maps, Lambda, SEEDS["validation"], n_val)
    for c in uniq:
        r = simulate(maps, c, Lambda, sc_val)
        c["S_val"] = score(r, Lambda)
        c["V_tours"] = need_fleet(maps, c, r)
        c["S_val_tours"] = score(simulate(maps, c, Lambda, sc_val, V=c["V_tours"]), Lambda)
    log(f"L={Lambda}: {len(uniq)} candidates validated ({time.time() - t0:.0f}s)")

    arms = {}
    for m in MAPS:
        arms[arm_name(m, "one", "-")] = [c for c in uniq if c["map"] == m and c["rule"] == "one"]
        for rule in RULES:
            for pol in POLICIES:
                arms[arm_name(m, rule, pol)] = [c for c in uniq if c["map"] == m and c["rule"] == rule
                                                and c["policy"] == pol]
    # model: the fleet the design's model chose (the sweep's rule).  tours: the
    # fleet its validation-day tours needed, fixed before the test.
    sel = {"model": "S_val", "tours": "S_val_tours"}
    chosen = {fr: {a: min(cs, key=lambda x: (x[key], x["k"])) for a, cs in arms.items() if cs}
              for fr, key in sel.items()}

    # test: 20 batches of 10 days, the same riders for every arm and fleet rule
    days = max(1, int(n_test) // int(n_batches))
    batch_seeds = [TEST_BATCH_SEED0 + b for b in range(int(n_batches))]
    batches = {fr: {a: [] for a in chosen[fr]} for fr in sel}
    for sd in batch_seeds:
        sc = scenarios(maps, Lambda, sd, days)
        for fr in sel:
            for a, c in chosen[fr].items():
                V = None if fr == "model" else c["V_tours"]
                batches[fr][a].append(metrics(simulate(maps, c, Lambda, sc, V=V), Lambda))
    log(f"L={Lambda}: tested {sum(len(v) for v in chosen.values())} arm-fleet pairs ({time.time() - t0:.0f}s)")

    keep = ("map", "rule", "policy", "k", "k_requested", "seed", "J_model", "c_h", "V", "V_tours",
            "S_val", "S_val_tours")
    rec["arms"] = {fr: {} for fr in sel}
    for fr in sel:
        for a, c in chosen[fr].items():
            rec["arms"][fr][a] = {"chosen": {x: c.get(x) for x in keep} | {"labels": c["labels"]},
                                  "test": summarize_batches(batches[fr][a]),
                                  "validation": [{x: v.get(x) for x in keep} for v in arms[a]]}
    rec["test_batches"] = {"n_batches": len(batch_seeds), "days_per_batch": days, "seeds": batch_seeds}
    rec["test_batch_S_dollars"] = {fr: {a: [b["S_dollars_per_h"] for b in v] for a, v in batches[fr].items()}
                                   for fr in sel}
    rec["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"L{Lambda:g}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    log(f"L={Lambda}: all done in {rec['runtime_s']:.0f}s")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["partitions", "run"])
    ap.add_argument("--lambdas", type=float, nargs="+", default=[50.0])
    ap.add_argument("--out", default="results/map_resolution/main")
    ap.add_argument("--n_val", type=int, default=20)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--n_batches", type=int, default=20)
    ap.add_argument("--coarse_restarts", type=int, default=100)
    ap.add_argument("--fine_cap", type=float, default=60.0, help="seconds per seed, k and timing rule")
    args = ap.parse_args()
    os.chdir(ROOT)
    log = lambda msg: print(time.strftime("%H:%M:%S"), msg, flush=True)  # noqa: E731
    if args.what == "partitions":
        build_partitions(Maps(), args.out, log=log)
        return
    for L in args.lambdas:
        run_lambda(L, args.out, n_val=args.n_val, n_test=args.n_test, n_batches=args.n_batches,
                   coarse_restarts=args.coarse_restarts, fine_cap=args.fine_cap, log=log)


if __name__ == "__main__":
    main()
