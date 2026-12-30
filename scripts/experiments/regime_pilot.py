#!/usr/bin/env python3
"""Regime-map pilot: which service is best as demand concentration and volume change.

Grid: concentration theta x arrival rate Lambda on a footprint of 25 block groups:
Pittsburgh by default, or (--regions) the small-town and rural footprints of
build_rural_footprints.py (kiski, indiana, beaver), whose files carry the region's name.
Demand share of block b is p_b(theta) proportional to area_b * density_b ** theta,
density = population / area: theta = 0 spreads riders evenly per km2, theta = 1 is
Pittsburgh as it is, theta > 1 piles them onto the densest blocks.  Reported as the
share of riders in the densest 20% of the area.

Three services, each designed by its own procedure, chosen on the same 20
validation days, reported on the same 20 test batches of 10 days (paired):

  ours    partitions from the manuscript model's search (BHH, as in the sweep);
          then, per district, headway AND fleet chosen together on validation days
          by simulation (lib.district_replay, exact replica of simulate_batched),
          within the seat filter Lambda_i * c <= lambda_bar(Q, eps);
  od      one vehicle per request, fleet V;
  fr      angular-sector lines, loops improved by 2-opt.

Two definitions of best, each its own selection on validation:

  system  lowest system score ($0.682/km + $54.13/vehicle-h + $19.60/rider-h);
  budget  fleet budget B: lowest mean trip (wait + ride + walk) with at most B
          vehicles.  Ours allocates B across districts (exact DP over the
          validation tables), fixed routes across lines (greedy, headway = loop /
          vehicles, number of lines on validation), on-demand runs V = B.

Writes results/regime_pilot/theta<t>_L<Lambda>.json; regime_pilot_report.py draws
the maps.  Every cell re-runs one chosen design of ours through the shared
simulate_design and stops if the replica disagrees.

Usage: python scripts/experiments/regime_pilot.py [--out results/regime_pilot] [--workers 8]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

import arrival_sweep as sw  # noqa: E402

THETAS = (0.0, 1.0, 3.0)
LAMBDAS = (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 400.0)
BUDGETS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 60)
C_MIN = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 18, 20, 22, 24, 26, 28, 30, 33, 36,
         40, 45, 50, 55, 60, 70, 80, 90, 105, 120)
N_VAL = 20
N_BATCH = 20
DAYS = 10
VMAX = 40
FR_MAX_LINES = 10
REPRO_TOL = 1e-9


# ---------------------------------------------------------------- regime
def concentration_share(p, area, top=0.2):
    o = np.argsort(-(p / area))
    return float(np.interp(top, np.cumsum(area[o]) / area.sum(), np.cumsum(p[o])))


def load_region(region="pittsburgh"):
    """arrival_sweep.load_pittsburgh for any footprint in data/city_bg_lists.

    Pittsburgh keeps its own loader and depot rule (block nearest the population-
    weighted centroid).  The small-town and rural footprints of
    build_rural_footprints.py put the depot in the main town's block group, as
    recorded in data/city_bg_lists/rural_footprints.json.
    """
    if region == "pittsburgh":
        return sw.load_pittsburgh()
    from lib.campaign.instance import Instance
    from lib.data import GeoData
    meta = json.load(open(os.path.join(ROOT, "data/city_bg_lists/rural_footprints.json")))[region]
    with open(os.path.join(ROOT, f"data/city_bg_lists/{region}.txt")) as fh:
        geoids = [x.strip() for x in fh if x.strip()]
    g = GeoData(os.path.join(ROOT, sw.SHAPEFILE), geoids, level="block_group")
    pops = json.load(open(os.path.join(ROOT, f"data/city_bg_populations/{region}.json")))
    ids = list(g.short_geoid_list)
    full = {idx: str(v) for idx, v in g.gdf["GEOID"].items()}
    pop = np.array([float(pops["1500000US" + full[b]]) for b in ids])   # strict: no fallback
    prob = pop / pop.sum()
    pos = np.array([g.pos[b] for b in ids], dtype=float) / 1000.0
    area = np.array([float(g.get_area(b)) for b in ids])
    idx = {b: i for i, b in enumerate(ids)}
    nbrs = [sorted(idx[m] for m in g.G.neighbors(b)) if b in g.G else [] for b in ids]
    d = next(i for i, b in enumerate(ids) if full[b] == meta["depot_geoid"])
    inst = Instance(name=f"{region}25", block_ids=ids, pos_km=pos, area_km2=area, neighbors=nbrs, prob=prob,
                    depot_km=pos[d], depot_block=d, gdf=g.gdf,
                    meta={"kind": "real", "crs": "EPSG:2163", "depot_rule": "main town's block group"})
    return g, inst, dict(zip(ids, prob.tolist())), ids[d]


def regime(theta, region="pittsburgh"):
    g, inst, _, depot_id = load_region(region)
    dens = inst.prob / inst.area_km2
    p = inst.area_km2 * dens ** float(theta)
    p = p / p.sum()
    inst2 = dataclasses.replace(inst, prob=p, meta=dict(inst.meta, theta=float(theta)))
    return g, inst2, dict(zip(inst.block_ids, p.tolist())), depot_id


def scen(g, prob_dict, L, n, seed):
    from lib.crn import sample_demand_scenarios
    return sample_demand_scenarios(g, prob_dict, Lambda=float(L), horizon_h=sw.HORIZON_H,
                                   n_scenarios=int(n), seed=int(seed))


def n_riders(sc):
    return int(sum(len(t) for t in sc.times))


# ---------------------------------------------------------------- ours
class DistrictTables:
    """Validation tables per district: for every feasible headway, the replay at each useful fleet."""

    def __init__(self, sc, depot, L, prob, lam_cap):
        self.sc, self.depot, self.L, self.prob, self.lam_cap = sc, depot, L, prob, lam_cap
        self.N = len(prob)
        self.tab = {}

    def get(self, members):
        from lib.district_replay import replay, run_district
        key = tuple(sorted(int(m) for m in members))
        if key in self.tab:
            return self.tab[key]
        mask = np.zeros(self.N, bool)
        mask[list(key)] = True
        mass = float(self.prob[list(key)].sum())
        rows = []                      # (c_h, v, sum_trip_h, km, day_max)
        for cm in C_MIN:
            c = cm / 60.0
            if self.L * mass * c > self.lam_cap * (1 + 1e-12):
                continue
            run = run_district(self.sc, mask, self.depot, c, sw.SPEED)
            for v in range(1, VMAX + 1):
                r = replay(run, v)
                rows.append((c, v, r["sum_wait_h"] + r["sum_ride_h"], r["km"], r["day_max_trip_h"]))
                if not r["delayed"]:
                    break
        self.tab[key] = rows
        return rows


def choose_ours(parts, tables, N_val, L):
    """System-score choice and, per budget, the lowest-mean-trip choice; each a list of (members, c, v)."""
    span = N_VAL * sw.HORIZON_H
    best_sys = None
    best_bud = {B: None for B in BUDGETS}
    Bmax = max(BUDGETS)
    for labels, dist in parts:
        rows = [tables.get(m) for m in dist]
        if any(len(r) == 0 for r in rows):
            continue
        # system score, separable by district
        tot, pick = 0.0, []
        for m, r in zip(dist, rows):
            cost = [sw.L_MODEL * v + km / span + sw.WR_MODEL * L * st / max(N_val, 1) for c, v, st, km, _ in r]
            j = int(np.argmin(cost))
            tot += cost[j]
            pick.append((m, r[j][0], r[j][1]))
        if best_sys is None or tot < best_sys[0] - 1e-12:
            best_sys = (tot, labels, pick)
        # budget: envelope g_d(v) = least riders' hours with at most v vehicles, then a DP
        env = []
        for r in rows:
            g = np.full(VMAX + 1, np.inf)
            arg = [None] * (VMAX + 1)
            for c, v, st, km, _ in r:
                if st < g[v] - 1e-12:
                    g[v], arg[v] = st, (c, v)
            for v in range(2, VMAX + 1):
                if g[v - 1] < g[v] - 1e-12:
                    g[v], arg[v] = g[v - 1], arg[v - 1]
            env.append((g, arg))
        # dp[b] = least riders' hours of the districts so far with at most b vehicles.
        # g is non-increasing in v (an envelope), so dp stays non-increasing in b.
        dp = np.zeros(Bmax + 1)
        back = []
        for g, _ in env:
            new = np.full(Bmax + 1, np.inf)
            bp = np.zeros(Bmax + 1, int)
            for b in range(1, Bmax + 1):
                for v in range(1, min(b, VMAX) + 1):
                    val = dp[b - v] + g[v]
                    if val < new[b] - 1e-12:
                        new[b], bp[b] = val, v
            back.append(bp)
            dp = new
        for B in BUDGETS:
            if not np.isfinite(dp[B]):
                continue
            if best_bud[B] is None or dp[B] < best_bud[B][0] - 1e-12:
                alloc, b = [], B
                for d in range(len(env) - 1, -1, -1):
                    v = int(back[d][b])
                    alloc.append(v)
                    b -= v
                alloc = alloc[::-1]
                pick_b = [(m, env[d][1][alloc[d]][0], env[d][1][alloc[d]][1]) for d, m in enumerate(dist)]
                best_bud[B] = (float(dp[B]), labels, pick_b)
    return best_sys, best_bud


def ours_batches(pick, test_sets, depot, N, L, cache):
    """Test metrics per batch for one design of ours, from the district replica."""
    from lib.district_replay import combine, replay, run_district
    out = []
    fleet = int(sum(v for _, _, v in pick))
    for b, sc in enumerate(test_sets):
        parts = []
        for m, c, v in pick:
            key = (tuple(sorted(int(x) for x in m)), round(c, 9), b)
            if key not in cache:
                mask = np.zeros(N, bool)
                mask[list(key[0])] = True
                cache[key] = run_district(sc, mask, depot, c, sw.SPEED)
            parts.append(replay(cache[key], v))
        t = combine(parts, n_riders(sc), len(sc), sc.horizon_h, fleet, L, sw.L_MODEL, sw.WR_MODEL)
        out.append(_row(t["S_model"], t["provider_model"], t["km_per_h"], fleet, t["wait_h"], t["ride_h"], 0.0,
                        t["day_worst_trip_h"]))
    return out


def _row(S, provider, km, fleet, wait_h, ride_h, walk_h, dw_h):
    k = sw.DOLLARS_PER_KM
    return {"S_dollars_per_h": S * k, "provider_dollars_per_h": provider * k, "km_per_h": km,
            "fleet": int(fleet), "wait_min": 60 * wait_h, "ride_min": 60 * ride_h, "walk_min": 60 * walk_h,
            "trip_min": 60 * (wait_h + ride_h + walk_h), "day_worst_trip_min": 60 * dw_h}


def _from_metrics(m):
    return {k: m[k] for k in ("S_dollars_per_h", "provider_dollars_per_h", "km_per_h", "fleet", "wait_min",
                              "ride_min", "trip_min", "day_worst_trip_min")} | {"walk_min": m.get("walk_min", 0.0)}


def _cand(ids, labels, pick):
    """The pick in districts(labels) order, as arrival_sweep.ours_design wants it."""
    from lib.campaign.partition import districts
    by = {tuple(sorted(int(x) for x in m)): (c, v) for m, c, v in pick}
    dist = districts(labels)
    cv = [by[tuple(sorted(int(x) for x in m))] for m in dist]
    return {"labels": list(labels), "c_h": [c for c, _ in cv], "V": [v for _, v in cv]}


# ---------------------------------------------------------------- one cell
def one_cell(theta, L, out_dir, n_batch=None, region="pittsburgh"):
    os.chdir(ROOT)
    n_batch = int(n_batch or N_BATCH)
    t0 = time.time()
    from lib.baselines.simple_fixed_route import budget_fixed_route, design_fixed_route, simulate_fixed_route
    from lib.campaign.model import lambda_bar
    from lib.campaign.partition import districts
    g, inst, pdict, depot_id = regime(theta, region)
    ids = list(inst.block_ids)
    depot = np.asarray(inst.depot_km, float)
    lam_cap = float(lambda_bar(np.array([float(sw.Q)]), sw.EPS)[0])
    val = scen(g, pdict, L, N_VAL, sw.SEEDS["validation"])
    N_val = n_riders(val)
    seeds = [sw.TEST_BATCH_SEED0 + b for b in range(n_batch)]
    tests = [scen(g, pdict, L, DAYS, s) for s in seeds]
    rec = {"region": region, "theta": theta, "Lambda": L, "share_densest_20pct_area": concentration_share(inst.prob, inst.area_km2),
           "n_validation_days": N_VAL, "test_batches": {"seeds": seeds, "days_per_batch": DAYS},
           "budgets": list(BUDGETS), "system": {}, "budget": {str(B): {} for B in BUDGETS}, "reproduction": {}}

    # ---- ours: partitions from the model's search, timing and fleet from validation
    cands = sw.ours_candidates(inst, L, k_max=10, restarts=100)
    seen, parts = set(), []
    for c in cands:
        key = tuple(c["labels"])
        if key not in seen:
            seen.add(key)
            parts.append((list(c["labels"]), districts(c["labels"])))
    tables = DistrictTables(val, depot, L, inst.prob, lam_cap)
    best_sys, best_bud = choose_ours(parts, tables, N_val, L)
    cache = {}
    rec["ours_n_partitions"] = len(parts)
    rec["ours_n_districts_tabled"] = len(tables.tab)

    # replica check against the shared simulator: the system choice on validation, one budget choice on test
    cand = _cand(ids, best_sys[1], best_sys[2])
    d, fleet = sw.ours_design(ids, cand, depot_id)
    r = sw.simulate(d, g, pdict, L, "validation", N_VAL, fleet_by_root=fleet)
    from lib.district_replay import combine, replay, run_district
    parts_val = []
    for m, c, v in best_sys[2]:
        mask = np.zeros(len(ids), bool)
        mask[[int(x) for x in m]] = True
        parts_val.append(replay(run_district(val, mask, depot, c, sw.SPEED), v))
    mine = combine(parts_val, N_val, N_VAL, sw.HORIZON_H, sum(cand["V"]), L, sw.L_MODEL, sw.WR_MODEL)
    err_val = abs(mine["S_model"] - sw.score(r, L)) / abs(sw.score(r, L))
    Bchk = min((B for B in BUDGETS if best_bud[B] is not None), key=lambda B: abs(B - 10))
    cand_b = _cand(ids, best_bud[Bchk][1], best_bud[Bchk][2])
    db, fb = sw.ours_design(ids, cand_b, depot_id)
    rb = sw.simulate(db, g, pdict, L, "test", DAYS, seed=seeds[0], fleet_by_root=fb)
    mine_b = ours_batches(best_bud[Bchk][2], tests[:1], depot, len(ids), L, cache)[0]
    err_test = abs(mine_b["trip_min"] - 60 * float(rb.total_user_time)) / (60 * float(rb.total_user_time))
    rec["reproduction"] = {"ours_system_validation_rel_err": err_val, f"ours_budget{Bchk}_test0_trip_rel_err": err_test}
    if max(err_val, err_test) > REPRO_TOL:
        raise RuntimeError(f"theta={theta} L={L}: district replica disagrees with simulate_design "
                           f"({err_val:.2e}, {err_test:.2e})")

    def ours_entry(choice):
        tot, labels, pick = choice
        bt = ours_batches(pick, tests, depot, len(ids), L, cache)
        cd = _cand(ids, labels, pick)
        return {"chosen": {"k": len(pick), "c_min": [60 * c for c in cd["c_h"]], "V": cd["V"],
                           "labels": cd["labels"], "val_objective": tot}, "batches": bt}

    rec["system"]["ours"] = ours_entry(best_sys)
    for B in BUDGETS:
        if best_bud[B] is not None:
            rec["budget"][str(B)]["ours"] = ours_entry(best_bud[B])

    # ---- on-demand
    grid, load = sw.od_fleet_grid(inst, L)
    dz = sw.od_design(ids, depot_id)
    rows = []
    for V in grid:
        rr = sw.simulate(dz, g, pdict, L, "validation", N_VAL, vehicles_per_district=int(V))
        rows.append({"V": int(V), "S_val": sw.score(rr, L)})
    Vs = min(rows, key=lambda x: (x["S_val"], x["V"]))["V"]
    od_cache = {}

    def od_batches(V):
        if V not in od_cache:
            od_cache[V] = [_from_metrics(sw.metrics(sw.simulate(sw.od_design(ids, depot_id), g, pdict, L, "test", DAYS,
                                                                seed=s, vehicles_per_district=int(V)), L))
                           for s in seeds]
        return od_cache[V]
    rec["system"]["od"] = {"chosen": {"V": Vs, "offered_load_vehicles": load}, "batches": od_batches(Vs)}
    for B in BUDGETS:
        rec["budget"][str(B)]["od"] = {"chosen": {"V": B, "utilization": load / B}, "batches": od_batches(B)}

    # ---- fixed routes, 2-opt loops
    def fr_run(dz_, sets):
        return [_from_metrics(sw.fr_metrics(simulate_fixed_route(dz_, s, Q=sw.Q, speed=sw.SPEED))) for s in sets]
    rows = []
    for nl in range(1, FR_MAX_LINES + 1):
        dzl = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, nl, L, sw.WR_MODEL, sw.L_MODEL,
                                 Q=sw.Q, eps=sw.EPS, speed=sw.SPEED, loop="2opt")
        o = sw.fr_metrics(simulate_fixed_route(dzl, val, Q=sw.Q, speed=sw.SPEED))
        rows.append((o["S_model"], nl, dzl))
    _, nl, dzl = min(rows, key=lambda x: (x[0], x[1]))
    rec["system"]["fr"] = {"chosen": {"lines": nl, "fleet": dzl.fleet,
                                      "headways_min": [60 * ln.T_h for ln in dzl.lines]},
                           "batches": fr_run(dzl, tests)}
    for B in BUDGETS:
        opts = []
        for nl in range(1, min(FR_MAX_LINES, B) + 1):
            dzb = budget_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, nl, B, L, speed=sw.SPEED)
            o = simulate_fixed_route(dzb, val, Q=sw.Q, speed=sw.SPEED)
            opts.append((o["wait_h"] + o["ride_h"] + o["walk_h"], nl, dzb))
        _, nl, dzb = min(opts, key=lambda x: (x[0], x[1]))
        rec["budget"][str(B)]["fr"] = {"chosen": {"lines": nl, "V_by_line": [ln.V for ln in dzb.lines],
                                                  "headways_min": [60 * ln.T_h for ln in dzb.lines]},
                                       "batches": fr_run(dzb, tests)}

    # ---- summaries and paired differences (other service minus ours)
    def summarize(entry_by_service):
        for s, e in entry_by_service.items():
            e["test"] = {k: float(np.mean([b[k] for b in e["batches"]])) for k in e["batches"][0]}
        if "ours" in entry_by_service:
            ours_b = entry_by_service["ours"]["batches"]
            for s, e in entry_by_service.items():
                if s != "ours":
                    e["paired_minus_ours"] = {k: sw.paired(e["batches"], ours_b, k)
                                              for k in ("S_dollars_per_h", "provider_dollars_per_h", "trip_min",
                                                        "day_worst_trip_min")}
    summarize(rec["system"])
    for B in BUDGETS:
        summarize(rec["budget"][str(B)])
    rec["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    stem = f"theta{theta:g}_L{L:g}.json"
    path = os.path.join(out_dir, stem if region == "pittsburgh" else f"{region}_{stem}")
    with open(path, "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    s = rec["system"]
    print(f"{region} theta={theta:g} L={L:g}: {rec['runtime_s']:.0f}s  system $/rider ours {s['ours']['test']['S_dollars_per_h'] / L:.2f} "
          f"od {s['od']['test']['S_dollars_per_h'] / L:.2f} fr {s['fr']['test']['S_dollars_per_h'] / L:.2f}  "
          f"repro {max(rec['reproduction'].values()):.1e}", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/regime_pilot")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--thetas", type=float, nargs="*", default=list(THETAS))
    ap.add_argument("--lambdas", type=float, nargs="*", default=list(LAMBDAS))
    ap.add_argument("--batches", type=int, default=N_BATCH, help="test batches of DAYS days")
    ap.add_argument("--regions", nargs="*", default=["pittsburgh"],
                    help="footprints in data/city_bg_lists (pittsburgh, kiski, indiana, beaver)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    cells = sorted([(r, t, L) for r in a.regions for t in a.thetas for L in a.lambdas],
                   key=lambda x: -x[2])   # heavy cells first
    with ProcessPoolExecutor(max_workers=min(a.workers, 8, len(cells))) as ex:
        futs = [ex.submit(one_cell, t, L, out, a.batches, r) for r, t, L in cells]
        for f in futs:
            f.result()


if __name__ == "__main__":
    main()
