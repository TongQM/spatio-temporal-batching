#!/usr/bin/env python3
"""One-dimensional arrival-rate sweep (plan arrival_sweep_v1).

Plan: partition/experiment-design-arrival-sweep.md.  Three services on
Pittsburgh's 25 block groups, each with its own optimizer:

  ours       the manuscript objective J = l sum_i V_i + max_i g_i(C_i), nominal
             demand, BHH tours, fleets from the seat and return-time chance
             constraints (lib.campaign.model), per-district headways, k = 1..6;
  od         fully on-demand: one district, a vehicle leaves with each request
             as soon as one is free (count dispatch with a batch of 1);
  fr         multi fixed-route: FR-Detour with no detours (delta = 0).

Every service: its optimizer proposes candidates, validation days choose one
by the system score, test days report it.  Nothing is resized after
optimization: ours runs the fleet its model chose, od the fleet chosen on
validation, fr the fleet its routes and headways need.

Costs are in the shared evaluator's unit, 1 per km driven; dollars are that
unit times DOLLARS_PER_KM.  The system score per hour is
    S = km per hour + l * vehicles + w_r * rider-hours per hour.

Distances are straight lines between points for every service in this pilot:
the shared evaluator routes tours by straight lines even when a street
network is loaded, so loading one would give the services different metrics.

Usage (from the repository root):
    python scripts/experiments/arrival_sweep.py --lambdas 10 100 --out results/arrival_sweep/pilot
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

# ---------------------------------------------------------------- unit costs
# PRT ACCESS paratransit, NTD 2024 (data.transportation.gov datasets dkxx-zjd6
# and wwdp-t4re): $38.65M over 556,223 vehicle-hours and 7.77M vehicle-miles.
# Fuel = 8.67% of vehicle operations (national directly operated DR, NTD 2024).
DOLLARS_PER_KM = (6_055_825 + 0.0867 * 28_657_163) / (7_774_295 * 1.609344)   # 0.682
DOLLARS_PER_VEH_H = ((28_657_163 * (1 - 0.0867)) + 917_645 + 3_019_997) / 556_223  # 54.13
VOT = 19.60            # USDOT BCA guidance 2024, local travel, all purposes, 2022 $
L_MODEL = DOLLARS_PER_VEH_H / DOLLARS_PER_KM
WR_MODEL = VOT / DOLLARS_PER_KM

SHAPEFILE = "data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp"
GEOIDS = "data/city_bg_lists/pittsburgh.txt"
POPULATION = "data/city_bg_populations/pittsburgh.json"
HORIZON_H = 6.0
Q = 12
EPS = 0.05
SPEED = 30.0
SEEDS = {"design": 3101, "validation": 3202, "test": 3303}
FR_T_VALUES = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.625,
               0.75, 0.875, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]


# ---------------------------------------------------------------- the region
def load_pittsburgh():
    """Harness geodata and a campaign Instance on the SAME coordinates (EPSG:2163)."""
    from lib.data import GeoData
    from lib.campaign.instance import Instance
    with open(GEOIDS) as fh:
        geoids = [x.strip() for x in fh if x.strip()]
    g = GeoData(SHAPEFILE, geoids, level="block_group")
    with open(POPULATION) as fh:
        pops = json.load(fh)
    ids = list(g.short_geoid_list)
    full = {idx: str(v) for idx, v in g.gdf["GEOID"].items()}
    pop = np.array([float(pops["1500000US" + full[b]]) for b in ids])   # strict: no fallback
    prob = pop / pop.sum()
    pos = np.array([g.pos[b] for b in ids], dtype=float) / 1000.0
    area = np.array([float(g.get_area(b)) for b in ids])
    idx = {b: i for i, b in enumerate(ids)}
    nbrs = [sorted(idx[m] for m in g.G.neighbors(b)) if b in g.G else [] for b in ids]
    centroid = (prob[:, None] * pos).sum(axis=0)
    d = int(np.argmin(np.linalg.norm(pos - centroid, axis=1)))
    inst = Instance(name="pittsburgh25", block_ids=ids, pos_km=pos, area_km2=area,
                    neighbors=nbrs, prob=prob, depot_km=pos[d], depot_block=d, gdf=g.gdf,
                    meta={"kind": "real", "crs": "EPSG:2163",
                          "depot_rule": "block nearest population-weighted centroid"})
    return g, inst, dict(zip(ids, prob.tolist())), ids[d]


def _zero_J(_omega):
    return 0.0


# ---------------------------------------------------------------- evaluation
def score(r, Lambda):
    """System score per hour in model units (1 per km)."""
    return float(r.provider_cost + WR_MODEL * r.total_user_time * Lambda)


def _trip_wait(rec):
    """Minutes per rider: total trip (wait + ride + walk) and wait."""
    wait = 60.0 * np.asarray(rec["wait_h"], dtype=float)
    trip = wait + 60.0 * np.asarray(rec["invehicle_h"], dtype=float)
    if "walk_h" in rec:
        trip = trip + 60.0 * np.asarray(rec["walk_h"], dtype=float)
    return trip, wait


def day_worst(rec):
    """Longest trip and longest wait of any rider, averaged over the days that had riders."""
    trip, wait = _trip_wait(rec)
    sc = np.asarray(rec["scenario"])
    if sc.size == 0:
        return {"day_worst_trip_min": None, "day_worst_wait_min": None}
    if sc.min() < 0:
        raise ValueError("rider records without a day; the worst rider of a day is undefined")
    out = {}
    for name, v in (("trip", trip), ("wait", wait)):
        m = np.full(int(sc.max()) + 1, -np.inf)
        np.maximum.at(m, sc, v)
        out[f"day_worst_{name}_min"] = float(m[np.isfinite(m)].mean())
    return out


def pooled_tail(recs):
    """Quantiles and maxima over every test rider of every batch."""
    parts = [_trip_wait(r) for r in recs if len(r["scenario"])]
    trip = np.concatenate([p[0] for p in parts])
    wait = np.concatenate([p[1] for p in parts])
    q = lambda a, x: float(np.quantile(a, x, method="inverted_cdf"))
    return {"n_riders": int(trip.size), "p95_trip_min": q(trip, .95), "p99_trip_min": q(trip, .99),
            "max_trip_min": float(trip.max()), "p95_wait_min": q(wait, .95), "p99_wait_min": q(wait, .99),
            "max_wait_min": float(wait.max())}


def metrics(r, Lambda):
    km_rate = float(r.provider_cost - L_MODEL * r.raw_fleet_size)
    S = score(r, Lambda)
    late = None
    if getattr(r, "district_costs", None):
        need = [d.get("fleet_needed_tours") for d in r.district_costs.values()]
        late = None if any(n is None for n in need) else int(sum(need))
    return {
        "S_model": S, "S_dollars_per_h": S * DOLLARS_PER_KM,
        "provider_dollars_per_h": float(r.provider_cost) * DOLLARS_PER_KM,
        "vehicle_dollars_per_h": L_MODEL * r.raw_fleet_size * DOLLARS_PER_KM,
        "km_per_h": km_rate,
        "rider_dollars_per_h": WR_MODEL * r.total_user_time * Lambda * DOLLARS_PER_KM,
        "fleet": int(r.raw_fleet_size),
        "fleet_needed_tours": late,
        "fleet_keeps_up": getattr(r, "fleet_requirement_met", None),
        "wait_min": 60.0 * float(r.avg_wait_time),
        "ride_min": 60.0 * float(r.avg_invehicle_time),
        "walk_min": 60.0 * float(r.avg_walk_time),
        "trip_min": 60.0 * float(r.total_user_time),
        "dispatch_interval_min": 60.0 * float(r.avg_dispatch_interval),
        **(day_worst(r.rider_records) if r.rider_records is not None else {}),
    }


def simulate(design, geodata, prob_dict, Lambda, which, n_days, seed=None, **fleet):
    from lib.baselines.base import simulate_design
    return simulate_design(design, geodata, prob_dict, {}, _zero_J, Lambda, WR_MODEL, 1.0,
                           fleet_cost_rate=L_MODEL, queueing=True, horizon_h=HORIZON_H,
                           n_scenarios=int(n_days), crn_seed=(SEEDS[which] if seed is None else int(seed)),
                           chance_eps=EPS, vehicle_capacity=float(Q), speed_kmh=SPEED,
                           **fleet)


TEST_BATCH_SEED0 = 40000     # test batch b uses seed TEST_BATCH_SEED0 + b; never a design or validation seed


def fr_metrics(o):
    """The fixed-route simulator's output in the same keys as metrics()."""
    S = o["km_per_h"] + L_MODEL * o["fleet"] + WR_MODEL * o["rider_hours_per_h"]
    return {"S_model": S, "S_dollars_per_h": S * DOLLARS_PER_KM,
            "provider_dollars_per_h": (o["km_per_h"] + L_MODEL * o["fleet"]) * DOLLARS_PER_KM,
            "vehicle_dollars_per_h": L_MODEL * o["fleet"] * DOLLARS_PER_KM, "km_per_h": o["km_per_h"],
            "rider_dollars_per_h": WR_MODEL * o["rider_hours_per_h"] * DOLLARS_PER_KM,
            "fleet": o["fleet"], "fleet_needed_tours": o["fleet"], "fleet_keeps_up": True,
            "wait_min": 60 * o["wait_h"], "ride_min": 60 * o["ride_h"], "walk_min": 60 * o["walk_h"],
            "trip_min": 60 * (o["wait_h"] + o["ride_h"] + o["walk_h"]),
            "dispatch_interval_min": float(np.mean(o["headways_min"])),
            **day_worst(o["rider_records"])}


def summarize_batches(batches):
    """Means over equal-size test batches; a t interval for the system score."""
    from scipy.stats import t as tdist
    out = {}
    for k in batches[0]:
        vals = [b[k] for b in batches]
        if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None for v in vals):
            out[k] = float(np.mean(vals))
        else:
            out[k] = vals[0] if all(v == vals[0] for v in vals) else vals
    S = np.array([b["S_dollars_per_h"] for b in batches])
    nb = len(S)
    se = float(S.std(ddof=1) / np.sqrt(nb)) if nb > 1 else float("nan")
    q = float(tdist.ppf(0.975, nb - 1)) if nb > 1 else float("nan")
    out["S_dollars_per_h_se"] = se
    out["S_dollars_per_h_ci95"] = [float(S.mean() - q * se), float(S.mean() + q * se)]
    out["n_batches"] = nb
    return out


def paired(batches_a, batches_b, key="S_dollars_per_h"):
    """Batch-paired difference a - b of one batch metric (default the system score, $/h), t interval."""
    from scipy.stats import t as tdist
    d = np.array([x[key] - y[key] for x, y in zip(batches_a, batches_b)])
    nb = len(d)
    se = float(d.std(ddof=1) / np.sqrt(nb))
    q = float(tdist.ppf(0.975, nb - 1))
    return {"mean": float(d.mean()), "lo": float(d.mean() - q * se), "hi": float(d.mean() + q * se),
            "se": se, "n_batches": nb}


# ---------------------------------------------------------------- ours
def ours_candidates(inst, Lambda, seeds=(11, 29, 47), k_max=6, restarts=100, time_cap=300.0):
    from lib.campaign.model import MModel, Params
    from lib.campaign.partition import districts
    from lib.campaign.search import budgeted_search
    P = Params(Lambda=float(Lambda), wr=float(WR_MODEL), ell=float(L_MODEL), Q=Q, eps=EPS,
               speed=SPEED, fleet_cap=10 ** 4, vmax=200)
    m = MModel(inst, P)

    def f(lab):
        s = m.schedule(districts(lab), "D")
        return (s.J if s.feasible else np.inf), (s if s.feasible else None)
    out = []
    for k in range(1, k_max + 1):
        if k == 1:
            lab = (0,) * inst.n
            J, s = f(lab)
            if s is not None:
                out.append({"k": 1, "seed": None, "labels": list(lab), "J_model": J,
                            "c_h": [float(P.menu_h[c]) for c in s.c_idx], "V": list(s.V)})
            continue
        for seed in seeds:
            res = budgeted_search(f, inst.n, inst.neighbors, k, np.random.default_rng(seed),
                                  max_restarts=restarts, time_cap=time_cap, keep_top=5)
            for c in res.top:
                s = c.info
                out.append({"k": k, "seed": seed, "labels": list(c.labels), "J_model": float(c.score),
                            "c_h": [float(P.menu_h[ci]) for ci in s.c_idx], "V": list(s.V)})
    uniq, seen = [], set()
    for c in out:
        key = (tuple(c["labels"]), tuple(c["c_h"]), tuple(c["V"]))
        if key not in seen:
            seen.add(key)
            uniq.append(c)
    return uniq


def ours_design(ids, cand, depot_id):
    from lib.baselines.base import ServiceDesign
    from lib.campaign.partition import districts
    N = len(ids)
    A = np.zeros((N, N))
    roots, intervals, fleet = [], {}, {}
    for members, c, v in zip(districts(cand["labels"]), cand["c_h"], cand["V"]):
        r = int(members[0])
        for j in members:
            A[int(j), r] = 1.0
        roots.append(ids[r])
        intervals[ids[r]] = float(c)
        fleet[ids[r]] = int(v)
    return ServiceDesign(name="Ours", assignment=A, depot_id=depot_id, district_roots=roots,
                         dispatch_intervals=intervals), fleet


# ---------------------------------------------------------------- fully on-demand
def od_design(ids, depot_id):
    from lib.baselines.base import ServiceDesign
    N = len(ids)
    r = ids.index(depot_id)
    A = np.zeros((N, N))
    A[:, r] = 1.0
    return ServiceDesign(name="OD", assignment=A, depot_id=depot_id, district_roots=[depot_id],
                         dispatch_intervals={depot_id: 1.0 / 60.0},
                         dispatch_batch_sizes={depot_id: 1})


def od_fleet_grid(inst, Lambda):
    """Fleets around the offered load: Lambda x mean round trip at SPEED."""
    rt_h = float((inst.prob * 2.0 * inst.depot_dist).sum()) / SPEED
    load = Lambda * rt_h
    lo = max(1, int(np.floor(0.8 * load)))
    hi = int(np.ceil(2.5 * load)) + 3
    grid = sorted(set(list(range(lo, min(hi, lo + 12) + 1)) +
                      [int(round(x)) for x in np.geomspace(max(lo, 1), max(hi, 2), 8)]))
    return [v for v in grid if v >= 1], load


# ---------------------------------------------------------------- multi fixed-route
def fr_run(geodata, prob_dict, ids, depot_id, Lambda, fleet, U, which_eval, U_eval, lines=3,
           load_low=None, load_high=None):
    from lib.baselines.fr_detour import FRDetour
    m = FRDetour(delta=0.0, max_fleet=float(fleet), max_iters=8, n_saa=int(U.shape[0]),
                 max_cg_iters=20, T_values=FR_T_VALUES, capacity=Q,
                 num_scenarios=int(U_eval.shape[0]), load_factor_low=load_low,
                 load_factor_high=load_high)
    omega = {b: np.zeros(1) for b in ids}
    d = m.design(geodata, prob_dict, omega, _zero_J, lines, Lambda=Lambda, wr=WR_MODEL,
                 wv=1.0, depot_id=depot_id, crn_uniforms=U)
    r = m.evaluate(d, geodata, prob_dict, omega, _zero_J, Lambda, WR_MODEL, 1.0,
                   fleet_cost_rate=L_MODEL, crn_uniforms=U_eval)
    # Seats are enforced in FR's design, not in its evaluation: report the
    # expected riders per trip so an overloaded line is visible.
    loads = {}
    mass = {}
    if d.assignment is not None:
        for i, root in enumerate(d.district_roots or []):
            ri = ids.index(root)
            mass[root] = float(sum(prob_dict[ids[j]] for j in range(len(ids))
                                   if round(d.assignment[j, ri]) == 1))
    for root, T in (d.dispatch_intervals or {}).items():
        loads[root] = Lambda * float(T) * mass.get(root, 0.0)
    return d, r, loads


# ---------------------------------------------------------------- one arrival rate
def run_lambda(Lambda, out_dir, n_val, n_test, n_saa, restarts=100, fr_fleets=(2, 3, 5, 8, 12, 16, 24),
               fr_val=100, fr_test=500, with_mind=False, k_max=10, fr_max_lines=10, n_batches=20,
               log=print):
    t0 = time.time()
    geodata, inst, prob_dict, depot_id = load_pittsburgh()
    ids = list(inst.block_ids)
    rec = {"Lambda": Lambda, "depot": depot_id, "n_validation_days": n_val, "n_test_days": n_test,
           "fr_cycles": {"design": n_saa, "validation": fr_val, "test": fr_test},
           "units": {"dollars_per_km": DOLLARS_PER_KM, "dollars_per_vehicle_hour": DOLLARS_PER_VEH_H,
                     "vot_dollars_per_rider_hour": VOT, "l_model": L_MODEL, "wr_model": WR_MODEL},
           "services": {}}

    batch_seeds = [TEST_BATCH_SEED0 + b for b in range(int(n_batches))]
    days = max(1, int(n_test) // int(n_batches))
    rec["test_batches"] = {"n_batches": len(batch_seeds), "days_per_batch": days, "seeds": batch_seeds}
    batches = {}

    # ---- ours
    cands = ours_candidates(inst, Lambda, k_max=k_max, restarts=restarts)
    log(f"L={Lambda}: ours {len(cands)} candidates from the model ({time.time() - t0:.0f}s)")
    rows = []
    for c in cands:
        d, fleet = ours_design(ids, c, depot_id)
        r = simulate(d, geodata, prob_dict, Lambda, "validation", n_val, fleet_by_root=fleet)
        rows.append(dict(c, S_val=score(r, Lambda)))
    rows.sort(key=lambda x: (x["S_val"], x["k"]))
    best = rows[0]
    d, fleet = ours_design(ids, best, depot_id)
    runs = [simulate(d, geodata, prob_dict, Lambda, "test", days, seed=sd, fleet_by_root=fleet)
            for sd in batch_seeds]
    batches["ours"] = [metrics(r, Lambda) for r in runs]
    rec["services"]["ours"] = {"chosen": {k: best[k] for k in ("k", "seed", "labels", "J_model", "c_h", "V", "S_val")},
                               "test": summarize_batches(batches["ours"]) |
                               {"worst_user": pooled_tail([r.rider_records for r in runs])},
                               "validation": [{k: x[k] for k in ("k", "seed", "J_model", "V", "S_val")} | {"c_min": [60 * c for c in x["c_h"]]} for x in rows]}
    log(f"L={Lambda}: ours done, k={best['k']}, fleet={sum(best['V'])} ({time.time() - t0:.0f}s)")

    # ---- fully on-demand
    grid, load = od_fleet_grid(inst, Lambda)
    dz = od_design(ids, depot_id)
    rows = []
    for V in grid:
        r = simulate(dz, geodata, prob_dict, Lambda, "validation", n_val, vehicles_per_district=int(V))
        rows.append({"V": int(V), "S_val": score(r, Lambda)})
    rows.sort(key=lambda x: (x["S_val"], x["V"]))
    Vb = rows[0]["V"]
    runs = [simulate(od_design(ids, depot_id), geodata, prob_dict, Lambda, "test", days,
                     seed=sd, vehicles_per_district=int(Vb)) for sd in batch_seeds]
    batches["od"] = [metrics(r, Lambda) for r in runs]
    rec["services"]["od"] = {"chosen": {"V": Vb, "S_val": rows[0]["S_val"], "offered_load": load,
                                        "grid": grid},
                             "test": summarize_batches(batches["od"]) |
                             {"worst_user": pooled_tail([r.rider_records for r in runs])},
                             "validation": rows}
    log(f"L={Lambda}: od done, V={Vb} of grid {grid[0]}..{grid[-1]} ({time.time() - t0:.0f}s)")

    # ---- multi fixed-route (transparent line model; see lib/baselines/simple_fixed_route.py)
    from lib.baselines.simple_fixed_route import design_fixed_route, simulate_fixed_route
    from lib.crn import sample_demand_scenarios

    def scen(seed, n):
        # the same call simulate_design makes, so every service sees the same riders
        return sample_demand_scenarios(geodata, prob_dict, Lambda=float(Lambda), horizon_h=HORIZON_H,
                                       n_scenarios=int(n), seed=int(seed))
    sc_val = scen(SEEDS["validation"], n_val)
    rows = []
    for L in range(1, int(fr_max_lines) + 1):
        dz = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, L, Lambda,
                                WR_MODEL, L_MODEL, Q=Q, eps=EPS, speed=SPEED)
        o = simulate_fixed_route(dz, sc_val, Q=Q, speed=SPEED)
        rows.append({"L": L, "S_val": fr_metrics(o)["S_model"], "fleet": dz.fleet,
                     "headways_min": o["headways_min"], "loops_km": o["loops_km"]})
    rows.sort(key=lambda x: (x["S_val"], x["L"]))
    Lb = rows[0]["L"]
    dz = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, Lb, Lambda,
                            WR_MODEL, L_MODEL, Q=Q, eps=EPS, speed=SPEED)
    runs = [simulate_fixed_route(dz, scen(sd, days), Q=Q, speed=SPEED) for sd in batch_seeds]
    batches["fr"] = [fr_metrics(o) for o in runs]
    rec["services"]["fr"] = {"chosen": rows[0], "validation": rows,
                             "test": summarize_batches(batches["fr"]) |
                             {"worst_user": pooled_tail([o["rider_records"] for o in runs])},
                             "headways_min": [60.0 * ln.T_h for ln in dz.lines],
                             "fleet_by_line": [ln.V for ln in dz.lines]}
    log(f"L={Lambda}: fr done, lines={Lb} ({time.time() - t0:.0f}s)")

    # batch-paired differences against ours (same riders in every batch)
    rec["paired_vs_ours"] = {s2: paired(batches[s2], batches["ours"]) for s2 in ("od", "fr")}
    rec["paired_vs_ours_day_worst_trip_min"] = {s2: paired(batches[s2], batches["ours"], "day_worst_trip_min")
                                                for s2 in ("od", "fr")}
    rec["test_batch_S_dollars"] = {s2: [b["S_dollars_per_h"] for b in v] for s2, v in batches.items()}

    if with_mind:
        N = len(ids)
        U_design = np.random.default_rng(SEEDS["design"]).uniform(size=(n_saa, N))
        # FR's evaluator draws one dispatch cycle per scenario, not a day.
        U_val = np.random.default_rng(SEEDS["validation"]).uniform(size=(fr_val, N))
        U_test = np.random.default_rng(SEEDS["test"]).uniform(size=(fr_test, N))
        # Two variants: the paper's load-factor band (0.75 to 1.25 of capacity),
        # and an ADAPTED one with no minimum load and at most the 12 seats.
        for name, lo, hi in (("mind_fr", None, None), ("mind_fr_adapted", 0.0, 1.0)):
            rows = []
            for fleet in fr_fleets:
                try:
                    dd, r, loads = fr_run(geodata, prob_dict, ids, depot_id, Lambda, fleet, U_design,
                                          "validation", U_val, load_low=lo, load_high=hi)
                    rows.append({"max_fleet": fleet, "S_val": score(r, Lambda), "fleet": int(r.raw_fleet_size),
                                 "headways_min": {k: 60 * v for k, v in dd.dispatch_intervals.items()},
                                 "max_expected_load": max(loads.values()) if loads else None})
                except Exception as e:  # keep going; record the failure
                    rows.append({"max_fleet": fleet, "error": repr(e)})
                log(f"L={Lambda}: {name} max_fleet={fleet}: {rows[-1].get('S_val', rows[-1].get('error'))} ({time.time() - t0:.0f}s)")
            ok = [x for x in rows if "S_val" in x]
            ok.sort(key=lambda x: (x["S_val"], x["max_fleet"]))
            if ok:
                fb = ok[0]["max_fleet"]
                dd, r, loads = fr_run(geodata, prob_dict, ids, depot_id, Lambda, fb, U_design, "test", U_test,
                                      load_low=lo, load_high=hi)
                rec["services"][name] = {"chosen": ok[0], "test": metrics(r, Lambda),
                                         "load_factor_band": [lo, hi], "expected_load_per_trip": loads,
                                         "validation": rows}
            else:
                rec["services"][name] = {"error": "every fleet setting failed", "validation": rows}
    rec["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"L{Lambda:g}.json"), "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    log(f"L={Lambda}: all done in {rec['runtime_s']:.0f}s")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lambdas", type=float, nargs="+", default=[10.0, 100.0])
    ap.add_argument("--out", default="results/arrival_sweep/pilot")
    ap.add_argument("--n_val", type=int, default=20)
    ap.add_argument("--n_test", type=int, default=200)
    ap.add_argument("--n_saa", type=int, default=20)
    ap.add_argument("--restarts", type=int, default=100)
    ap.add_argument("--fr_fleets", type=int, nargs="+", default=[2, 3, 5, 8, 12, 16, 24])
    ap.add_argument("--fr_val", type=int, default=100)
    ap.add_argument("--fr_test", type=int, default=500)
    ap.add_argument("--with_mind", action="store_true", help="also run the MiND-VRP fixed-route adaptation")
    ap.add_argument("--k_max", type=int, default=10)
    ap.add_argument("--fr_max_lines", type=int, default=10)
    ap.add_argument("--n_batches", type=int, default=20)
    args = ap.parse_args()
    os.chdir(ROOT)
    print(f"units: ${DOLLARS_PER_KM:.3f}/km, ${DOLLARS_PER_VEH_H:.2f}/vehicle-hour, VOT ${VOT}/h; "
          f"model l={L_MODEL:.1f}, w_r={WR_MODEL:.1f}", flush=True)
    for L in args.lambdas:
        run_lambda(L, args.out, args.n_val, args.n_test, args.n_saa, restarts=args.restarts,
                   fr_fleets=tuple(args.fr_fleets), fr_val=args.fr_val, fr_test=args.fr_test, with_mind=args.with_mind,
                   k_max=args.k_max, fr_max_lines=args.fr_max_lines, n_batches=args.n_batches,
                   log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))


if __name__ == "__main__":
    main()
