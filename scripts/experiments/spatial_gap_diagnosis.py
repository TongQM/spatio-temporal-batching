#!/usr/bin/env python3
"""Why redrawing territories wins in the model and loses in the simulator.

In the controlled 2x2 on Pittsburgh, swapping the demand-even partition for the
cost-aware one under ONE shared interval improves the design objective by 11%
(median) and worsens the simulated per-user cost by 4%.  The two numbers score
the same designs, so the gap is in how they are scored.  They differ in several
ways at once:

  * the objective takes the WORST district; the simulator adds up the provider
    cost of every district and averages user time over every user
  * the objective charges a user the full interval and the full tour, the worst
    user's experience; the simulator measures the average user
  * the objective has no fleet cost; the simulator charges each vehicle
  * the objective predicts tour length by BHH plus a linehaul; the simulator
    routes the realised users
  * the model sizes the fleet by its BHH rule; the simulator sizes it from the
    routed tours
  * the objective assumes a vehicle is always back; the simulator makes users
    queue when it is not

This re-scores each design on a ladder that changes ONE of those per rung, so
the rung where the spatial effect changes sign names the cause:

  R0  design objective: worst district, worst user, BHH, no fleet
  R1  every district: provider summed, user time demand-weighted
  R2  average user instead of worst user
  R3  plus fleet cost, fleet sized by the model's BHH rule
  R4  routed tours instead of BHH (fleet still the model's, no queue)
  R5  fleet sized from routed tours (no queue)
  R6  queueing: the full simulator, per_rider_selection_cost

R0 and R6 are the two numbers already reported, and the script checks that it
reproduces both against the saved ablation before trusting anything between.

Usage:
  python scripts/experiments/spatial_gap_diagnosis.py \\
      --check results/ablation_controlled_pgh/controlled_ablation.json \\
      --out results/ablation_controlled_pgh/spatial_gap.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.baselines.base import (per_rider_selection_cost, serialize_design,
                                simulate_design, with_common_interval)
from lib.constants import TSP_TRAVEL_DISCOUNT, VEHICLE_SPEED_KMH

RUNGS = ["R0", "R1", "R2", "R3", "R4", "R5", "R6"]
RUNG_LABELS = {
    "R0": "design objective (worst district, worst user, BHH, no fleet)",
    "R1": "every district instead of the worst",
    "R2": "average user instead of the worst user",
    "R3": "plus fleet cost, model's BHH fleet",
    "R4": "routed tours instead of BHH",
    "R5": "fleet sized from routed tours",
    "R6": "queueing (full simulator)",
}
# A fleet no district can outrun, so the R4/R5 run has no queue.  Only its
# travel and user time are read; its fleet cost is never used.
_NO_QUEUE_FLEET = 100


def model_ledger(partition, design, prob_dict, Lambda, wr, wv=1.0, beta=0.7120,
                 T_override=None, speed_kmh=VEHICLE_SPEED_KMH,
                 discount=TSP_TRAVEL_DISCOUNT):
    """The model's own view of one design, district by district.

    Rebuilds each district's cost from the same terms as ``g_bar_objective`` in
    ``Partition._CQCP_benders`` and returns them split into provider and user
    parts, so they can be re-aggregated the way the simulator aggregates.
    ``district_cost`` is what the CQCP returned; the rebuilt ``g`` must match it
    or the ladder is scoring a different model.
    """
    obj, info = partition.evaluate_partition_objective(
        design.assignment, design.depot_id, prob_dict, Lambda, wr, wv, beta,
        {}, lambda o: 0.0, T_override=T_override)
    ids = partition.short_geoid_list
    N = len(ids)
    rows = []
    for cost, root, K_i, F_i, C_i, _x, alpha_i in info:
        i = ids.index(root)
        mass = sum(prob_dict.get(ids[j], 0.0) for j in range(N)
                   if round(design.assignment[j, i]) == 1)
        sc = float(np.sqrt(C_i))
        provider = (K_i + F_i) / C_i + (alpha_i / discount) / sc
        worst_user = K_i / (2.0 * speed_kmh) + alpha_i * sc / speed_kmh + C_i
        avg_user = (K_i / (2.0 * speed_kmh) + alpha_i * sc / (2.0 * speed_kmh)
                    + C_i / 2.0)
        rows.append(dict(root=root, mass=float(mass), C=float(C_i),
                         K=float(K_i), alpha=float(alpha_i),
                         provider=float(provider), worst_user=float(worst_user),
                         avg_user=float(avg_user),
                         g=float(provider + wr * worst_user),
                         district_cost=float(cost)))
    return float(obj), rows


def ladder(obj, districts, sim, sim_free, wr, fleet_cost_rate):
    """R0..R6 for one design.  See the module docstring for what each rung changes."""
    prov = sum(d["provider"] for d in districts)
    tot_mass = sum(d["mass"] for d in districts) or 1.0
    worst = sum(d["mass"] * d["worst_user"] for d in districts) / tot_mass
    avg = sum(d["mass"] * d["avg_user"] for d in districts) / tot_mass
    model_fleet = fleet_cost_rate * float(sim.model_raw_fleet_size)
    real_fleet = fleet_cost_rate * float(sim.raw_fleet_size)
    routed_user = sim_free.avg_wait_time + sim_free.avg_invehicle_time
    routed_km = sim_free.in_district_cost + sim_free.odd_cost
    return {
        "R0": obj,
        "R1": prov + wr * worst,
        "R2": prov + wr * avg,
        "R3": prov + wr * avg + model_fleet,
        "R4": routed_km + wr * routed_user + model_fleet,
        "R5": routed_km + wr * routed_user + real_fleet,
        "R6": per_rider_selection_cost(sim, wr),
    }


def score_design(design, partition, geodata, prob_dict, Lambda, wr, sim_kw,
                 T_override=None):
    """Ladder plus the pieces behind it, for one design under one policy."""
    obj, districts = model_ledger(partition, design, prob_dict, Lambda, wr,
                                  T_override=T_override)
    sim = simulate_design(copy.copy(design), geodata, prob_dict, {},
                          lambda o: 0.0, Lambda, wr, 1.0, **sim_kw)
    free = copy.copy(design)
    free.vehicles_by_district = {}
    sim_free = simulate_design(free, geodata, prob_dict, {}, lambda o: 0.0,
                               Lambda, wr, 1.0,
                               vehicles_per_district=_NO_QUEUE_FLEET, **sim_kw)
    rungs = ladder(obj, districts, sim, sim_free, wr, sim_kw["fleet_cost_rate"])
    return dict(
        rungs=rungs, districts=districts,
        model_fleet=int(sim.model_raw_fleet_size), fleet=int(sim.raw_fleet_size),
        model_km=sum(d["provider"] for d in districts),
        routed_km=float(sim_free.in_district_cost),
        model_ride_h=sum(d["mass"] * (d["avg_user"] - d["C"] / 2.0)
                         for d in districts),
        routed_ride_h=float(sim_free.avg_invehicle_time),
        wait_noqueue_h=float(sim_free.avg_wait_time),
        wait_h=float(sim.avg_wait_time),
    )


def _load_instance(args):
    from lib.data import GeoData
    with open(args.geoid_list) as fh:
        geoids = [x.strip() for x in fh if x.strip()]
    with open(args.population_json) as fh:
        pops = json.load(fh)
    geodata = GeoData(args.shapefile, geoids, level="block_group")
    ids = list(geodata.short_geoid_list)
    if args.subset_size and args.subset_size < len(ids):
        pos = np.array([geodata.pos[b] for b in ids], dtype=float)
        c = pos.mean(axis=0)
        order = np.argsort(((pos - c) ** 2).sum(axis=1))[:args.subset_size]
        keep = {ids[i] for i in order}
        geodata = GeoData(args.shapefile, [g for g in geoids
                                           if g[-len(ids[0]):] in keep or g in keep],
                          level="block_group")
        ids = list(geodata.short_geoid_list)
    w = {b: float(pops.get(b, pops.get(str(b), 1.0))) for b in ids}
    tot = sum(w.values()) or 1.0
    return geodata, {b: v / tot for b, v in w.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ablation_controlled_pgh/spatial_gap.json")
    ap.add_argument("--check", default="results/ablation_controlled_pgh/controlled_ablation.json",
                    help="saved ablation to reproduce R0 and R6 against")
    ap.add_argument("--resume", action="store_true")
    # Everything below must match controlled_ablation.py's run, or the designs differ.
    ap.add_argument("--lambdas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--wrs", type=float, nargs="+", default=[1, 3, 10])
    ap.add_argument("--k_grid", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--headway_grid", type=float, nargs="+",
                    default=[0.1, 0.2, 0.35, 0.6, 1.0, 1.75, 3.0])
    ap.add_argument("--rs_iters", type=int, default=100)
    ap.add_argument("--balance_tol", type=float, default=0.15)
    ap.add_argument("--vehicle_capacity", type=float, default=12.0)
    ap.add_argument("--capacity_eps", type=float, default=0.05)
    ap.add_argument("--fleet_cost_rate", type=float, default=4.0)
    ap.add_argument("--horizon_h", type=float, default=6.0)
    ap.add_argument("--crn_seed", type=int, default=20260830)
    ap.add_argument("--n_scenarios", type=int, default=8)
    ap.add_argument("--shapefile",
                    default="data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp")
    ap.add_argument("--geoid_list", default="data/city_bg_lists/pittsburgh.txt")
    ap.add_argument("--population_json",
                    default="data/city_bg_populations/pittsburgh.json")
    ap.add_argument("--subset_size", type=int, default=25)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    from lib.algorithm import Partition
    from lib.baselines.balanced_partition import BalancedPartition
    from lib.baselines.spatio_temporal import JointNom

    geodata, prob = _load_instance(args)
    ids = list(geodata.short_geoid_list)
    print(f"{len(ids)} block groups, population-weighted demand")
    sim_kw = dict(fleet_cost_rate=args.fleet_cost_rate, queueing=True,
                  horizon_h=args.horizon_h, n_scenarios=args.n_scenarios,
                  crn_seed=args.crn_seed, chance_eps=args.capacity_eps,
                  vehicle_capacity=args.vehicle_capacity)

    saved = {}
    if args.check and os.path.exists(args.check):
        for r in json.load(open(args.check)):
            saved[(r["Lambda"], r["wr"], r["K"])] = r

    rows = []
    if args.resume and os.path.exists(args.out):
        rows = json.load(open(args.out))
    done = {(r["Lambda"], r["wr"], r["K"]) for r in rows}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    for L in args.lambdas:
        for wr in args.wrs:
            for K in args.k_grid:
                if (L, wr, K) in done:
                    continue
                cell = dict(Lambda=L, wr=wr, K=K)
                for arm, Method, kw in (
                        ("balanced", BalancedPartition,
                         dict(balance_tol=args.balance_tol)),
                        ("costaware", JointNom, {})):
                    np.random.seed(args.seed)          # as controlled_ablation.py
                    m = Method(max_iters=args.rs_iters, synthetic_refine_factor=1,
                               chance_eps=args.capacity_eps,
                               vehicle_capacity=args.vehicle_capacity, **kw)
                    d = m.design(geodata=geodata, prob_dict=prob, Omega_dict={},
                                 J_function=lambda o: 0.0, num_districts=K,
                                 Lambda=L, wr=wr, wv=1.0)
                    part = Partition(geodata, K, prob, epsilon=0.0,
                                     chance_eps=args.capacity_eps,
                                     vehicle_capacity=args.vehicle_capacity)
                    cell[f"{arm}_design"] = serialize_design(d, ids)
                    cell[f"{arm}_per"] = score_design(d, part, geodata, prob,
                                                      L, wr, sim_kw)
                    _, c, _ = part._best_common_interval(
                        d.assignment, d.depot_id, prob, L, wr, 1.0, 0.7120, {},
                        lambda o: 0.0, args.headway_grid)
                    cell[f"{arm}_one"] = score_design(
                        with_common_interval(d, c), part, geodata, prob, L, wr,
                        sim_kw, T_override=float(c))
                    cell[f"{arm}_one"]["common_interval"] = float(c)

                ref = saved.get((L, wr, K))
                if ref is not None:
                    cell["reproduced"] = all(
                        abs(cell[k]["rungs"]["R0"] - ref[k]["design_obj"]) < 1e-6
                        and abs(cell[k]["rungs"]["R6"] - ref[k]["per_rider"]) < 1e-6
                        for k in ("balanced_one", "balanced_per",
                                  "costaware_one", "costaware_per"))
                rows.append(cell)
                g = lambda k, r: cell[k]["rungs"][r]
                print(f"  L={L:g} wr={wr:g} K={K} reproduced={cell.get('reproduced')}  "
                      + "  ".join(f"{r}:{100*(g('balanced_one',r)-g('costaware_one',r))/g('balanced_one',r):+.1f}%"
                                  for r in RUNGS), flush=True)
                with open(args.out, "w") as fh:
                    json.dump(rows, fh, indent=1)

    report(rows)
    return 0


def report(rows):
    """Median spatial effect at each rung, and how many cells it favours cost-aware."""
    differ = [r for r in rows
              if r["balanced_design"]["block_to_root"] != r["costaware_design"]["block_to_root"]]
    print(f"\n{len(rows)} cells; {len(differ)} where the two rules drew different "
          f"districts; {sum(1 for r in rows if r.get('reproduced') is False)} "
          f"failed to reproduce the saved ablation")
    for policy in ("one", "per"):
        print(f"\nspatial effect, {'one shared interval' if policy == 'one' else 'per-district intervals'}"
              f"  (positive = cost-aware cheaper)")
        prev = None
        for rung in RUNGS:
            v = [100 * (r[f"balanced_{policy}"]["rungs"][rung]
                        - r[f"costaware_{policy}"]["rungs"][rung])
                 / r[f"balanced_{policy}"]["rungs"][rung] for r in differ]
            med = st.median(v) if v else float("nan")
            step = "" if prev is None else f"  step {med - prev:+6.2f}"
            print(f"  {rung} {med:+7.2f}%  better in {sum(x > 0 for x in v):2d}/{len(v)}"
                  f"{step}   {RUNG_LABELS[rung]}")
            prev = med


if __name__ == "__main__":
    sys.exit(main())
