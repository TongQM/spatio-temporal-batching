#!/usr/bin/env python3
"""The 2x2 again, with Carlsson's cuts as the reference partition.

The first ablation used demand-even districting (Hess et al. 1965) as the
spatial arm.  That is the textbook rule and what practice does, but it is the
WEAK alternative: Carlsson et al. (2024) already show that balancing demand or
area is the wrong target and that routing plus access workload is the right one.
Beating demand-even therefore restates his result rather than ours.

Our claim sits a level above his: once each district may choose its own
interval, what counts as workload changes, because it now includes how long that
district should pool.  The test that speaks to THAT is his partition against
ours, so his cuts become the reference cell:

                        one shared interval      per-district intervals
  Carlsson's cuts             Z00                       Z01
  our cost-aware cuts         Z10                       Z11 = the joint method

Demand-even is kept as a third row, as the practice reference.

WHAT IS HELD FIXED, so the lever is the partition rule and nothing else:

* the depot.  His rule puts it at the centroid block; our search picks its own,
  and they agree in only 26 of 36 cells.  Each cell pins the depot our arm chose
  and re-cuts his partition for it.  His own-centroid variant runs alongside as
  a check.
* the interval rule.  Every arm's per-district intervals come from
  ``evaluate_partition_objective`` and every arm's shared interval from
  ``_best_common_interval``, on one grid.  His paper takes T as exogenous; here
  he gets the same interval treatment as everyone else, which is the point of an
  internal ablation and is NOT his method.
* the fleet rule.  Every arm is sized from its realised tours.  One vehicle per
  district is faithful to his paper and belongs to the external comparison; here
  it would show up as a fleet difference inside a partition lever.
* the evaluator, the demand draws, the number of districts, the horizon.

Our partition and the demand-even one are read back from the saved ablation
rather than re-solved, so both are exactly the designs already reported.

Usage:
  python scripts/experiments/reference_partition_ablation.py \\
      --designs results/ablation_controlled_pgh/spatial_gap.json \\
      --out results/ablation_controlled_pgh/reference_partition.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.baselines.base import (ServiceDesign, aggregate_selection_cost,
                                per_rider_selection_cost, serialize_design,
                                simulate_design, worst_district_cost)
from lib.baselines.carlsson import CarlssonPartition
from spatial_gap_diagnosis import _load_instance
from worst_district_check import rebuild

ARMS = ["carlsson", "carlsson_own_depot", "costaware", "balanced"]
POLICIES = ["one", "per"]


def _design_from(partition, assignment, depot_id, block_ids, prob, L, wr, grid,
                 policy):
    """Same partition, priced and scheduled by the model's own routines."""
    if policy == "per":
        obj, info = partition.evaluate_partition_objective(
            assignment, depot_id, prob, L, wr, 1.0, 0.7120, {}, lambda o: 0.0)
        intervals = {i[1]: float(i[4]) for i in info}
    else:
        obj, c, info = partition._best_common_interval(
            assignment, depot_id, prob, L, wr, 1.0, 0.7120, {},
            lambda o: 0.0, grid)
        intervals = {i[1]: float(c) for i in info}
    d = ServiceDesign(name=policy, assignment=assignment, depot_id=depot_id,
                      district_roots=list(intervals), dispatch_intervals=intervals,
                      service_mode="partition")
    return d, float(obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs",
                    default="results/ablation_controlled_pgh/spatial_gap.json")
    ap.add_argument("--out",
                    default="results/ablation_controlled_pgh/reference_partition.json")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--headway_grid", type=float, nargs="+",
                    default=[0.1, 0.2, 0.35, 0.6, 1.0, 1.75, 3.0])
    ap.add_argument("--fleet_cost_rate", type=float, default=4.0)
    ap.add_argument("--horizon_h", type=float, default=6.0)
    ap.add_argument("--crn_seed", type=int, default=20260830)
    ap.add_argument("--n_scenarios", type=int, default=8)
    ap.add_argument("--capacity_eps", type=float, default=0.05)
    ap.add_argument("--vehicle_capacity", type=float, default=12.0)
    ap.add_argument("--shapefile",
                    default="data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp")
    ap.add_argument("--geoid_list", default="data/city_bg_lists/pittsburgh.txt")
    ap.add_argument("--population_json",
                    default="data/city_bg_populations/pittsburgh.json")
    ap.add_argument("--subset_size", type=int, default=25)
    args = ap.parse_args()

    from lib.algorithm import Partition

    geodata, prob = _load_instance(args)
    ids = list(geodata.short_geoid_list)
    sim_kw = dict(fleet_cost_rate=args.fleet_cost_rate, queueing=True,
                  horizon_h=args.horizon_h, n_scenarios=args.n_scenarios,
                  crn_seed=args.crn_seed, chance_eps=args.capacity_eps,
                  vehicle_capacity=args.vehicle_capacity)

    cells = json.load(open(args.designs))
    rows = []
    if args.resume and os.path.exists(args.out):
        rows = json.load(open(args.out))
    done = {(r["Lambda"], r["wr"], r["K"]) for r in rows}
    cuts = {}   # (K, depot) -> assignment; his cuts ignore Lambda and wr

    for cell in cells:
        L, wr, K = float(cell["Lambda"]), float(cell["wr"]), int(cell["K"])
        if (L, wr, K) in done:
            continue
        depot = cell["costaware_design"]["depot_id"]
        part = Partition(geodata, K, prob, epsilon=0.0,
                         chance_eps=args.capacity_eps,
                         vehicle_capacity=args.vehicle_capacity)
        partitions = {}
        for arm in ARMS:
            if arm == "costaware":
                d = rebuild(cell["costaware_design"], ids)
                partitions[arm] = (d.assignment, d.depot_id)
            elif arm == "balanced":
                d = rebuild(cell["balanced_design"], ids)
                partitions[arm] = (d.assignment, d.depot_id)
            else:
                pin = depot if arm == "carlsson" else None
                key = (K, pin)
                if key not in cuts:
                    cd = CarlssonPartition(
                        T_fixed=0.5, depot_id=pin,
                        chance_eps=args.capacity_eps,
                        vehicle_capacity=args.vehicle_capacity).design(
                            geodata, prob, {}, lambda o: 0.0, K,
                            Lambda=L, wr=wr, wv=1.0)
                    cuts[key] = (cd.assignment, cd.depot_id)
                partitions[arm] = cuts[key]

        out = dict(Lambda=L, wr=wr, K=K, depot=depot)
        for arm in ARMS:
            a, dep = partitions[arm]
            for policy in POLICIES:
                d, obj = _design_from(part, a, dep, ids, prob, L, wr,
                                      args.headway_grid, policy)
                r = simulate_design(d, geodata, prob, {}, lambda o: 0.0,
                                    L, wr, 1.0, **sim_kw)
                out[f"{arm}_{policy}"] = dict(
                    design_obj=obj,
                    per_rider=per_rider_selection_cost(r, wr),
                    agg=aggregate_selection_cost(r, L, wr),
                    worst=worst_district_cost(r, wr),
                    fleet=int(r.raw_fleet_size),
                    n_districts=len(d.district_roots),
                    intervals=sorted(round(v, 4)
                                     for v in d.dispatch_intervals.values()),
                    districts=r.district_costs)
            out[f"{arm}_design"] = serialize_design(
                ServiceDesign(name=arm, assignment=a, depot_id=dep,
                              district_roots=[], dispatch_intervals={},
                              service_mode="partition"), ids)
        rows.append(out)
        g = lambda arm, pol: out[f"{arm}_{pol}"]["per_rider"]
        print(f"  L={L:g} wr={wr:g} K={K}  per-user cost  "
              f"carlsson one {g('carlsson','one'):7.1f} per {g('carlsson','per'):7.1f} | "
              f"ours one {g('costaware','one'):7.1f} per {g('costaware','per'):7.1f}",
              flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(rows, fh, indent=1)

    report(rows)
    return 0


def _differ(r, a, b):
    return r[f"{a}_design"]["block_to_root"] != r[f"{b}_design"]["block_to_root"]


def report(rows):
    kept = [r for r in rows if _differ(r, "carlsson", "costaware")]
    print(f"\n{len(rows)} cells; {len(kept)} where Carlsson's cuts and ours differ\n")
    print("2x2 with CARLSSON's cuts as the reference (median vs Z00, and count better)")
    print(f"  {'metric':<26}{'Z01 temporal':>18}{'Z10 spatial':>18}{'Z11 joint':>18}{'interaction':>18}")
    for key, lab in (("design_obj", "design objective"),
                     ("per_rider", "simulated per-user"),
                     ("agg", "simulated aggregate"),
                     ("worst", "simulated worst district")):
        T, S, J, I = [], [], [], []
        for r in kept:
            z00 = r["carlsson_one"][key]
            t = 100 * (z00 - r["carlsson_per"][key]) / z00
            s = 100 * (z00 - r["costaware_one"][key]) / z00
            j = 100 * (z00 - r["costaware_per"][key]) / z00
            T.append(t); S.append(s); J.append(j); I.append(j - s - t)
        f = lambda v: f"{st.median(v):+8.2f}% {sum(x > 0 for x in v):2d}/{len(v)}"
        print(f"  {lab:<26}{f(T):>18}{f(S):>18}{f(J):>18}{f(I):>18}")

    print("\nhead to head under the SAME interval policy (positive = ours cheaper)")
    for base in ("carlsson", "carlsson_own_depot", "balanced"):
        sub = [r for r in rows if _differ(r, base, "costaware")]
        line = f"  ours vs {base:<20}"
        for policy in POLICIES:
            for key in ("per_rider", "worst"):
                v = [100 * (r[f"{base}_{policy}"][key] - r[f"costaware_{policy}"][key])
                     / r[f"{base}_{policy}"][key] for r in sub]
                line += f"  {policy}/{key.split('_')[0]} {st.median(v):+6.2f}% {sum(x > 0 for x in v):2d}/{len(v)}"
        print(line)

    print("\nfleet, median vehicles")
    for arm in ARMS:
        print(f"  {arm:<22}" + "  ".join(
            f"{p}: {st.median([r[f'{arm}_{p}']['fleet'] for r in rows]):.1f}"
            for p in POLICIES))


if __name__ == "__main__":
    sys.exit(main())
