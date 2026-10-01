#!/usr/bin/env python3
"""What the dispatch rule costs, on one partition rule and one vehicle.

Carlsson et al. never publish a timetable.  Inside a region their driver runs
Bertsimas and Van Ryzin's MTP policy: collect a batch, route a TSP tour, repeat.
The time between dispatches is then an output, b / lambda_i, and it responds to
the arrival rate and to nothing else.  Our service publishes a headway instead,
which bounds a user's wait at one interval by construction.

Carrying people rather than parcels is why that distinction matters, so this
compares the rules on the WAIT TAIL as well as on cost, holding everything else
fixed: his cuts, one vehicle per district, the same 12 seats, the same demand
draws, the same evaluator.

  clock        his cuts, one interval shared by every district (our service)
  per-district his cuts, our interval rule district by district
  count        his cuts, his rule: leave when the vehicle's worth is in
  joint        our partition and our intervals, fleet sized from its own tours

Every arm sweeps the number of districts and keeps its best feasible design by
aggregate cost, which is the rule the sweep uses.  The two arms whose interval
comes from our Newton rule also get a grid of multipliers around it, because the
clock arm searches eight intervals under the reporting objective and a method
that computes ONE interval from a different objective is otherwise being
compared on search budget as much as on design.  Feasible means: seats fit at
1 - eps and the single vehicle returns in time (clock arms), or the vehicle
keeps up at all (count arm, which cannot overfill a vehicle).

Usage:
  python scripts/experiments/dispatch_rule_comparison.py --lambdas 25 100
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lib.baselines.base import (aggregate_selection_cost, per_rider_selection_cost,
                                simulate_design, worst_district_cost)
from lib.baselines.carlsson import CarlssonPartition
from lib.baselines.spatio_temporal import JointNom
from lib.capacity import feasibility
from spatial_gap_diagnosis import _load_instance


def _scaled(design, m):
    """The same design with every interval multiplied, as the sweep does."""
    import copy
    d = copy.copy(design)
    d.dispatch_intervals = {k: float(v) * float(m)
                            for k, v in (design.dispatch_intervals or {}).items()}
    d.vehicles_by_district = {}
    return d


def _row(name, K, r, wr, Lambda, feasible):
    waits = [d["wait_h"] for d in r.district_costs.values()]
    return dict(
        arm=name, K=K, feasible=bool(feasible),
        provider=r.provider_cost, fleet=int(r.raw_fleet_size),
        wait_h=r.avg_wait_time, invehicle_h=r.avg_invehicle_time,
        user_h=r.total_user_time,
        wait_p90_h=max(d["wait_p90_h"] for d in r.district_costs.values()),
        wait_max_h=max(d["wait_max_h"] for d in r.district_costs.values()),
        # How much of the wait is the vehicle still being out, rather than the
        # dispatch not being due yet.
        wait_vehicle_h=max(d["wait_vehicle_h"] for d in r.district_costs.values()),
        wait_vehicle_max_h=max(d["wait_vehicle_max_h"]
                               for d in r.district_costs.values()),
        worst_district=worst_district_cost(r, wr),
        agg=aggregate_selection_cost(r, Lambda, wr),
        per_rider=per_rider_selection_cost(r, wr),
        interval_h=r.avg_dispatch_interval,
        stable=r.fleet_requirement_met,
        districts=len(r.district_costs),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ablation_controlled_pgh/dispatch_rules.json")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[25, 100])
    ap.add_argument("--wr", type=float, default=1.0)
    ap.add_argument("--k_grid", type=int, nargs="+", default=list(range(2, 13)))
    ap.add_argument("--joint_k_grid", type=int, nargs="+", default=[2, 3, 4, 5])
    ap.add_argument("--t_grid", type=float, nargs="+",
                    default=[0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0])
    ap.add_argument("--t_multipliers", type=float, nargs="+",
                    default=[0.5, 0.75, 1.0, 1.5, 2.0],
                    help="offered around each Newton interval, to even the "
                         "search budget against the clock arm's grid")
    ap.add_argument("--rs_iters", type=int, default=60)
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
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    geodata, prob = _load_instance(args)
    sim = dict(fleet_cost_rate=args.fleet_cost_rate, queueing=True,
               horizon_h=args.horizon_h, n_scenarios=args.n_scenarios,
               crn_seed=args.crn_seed, chance_eps=args.capacity_eps,
               vehicle_capacity=args.vehicle_capacity)
    one_vehicle = dict(vehicles_per_district=1)
    rows = []

    for L in args.lambdas:
        cands = {}
        for K in args.k_grid:
            cuts = CarlssonPartition(T_fixed=0.5, chance_eps=args.capacity_eps,
                                     vehicle_capacity=args.vehicle_capacity)
            base = cuts.design(geodata, prob, {}, lambda o: 0.0, K,
                               Lambda=L, wr=args.wr, wv=1.0)
            # clock: his cuts under our timetable, one shared interval
            for T in args.t_grid:
                d = CarlssonPartition(T_fixed=T, chance_eps=args.capacity_eps,
                                      vehicle_capacity=args.vehicle_capacity
                                      ).design(geodata, prob, {}, lambda o: 0.0, K,
                                               Lambda=L, wr=args.wr, wv=1.0)
                r = simulate_design(d, geodata, prob, {}, lambda o: 0.0, L,
                                    args.wr, 1.0, **sim, **one_vehicle)
                chk = feasibility(d, geodata, prob, L, args.vehicle_capacity,
                                  args.capacity_eps)
                ok = (not chk.applicable or chk.feasible) and r.fleet_requirement_met
                cands.setdefault("clock", []).append(_row("clock", K, r, args.wr, L, ok))
            # per-district: his cuts under our interval rule
            d0 = CarlssonPartition(T_fixed=None, chance_eps=args.capacity_eps,
                                   vehicle_capacity=args.vehicle_capacity
                                   ).design(geodata, prob, {}, lambda o: 0.0, K,
                                            Lambda=L, wr=args.wr, wv=1.0)
            for m in args.t_multipliers:
                d = _scaled(d0, m)
                r = simulate_design(d, geodata, prob, {}, lambda o: 0.0, L, args.wr,
                                    1.0, **sim, **one_vehicle)
                chk = feasibility(d, geodata, prob, L, args.vehicle_capacity,
                                  args.capacity_eps)
                ok = (not chk.applicable or chk.feasible) and r.fleet_requirement_met
                cands.setdefault("per-district", []).append(
                    _row("per-district", K, r, args.wr, L, ok))
            # count: his own rule, batch = the vehicle
            d = CarlssonPartition(count_triggered=True, chance_eps=args.capacity_eps,
                                  vehicle_capacity=args.vehicle_capacity
                                  ).design(geodata, prob, {}, lambda o: 0.0, K,
                                           Lambda=L, wr=args.wr, wv=1.0)
            r = simulate_design(d, geodata, prob, {}, lambda o: 0.0, L, args.wr,
                                1.0, **sim, **one_vehicle)
            cands.setdefault("count", []).append(
                _row("count", K, r, args.wr, L, bool(r.fleet_requirement_met)))
        # ours, at its own best K, with its own fleet rule
        for K in args.joint_k_grid:
            np.random.seed(args.seed)
            d = JointNom(max_iters=args.rs_iters, synthetic_refine_factor=1,
                         chance_eps=args.capacity_eps,
                         vehicle_capacity=args.vehicle_capacity).design(
                geodata=geodata, prob_dict=prob, Omega_dict={},
                J_function=lambda o: 0.0, num_districts=K, Lambda=L,
                wr=args.wr, wv=1.0)
            for m in args.t_multipliers:
                dm = _scaled(d, m)
                r = simulate_design(dm, geodata, prob, {}, lambda o: 0.0, L,
                                    args.wr, 1.0, **sim)
                chk = feasibility(dm, geodata, prob, L, args.vehicle_capacity,
                                  args.capacity_eps)
                cands.setdefault("joint", []).append(
                    _row("joint", K, r, args.wr, L,
                         not chk.applicable or chk.feasible))

        print(f"\nLambda = {L:g}, wr = {args.wr:g}   "
              f"(best feasible design per rule, by aggregate cost)")
        print(f"  {'rule':<13}{'K':>3}{'prov':>8}{'wait':>8}{'p90':>8}{'max':>8}"
              f"{'onveh':>8}{'vehmax':>8}{'ride':>7}{'V':>4}{'headway':>9}"
              f"{'agg':>9}  feasible")
        for arm in ("clock", "per-district", "count", "joint"):
            got = [c for c in cands.get(arm, []) if c["feasible"]] or cands.get(arm, [])
            best = min(got, key=lambda c: c["agg"])
            best["Lambda"] = L
            rows.append(best)
            print(f"  {arm:<13}{best['districts']:>3}{best['provider']:>8.1f}"
                  f"{60*best['wait_h']:>7.1f}m{60*best['wait_p90_h']:>7.1f}m"
                  f"{60*best['wait_max_h']:>7.1f}m{60*best['wait_vehicle_h']:>7.1f}m"
                  f"{60*best['wait_vehicle_max_h']:>7.1f}m{60*best['invehicle_h']:>6.1f}m"
                  f"{best['fleet']:>4}{best['interval_h']:>8.2f}h{best['agg']:>9.1f}"
                  f"   {best['feasible']}")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(rows, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
