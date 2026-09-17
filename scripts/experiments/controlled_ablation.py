#!/usr/bin/env python3
"""Controlled 2x2: hold the territories and K fixed, vary only the headway policy.

Construction A.  The policy comparison (construction B, the *_one_headway
services in baseline_cloud_sweep.py) lets every cell re-optimise the partition,
the district count AND the intervals under its own policy.  That answers "what
is the best achievable design under each operating policy", but it is not an
ablation: the cells then differ in three things at once, and the interaction
term of a decomposition only means something if the levers are separable.

Here every cell is the SAME partition and the SAME K, evaluated under one of two
headway policies:

                        one shared headway      per-district headways
  balanced territories        Z00                     Z01
  cost-aware territories      Z10                     Z11  = the joint method

  value of redrawing territories = Z00 - Z10   (under one headway)
                                   Z01 - Z11   (under per-district headways)
  value of differentiating       = Z00 - Z01   (on balanced territories)
                                   Z10 - Z11   (on cost-aware territories)
  interaction                    = (Z00 - Z11) - (Z00 - Z10) - (Z00 - Z01)

Two choices that keep the arms comparable, both deliberate:

* Both partitions are solved under PER-DISTRICT headways, and the uniform-headway
  cells restrict them.  Applying the restriction to both arms equally is what
  makes it controlled.  It does mean Z00 and Z10 are territories priced under a
  policy they were not designed for -- that is the definition of this ablation,
  and construction B is the one that re-optimises.

* Each cell yields exactly ONE design, simulated once.  The shared headway is
  chosen at DESIGN time by the model's own objective, not by a grid search over
  simulations, so neither arm gets a larger evaluation-time search than the
  other.  An earlier version rescaled each design by a grid of multipliers; the
  two arms then reached different headway ranges and the restriction "beat" the
  relaxation, which is impossible and is how the defect announced itself.

Usage:
  python scripts/experiments/controlled_ablation.py --out results/ablation_controlled_pgh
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

from lib.baselines.base import (aggregate_selection_cost, per_rider_selection_cost,
                                simulate_design, with_common_interval)
from lib.baselines.balanced_partition import BalancedPartition
from lib.baselines.spatio_temporal import JointNom

CELLS = [("balanced", "one"), ("balanced", "per"),
         ("costaware", "one"), ("costaware", "per")]


def _shared_headway(design, partition, prob, Lambda, wr, wv, grid):
    """The best single headway for THIS partition, by the model's own objective.

    Chosen at design time so each cell produces one design and one simulation;
    picking it by simulated cost would hand the uniform arm a search the
    per-district arm does not get.

    Returns (c_star, design_objective).
    """
    obj, c_star, _ = partition._best_common_interval(
        design.assignment, design.depot_id, prob, Lambda, wr, wv, 0.7120, {},
        lambda o: 0.0, grid)
    return c_star, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/ablation_controlled_pgh")
    ap.add_argument("--lambdas", type=float, nargs="+", default=[25, 50, 100])
    ap.add_argument("--wrs", type=float, nargs="+", default=[1, 3, 10])
    ap.add_argument("--k_grid", type=int, nargs="+", default=[2, 3, 4, 5, 6])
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

    from lib.data import GeoData
    with open(args.geoid_list) as fh:
        geoids = [x.strip() for x in fh if x.strip()]
    with open(args.population_json) as fh:
        pops = json.load(fh)
    geodata = GeoData(args.shapefile, geoids, level="block_group")
    ids = list(geodata.short_geoid_list)
    if args.subset_size and args.subset_size < len(ids):
        import numpy as _np
        pos = _np.array([geodata.pos[b] for b in ids], dtype=float)
        c = pos.mean(axis=0)
        order = _np.argsort(((pos - c) ** 2).sum(axis=1))[:args.subset_size]
        keep = {ids[i] for i in order}
        geodata = GeoData(args.shapefile, [g for g in geoids
                                           if g[-len(ids[0]):] in keep or g in keep],
                          level="block_group")
        ids = list(geodata.short_geoid_list)
    w = {b: float(pops.get(b, pops.get(str(b), 1.0))) for b in ids}
    tot = sum(w.values()) or 1.0
    prob = {b: v / tot for b, v in w.items()}
    print(f"{len(ids)} block groups, population-weighted demand")

    sim_kw = dict(fleet_cost_rate=args.fleet_cost_rate,
                  queueing=True, horizon_h=args.horizon_h,
                  n_scenarios=args.n_scenarios, crn_seed=args.crn_seed,
                  chance_eps=args.capacity_eps,
                  vehicle_capacity=args.vehicle_capacity)

    os.makedirs(args.out, exist_ok=True)
    rows = []
    for L in args.lambdas:
        for wr in args.wrs:
            for K in args.k_grid:
                cell = {}
                for arm, Method, kw in (
                        ("balanced", BalancedPartition,
                         dict(balance_tol=args.balance_tol)),
                        ("costaware", JointNom, {})):
                    np.random.seed(args.seed)          # same draws for both arms
                    m = Method(max_iters=args.rs_iters,
                               synthetic_refine_factor=1,
                               chance_eps=args.capacity_eps,
                               vehicle_capacity=args.vehicle_capacity, **kw)
                    try:
                        d = m.design(geodata=geodata, prob_dict=prob, Omega_dict={},
                                     J_function=lambda o: 0.0, num_districts=K,
                                     Lambda=L, wr=wr, wv=1.0)
                    except Exception as exc:
                        print(f"  L={L:g} wr={wr:g} K={K} {arm}: design failed -- {exc}")
                        break
                    from lib.algorithm import Partition
                    part = Partition(geodata, K, prob, epsilon=0.0,
                                     chance_eps=args.capacity_eps,
                                     vehicle_capacity=args.vehicle_capacity)
                    # The design objective for the UNRESTRICTED policy, i.e.
                    # the model's own view of this partition with each district
                    # free to choose its headway.
                    free_obj, _ = part.evaluate_partition_objective(
                        d.assignment, d.depot_id, prob, L, wr, 1.0, 0.7120,
                        {}, lambda o: 0.0)
                    for policy in ("per", "one"):
                        dd, dobj = d, free_obj
                        if policy == "one":
                            c, dobj = _shared_headway(d, part, prob, L, wr, 1.0,
                                                      args.headway_grid)
                            if c is None:
                                continue
                            dd = with_common_interval(d, c)
                        r = simulate_design(dd, geodata, prob, {},
                                            lambda o: 0.0, L, wr, 1.0, **sim_kw)
                        cell[(arm, policy)] = dict(
                            # The model's own objective. Restricting to one
                            # headway can only RAISE this, so it is the column
                            # where the ablation's nesting is guaranteed --
                            # unlike the simulated costs below, which answer to
                            # a different objective and can inverted.
                            design_obj=float(dobj),
                            agg=aggregate_selection_cost(r, L, wr),
                            per_rider=per_rider_selection_cost(r, wr),
                            provider=r.provider_cost, user=r.total_user_time,
                            fleet=r.raw_fleet_size,
                            C=sorted(round(float(v), 4) for v
                                     in (dd.dispatch_intervals or {}).values()))
                if len(cell) == 4:
                    rows.append(dict(Lambda=L, wr=wr, K=K,
                                     **{f"{a}_{p}": cell[(a, p)] for a, p in CELLS}))
                    g = lambda a, p, k: cell[(a, p)][k]
                    print(f"  L={L:g} wr={wr:g} K={K}: "
                          f"design Z00={g('balanced','one','design_obj'):.3f} "
                          f"Z01={g('balanced','per','design_obj'):.3f} "
                          f"Z10={g('costaware','one','design_obj'):.3f} "
                          f"Z11={g('costaware','per','design_obj'):.3f} | "
                          f"sim Z00={g('balanced','one','agg'):.1f} "
                          f"Z01={g('balanced','per','agg'):.1f} "
                          f"Z10={g('costaware','one','agg'):.1f} "
                          f"Z11={g('costaware','per','agg'):.1f}")

    path = os.path.join(args.out, "controlled_ablation.json")
    with open(path, "w") as fh:
        json.dump(rows, fh, indent=2)
    print(f"\n{len(rows)} complete (Lambda, wr, K) cells -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
