#!/usr/bin/env python3
"""Does the cost-aware partition keep its advantage on the metric it optimises?

The model minimises the WORST district's cost.  Everything reported so far is a
region-wide total, and on that the spatial lever loses.  That is a comparison
between two objectives as much as between two designs, so the missing column is
the simulated cost of the worst district: the same quantity the model targets,
measured on routed tours instead of BHH.

Reads the designs saved by spatial_gap_diagnosis.py and only re-simulates them,
so no partition is re-optimised and the arms stay exactly the ones already
reported.  The reproduced total is checked against the saved run.

Usage:
  python scripts/experiments/worst_district_check.py \\
      --designs results/ablation_controlled_pgh/spatial_gap.json \\
      --out results/ablation_controlled_pgh/worst_district.json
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

from lib.baselines.base import (ServiceDesign, per_rider_selection_cost,
                                simulate_design, worst_district_cost)
from spatial_gap_diagnosis import _load_instance

ARMS = [("balanced", "one"), ("costaware", "one"),
        ("balanced", "per"), ("costaware", "per")]


def rebuild(record, block_ids, common_interval=None):
    """The saved partition as a ServiceDesign again, with nothing re-optimised."""
    idx = {b: j for j, b in enumerate(block_ids)}
    N = len(block_ids)
    a = np.zeros((N, N))
    for b, root in record["block_to_root"].items():
        a[idx[b], idx[root]] = 1.0
    intervals = {str(k): float(v) for k, v in record["dispatch_intervals"].items()}
    if common_interval is not None:
        intervals = {k: float(common_interval) for k in intervals}
    return ServiceDesign(
        name="rebuilt", assignment=a, depot_id=record["depot_id"],
        district_roots=[str(r) for r in record["district_roots"]],
        dispatch_intervals=intervals, service_mode="partition")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs",
                    default="results/ablation_controlled_pgh/spatial_gap.json")
    ap.add_argument("--out",
                    default="results/ablation_controlled_pgh/worst_district.json")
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

    geodata, prob = _load_instance(args)
    ids = list(geodata.short_geoid_list)
    sim_kw = dict(fleet_cost_rate=args.fleet_cost_rate, queueing=True,
                  horizon_h=args.horizon_h, n_scenarios=args.n_scenarios,
                  crn_seed=args.crn_seed, chance_eps=args.capacity_eps,
                  vehicle_capacity=args.vehicle_capacity)

    cells = json.load(open(args.designs))
    rows, mismatched = [], 0
    for cell in cells:
        L, wr = float(cell["Lambda"]), float(cell["wr"])
        out = dict(Lambda=L, wr=wr, K=cell["K"],
                   differ=(cell["balanced_design"]["block_to_root"]
                           != cell["costaware_design"]["block_to_root"]))
        for arm, policy in ARMS:
            c = float(cell[f"{arm}_{policy}"]["common_interval"]) if policy == "one" else None
            d = rebuild(cell[f"{arm}_design"], ids, common_interval=c)
            r = simulate_design(d, geodata, prob, {}, lambda o: 0.0, L, wr, 1.0,
                                **sim_kw)
            total = per_rider_selection_cost(r, wr)
            if abs(total - cell[f"{arm}_{policy}"]["rungs"]["R6"]) > 1e-6:
                mismatched += 1
            out[f"{arm}_{policy}"] = dict(
                total=total,
                worst=worst_district_cost(r, wr),
                worst_p90=worst_district_cost(r, wr, "user_time_p90_h"),
                model_obj=cell[f"{arm}_{policy}"]["rungs"]["R0"],
                districts=r.district_costs)
        rows.append(out)
        g = lambda a, p, k: out[f"{a}_{p}"][k]
        print(f"  L={L:g} wr={wr:g} K={cell['K']}  "
              f"worst {100*(g('balanced','one','worst')-g('costaware','one','worst'))/g('balanced','one','worst'):+6.1f}%  "
              f"total {100*(g('balanced','one','total')-g('costaware','one','total'))/g('balanced','one','total'):+6.1f}%",
              flush=True)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump(rows, fh, indent=1)

    print(f"\n{mismatched} of {4*len(rows)} designs did not reproduce their saved total")
    report(rows)
    return 0


def report(rows):
    differ = [r for r in rows if r["differ"]]
    print(f"\nspatial effect over {len(differ)} cells where the rules drew "
          f"different districts (positive = cost-aware cheaper)\n")
    print(f"  {'policy':<22}{'metric':<28}{'median':>9}  better in")
    for policy, label in (("one", "one shared interval"),
                          ("per", "per-district intervals")):
        for key, name in (("model_obj", "model objective (BHH, worst)"),
                          ("worst", "SIMULATED worst district"),
                          ("worst_p90", "SIMULATED worst district, p90 user"),
                          ("total", "SIMULATED region total")):
            v = [100 * (r[f"balanced_{policy}"][key] - r[f"costaware_{policy}"][key])
                 / r[f"balanced_{policy}"][key] for r in differ]
            print(f"  {label:<22}{name:<28}{st.median(v):>+8.2f}%  "
                  f"{sum(x > 0 for x in v):2d}/{len(v)}")
        print()


if __name__ == "__main__":
    sys.exit(main())
