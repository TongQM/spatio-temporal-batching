#!/usr/bin/env python3
"""East Pittsburgh designs measured on the HCT evidence slide's own terms.

The INFORMS slide "Service Inefficiencies and Challenges" reports, from HCT's FY23
shuttle reports:
  uneven workload   46.4 / 24.3 / 29.3% of boardings on the three routes;
  near-empty runs   1.6 riders onboard on average (passenger-miles / vehicle-miles)
                    and 60% of distance driven with 0-1 riders aboard,
                    garage pull-out and pull-in legs left out.

This script puts the two demand-responsive designs of the slide "Back to East
Pittsburgh" (existing districts, robust districts; designs dumped from the
reproduced CAV run) on the same footing:
  demand  FY23 boardings by block group, at HCT's 8.75 boardings per service hour;
  riders  sampled inside their block group (lib.crn), dropped off door to door;
  tours   each district dispatches every C_i from the hub: hub -> nearest-neighbour
          order over the batch -> hub; Euclidean km, as in the CAV case study.
Reported per design: each district's share of riders and of driving, riders
onboard (passenger-km / vehicle-km) and the share of km with 0-1 riders aboard.
The empty return to the hub counts, as HCT's in-service empty legs do.

Usage:
  python scripts/experiments/east_pgh_scope.py --designs <designs_dump.json> --boardings <monthly-boardings.csv>
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

import numpy as np
import pandas as pd

from lib.baselines.base import _get_pos
from lib.crn import sample_demand_scenarios
from real_case.inputs import load_geodata

RATE = 8.75            # FY23 boardings per service hour (37,217 over 4,252 service hours)


def nn_tour_legs(hub, pts):
    """Leg lengths and loads of hub -> nearest neighbour -> ... -> hub, dropping one rider per stop."""
    left = list(range(len(pts)))
    cur, load = hub, len(pts)
    km, loads = [], []
    while left:
        d = [np.hypot(*(pts[j] - cur)) for j in left]
        j = left.pop(int(np.argmin(d)))
        km.append(min(d)); loads.append(load)
        cur, load = pts[j], load - 1
    km.append(float(np.hypot(*(hub - cur)))); loads.append(0)
    return np.array(km), np.array(loads)


def measure(scen, geo, design):
    ids = list(geo.short_geoid_list)
    roots = list(design["roots"])
    lab = np.array([roots.index(design["labels"][b]) for b in ids])
    hub = np.asarray(_get_pos(geo, design["depot"]), float) / 1000.0
    T = [float(design["T_h"][r]) for r in roots]
    riders = np.zeros(len(roots)); km_d = np.zeros(len(roots)); disp = np.zeros(len(roots))
    km_all = km_load = km_low = 0.0
    for s in range(len(scen)):
        t, b, xy = scen.times[s], scen.block_of[s], np.asarray(scen.scenarios[s], float)
        for d in range(len(roots)):
            m = lab[b] == d
            if not m.any():
                continue
            win = np.floor(t[m] / T[d]).astype(int)
            pts_d = xy[m]
            for w in np.unique(win):
                km, load = nn_tour_legs(hub, pts_d[win == w])
                riders[d] += (win == w).sum(); km_d[d] += km.sum(); disp[d] += 1
                km_all += km.sum(); km_load += (km * load).sum(); km_low += km[load <= 1].sum()
    return {"district_rider_share": (riders / riders.sum()).tolist(),
            "district_km_share": (km_d / km_d.sum()).tolist(),
            "riders_per_dispatch": (riders / np.maximum(disp, 1)).tolist(),
            "interval_min": [60 * x for x in T],
            "onboard": km_load / km_all, "share_km_0_1": km_low / km_all,
            "km_per_rider": km_all / riders.sum()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", required=True)
    ap.add_argument("--boardings", default="data/monthly-boardings.csv",
                    help="FY23 CSV with a month column and one column per block group")
    ap.add_argument("--rate", type=float, default=RATE)
    ap.add_argument("--horizon", type=float, default=12.0)
    ap.add_argument("--days", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261101)
    ap.add_argument("--out", default="results/east_pgh_slide_repro/scope_hct_boardings.json")
    a = ap.parse_args()
    geo = load_geodata()
    ids = list(geo.short_geoid_list)
    mb = pd.read_csv(a.boardings).drop(columns="month").sum()
    short = {g[5:]: v for g, v in mb.items()}
    inside = sum(short.get(b, 0.0) for b in ids)
    prob = {b: short.get(b, 0.0) / inside for b in ids}
    print(f"boardings inside the {len(ids)} model block groups: {inside:.0f} of {mb.sum():.0f}")
    scen = sample_demand_scenarios(geo, prob, Lambda=a.rate, horizon_h=a.horizon,
                                   n_scenarios=a.days, seed=a.seed)
    dz = json.load(open(a.designs))
    out = {"rate_per_h": a.rate, "days": a.days, "horizon_h": a.horizon,
           "boardings_inside": inside, "boardings_total": float(mb.sum())}
    for name in ("existing", "robust"):
        r = measure(scen, geo, dz[name])
        out[name] = r
        print(f"{name:9s} riders by district " + " / ".join(f"{100 * x:.1f}" for x in r["district_rider_share"])
              + "% | driving " + " / ".join(f"{100 * x:.1f}" for x in r["district_km_share"])
              + f"% | onboard {r['onboard']:.2f} | km with 0-1 aboard {100 * r['share_km_0_1']:.0f}%"
              + " | riders/dispatch " + " / ".join(f"{x:.1f}" for x in r["riders_per_dispatch"])
              + " | every " + " / ".join(f"{x:.0f}" for x in r["interval_min"]) + " min")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
