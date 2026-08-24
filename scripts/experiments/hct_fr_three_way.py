#!/usr/bin/env python3
"""Three-way fixed-route comparison on HCT data at matched fleet.

Arms
----
A. Incumbent      HCT's three real routes (data/hct_routes.json), evaluated by
                  the real_case pipeline: walk to nearest stop + SimPy wait /
                  in-vehicle time + real route geometry.
B. Optimized FR   FRDetour(delta=0) -- the "Multi-FR (Jacquillat)" baseline --
                  designed on HCT geography under a fleet budget, evaluated by
                  its own pipeline.
C. Joint design   partition + dispatch interval, from real_case.experiment.

CAVEAT (important, do not drop when reporting)
----------------------------------------------
Arms A and B are evaluated by DIFFERENT pipelines.  FRDetour.design selects
reference trips from its own candidate library and cannot be pinned to HCT's
actual routes, and FRDetour.evaluate needs service_metadata it produces
itself.  Each arm is a faithful evaluation of its own design, and the metrics
are conceptually aligned (rider minutes; provider vehicle-km/h), but this is
an indicative comparison, not a controlled one.

Usage:
  python scripts/experiments/hct_fr_three_way.py --arrival-rate 9.0 --fleet 3
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

from real_case.inputs import (load_geodata, set_geodata_speeds,
                              load_probability_from_population)
from lib.baselines.fr_detour import FRDetour


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arrival-rate', type=float, default=9.0,
                    help="Lambda [pax/h]. HCT actual: ~9 average, ~17.3 peak.")
    ap.add_argument('--fleet', type=float, default=3.0,
                    help="Fleet budget. HCT operates 3 vehicles.")
    ap.add_argument('--wr', type=float, default=1.0)
    # Speed in km/h; must match the real_case rows (18.7108), not 1.0.
    ap.add_argument('--wv', type=float, default=18.710765208297367)
    ap.add_argument('--districts', type=int, default=3)
    ap.add_argument('--rs-iters', type=int, default=10)
    args = ap.parse_args()

    print(f"HCT three-way FR comparison | Lambda={args.arrival_rate} "
          f"fleet<={args.fleet} wr={args.wr} wv={args.wv}\n")

    geodata = load_geodata()
    set_geodata_speeds(geodata, 'data/hct_routes.json', walk_kmh=5.04,
                       vehicle_kmh=18.710765208297367, compute_from_routes=False)
    prob = load_probability_from_population(geodata)
    omega = {}                       # no ODD (de-CAV'd model)
    J = lambda w: 0.0

    print(f"blocks: {len(geodata.short_geoid_list)}")

    # ---- Arm B: optimized Multi-FR = FRDetour(delta=0) --------------------
    t0 = time.time()
    method = FRDetour(delta=0.0, max_iters=args.rs_iters,
                      max_fleet=float(args.fleet),
                      name="Multi-FR (optimized)")
    design = method.design(geodata, prob, omega, J, args.districts,
                           Lambda=args.arrival_rate, wr=args.wr, wv=args.wv)
    res = method.evaluate(design, geodata, prob, omega, J,
                          Lambda=args.arrival_rate, wr=args.wr, wv=args.wv)
    dt = time.time() - t0

    out = res.to_dict() if hasattr(res, 'to_dict') else dict(res.__dict__)
    print(f"\n--- Arm B: optimized Multi-FR (FRDetour delta=0), {dt:.0f}s ---")
    for k in sorted(out):
        v = out[k]
        if isinstance(v, (int, float)):
            print(f"   {k:<32}{v:>12.4f}")
    os.makedirs('results/hct_three_way', exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    path = f'results/hct_three_way/multi_fr_lambda{args.arrival_rate:g}_fleet{args.fleet:g}_{stamp}.json'
    with open(path, 'w') as f:
        json.dump({k: (v if isinstance(v, (int, float, str, list, dict)) else str(v))
                   for k, v in out.items()}, f, indent=2, default=str)
    print(f"\nsaved: {path}")


if __name__ == '__main__':
    main()
