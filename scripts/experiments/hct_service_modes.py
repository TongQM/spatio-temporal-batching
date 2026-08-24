#!/usr/bin/env python3
"""HCT-specific service-mode comparison on the user/provider plane.

Runs each service mode on Heritage Community Transportation's actual geography
and demand, at HCT's actual arrival rate, and writes one row per mode for the
introduction's key figure.

Modes
-----
  incumbent      HCT's three real fixed routes (data/hct_routes.json), evaluated
                 by the real_case pipeline.  Read from an existing
                 results/real_case_summary_*.json rather than re-solved.
  multi_fr       FRDetour(delta=0), an optimized fixed-route design
  fr_detour      FRDetour(delta>0), fixed route with permitted deviation
  od             FullyOD, door-to-door with no districting
  vcc            VCC, virtual checkpoints
  sp_lit         CarlssonPartition, space-only districting
  joint_dro      JointDRO, districts and dispatch intervals chosen together

Caveat carried into the figure caption
--------------------------------------
The incumbent is evaluated by the real_case pipeline; every other mode by its
own designer/evaluator.  FRDetour.design cannot be pinned to HCT's actual
routes, so a fully controlled comparison is not available.  Each arm is a
faithful evaluation of its own design and the axes are conceptually aligned.

Usage:
  python scripts/experiments/hct_service_modes.py --arrival-rate 9.0
"""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

from real_case.inputs import (load_geodata, set_geodata_speeds,
                              load_probability_from_population)

VEHICLE_KMH = 18.710765208297367


def _incumbent_row():
    """Read HCT's incumbent from the most recent real_case summary."""
    files = sorted(glob.glob('results/real_case_summary_*.json'))
    if not files:
        return None
    d = json.load(open(files[-1]))
    fr = d['evaluations']['FR_original']
    e, p = fr['rider']['expected_min'], fr['provider']['expected']
    return {
        'mode': 'Incumbent fixed route',
        'user_min': e['walk_min'] + e['wait_min'] + e['transit_min'],
        'walk_min': e['walk_min'], 'wait_min': e['wait_min'],
        'invehicle_min': e['transit_min'],
        'provider_kmph': p['travel_kmph'],
        'fleet': p.get('fleet_vehicles'),
        'source': files[-1],
    }


def _joint_row():
    """Read the joint design from the same summary."""
    files = sorted(glob.glob('results/real_case_summary_*.json'))
    if not files:
        return None
    d = json.load(open(files[-1]))
    a = d['evaluations']['TSP_opt_unconstrained']['aggregate_expected']
    return {
        'mode': 'Joint (districts + interval)',
        'user_min': a['rider_wait_min'] + a['rider_transit_min'],
        'walk_min': 0.0, 'wait_min': a['rider_wait_min'],
        'invehicle_min': a['rider_transit_min'],
        'provider_kmph': a['provider_travel_kmph'],
        'fleet': a.get('fleet_vehicles'),
        'source': files[-1],
    }


def _run(method, label, geodata, prob, omega, J, k, Lam, wr, wv):
    t0 = time.time()
    design = method.design(geodata, prob, omega, J, k, Lambda=Lam, wr=wr, wv=wv)
    res = method.evaluate(design, geodata, prob, omega, J, Lambda=Lam, wr=wr, wv=wv)
    d = res.to_dict() if hasattr(res, 'to_dict') else dict(res.__dict__)
    u, p = d.get('user', {}), d.get('provider', {})
    return {
        'mode': label,
        'user_min': 60.0 * float(u.get('total_user_time_h', float('nan'))),
        'walk_min': 60.0 * float(u.get('avg_walk_time_h', 0.0)),
        'wait_min': 60.0 * float(u.get('avg_wait_time_h', 0.0)),
        'invehicle_min': 60.0 * float(u.get('avg_invehicle_time_h', 0.0)),
        'provider_kmph': float(p.get('total_travel_cost', float('nan'))),
        'fleet': p.get('raw_fleet_size'),
        'in_district_se': p.get('in_district_cost_se'),   # None = not computed
        'n_scenarios': p.get('n_scenarios'),
        'seconds': round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arrival-rate', type=float, default=9.0)
    ap.add_argument('--districts', type=int, default=3)
    ap.add_argument('--wr', type=float, default=1.0)
    # wv is a SPEED in km/h inside every g_bar objective.  Defaulting it to 1.0
    # put three different speeds on one figure: 18.71 for the real_case rows,
    # 30.0 hardcoded inside the baseline evaluators, and 1.0 here.
    ap.add_argument('--wv', type=float, default=VEHICLE_KMH)
    ap.add_argument('--fleet', type=float, default=3.0)
    ap.add_argument('--rs-iters', type=int, default=10)
    ap.add_argument('--modes', nargs='*', default=None)
    args = ap.parse_args()

    geodata = load_geodata()
    set_geodata_speeds(geodata, 'data/hct_routes.json', walk_kmh=5.04,
                       vehicle_kmh=VEHICLE_KMH, compute_from_routes=False)
    prob = load_probability_from_population(geodata)
    omega, J = {}, (lambda w: 0.0)
    Lam, k = args.arrival_rate, args.districts

    from lib.baselines.fr_detour import FRDetour
    from lib.baselines.fully_od import FullyOD
    from lib.baselines.vcc import VCC
    from lib.baselines.carlsson import CarlssonPartition
    from lib.baselines.spatio_temporal import JointDRO

    catalog = {
        'multi_fr':  ("Optimized fixed route",
                      lambda: FRDetour(delta=0.0, max_iters=args.rs_iters,
                                       max_fleet=args.fleet, name="Multi-FR")),
        'fr_detour': ("Fixed route with detour",
                      lambda: FRDetour(delta=0.5, max_iters=args.rs_iters,
                                       max_fleet=args.fleet, name="Multi-FR-Detour")),
        'od':        ("Fully on-demand", lambda: FullyOD()),
        'vcc':       ("Virtual checkpoints", lambda: VCC()),
        'sp_lit':    ("Space-only districting", lambda: CarlssonPartition()),
        'joint_dro': ("Joint, DRO", lambda: JointDRO()),
    }
    wanted = args.modes or list(catalog)

    rows = [r for r in (_incumbent_row(), _joint_row()) if r]
    for key in wanted:
        if key not in catalog:
            print(f"[skip] unknown mode {key}"); continue
        label, ctor = catalog[key]
        print(f"[run ] {label} ...", flush=True)
        try:
            rows.append(_run(ctor(), label, geodata, prob, omega, J, k,
                             Lam, args.wr, args.wv))
            print(f"[ok  ] {label}: user {rows[-1]['user_min']:.1f} min, "
                  f"provider {rows[-1]['provider_kmph']:.1f}, fleet {rows[-1]['fleet']}")
        except Exception as e:
            # Record the failure instead of dropping the mode. A missing arm in
            # the results JSON renders as a silently absent point on the figure.
            print(f"[FAIL] {label}: {type(e).__name__}: {e}")
            rows.append({'mode': label, 'error': f"{type(e).__name__}: {e}"})

    os.makedirs('results/hct_service_modes', exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = f'results/hct_service_modes/hct_modes_lambda{Lam:g}_{stamp}.json'
    with open(out, 'w') as f:
        json.dump({'arrival_rate': Lam, 'districts': k, 'wr': args.wr,
                   'wv': args.wv, 'fleet_budget': args.fleet, 'rows': rows},
                  f, indent=2, default=str)
    print(f"\nsaved {out}")
    print(f"\n{'mode':<28}{'user min':>10}{'provider':>11}{'fleet':>7}")
    for r in sorted(rows, key=lambda x: x.get('user_min') or 1e9):
        print(f"{r['mode'][:27]:<28}{r.get('user_min', float('nan')):>10.2f}"
              f"{r.get('provider_kmph', float('nan')):>11.2f}{str(r.get('fleet')):>7}")


if __name__ == '__main__':
    main()
