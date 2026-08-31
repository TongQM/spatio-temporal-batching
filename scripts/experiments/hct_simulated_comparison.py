#!/usr/bin/env python3
"""All service modes on HCT, evaluated by SIMULATION on shared demand.

Separation of concerns, which is the point of this script:
  DESIGN      each mode uses its own designer, with whatever approximations it
              likes (BHH, continuous approximation, LP, heuristics).
  EVALUATION  every design is then scored the SAME way, by sampling demand and
              running the service, so no mode is graded on its own convention.

Common random numbers: all modes see identical sampled users, so a difference
between two modes is the service logic and not sampling noise.

Usage:
  python scripts/experiments/hct_simulated_comparison.py --arrival-rate 9.0
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))

import numpy as np

from real_case.inputs import (load_geodata, set_geodata_speeds,
                              load_probability_from_population,
                              load_baseline_assignment)
from lib.crn import sample_demand_scenarios
from lib.sim_metrics import (simulate_batched, simulate_on_demand,
                             simulate_fixed_route, district_tour_hours,
                             UserOutcome, ProviderOutcome)
from lib.fleet_sizing import fleet_from_tour_sample
from lib.baselines.base import evaluate_design
from lib.baselines.base import _get_pos

VEHICLE_KMH = 18.710765208297367
WALK_KMH = 5.04


def _pos_km(geo, b):
    return np.asarray(_get_pos(geo, b), dtype=float) / 1000.0


def _district_map(geo, assignment, roots):
    """block index -> district index, from an N x N assignment matrix."""
    ids = list(geo.short_geoid_list)
    root_idx = {r: k for k, r in enumerate(roots)}
    out = np.full(len(ids), -1, dtype=int)
    for j in range(len(ids)):
        for r in roots:
            if round(assignment[j, ids.index(r)]) == 1:
                out[j] = root_idx[r]; break
    # any unassigned block goes to its nearest root
    for j in range(len(ids)):
        if out[j] < 0:
            out[j] = root_idx[min(roots, key=lambda r: geo.get_dist(r, ids[j]))]
    return out



def _hct_routes_km(geo, depot_km, routes_json='data/hct_routes.json'):
    """HCT's own routes in the km frame the demand lives in.

    Returns one dict per route with its stop positions, cycle time from the
    published SecondsToNextStop, circuit length, and the stop nearest the depot.
    """
    import json as _json
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:2163", always_xy=True)
    raw = _json.load(open(routes_json))
    raw = raw if isinstance(raw, list) else raw.get('routes', raw)
    out = []
    for rt in raw:
        stops = rt.get('Stops', [])
        if not stops:
            continue
        xy = np.array([tr.transform(float(s['Longitude']), float(s['Latitude']))
                       for s in stops], dtype=float) / 1000.0
        cycle = sum(s.get('SecondsToNextStop', 0) for s in stops) / 3600.0
        if cycle <= 0:
            continue
        seg = np.linalg.norm(np.diff(np.vstack([xy, xy[:1]]), axis=0), axis=1)
        out.append(dict(name=rt.get('Description', '?'), stops=xy, cycle=cycle,
                        length=float(seg.sum()),
                        dest=int(np.argmin(np.linalg.norm(xy - depot_km, axis=1)))))
    return out


def _subset_scenarios(scen, keep):
    """A DemandScenarios holding only the users for which keep(block_of) is True."""
    import copy as _copy
    sub = _copy.copy(scen)
    sub.scenarios, sub.times, sub.block_of = [], [], []
    for i in range(len(scen)):
        m = keep(scen.block_of[i])
        sub.scenarios.append(scen.scenarios[i][m])
        sub.times.append(scen.times[i][m])
        sub.block_of.append(scen.block_of[i][m])
    return sub


def simulate_incumbent_route(scen, geo, dmap, depot_km, horizon_h, speed_kmh,
                             walk_kmh):
    """HCT's incumbent, simulated as the route it actually is.

    Users walk to the nearest stop on their district's route, wait for the
    circulating vehicle, and ride the remaining arc to the hub; the vehicle
    drives its circuit for the whole horizon whether or not anyone is aboard.

    Modelling it instead as door-to-door batching at the route headway -- which
    is what this script did before -- understated the incumbent by 67 minutes
    (117.66 against 184.72). That version gave users a zero-length walk and a
    near-direct tour in place of the circuit, so it flattered the service this
    paper is arguing against.
    """
    routes = _hct_routes_km(geo, depot_km)
    pooled = UserOutcome()
    km = np.zeros(len(scen))
    for k, rt in enumerate(routes):
        sub = _subset_scenarios(scen, lambda blk, k=k: dmap[blk] == k)
        u, p = simulate_fixed_route(sub, rt['stops'], rt['cycle'], rt['length'],
                                    speed_kmh, walk_speed_kmh=walk_kmh,
                                    destination_index=rt['dest'])
        pooled.wait_h += u.wait_h
        pooled.invehicle_h += u.invehicle_h
        pooled.walk_h += u.walk_h
        km += np.array(p.km_per_scenario)
    prov = ProviderOutcome(horizon_h=horizon_h)
    for v in km:
        prov.add(float(v))
    return pooled, prov, routes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arrival-rate', type=float, default=9.0)
    ap.add_argument('--districts', type=int, default=3)
    ap.add_argument('--scenarios', type=int, default=200)
    ap.add_argument('--horizon', type=float, default=4.0)
    ap.add_argument('--seed', type=int, default=20260824)
    ap.add_argument('--fleet', type=float, default=3.0)
    ap.add_argument('--fleet_cost_rate', type=float, default=4.0,
                    help=('Provider cost charged per vehicle, added to travel '
                          'km/h. Reporting travel alone made a design that '
                          'buys its user time with vehicles look free: '
                          'Spatial-only reaches 35.9 min on HCT with EIGHT '
                          'vehicles against Joint-Nom\'s three, and on travel '
                          'alone that reads as a better service. The four-city '
                          'sweep prices fleet at 4.0; this matches it. Pass 0 '
                          'to report travel only.'))
    ap.add_argument('--wr', type=float, default=1.0,
                    help=('Rider-time weight the DESIGNS are solved at. It sets the '
                          'dispatch interval through the Newton T*, so it is the knob '
                          'that trades wait against provider distance. Every mode is '
                          'still EVALUATED the same way, on the same demand draws, so '
                          'the reported minutes and km/h are comparable across wr.'))
    args = ap.parse_args()

    geo = load_geodata()
    set_geodata_speeds(geo, 'data/hct_routes.json', walk_kmh=WALK_KMH,
                       vehicle_kmh=VEHICLE_KMH, compute_from_routes=False)
    geo.chance_eps, geo.vehicle_capacity = 0.05, 12.0
    prob = load_probability_from_population(geo)
    ids = list(geo.short_geoid_list)
    Lam, K = args.arrival_rate, args.districts

    # ONE demand realisation set, shared by every mode.
    scen = sample_demand_scenarios(geo, prob, Lambda=Lam, horizon_h=args.horizon,
                                   n_scenarios=args.scenarios, seed=args.seed)
    print(f"shared demand: {len(scen)} scenarios, horizon {args.horizon}h, "
          f"mean {scen.counts.mean():.1f} users/scenario\n")

    from lib.baselines.spatio_temporal import JointDRO, JointNom
    from lib.baselines.carlsson import CarlssonPartition
    from lib.baselines.fully_od import FullyOD

    rows = []

    # ---- designs that produce districts + dispatch intervals ---------------
    for label, method in (("Joint-DRO", JointDRO()),
                          ("Joint-Nom", JointNom()),
                          ("Spatial-only (Carlsson)", CarlssonPartition())):
        try:
            t0 = time.time()
            d = method.design(geo, prob, {}, lambda w: 0.0, K,
                              Lambda=Lam, wr=args.wr, wv=VEHICLE_KMH)
            roots = list(d.district_roots)
            dmap = _district_map(geo, d.assignment, roots)
            intervals = [float(d.dispatch_intervals.get(r, 1.0)) for r in roots]
            depot = _pos_km(geo, d.depot_id or roots[0])
            # Fleet sized from the tours this simulation will actually run, by
            # the same return-time constraint the model states: smallest V with
            # the vehicle back within C*V on 1-eps of dispatches.
            #
            # This used to call evaluate_design and read back its V_i, which
            # applies the constraint through the BHH closed form.  BHH is a
            # design-layer approximation and it is biased low at the batch sizes
            # here, so the fleet it certified did not clear the queue it was
            # given: at wr=10 it returned one vehicle per district against a
            # 0.5 h headway and the simulated wait came out at 55 minutes.  That
            # made the wr=10 design look worse than the wr=3 design on BOTH
            # axes, which is not a property of the designs.
            #
            # model_fleets keeps what the closed form asked for, so the two can
            # be reported against each other rather than one silently replacing
            # the other.
            model_fleets = None
            try:
                evaluate_design(d, geo, prob, {}, lambda w: 0.0, Lam, args.wr, VEHICLE_KMH,
                                speed_kmh=VEHICLE_KMH)
                model_fleets = [int(d.vehicles_by_district.get(r, 0)) for r in roots]
                if not all(v > 0 for v in model_fleets):
                    model_fleets = None
            except Exception as fe:
                print(f"[warn] {label}: the model's fleet rule is unavailable "
                      f"({type(fe).__name__}: {fe})")
            tours = district_tour_hours(scen, depot, dmap, intervals,
                                        VEHICLE_KMH, len(roots))
            fleets = [fleet_from_tour_sample(tours[k], intervals[k],
                                             eps=float(geo.chance_eps))[0]
                      for k in range(len(roots))]
            u, p = simulate_batched(scen, depot, dmap, intervals, VEHICLE_KMH,
                                    len(roots), fleet_by_district=fleets)
            su = u.summary(); pr = p.rate_kmph()
            rows.append(dict(mode=label, n_users=len(u), fleet=fleets,
                             fleet_total=int(sum(fleets)),
                             model_fleet=model_fleets,
                             wait_min=su['wait_h'].mean*60, wait_se=su['wait_h'].se*60,
                             invehicle_min=su['invehicle_h'].mean*60,
                             invehicle_se=su['invehicle_h'].se*60,
                             walk_min=su['walk_h'].mean*60,
                             user_min=su['total_h'].mean*60, user_se=su['total_h'].se*60,
                             provider_kmph=pr.mean, provider_se=pr.se,
                             intervals=[round(x,4) for x in intervals],
                             seconds=round(time.time()-t0,1)))
            print(f"[ok] {label}: user {rows[-1]['user_min']:.2f} min, "
                  f"provider {pr.mean:.2f} km/h")
        except Exception as e:
            print(f"[FAIL] {label}: {type(e).__name__}: {e}")
            rows.append(dict(mode=label, error=f"{type(e).__name__}: {e}"))

    # ---- fully on-demand ---------------------------------------------------
    try:
        depot = _pos_km(geo, ids[0])
        try:
            od_design = FullyOD().design(geo, prob, {}, lambda w: 0.0, K,
                                         Lambda=Lam, wr=args.wr, wv=VEHICLE_KMH)
            if od_design.depot_id:
                depot = _pos_km(geo, od_design.depot_id)
        except Exception:
            pass
        for fleet in (None, int(args.fleet)):
            u, p = simulate_on_demand(scen, depot, VEHICLE_KMH, fleet_size=fleet)
            su = u.summary(); pr = p.rate_kmph()
            lbl = "Fully on-demand (unlimited fleet)" if fleet is None \
                  else f"Fully on-demand (fleet {fleet})"
            rows.append(dict(mode=lbl, n_users=len(u),
                             wait_min=su['wait_h'].mean*60, wait_se=su['wait_h'].se*60,
                             invehicle_min=su['invehicle_h'].mean*60,
                             invehicle_se=su['invehicle_h'].se*60, walk_min=0.0,
                             user_min=su['total_h'].mean*60, user_se=su['total_h'].se*60,
                             provider_kmph=pr.mean, provider_se=pr.se,
                             # None means "unbounded", not "free": an unlimited
                             # fleet has no vehicle count to price, so it gets no
                             # priced provider cost rather than a flattering one.
                             fleet_total=(int(fleet) if fleet is not None else None)))
            print(f"[ok] {lbl}: user {rows[-1]['user_min']:.2f} min, provider {pr.mean:.2f} km/h")
    except Exception as e:
        print(f"[FAIL] on-demand: {type(e).__name__}: {e}")
        rows.append(dict(mode="Fully on-demand", error=f"{type(e).__name__}: {e}"))

    # ---- HCT's incumbent districts, its own three routes as the partition ---
    try:
        t0 = time.time()
        base_assign, centers = load_baseline_assignment(geo)
        roots = [str(c) for c in centers]
        N = len(ids)
        sq = np.zeros((N, N))
        for j in range(base_assign.shape[0]):
            for k, r in enumerate(roots):
                if round(base_assign[j, k]) == 1:
                    sq[j, ids.index(r)] = 1
        dmap = _district_map(geo, sq, roots)
        # incumbent headway = route cycle time; one vehicle per route
        import json as _json
        routes = _json.load(open('data/hct_routes.json'))
        routes = routes if isinstance(routes, list) else routes.get('routes', routes)
        cyc = {}
        for rt in routes:
            secs = [s.get('SecondsToNextStop', 0) for s in rt.get('Stops', [])]
            if secs:
                cyc[rt.get('Description', '?')] = sum(secs) / 3600.0
        headway = float(np.mean(list(cyc.values()))) if cyc else 2.5
        depot = _pos_km(geo, roots[0])
        # Simulated as the route it actually is, not as door-to-door batching at
        # the route headway: users walk to a stop and ride the circuit.
        u, p, _routes = simulate_incumbent_route(
            scen, geo, dmap, depot, args.horizon, VEHICLE_KMH, WALK_KMH)
        su = u.summary(); pr = p.rate_kmph()
        rows.append(dict(mode="Incumbent districts, route headway", n_users=len(u),
                         wait_min=su['wait_h'].mean*60, wait_se=su['wait_h'].se*60,
                         invehicle_min=su['invehicle_h'].mean*60,
                         invehicle_se=su['invehicle_h'].se*60,
                         # The incumbent is the ONLY mode with a walk, and it is
                         # its second largest component; a hardcoded 0.0 here hid
                         # 42 of its 185 minutes.
                         walk_min=su['walk_h'].mean*60,
                         user_min=su['total_h'].mean*60, user_se=su['total_h'].se*60,
                         provider_kmph=pr.mean, provider_se=pr.se,
                         # HCT runs one vehicle per route.
                         fleet_total=len(_routes),
                         route_cycles_h=[round(r['cycle'],3) for r in _routes],
                         route_km=[round(r['length'],1) for r in _routes],
                         intervals=[round(headway,4)]*len(roots),
                         seconds=round(time.time()-t0,1)))
        print(f"[ok] incumbent: user {rows[-1]['user_min']:.2f} min, provider {pr.mean:.2f} km/h")
    except Exception as e:
        print(f"[FAIL] incumbent: {type(e).__name__}: {e}")
        rows.append(dict(mode="Incumbent", error=f"{type(e).__name__}: {e}"))

    os.makedirs('results/hct_simulated', exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    out = f'results/hct_simulated/hct_sim_lambda{Lam:g}_wr{args.wr:g}_{stamp}.json'
    json.dump(dict(arrival_rate=Lam, districts=K, wr=args.wr, scenarios=args.scenarios,
                   horizon_h=args.horizon, seed=args.seed, rows=rows),
              open(out, 'w'), indent=2, default=str)
    print(f"\nsaved {out}\n")

    ok = [r for r in rows if 'error' not in r]
    # walk is shown because it is the incumbent's second largest component and is
    # zero for every door-to-door mode; hiding it made the fixed route look far
    # better than it is.
    for r in ok:
        v = r.get('fleet_total')
        r['provider_cost'] = (r['provider_kmph'] + args.fleet_cost_rate * v
                              if v is not None else None)

    print(f"\nwr = {args.wr:g}   (provider cost = travel km/h + "
          f"{args.fleet_cost_rate:g} per vehicle)")
    print(f"{'mode':<38}{'user min':>16}{'walk':>8}{'wait':>8}{'ride':>8}"
          f"{'travel km/h':>18}{'V':>5}{'provider':>11}")
    for r in sorted(ok, key=lambda x: x['user_min']):
        v = r.get('fleet_total')
        pc = r.get('provider_cost')
        print(f"{r['mode'][:37]:<38}{r['user_min']:>9.2f} ±{r['user_se']:<5.2f}"
              f"{r.get('walk_min', 0.0):>8.2f}"
              f"{r['wait_min']:>8.2f}{r['invehicle_min']:>8.2f}"
              f"{r['provider_kmph']:>11.2f} ±{r['provider_se']:<5.2f}"
              f"{(str(v) if v is not None else '-'):>5}"
              f"{(f'{pc:.2f}' if pc is not None else 'n/a'):>11}")


if __name__ == '__main__':
    main()
