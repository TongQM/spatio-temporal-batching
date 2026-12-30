#!/usr/bin/env python3
"""Workload balance, distance per dispatch and riders aboard, for the chosen designs.

For each footprint and arrival rate (demand in proportion to population), the
designs each service chose on validation by the system score are run again on the
same 20 test batches, and every dispatch is counted:

  workload    each vehicle's driving hours per day, averaged over days; imbalance =
              busiest vehicle / average vehicle, and the coefficient of variation;
  distance    km per dispatch (tour, request or loop trip) and km per rider;
  aboard      riders per dispatch, and occupancy = passenger-hours aboard / vehicle
              hours driving (the average number of riders in a moving vehicle).

Services:
  ours          the regime run's design (districts from the model's search, headway
                and fleet per district chosen on validation);
  ours_1        the same procedure on ONE district (the whole region): what our
                timetable and fleet choice give without districting;
  od, fr        the regime run's on-demand and fixed-route designs.

Fixed routes have no per-day record per vehicle: a line's vehicles share its trips,
so each is credited trips x loop time / vehicles.

Sources: results/regime_pilot/theta1_L*.json (Pittsburgh) and
results/regime_rural/<region>_theta1_L*.json.  Writes results/dispatch_metrics/metrics.json.

Usage: python scripts/experiments/dispatch_metrics.py
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

import arrival_sweep as sw  # noqa: E402
import regime_pilot as rp  # noqa: E402

REGIONS = ("pittsburgh", "kiski", "indiana", "beaver")
LAMBDAS = (10.0, 20.0, 50.0, 100.0, 200.0)
OUT = "results/dispatch_metrics"


def src(region, L):
    if region == "pittsburgh":
        return f"results/regime_pilot/theta1_L{L:g}.json"
    return f"results/regime_rural/{region}_theta1_L{L:g}.json"


def summarize(riders, km, busy_by_vehicle, passenger_h, driving_h, fleet):
    riders, km, busy = np.asarray(riders, float), np.asarray(km, float), np.asarray(busy_by_vehicle, float)
    return {"fleet": int(fleet), "dispatches_per_day": None,
            "riders_per_dispatch": float(riders.mean()), "riders_per_dispatch_p90": float(np.quantile(riders, 0.9)),
            "km_per_dispatch": float(km.mean()), "km_per_rider": float(km.sum() / max(riders.sum(), 1)),
            "occupancy": passenger_h / max(driving_h, 1e-12),
            "busy_h_mean": float(busy.mean()), "busy_h_max": float(busy.max()),
            "busy_imbalance": float(busy.max() / max(busy.mean(), 1e-12)),
            "busy_cv": float(busy.std() / max(busy.mean(), 1e-12))}


def batched(region, L, design, tests, depot, n_blocks):
    """Ours: design = list of (members, c_h, V)."""
    from lib.district_replay import dispatch_detail, run_district
    riders, km, busy, ph, dh, ndisp = [], [], [], 0.0, 0.0, 0
    per_vehicle = []
    for sc in tests:
        for m, c, v in design:
            mask = np.zeros(n_blocks, bool)
            mask[[int(x) for x in m]] = True
            d = dispatch_detail(run_district(sc, mask, depot, c, sw.SPEED), v)
            riders.append(d["riders_per_dispatch"])
            km.append(d["km_per_dispatch"])
            per_vehicle.append((tuple(int(x) for x in m), d["busy_h"].sum(axis=0), d["busy_h"].shape[0]))
            ph += d["passenger_h"]
            dh += d["driving_h"]
    return riders, km, per_vehicle, ph, dh


def vehicle_means(per_vehicle):
    """Average daily driving hours of each vehicle across all batches."""
    acc = {}
    for key, tot, days in per_vehicle:
        a = acc.setdefault(key, [np.zeros_like(tot), 0])
        a[0] += tot
        a[1] += days
    return np.concatenate([t / d for t, d in acc.values()])


def one(region, L):
    os.chdir(ROOT)
    from lib.baselines.simple_fixed_route import design_fixed_route, simulate_fixed_route
    from lib.campaign.model import lambda_bar
    from lib.campaign.partition import districts
    from lib.district_replay import dispatch_detail, run_requests
    rec = json.load(open(src(region, L)))
    g, inst, pdict, _ = rp.regime(1.0, region)
    depot = np.asarray(inst.depot_km, float)
    tests = [rp.scen(g, pdict, L, rec["test_batches"]["days_per_batch"], s) for s in rec["test_batches"]["seeds"]]
    N = len(inst.prob)
    out = {"region": region, "Lambda": L}

    # ours, the regime run's design
    ch = rec["system"]["ours"]["chosen"]
    design = [(m, rp.C_MIN[int(np.argmin([abs(x - cm) for x in rp.C_MIN]))] / 60.0, v)
              for m, cm, v in zip(districts(ch["labels"]), ch["c_min"], ch["V"])]
    r, k, pv, ph, dh = batched(region, L, design, tests, depot, N)
    out["ours"] = summarize(np.concatenate(r), np.concatenate(k), vehicle_means(pv), ph, dh, sum(ch["V"]))
    out["ours"]["k"] = len(design)

    # ours on one district: same validation choice of headway and fleet
    val = rp.scen(g, pdict, L, rec["n_validation_days"], sw.SEEDS["validation"])
    lam_cap = float(lambda_bar(np.array([float(sw.Q)]), sw.EPS)[0])
    tables = rp.DistrictTables(val, depot, L, inst.prob, lam_cap)
    labels = [0] * N
    best_sys, _ = rp.choose_ours([(labels, districts(labels))], tables, rp.n_riders(val), L)
    if best_sys is None:
        out["ours_1"] = None          # one district cannot meet the seat filter at this rate
    else:
        d1 = [(m, c, v) for m, c, v in best_sys[2]]
        r, k, pv, ph, dh = batched(region, L, d1, tests, depot, N)
        out["ours_1"] = summarize(np.concatenate(r), np.concatenate(k), vehicle_means(pv), ph, dh,
                                  sum(v for *_, v in d1))
        out["ours_1"]["headway_min"] = 60 * d1[0][1]

    # on-demand
    V = int(rec["system"]["od"]["chosen"]["V"])
    r, k, pv, ph, dh = [], [], [], 0.0, 0.0
    for sc in tests:
        d = dispatch_detail(run_requests(sc, depot, sw.SPEED), V)
        r.append(d["riders_per_dispatch"]); k.append(d["km_per_dispatch"])
        pv.append(("od", d["busy_h"].sum(axis=0), d["busy_h"].shape[0]))
        ph += d["passenger_h"]; dh += d["driving_h"]
    out["od"] = summarize(np.concatenate(r), np.concatenate(k), vehicle_means(pv), ph, dh, V)

    # fixed routes
    fc = rec["system"]["fr"]["chosen"]
    dz = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, fc["lines"], L, sw.WR_MODEL,
                            sw.L_MODEL, Q=sw.Q, eps=sw.EPS, speed=sw.SPEED, loop="2opt")
    riders_l = np.zeros(len(dz.lines)); trips_l = np.zeros(len(dz.lines)); ph = 0.0; days = 0
    for sc in tests:
        o = simulate_fixed_route(dz, sc, Q=sw.Q, speed=sw.SPEED)
        riders_l += o["line_riders"]; trips_l += o["line_trips"]
        ph += o["ride_h"] * o["n_riders"]; days += len(sc)
    loop_km = np.array([ln.loop_km for ln in dz.lines]); loop_h = loop_km / sw.SPEED
    Vl = np.array([ln.V for ln in dz.lines])
    busy = np.concatenate([np.full(v, t * lh / v / days) for v, t, lh in zip(Vl, trips_l, loop_h)])
    # per-trip arrays are not kept; the mean and km come from the line totals
    out["fr"] = {"fleet": int(Vl.sum()), "riders_per_dispatch": float(riders_l.sum() / trips_l.sum()),
                 "riders_per_dispatch_p90": None,
                 "km_per_dispatch": float((trips_l * loop_km).sum() / trips_l.sum()),
                 "km_per_rider": float((trips_l * loop_km).sum() / riders_l.sum()),
                 "occupancy": ph / float((trips_l * loop_h).sum()),
                 "busy_h_mean": float(busy.mean()), "busy_h_max": float(busy.max()),
                 "busy_imbalance": float(busy.max() / busy.mean()), "busy_cv": float(busy.std() / busy.mean())}
    print(f"{region} L={L:g}: riders/dispatch ours {out['ours']['riders_per_dispatch']:.1f} "
          f"(one district {out['ours_1']['riders_per_dispatch'] if out['ours_1'] else float('nan'):.1f}), "
          f"km/rider ours {out['ours']['km_per_rider']:.2f} od {out['od']['km_per_rider']:.2f} "
          f"fr {out['fr']['km_per_rider']:.2f}; imbalance ours {out['ours']['busy_imbalance']:.2f}", flush=True)
    return out


def main():
    cells = [(r, L) for r in REGIONS for L in LAMBDAS]
    cells.sort(key=lambda x: -x[1])
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, [c[0] for c in cells], [c[1] for c in cells]))
    os.makedirs(os.path.join(ROOT, OUT), exist_ok=True)
    with open(os.path.join(ROOT, OUT, "metrics.json"), "w") as fh:
        json.dump(sorted(res, key=lambda x: (REGIONS.index(x["region"]), x["Lambda"])), fh, indent=1, default=float)


if __name__ == "__main__":
    main()
