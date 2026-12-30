#!/usr/bin/env python3
"""How even the districts are, for the provider and for riders.

Per district, on the same 20 test batches (demand in proportion to population):

  provider    utilization = driving hours / (vehicles x days x 6 h), and minutes per tour;
  riders      mean trip (wait + ride, walk for fixed routes) and the day-worst trip
              (longest trip in the district on a day, averaged over days).

Balance across districts: worst / mean, and the coefficient of variation (unweighted,
one value per district).  Four designs, every one choosing headways and fleets by
the system score on the same validation days:

  ours          the regime run's design: our districts, a headway per district;
  shared        our districts, one headway for all of them (fleets chosen again);
  sectors       as many districts as ours, cut as angular sectors around the depot
                with equal rider shares (the fixed-route lines' rule), our timing
                and fleet choice;
  fr            the fixed-route design, each line counted as a district.

Cells where our design uses one district have nothing to balance and are skipped.
Writes results/district_balance/balance.json.

Usage: python scripts/experiments/district_balance.py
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
import dispatch_metrics as dm  # noqa: E402
import regime_pilot as rp  # noqa: E402

OUT = "results/district_balance"


def spread(v):
    v = np.asarray(v, float)
    return {"values": v.tolist(), "max_over_mean": float(v.max() / v.mean()), "cv": float(v.std() / v.mean()),
            "min": float(v.min()), "max": float(v.max())}


def per_district(design, tests, depot, N):
    """design: list of (members, c_h, V).  Test-day totals per district."""
    from lib.district_replay import dispatch_detail, replay, run_district
    acc = [dict(n=0, trip=0.0, dmax=[], busy=0.0, tours=0, tour_h=0.0, days=0) for _ in design]
    for sc in tests:
        for a, (m, c, v) in zip(acc, design):
            mask = np.zeros(N, bool)
            mask[[int(x) for x in m]] = True
            run = run_district(sc, mask, depot, c, sw.SPEED)
            r = replay(run, v)
            d = dispatch_detail(run, v)
            a["n"] += r["n"]
            a["trip"] += r["sum_wait_h"] + r["sum_ride_h"]
            a["dmax"] += [x for x in r["day_max_trip_h"] if np.isfinite(x)]
            a["busy"] += d["driving_h"]
            a["tours"] += len(run.win_close)
            a["tour_h"] += float(run.win_tour_h.sum())
            a["days"] += len(sc)
    rows = []
    for a, (m, c, v) in zip(acc, design):
        rows.append({"blocks": len(m), "headway_min": 60 * c, "vehicles": int(v),
                     "utilization": a["busy"] / (v * a["days"] * sw.HORIZON_H),
                     "tour_min": 60 * a["tour_h"] / max(a["tours"], 1),
                     "mean_trip_min": 60 * a["trip"] / max(a["n"], 1),
                     "day_worst_trip_min": 60 * float(np.mean(a["dmax"])) if a["dmax"] else float("nan"),
                     "riders": a["n"]})
    return rows


def summary(rows, totals=None):
    out = {"districts": rows}
    for k in ("utilization", "tour_min", "mean_trip_min", "day_worst_trip_min"):
        out[k] = spread([r[k] for r in rows])
    out["fleet"] = int(sum(r["vehicles"] for r in rows))
    n = sum(r["riders"] for r in rows)
    out["mean_trip_min_all"] = float(sum(r["mean_trip_min"] * r["riders"] for r in rows) / max(n, 1))
    return out


def choose_shared(dists, tables, N_val, L):
    """One headway for every district; each district's fleet by the system score at that headway."""
    span = rp.N_VAL * sw.HORIZON_H
    rows = [tables.get(m) for m in dists]
    best = None
    for cm in rp.C_MIN:
        c = cm / 60.0
        tot, pick = 0.0, []
        for m, r in zip(dists, rows):
            cand = [(sw.L_MODEL * v + km / span + sw.WR_MODEL * L * st / max(N_val, 1), v)
                    for cc, v, st, km, _ in r if abs(cc - c) < 1e-12]
            if not cand:
                break
            cost, v = min(cand)
            tot += cost
            pick.append((m, c, v))
        else:
            if best is None or tot < best[0] - 1e-12:
                best = (tot, pick)
    return best[1] if best else None


def one(region, L):
    os.chdir(ROOT)
    from lib.baselines.simple_fixed_route import design_fixed_route, sector_lines, simulate_fixed_route
    from lib.campaign.model import lambda_bar
    from lib.campaign.partition import districts
    rec = json.load(open(dm.src(region, L)))
    ch = rec["system"]["ours"]["chosen"]
    if len(ch["V"]) < 2:
        return {"region": region, "Lambda": L, "k": 1}
    g, inst, pdict, _ = rp.regime(1.0, region)
    depot = np.asarray(inst.depot_km, float)
    N = len(inst.prob)
    tests = [rp.scen(g, pdict, L, rec["test_batches"]["days_per_batch"], s) for s in rec["test_batches"]["seeds"]]
    val = rp.scen(g, pdict, L, rec["n_validation_days"], sw.SEEDS["validation"])
    N_val = rp.n_riders(val)
    lam_cap = float(lambda_bar(np.array([float(sw.Q)]), sw.EPS)[0])
    tables = rp.DistrictTables(val, depot, L, inst.prob, lam_cap)
    snap = lambda cm: rp.C_MIN[int(np.argmin([abs(x - cm) for x in rp.C_MIN]))] / 60.0
    dists = districts(ch["labels"])
    k = len(dists)
    out = {"region": region, "Lambda": L, "k": k}

    ours = [(m, snap(cm), v) for m, cm, v in zip(dists, ch["c_min"], ch["V"])]
    out["ours"] = summary(per_district(ours, tests, depot, N))

    shared = choose_shared(dists, tables, N_val, L)
    out["shared"] = summary(per_district(shared, tests, depot, N)) if shared else None

    groups = sector_lines(inst.pos_km, inst.prob, inst.depot_km, k)
    labels = [0] * N
    for j, gr in enumerate(groups):
        for b in gr:
            labels[b] = j
    best, _ = rp.choose_ours([(labels, districts(labels))], tables, N_val, L)
    out["sectors"] = summary(per_district(best[2], tests, depot, N)) if best else None

    fc = rec["system"]["fr"]["chosen"]
    dz = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, fc["lines"], L, sw.WR_MODEL,
                            sw.L_MODEL, Q=sw.Q, eps=sw.EPS, speed=sw.SPEED, loop="2opt")
    nl = len(dz.lines)
    trips = np.zeros(nl); n = np.zeros(nl); trip = np.zeros(nl); dmax = [[] for _ in range(nl)]; days = 0
    for sc in tests:
        o = simulate_fixed_route(dz, sc, Q=sw.Q, speed=sw.SPEED)
        rr = o["rider_records"]
        t = rr["wait_h"] + rr["invehicle_h"] + rr["walk_h"]
        for li in range(nl):
            m = rr["line"] == li
            n[li] += m.sum(); trip[li] += t[m].sum()
            for s in np.unique(rr["scenario"][m]):
                dmax[li].append(float(t[m & (rr["scenario"] == s)].max()))
        trips += o["line_trips"]; days += len(sc)
    rows = []
    for li, ln in enumerate(dz.lines):
        lh = ln.loop_km / sw.SPEED
        rows.append({"blocks": len(ln.blocks), "headway_min": 60 * ln.T_h, "vehicles": int(ln.V),
                     "utilization": trips[li] * lh / (ln.V * days * sw.HORIZON_H), "tour_min": 60 * lh,
                     "mean_trip_min": 60 * trip[li] / max(n[li], 1),
                     "day_worst_trip_min": 60 * float(np.mean(dmax[li])) if dmax[li] else float("nan"),
                     "riders": int(n[li])})
    out["fr"] = summary(rows)
    o = out["ours"]
    print(f"{region} L={L:g} k={k}: utilization max/mean ours {o['utilization']['max_over_mean']:.2f} "
          f"shared {out['shared']['utilization']['max_over_mean'] if out['shared'] else float('nan'):.2f} "
          f"sectors {out['sectors']['utilization']['max_over_mean'] if out['sectors'] else float('nan'):.2f}; "
          f"mean trip max/mean ours {o['mean_trip_min']['max_over_mean']:.2f} "
          f"shared {out['shared']['mean_trip_min']['max_over_mean'] if out['shared'] else float('nan'):.2f} "
          f"sectors {out['sectors']['mean_trip_min']['max_over_mean'] if out['sectors'] else float('nan'):.2f}",
          flush=True)
    return out


def main():
    cells = sorted([(r, L) for r in dm.REGIONS for L in dm.LAMBDAS], key=lambda x: -x[1])
    with ProcessPoolExecutor(max_workers=8) as ex:
        res = list(ex.map(one, [c[0] for c in cells], [c[1] for c in cells]))
    os.makedirs(os.path.join(ROOT, OUT), exist_ok=True)
    with open(os.path.join(ROOT, OUT, "balance.json"), "w") as fh:
        json.dump(sorted(res, key=lambda x: (dm.REGIONS.index(x["region"]), x["Lambda"])), fh, indent=1,
                  default=float)


if __name__ == "__main__":
    main()
