#!/usr/bin/env python3
"""Re-book the regime pilot's provider cost over each vehicle's real working day.

The pilot charged every vehicle for the scheduled day H and every km driven.  When
a fleet cannot keep up, the simulators still serve every rider, so vehicles drive
for hours after H: those km were charged, the hours were not, and a 5-vehicle
fleet showed up to 1,620 km per hour of service.

Here each vehicle is paid from the start of the day until it is back from its last
trip, and at least H; km are unchanged.  Cost stays per scheduled hour, so overtime
raises the bill.  The same rule applies to all three services:

  ours          lib.district_replay.vehicle_hours on each district's replay;
  on-demand     the same on lib.district_replay.run_requests (one window per request);
  fixed routes  simulate_fixed_route's vehicle_hours_per_h (trip s on vehicle (s-1) mod V).

Nothing is re-designed: every chosen design is rebuilt from the pilot's records and
run on the same test batches.  Each batch's mean trip and km must equal the stored
ones (relative 1e-9) or the run stops.  The system score is the stored one plus the
change in provider cost.

Writes <folder>/overtime/theta<t>_L<Lambda>.json in the pilot's format.

Usage: python scripts/experiments/regime_pilot_overtime.py results/regime_pilot
"""
from __future__ import annotations

import glob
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

TOL = 1e-9


def _snap(c_min):
    """The pilot's headway grid value, so window boundaries are bit-identical."""
    return min(rp.C_MIN, key=lambda x: abs(x - c_min)) / 60.0


def _check(new, old, what):
    for k in ("trip_min", "km_per_h"):
        a, b = float(new[k]), float(old[k])
        if abs(a - b) > TOL * max(abs(b), 1e-12):
            raise RuntimeError(f"{what}: {k} {a!r} != stored {b!r}")


def _rebook(old, vh_per_h, day_end):
    """A stored batch row with provider cost over the working day."""
    k = sw.DOLLARS_PER_KM
    prov = (sw.L_MODEL * vh_per_h + old["km_per_h"]) * k
    return dict(old, provider_scheduled_dollars_per_h=old["provider_dollars_per_h"],
                S_scheduled_dollars_per_h=old["S_dollars_per_h"], provider_dollars_per_h=prov,
                S_dollars_per_h=old["S_dollars_per_h"] + prov - old["provider_dollars_per_h"],
                vehicle_hours_per_h=vh_per_h, day_end_mean_h=float(np.mean(day_end)),
                day_end_max_h=float(np.max(day_end)))


def one(path, out_dir):
    os.chdir(ROOT)
    from lib.baselines.simple_fixed_route import budget_fixed_route, design_fixed_route, simulate_fixed_route
    from lib.campaign.partition import districts
    from lib.district_replay import replay, run_district, run_requests, vehicle_hours
    rec = json.load(open(path))
    th, L = rec["theta"], rec["Lambda"]
    g, inst, pdict, _ = rp.regime(th, rec.get("region", "pittsburgh"))
    depot = np.asarray(inst.depot_km, float)
    tests = [rp.scen(g, pdict, L, rec["test_batches"]["days_per_batch"], s) for s in rec["test_batches"]["seeds"]]
    H = float(tests[0].horizon_h)
    runs, od_runs = {}, {}

    def ours_rows(ch, old_rows, what):
        out = []
        dist = districts(ch["labels"])
        for b, sc in enumerate(tests):
            parts, vh, ends = [], 0.0, np.zeros(len(sc))
            for m, cm, v in zip(dist, ch["c_min"], ch["V"]):
                key = (tuple(int(x) for x in m), cm, b)
                if key not in runs:
                    mask = np.zeros(len(inst.prob), bool)
                    mask[[int(x) for x in m]] = True
                    runs[key] = run_district(sc, mask, depot, _snap(cm), sw.SPEED)
                parts.append(replay(runs[key], v))
                h = vehicle_hours(runs[key], v)
                vh += h["vehicle_hours"]
                ends = np.maximum(ends, h["day_end_h"])
            n = rp.n_riders(sc)
            trip = 60 * sum(p["sum_wait_h"] + p["sum_ride_h"] for p in parts) / n
            km = sum(p["km"] for p in parts) / (len(sc) * H)
            _check({"trip_min": trip, "km_per_h": km}, old_rows[b], f"{what} batch {b}")
            out.append(_rebook(old_rows[b], vh / (len(sc) * H), ends))
        return out

    def od_rows(V, old_rows, what):
        out = []
        for b, sc in enumerate(tests):
            if b not in od_runs:
                od_runs[b] = run_requests(sc, depot, sw.SPEED)
            r = replay(od_runs[b], V)
            _check({"trip_min": 60 * (r["sum_wait_h"] + r["sum_ride_h"]) / r["n"],
                    "km_per_h": r["km"] / (len(sc) * H)}, old_rows[b], f"{what} batch {b}")
            h = vehicle_hours(od_runs[b], V)
            out.append(_rebook(old_rows[b], h["vehicle_hours"] / (len(sc) * H), h["day_end_h"]))
        return out

    def fr_rows(dz, old_rows, what):
        out = []
        for b, sc in enumerate(tests):
            o = simulate_fixed_route(dz, sc, Q=sw.Q, speed=sw.SPEED)
            _check({"trip_min": 60 * (o["wait_h"] + o["ride_h"] + o["walk_h"]), "km_per_h": o["km_per_h"]},
                   old_rows[b], f"{what} batch {b}")
            out.append(_rebook(old_rows[b], o["vehicle_hours_per_h"], o["day_end_h"]))
        return out

    def redo(entries, B):
        what = f"theta={th:g} L={L:g} " + ("system" if B is None else f"budget {B}")
        for s, e in entries.items():
            if s == "ours":
                e["batches"] = ours_rows(e["chosen"], e["batches"], what + " ours")
            elif s == "od":
                e["batches"] = od_rows(int(e["chosen"]["V"]), e["batches"], what + " od")
            else:
                ch = e["chosen"]
                if B is None:
                    dz = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, ch["lines"], L,
                                            sw.WR_MODEL, sw.L_MODEL, Q=sw.Q, eps=sw.EPS, speed=sw.SPEED, loop="2opt")
                else:
                    dz = budget_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km, ch["lines"], B, L,
                                            speed=sw.SPEED)
                if not np.allclose([60 * ln.T_h for ln in dz.lines], ch["headways_min"], rtol=1e-12):
                    raise RuntimeError(f"{what} fr: rebuilt headways differ")
                e["batches"] = fr_rows(dz, e["batches"], what + " fr")
            e["test"] = {k: float(np.mean([x[k] for x in e["batches"]])) for k in e["batches"][0]}
        if "ours" in entries:
            for s, e in entries.items():
                if s != "ours":
                    e["paired_minus_ours"] = {k: sw.paired(e["batches"], entries["ours"]["batches"], k)
                                              for k in ("S_dollars_per_h", "provider_dollars_per_h", "trip_min",
                                                        "day_worst_trip_min")}

    redo(rec["system"], None)
    for B in rec["budgets"]:
        redo(rec["budget"][str(B)], B)
    rec["cost_booking"] = ("vehicle-hours from the start of the day until each vehicle is back from its last trip, "
                           "at least the scheduled day; km as driven; per scheduled hour")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, os.path.basename(path)), "w") as fh:
        json.dump(rec, fh, indent=1, default=float)
    e = rec["budget"]["5"]
    print(f"{rec.get('region', 'pittsburgh')} theta={th:g} L={L:g}: budget 5 provider $/h " + ", ".join(
        f"{s} {e[s]['test']['provider_scheduled_dollars_per_h']:.0f}->{e[s]['test']['provider_dollars_per_h']:.0f}"
        f" (day ends {e[s]['test']['day_end_mean_h']:.1f} h)" for s in ("ours", "od", "fr")), flush=True)


def main(folder):
    paths = sorted(glob.glob(os.path.join(folder, "*theta*_L*.json")),
                   key=lambda p: -float(p.rsplit("_L", 1)[1][:-5]))
    out = os.path.abspath(os.path.join(folder, "overtime"))
    with ProcessPoolExecutor(max_workers=min(8, len(paths))) as ex:
        list(ex.map(one, [os.path.abspath(p) for p in paths], [out] * len(paths)))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/regime_pilot")
