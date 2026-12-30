#!/usr/bin/env python3
"""Worst-user statistics for a finished arrival-rate sweep, without re-optimizing.

The sweep's L*.json files record the setting each service chose on validation.
This script rebuilds those designs, runs them again on the SAME test batches
(same seeds, same days), and keeps every rider.  It first checks that each
batch's system score reproduces the saved one; a mismatch stops the run,
because then the riders would not be the riders the sweep reported.

Writes <folder>/worst_user.json.  Runs started after this change record the
same statistics themselves (see arrival_sweep.run_lambda).

Usage: python scripts/experiments/arrival_sweep_worst_user.py results/arrival_sweep/full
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

TOL = 1e-6      # relative, on each batch's system score


def one_lambda(path):
    os.chdir(ROOT)
    rec = json.load(open(path))
    L = float(rec["Lambda"])
    geodata, inst, prob_dict, depot_id = sw.load_pittsburgh()
    ids = list(inst.block_ids)
    seeds = rec["test_batches"]["seeds"]
    days = int(rec["test_batches"]["days_per_batch"])
    from lib.baselines.simple_fixed_route import design_fixed_route, simulate_fixed_route
    from lib.crn import sample_demand_scenarios

    d, fleet = sw.ours_design(ids, rec["services"]["ours"]["chosen"], depot_id)
    V = int(rec["services"]["od"]["chosen"]["V"])
    fr = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km,
                            int(rec["services"]["fr"]["chosen"]["L"]), L, sw.WR_MODEL, sw.L_MODEL,
                            Q=sw.Q, eps=sw.EPS, speed=sw.SPEED)

    def scen(seed):
        return sample_demand_scenarios(geodata, prob_dict, Lambda=L, horizon_h=sw.HORIZON_H,
                                       n_scenarios=days, seed=int(seed))
    runs = {
        "ours": [sw.simulate(d, geodata, prob_dict, L, "test", days, seed=sd, fleet_by_root=fleet)
                 for sd in seeds],
        "od": [sw.simulate(sw.od_design(ids, depot_id), geodata, prob_dict, L, "test", days, seed=sd,
                           vehicles_per_district=V) for sd in seeds],
        "fr": [simulate_fixed_route(fr, scen(sd), Q=sw.Q, speed=sw.SPEED) for sd in seeds],
    }
    batches = {s: ([sw.fr_metrics(o) for o in r] if s == "fr" else [sw.metrics(x, L) for x in r])
               for s, r in runs.items()}
    out = {"Lambda": L, "services": {}, "reproduction": {}}
    for s, b in batches.items():
        new = np.array([x["S_dollars_per_h"] for x in b])
        old = np.array(rec["test_batch_S_dollars"][s])
        err = float(np.max(np.abs(new - old) / np.abs(old)))
        out["reproduction"][s] = err
        if err > TOL:
            raise RuntimeError(f"L={L:g} {s}: test batches do not reproduce the sweep (max rel. error {err:.2e})")
        recs = [o["rider_records"] for o in runs[s]] if s == "fr" else [x.rider_records for x in runs[s]]
        dw = np.array([x["day_worst_trip_min"] for x in b])
        ww = np.array([x["day_worst_wait_min"] for x in b])
        out["services"][s] = {"day_worst_trip_min": float(dw.mean()), "day_worst_wait_min": float(ww.mean()),
                              "day_worst_trip_min_ci95": _t_ci(dw), "mean_trip_min": float(np.mean(
                                  [x["trip_min"] for x in b])), **sw.pooled_tail(recs)}
    out["paired_vs_ours_day_worst_trip_min"] = {s: sw.paired(batches[s], batches["ours"], "day_worst_trip_min")
                                                for s in ("od", "fr")}
    out["paired_vs_ours_day_worst_wait_min"] = {s: sw.paired(batches[s], batches["ours"], "day_worst_wait_min")
                                                for s in ("od", "fr")}
    return out


def _t_ci(x):
    from scipy.stats import t as tdist
    se = float(x.std(ddof=1) / np.sqrt(len(x)))
    q = float(tdist.ppf(0.975, len(x) - 1))
    return [float(x.mean() - q * se), float(x.mean() + q * se)]


def main(folder):
    paths = sorted(glob.glob(os.path.join(folder, "L*.json")),
                   key=lambda p: float(os.path.basename(p)[1:-5]))
    with ProcessPoolExecutor(max_workers=min(8, len(paths))) as ex:
        res = list(ex.map(one_lambda, [os.path.abspath(p) for p in paths]))
    with open(os.path.join(folder, "worst_user.json"), "w") as fh:
        json.dump({"note": "Test batches of the chosen designs re-run with every rider kept; "
                           "reproduction = max relative error of each batch's system score.",
                   "by_lambda": res}, fh, indent=1)
    for r in res:
        print(f"L={r['Lambda']:g}: " + ", ".join(
            f"{s} day-worst trip {v['day_worst_trip_min']:.1f}, p99 {v['p99_trip_min']:.1f}"
            for s, v in r["services"].items()) + f"  (repro {max(r['reproduction'].values()):.1e})")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/arrival_sweep/full")
