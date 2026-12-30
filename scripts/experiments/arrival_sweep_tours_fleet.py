#!/usr/bin/env python3
"""Arrival-rate sweep, our service with tour-sized fleets (a check on the model fleet).

The sweep runs our designs with the fleet the model chose (BHH tours, seat and
return-time chance constraints).  Those fleets fall short of what the realised
tours need, so riders queue.  This check gives ours the fleet its tours need
and nothing else changes:

  same_design   the sweep's chosen districts and headways; each district gets the
                vehicles its validation-day tours needed (at most 5% late);
  rechosen      every model candidate gets its own tour-sized fleet, and the
                validation days choose again (the map-resolution "tours" rule).

The fleet is fixed from validation days before any test day is drawn.  The
candidates are regenerated with the sweep's own settings, and the run records
whether they and the model-fleet choice reproduce the sweep.  On-demand and
fixed routes are re-run on the same test batches so every difference is paired.

Writes <folder>/tours_fleet/L*.json; arrival_sweep_report.py adds a section.

Usage: python scripts/experiments/arrival_sweep_tours_fleet.py results/arrival_sweep/full
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402

import arrival_sweep as sw  # noqa: E402

K_MAX = 10          # the full run's settings (sweep memory: k <= 10, 100 restarts)
RESTARTS = 100


def tours_fleet(ids, cand, r):
    """Vehicles each district's tours needed on these days, in the candidate's district order."""
    from lib.campaign.partition import districts
    out = []
    for j, members in enumerate(districts(cand["labels"])):
        root = ids[int(members[0])]
        need = (r.district_costs or {}).get(str(root), {}).get("fleet_needed_tours")
        out.append(max(1, int(need)) if need is not None else int(cand["V"][j]))
    return out


def one_lambda(path, out_dir):
    os.chdir(ROOT)
    t0 = time.time()
    rec = json.load(open(path))
    L = float(rec["Lambda"])
    n_val = int(rec["n_validation_days"])
    geodata, inst, prob_dict, depot_id = sw.load_pittsburgh()
    ids = list(inst.block_ids)
    seeds = rec["test_batches"]["seeds"]
    days = int(rec["test_batches"]["days_per_batch"])
    saved = rec["services"]["ours"]

    # ---- candidates and validation under both fleet rules
    cands = sw.ours_candidates(inst, L, k_max=K_MAX, restarts=RESTARTS)
    for c in cands:
        d, fleet = sw.ours_design(ids, c, depot_id)
        r = sw.simulate(d, geodata, prob_dict, L, "validation", n_val, fleet_by_root=fleet)
        c["S_val"] = sw.score(r, L)
        c["V_tours"] = tours_fleet(ids, c, r)
        d, _ = sw.ours_design(ids, c, depot_id)
        roots = list(d.district_roots)
        c["S_val_tours"] = sw.score(sw.simulate(d, geodata, prob_dict, L, "validation", n_val,
                                                fleet_by_root=dict(zip(roots, c["V_tours"]))), L)
    by_model = min(cands, key=lambda x: (x["S_val"], x["k"]))
    old = np.sort([x["S_val"] for x in saved["validation"]])
    new = np.sort([x["S_val"] for x in cands])
    repro = {"n_candidates_saved": int(old.size), "n_candidates_now": int(new.size),
             "validation_scores_match": bool(old.size == new.size and np.allclose(old, new, rtol=1e-9, atol=0)),
             "model_choice_matches": by_model["labels"] == saved["chosen"]["labels"]
             and np.allclose(by_model["c_h"], saved["chosen"]["c_h"]) and by_model["V"] == saved["chosen"]["V"]}
    # the sweep's own choice, whatever the regeneration gives
    same = dict(saved["chosen"])
    d, fleet = sw.ours_design(ids, same, depot_id)
    r = sw.simulate(d, geodata, prob_dict, L, "validation", n_val, fleet_by_root=fleet)
    same["V_tours"] = tours_fleet(ids, same, r)
    rech = min(cands, key=lambda x: (x["S_val_tours"], x["k"]))

    # ---- test: 20 batches of 10 days, the sweep's seeds
    from lib.baselines.simple_fixed_route import design_fixed_route, simulate_fixed_route
    from lib.crn import sample_demand_scenarios
    fr = design_fixed_route(inst.pos_km, inst.prob, inst.area_km2, inst.depot_km,
                            int(rec["services"]["fr"]["chosen"]["L"]), L, sw.WR_MODEL, sw.L_MODEL,
                            Q=sw.Q, eps=sw.EPS, speed=sw.SPEED)
    V_od = int(rec["services"]["od"]["chosen"]["V"])

    def ours_runs(c, V):
        dd, _ = sw.ours_design(ids, c, depot_id)
        f = dict(zip(dd.district_roots, V))
        return [sw.simulate(sw.ours_design(ids, c, depot_id)[0], geodata, prob_dict, L, "test", days, seed=sd,
                            fleet_by_root=f) for sd in seeds]
    runs = {"ours_model": ours_runs(same, same["V"]),
            "ours_same_design_tours": ours_runs(same, same["V_tours"]),
            "ours_rechosen_tours": ours_runs(rech, rech["V_tours"]),
            "od": [sw.simulate(sw.od_design(ids, depot_id), geodata, prob_dict, L, "test", days, seed=sd,
                               vehicles_per_district=V_od) for sd in seeds],
            "fr": [simulate_fixed_route(fr, sample_demand_scenarios(
                geodata, prob_dict, Lambda=L, horizon_h=sw.HORIZON_H, n_scenarios=days, seed=int(sd)),
                Q=sw.Q, speed=sw.SPEED) for sd in seeds]}
    batches = {a: ([sw.fr_metrics(o) for o in rr] if a == "fr" else [sw.metrics(x, L) for x in rr])
               for a, rr in runs.items()}
    for a, b in (("ours_model", "ours"), ("od", "od"), ("fr", "fr")):
        got = np.array([x["S_dollars_per_h"] for x in batches[a]])
        want = np.array(rec["test_batch_S_dollars"][b])
        repro[f"test_{a}_max_rel_err"] = float(np.max(np.abs(got - want) / np.abs(want)))
    out = {"Lambda": L, "reproduction": repro, "arms": {}, "paired": {}}
    keep = ("k", "seed", "labels", "c_h", "V", "V_tours", "S_val", "S_val_tours")
    for a, rr in runs.items():
        recs = [o["rider_records"] for o in rr] if a == "fr" else [x.rider_records for x in rr]
        out["arms"][a] = {"test": sw.summarize_batches(batches[a]) | {"worst_user": sw.pooled_tail(recs)}}
    out["arms"]["ours_model"]["chosen"] = {x: same.get(x) for x in keep}
    out["arms"]["ours_same_design_tours"]["chosen"] = {x: same.get(x) for x in keep}
    out["arms"]["ours_rechosen_tours"]["chosen"] = {x: rech.get(x) for x in keep}
    for base in ("ours_model", "ours_same_design_tours", "ours_rechosen_tours"):
        out["paired"][base] = {
            other: {"S_dollars_per_h": sw.paired(batches[other], batches[base]),
                    "day_worst_trip_min": sw.paired(batches[other], batches[base], "day_worst_trip_min")}
            for other in ("od", "fr")}
    out["paired"]["ours_rechosen_tours_vs_ours_model"] = {
        "S_dollars_per_h": sw.paired(batches["ours_rechosen_tours"], batches["ours_model"]),
        "day_worst_trip_min": sw.paired(batches["ours_rechosen_tours"], batches["ours_model"], "day_worst_trip_min")}
    out["validation"] = [{x: c.get(x) for x in ("k", "seed", "V", "V_tours", "S_val", "S_val_tours")}
                         for c in sorted(cands, key=lambda x: x["S_val_tours"])]
    out["runtime_s"] = round(time.time() - t0, 1)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"L{L:g}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def main(folder):
    paths = sorted(glob.glob(os.path.join(folder, "L*.json")),
                   key=lambda p: float(os.path.basename(p)[1:-5]))
    out_dir = os.path.abspath(os.path.join(folder, "tours_fleet"))
    with ProcessPoolExecutor(max_workers=min(8, len(paths))) as ex:
        res = list(ex.map(one_lambda, [os.path.abspath(p) for p in paths], [out_dir] * len(paths)))
    for r in res:
        a = r["arms"]
        L = r["Lambda"]
        print(f"L={L:g}: " + "; ".join(
            f"{k} ${v['test']['S_dollars_per_h'] / L:.2f}/rider fleet {v['test']['fleet']:.0f} "
            f"day-worst {v['test']['day_worst_trip_min']:.1f}" for k, v in a.items())
            + f"  repro {r['reproduction']}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/arrival_sweep/full")
