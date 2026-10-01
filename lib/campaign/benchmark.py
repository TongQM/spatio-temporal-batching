"""3x3 exact benchmark (plan section 2) and the fleet-budget feasibility study.

The benchmark certifies the finite-menu planning model and the finite empirical
operational problem on tiny instances by exhaustive enumeration of connected
partitions.  Passing it permits experimentation; it establishes no research claim.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List

import numpy as np

from lib.campaign.cells import Config, _jdump, e_search, m_exact, m_search
from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.instance import pittsburgh, strict_population, synthetic_grid
from lib.campaign.model import MModel, Params
from lib.campaign.operational import EModel, TableStore
from lib.campaign.partition import districts, enumerate_connected_partitions
from lib.campaign.reference import WorkloadObjective
from lib.campaign.scenarios import make_scenarios

TOL = 1e-9


def _check(checks: List[Dict], name: str, ok: bool, **detail):
    checks.append({"check": name, "pass": bool(ok), **detail})


def run_validation(out_dir: str, quick: bool = False) -> Dict:
    t0 = time.time()
    checks: List[Dict] = []
    cfg = Config(max_restarts=100, time_cap=120.0)

    # --- inputs, units, adjacency ---------------------------------------
    g5 = synthetic_grid(5)
    _check(checks, "5x5 adjacency is rook (40 shared edges), not complete",
           sum(len(x) for x in g5.neighbors) == 80, edges=sum(len(x) for x in g5.neighbors) // 2)
    _check(checks, "adjacent block centroids 1 km apart, block area 1 km2",
           abs(np.linalg.norm(g5.pos_km[0] - g5.pos_km[1]) - 1.0) < 1e-12
           and np.all(g5.area_km2 == 1.0))
    # speed units: one passenger 1.5 km east of the depot, 30 km/h, 1-hour headway
    from lib.campaign.scenarios import ScenarioSet
    from lib.campaign.sim import DistrictData
    ss1 = ScenarioSet("t", 0, 1.0, 2.0, 1, np.array([0.5]), np.array([2.0]), np.array([0.5]),
                      np.array([1]), np.array([0]), np.array([0]), np.array([0, 1]), "u")
    r1 = DistrictData(ss1, [1], 25, g5.depot_km, 30.0, 12)
    run1 = r1.run(r1.recurring(1.0), 1)
    _check(checks, "speed units: 1.5 km at 30 km/h is a 3-minute ride and a 6-minute round trip",
           abs(run1.trips.p_ride_h[0] * 60 - 3.0) < 1e-9 and abs(run1.trips.b_hours[0] * 60 - 6.0) < 1e-9)
    for prof in ("uniform", "near", "far"):
        p = synthetic_grid(5, prof).prob
        _check(checks, f"{prof} demand masses normalised", abs(p.sum() - 1) < 1e-12)
    try:
        pg = pittsburgh()
        _check(checks, "Pittsburgh population matched on full GEOIDs (25 of 25)",
               pg.n == 25 and len(pg.meta["population"]) == 25, n=pg.n)
        _check(checks, "Pittsburgh demand is not uniform",
               float(pg.prob.max() / pg.prob.min()) > 1.5,
               max_over_min=float(pg.prob.max() / pg.prob.min()))
        try:
            strict_population(["420030000000"], {"1500000US420035041001": 1.0})
            _check(checks, "missing population key stops the run", False)
        except ValueError:
            _check(checks, "missing population key stops the run", True)
        # the historical bug, reproduced: short ids against full keys
        pops = json.load(open(pg.meta["population_json"]))
        _check(checks, "historical loader matched 0 of 25 (documents equal-block demand)",
               sum(1 for b in pg.block_ids if b in pops) == 0)
    except Exception as e:
        _check(checks, "Pittsburgh footprint loads", False, error=repr(e))

    # --- Track M and reference: search vs enumeration --------------------
    grid = [("uniform", 25.0, 1.0), ("uniform", 100.0, 10.0), ("far", 25.0, 10.0),
            ("far", 100.0, 1.0)]
    for prof, L, wr in grid:
        inst = synthetic_grid(3, prof)
        P = cfg.params(L, wr)
        m = MModel(inst, P)
        one = m.schedule([tuple(range(9))], "C").J, m.schedule([tuple(range(9))], "D").J
        _check(checks, f"one district: common == differentiated (M) {prof} L{L:g} w{wr:g}",
               abs(one[0] - one[1]) < TOL)
        for k in (2, 3):
            tag = f"{prof} L{L:g} w{wr:g} k{k}"
            exA, exD = m_exact(inst, P, k, "C"), m_exact(inst, P, k, "D")
            sA = m_search(inst, P, k, "C", 11, cfg)
            sD = m_search(inst, P, k, "D", 11, cfg, warm=[sA["labels"]] if sA["labels"] else [])
            if exA is None:
                _check(checks, f"M common infeasible everywhere, search agrees {tag}", sA["labels"] is None)
            else:
                _check(checks, f"M common: search reaches exact optimum {tag}",
                       abs(sA["sched"].J - exA[1].J) < TOL, exact=exA[1].J, search=sA["sched"].J)
            if exD is not None:
                _check(checks, f"M differentiated: search reaches exact optimum {tag}",
                       abs(sD["sched"].J - exD[1].J) < TOL, exact=exD[1].J, search=sD["sched"].J)
            if exA is not None and exD is not None:
                B = m.schedule(districts(exA[0]), "D").J
                Eo = m.schedule(districts(exD[0]), "C")
                _check(checks, f"nesting A >= B >= D at exact optimum {tag}",
                       exA[1].J >= B - TOL and B >= exD[1].J - TOL, A=exA[1].J, B=B, D=exD[1].J)
                _check(checks, f"crossed interaction nonnegative (E+B-A-D >= 0) {tag}",
                       (not Eo.feasible) or (Eo.J + B - exA[1].J - exD[1].J >= -TOL))
            W = WorkloadObjective(inst, L)
            parts = enumerate_connected_partitions(9, inst.neighbors, k)
            wex = min(W(districts(p)) for p in parts)
            from lib.campaign.search import budgeted_search
            ws = budgeted_search(lambda p: (W(districts(p)), None), 9, inst.neighbors, k,
                                 np.random.default_rng(11), max_restarts=100, time_cap=60)
            _check(checks, f"workload reference: search reaches exact optimum {tag}",
                   abs(ws.best.score - wex) < TOL)

    # --- Track E: heuristic vs enumerated candidates (fixed tiny scenarios) --
    for prof, L, wr in (("far", 50.0, 3.0), ("uniform", 100.0, 10.0)):
        inst = synthetic_grid(3, prof)
        P = cfg.params(L, wr)
        ss = make_scenarios(inst, "pilot-design", L, 6.0, 8)
        em = EModel(inst, ss, P, store=TableStore())
        lab1 = (0,) * 9
        c1, _ = em.solve(lab1, districts(lab1), "C")
        d1, _ = em.solve(lab1, districts(lab1), "D")
        _check(checks, f"one district: common == differentiated (E) {prof} L{L:g}",
               abs(c1.J_hat - d1.J_hat) < TOL)
        for k in (2, 3):
            tag = f"{prof} L{L:g} w{wr:g} k{k}"
            parts = enumerate_connected_partitions(9, inst.neighbors, k)
            best = {}
            for pol in ("Q", "C", "D"):
                vals = []
                for p in parts:
                    d, _ = em.solve(p, districts(p), pol)
                    if d.feasible:
                        vals.append(d.J_hat)
                best[pol] = min(vals) if vals else np.inf
                r = e_search(em, k, pol, 11, cfg)
                got = r["shortlist"][0].J_hat if r["shortlist"] else np.inf
                _check(checks, f"E {pol}: search reaches enumerated optimum {tag}",
                       (not np.isfinite(best[pol]) and not np.isfinite(got)) or abs(got - best[pol]) < TOL,
                       exact=best[pol], search=got)
            _check(checks, f"E nesting O_D <= O_C (design score) {tag}", best["D"] <= best["C"] + TOL)
            # Track S: the system-score search against enumeration as well
            bestS = {}
            for pol in ("Q", "C", "D"):
                vals = [em.solve_sys(p, districts(p), pol) for p in parts]
                vals = [d.S_sys for d in vals if d.feasible]
                bestS[pol] = min(vals) if vals else np.inf
                r = e_search(em, k, pol, 11, cfg, objective="S")
                got = r["shortlist"][0].S_sys if r["shortlist"] else np.inf
                _check(checks, f"S {pol}: search reaches enumerated optimum {tag}",
                       (not np.isfinite(bestS[pol]) and not np.isfinite(got)) or abs(got - bestS[pol]) < TOL,
                       exact=bestS[pol], search=got)
            _check(checks, f"S nesting O_D <= O_C (system score) {tag}", bestS["D"] <= bestS["C"] + TOL)
            # locked evaluation invariants on a fresh set
            ev_set = make_scenarios(inst, "pilot-eval", L, 6.0, 8)
            d, _ = em.solve(parts[0], districts(parts[0]), "Q")
            ld = LockedDesign("probe", "E", "Q", parts[0], [None] * k, d.V, batch=P.Q)
            ev = evaluate_locked(inst, ev_set, ld, P)
            dsp, pax = ev.dispatch_records(), ev.passenger_records()
            _check(checks, f"no overloaded departure, no dropped passenger, frozen fleet {tag}",
                   bool((dsp["n"] <= P.Q).all()) and pax["scen"].size == ev_set.n_pax
                   and all((dsp["vehicle"][dsp["district"] == i] < V).all() for i, V in enumerate(d.V)))
    # multi-vehicle one-district fleet
    inst = synthetic_grid(3, "far")
    ss = make_scenarios(inst, "pilot-eval", 100.0, 6.0, 4)
    ld = LockedDesign("U", "E", "Q", (0,) * 9, [None], [3], batch=12)
    ev = evaluate_locked(inst, ss, ld, cfg.params(100.0, 3.0))
    _check(checks, "one-district service runs a multi-vehicle fleet",
           set(ev.dispatch_records()["vehicle"].tolist()) == {0, 1, 2})

    n_fail = sum(1 for c in checks if not c["pass"])
    rep = {"summary": {"checks": len(checks), "failed": n_fail,
                       "runtime_s": time.time() - t0},
           "checks": checks}
    _jdump(os.path.join(out_dir, "validation_report.json"), rep)
    return rep


def run_feasibility(out_dir: str) -> Dict:
    """Exact 3x3 fleet-budget feasibility (plan section 3): 36 combinations."""
    t0 = time.time()
    rows = []
    for prof in ("uniform", "far"):
        inst = synthetic_grid(3, prof)
        for L in (25.0, 50.0, 100.0):
            for k in (2, 3):
                parts = enumerate_connected_partitions(9, inst.neighbors, k)
                W = WorkloadObjective(inst, L)
                ref = min(parts, key=lambda p: (round(W(districts(p)), 12), p))
                for budget in (k, k + 1, k + 2):
                    P = Params(Lambda=L, wr=3.0, fleet_cap=budget)
                    m = MModel(inst, P)
                    feasC = [p for p in parts if m.schedule(districts(p), "C").feasible]
                    feasD = [p for p in parts if m.schedule(districts(p), "D").feasible]
                    rows.append({
                        "profile": prof, "Lambda": L, "k": k, "budget": budget,
                        "n_partitions": len(parts),
                        "n_feasible_common": len(feasC), "n_feasible_joint": len(feasD),
                        "reference_common": m.schedule(districts(ref), "C").feasible,
                        "reference_diff": m.schedule(districts(ref), "D").feasible,
                        "joint_only": bool(feasD) and not feasC,
                        "classification": ("joint-only feasible" if feasD and not feasC else
                                           "both feasible" if feasC else
                                           "none feasible")})
    summ = {"combinations": len(rows),
            "joint_only": sum(r["joint_only"] for r in rows),
            "both": sum(r["classification"] == "both feasible" for r in rows),
            "none": sum(r["classification"] == "none feasible" for r in rows),
            "reference_needs_timing_differentiation": sum(
                (not r["reference_common"]) and r["reference_diff"] for r in rows),
            "scope": "admissible connected partitions of the 3x3 grid, 1-180 min menu, "
                     "stated budget, capacity and return-time chance constraints",
            "runtime_s": time.time() - t0}
    rep = {"summary": summ, "rows": rows}
    _jdump(os.path.join(out_dir, "feasibility.json"), rep)
    return rep
