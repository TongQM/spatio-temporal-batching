"""External architecture comparison for point 3 (plan section 4).

Architectures, each with its own legitimate configuration choices, selected by
the aggregate score (provider rate + fleet + w * passenger-hours per hour,
i.e. S_sys) on VALIDATION scenarios and reported on test scenarios:

X_joint        our joint recurring service: the Track M differentiated
               partition P^J_k for k = 1..6, with (c_i, V_i) re-optimised for
               the aggregate score on design scenarios (planning constraints
               kept).  The design chosen strictly by the manuscript objective
               is kept separately as X_joint_M (frozen model fleet).
X_count        Carlsson et al.'s workload territories (lib.baselines.carlsson,
               depot pinned to ours) with district-local FIFO count-triggered
               dispatch, b = Q = 12, ONE vehicle per district, K = 1..12.  This
               is an ADAPTED implementation: arrival-order batches, no radial
               sub-batching (validation note; plan section 4).
X_carlsson_rec the same territories with district-specific recurring
               intervals and fleets chosen for the aggregate score.

Requested and actual district counts are both recorded: the cuts assign
blocks by centroid and can leave a territory empty.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from lib.campaign.cells import Config, _jdump, _rank_key, e_locked, m_locked, m_search
from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.model import MModel, Params
from lib.campaign.operational import EDesign, EModel, TableStore, rank_tol, solve_sys_fixed_fleet
from lib.campaign.partition import canonical, districts, is_connected
from lib.campaign.scenarios import make_scenarios

JOINT_K = tuple(range(1, 7))
COUNT_K = tuple(range(1, 13))


def carlsson_labels(inst, K: int, cache_dir: str) -> Dict:
    """His ham-sandwich territories on this footprint with our fixed depot."""
    path = os.path.join(cache_dir, f"carlsson__{inst.name}__{inst.geometry_hash()}__K{K}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    from lib.baselines.carlsson import CarlssonPartition
    geo = inst.sampler_geodata()
    prob = dict(zip(inst.block_ids, inst.prob.tolist()))
    cp = CarlssonPartition(T_fixed=None, count_triggered=True, vehicle_capacity=12.0,
                           depot_id=inst.block_ids[inst.depot_block])
    des = cp.design(geo, prob, {}, lambda o: 0.0, num_districts=K, Lambda=1.0)
    A = np.asarray(des.assignment)
    lab = canonical([int(np.argmax(A[j])) for j in range(inst.n)])
    ds = districts(lab)
    out = {"K_requested": K, "k_actual": len(ds), "labels": list(lab),
           "connected": [is_connected(d, inst.neighbors) for d in ds],
           "source": "lib.baselines.carlsson.CarlssonPartition (ham-sandwich cuts, depot pinned)"}
    _jdump(path, out)
    return out


def joint_partition(inst, P: Params, k: int, cfg: Config, cache_dir: str) -> Optional[Dict]:
    """Track M differentiated partition, pooled over the configured seeds."""
    path = os.path.join(cache_dir, f"joint__{inst.name}__{inst.geometry_hash()}__L{P.Lambda:g}"
                                   f"__wr{P.wr:g}__k{k}__cap{P.fleet_cap}_v{P.vmax}"
                                   f"__r{cfg.max_restarts}_t{cfg.time_cap:g}"
                                   f"__s{'-'.join(map(str, cfg.seeds))}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    best = None
    stats = {}
    for seed in cfg.seeds:
        a = m_search(inst, P, k, "C", seed, cfg)
        warm = [a["labels"]] if a["labels"] is not None else []
        d = m_search(inst, P, k, "D", seed, cfg, warm=warm)
        stats[seed] = d["status"]
        if d["labels"] is not None:
            key = _rank_key(d["sched"].J, d["sched"].fleet, d["labels"])
            if best is None or key < best[0]:
                best = (key, d)
    if best is None:
        out = None
    else:
        d = best[1]
        out = {"labels": list(d["labels"]), "J": d["sched"].J, "c_idx": d["sched"].c_idx,
               "V": d["sched"].V, "h": d["sched"].h, "k": k,
               "search": {str(s): {kk: v for kk, v in st.items() if kk != "improvements"}
                          for s, st in stats.items()}}
    _jdump(path, out if out is not None else {"labels": None})
    return out


def _select(vem: EModel, cands: List[Dict]) -> List[Dict]:
    rows = []
    for c in cands:
        d = c["design"]
        v = vem.score_design_sys(d, districts(d.labels))
        if np.isfinite(v):
            rows.append(dict(c, val_S=v))
    return rank_tol(rows, lambda r: r["val_S"],
                    lambda r: (r["design"].fleet, len(r["design"].V), tuple(r["design"].labels)))


def _locked(arm, d: EDesign, P, meta) -> LockedDesign:
    ld = e_locked(arm, d, P, meta, track="X")
    return ld


def run_external_cell(inst, Lambda: float, wr: float, cfg: Config, out_root: str,
                      fleet_cap: int = 12, audit: bool = False, tag: str = "",
                      horizon_h: Optional[float] = None, log=print) -> Dict:
    H = cfg.horizon_h if horizon_h is None else float(horizon_h)
    cell_id = f"{inst.name}__L{Lambda:g}__wr{wr:g}__cap{fleet_cap}{tag}"
    cdir = os.path.join(out_root, "external", cell_id)
    if os.path.exists(os.path.join(cdir, "status.json")):
        with open(os.path.join(cdir, "cell.json")) as fh:
            return json.load(fh)
    t0 = time.perf_counter()
    P = Params(Lambda=float(Lambda), wr=float(wr), ell=cfg.ell, Q=cfg.Q, eps=cfg.eps,
               speed=cfg.speed, fleet_cap=int(fleet_cap), vmax=min(cfg.vmax, int(fleet_cap)),
               menu_min=tuple(cfg.menu_min))
    sets = {"design": make_scenarios(inst, "external-design", Lambda, H, cfg.n_design),
            "validation": make_scenarios(inst, "external-validation", Lambda, H, cfg.n_val),
            "test": make_scenarios(inst, "external-test", Lambda, H, cfg.n_test)}
    em = EModel(inst, sets["design"], P, store=TableStore())
    vem = EModel(inst, sets["validation"], P, store=TableStore())
    cache = os.path.join(out_root, "external", "_partitions")
    rec = {"cell_id": cell_id, "instance": inst.describe(), "Lambda": Lambda, "wr": wr,
           "fleet_cap": fleet_cap, "horizon_h": H, "params": P.asdict(), "config": cfg.to_json(),
           "scenario_sets": {n: {"namespace": s.namespace, "seed": s.seed, "n_scen": s.n_scen,
                                 "digest": s.digest} for n, s in sets.items()},
           "architectures": {}, "controls": {}, "sensitivities": {}}
    locked: Dict[str, LockedDesign] = {}

    # ---- candidate libraries -------------------------------------------
    joint = {}
    for k in JOINT_K:
        if k > inst.n or k > fleet_cap:
            continue
        jp = joint_partition(inst, Params(Lambda=float(Lambda), wr=float(wr), ell=cfg.ell, Q=cfg.Q,
                                          eps=cfg.eps, speed=cfg.speed, fleet_cap=int(fleet_cap),
                                          vmax=min(cfg.vmax, int(fleet_cap)),
                                          menu_min=tuple(cfg.menu_min)), k, cfg, cache)
        if jp is not None and jp.get("labels") is not None:
            joint[k] = jp
    terr = {K: carlsson_labels(inst, K, cache) for K in COUNT_K if K <= inst.n}

    def lib_joint():
        out = []
        for k, jp in joint.items():
            lab = tuple(jp["labels"])
            d = em.solve_sys(lab, districts(lab), "D")
            if d.feasible:
                out.append({"design": d, "k": k, "provenance": f"P^J_{k}"})
        return out

    def lib_count(b=None, timeout=0.0):
        m = em if (b is None and timeout == 0.0) else EModel(inst, sets["design"], P, batch=b,
                                                              timeout_h=timeout, store=TableStore())
        out = []
        for K, tr in terr.items():
            lab = tuple(tr["labels"])
            if tr["k_actual"] > fleet_cap:
                continue
            d = solve_sys_fixed_fleet(m, lab, districts(lab), [1] * tr["k_actual"], "Q")
            if d.feasible:
                out.append({"design": d, "k": tr["k_actual"], "K_requested": K,
                            "provenance": f"Carlsson K={K}"})
        return out

    def lib_carlsson_rec():
        out = []
        for K, tr in terr.items():
            lab = tuple(tr["labels"])
            d = em.solve_sys(lab, districts(lab), "D")
            if d.feasible:
                out.append({"design": d, "k": tr["k_actual"], "K_requested": K,
                            "provenance": f"Carlsson K={K}"})
        return out

    def choose(arm, cands, extra=None, vmodel=None):
        vm = vem if vmodel is None else vmodel
        ranked = _select(vm, cands)
        rec_arm = {"n_candidates": len(cands), "status": "selected" if ranked else "none feasible",
                   "ledger": [{"k": r["k"], "K_requested": r.get("K_requested"),
                               "provenance": r["provenance"], "val_S": r["val_S"],
                               "design_S": r["design"].S_sys, "fleet": r["design"].fleet}
                              for r in ranked],
                   "failed": [c["provenance"] for c in cands
                              if c["provenance"] not in {r["provenance"] for r in ranked}]}
        if ranked:
            w = ranked[0]
            ld = _locked(arm, w["design"], P, {"provenance": w["provenance"], "val_S": w["val_S"],
                                               "selection": "validation S_sys", **(extra or {})})
            if vmodel is not None and vmodel.batch != P.Q or (vmodel is not None and vmodel.timeout_h):
                ld.batch, ld.timeout_h = vmodel.batch, vmodel.timeout_h
            locked[arm] = ld
            rec_arm.update({"k": w["k"], "K_requested": w.get("K_requested"),
                            "fleet": w["design"].fleet})
        rec["architectures"][arm] = rec_arm
        return ranked[0] if ranked else None

    wj = choose("X_joint", lib_joint())
    wc = choose("X_count", lib_count())
    choose("X_carlsson_rec", lib_carlsson_rec())
    # manuscript-objective selection, kept separately (frozen model fleet)
    mm = MModel(inst, P)
    best_m = None
    for k, jp in joint.items():
        s = mm.schedule(districts(tuple(jp["labels"])), "D")
        if s.feasible and (best_m is None or _rank_key(s.J, s.fleet, jp["labels"], k) <
                           _rank_key(best_m[1].J, best_m[1].fleet, best_m[0], best_m[2])):
            best_m = (tuple(jp["labels"]), s, k)
    if best_m is not None:
        ld = m_locked("X_joint_M", best_m[0], best_m[1], P, {"selection": "manuscript objective over k"})
        ld.track = "X"
        locked["X_joint_M"] = ld
        rec["architectures"]["X_joint_M"] = {"k": best_m[2], "M_objective": best_m[1].J,
                                             "fleet": best_m[1].fleet}

    # ---- audit subset: matched controls and sensitivities --------------------
    if audit:
        ctl = {}
        if wj is not None:
            d = wj["design"]
            q = solve_sys_fixed_fleet(em, d.labels, districts(d.labels), d.V, "Q")
            ctl["joint partition+fleet, count dispatch"] = q
        if wc is not None:
            d = wc["design"]
            r = solve_sys_fixed_fleet(em, d.labels, districts(d.labels), d.V, "D")
            ctl["Carlsson partition+fleet, recurring dispatch"] = r
        for name, lab in (("P^J_3", tuple(joint[3]["labels"]) if 3 in joint else None),
                          ("Carlsson_3", tuple(terr[3]["labels"]) if 3 in terr else None)):
            if lab is None:
                continue
            k = len(districts(lab))
            for pol in ("Q", "D"):
                ctl[f"{name}, {pol}, one vehicle per district"] = solve_sys_fixed_fleet(
                    em, lab, districts(lab), [1] * k, pol)
                ctl[f"{name}, {pol}, reoptimised fleet"] = em.solve_sys(lab, districts(lab), pol)
        for name, d in ctl.items():
            entry = {"feasible": bool(d.feasible), "reason": d.reason}
            if d.feasible:
                arm = "C:" + name
                locked[arm] = _locked(arm, d, P, {"control": name})
                entry.update({"fleet": d.fleet, "design_S": d.S_sys})
            rec["controls"][name] = entry
        sens = {}
        for b in (3, 6):
            m = EModel(inst, sets["design"], P, batch=b, store=TableStore())
            vm = EModel(inst, sets["validation"], P, batch=b, store=TableStore())
            cands = []
            for K, tr in terr.items():
                lab = tuple(tr["labels"])
                if tr["k_actual"] > fleet_cap:
                    continue
                d = solve_sys_fixed_fleet(m, lab, districts(lab), [1] * tr["k_actual"], "Q")
                if d.feasible:
                    cands.append({"design": d, "k": tr["k_actual"], "K_requested": K,
                                  "provenance": f"Carlsson K={K} b={b}"})
            r = _select(vm, cands)
            if r:
                ld = _locked(f"S:X_count_b{b}", r[0]["design"], P, {"batch": b})
                ld.batch = b
                locked[ld.arm] = ld
                sens[f"count b={b}"] = {"k": r[0]["k"], "val_S": r[0]["val_S"]}
        for to in (0.25, 0.5):
            m = EModel(inst, sets["design"], P, timeout_h=to, store=TableStore())
            vm = EModel(inst, sets["validation"], P, timeout_h=to, store=TableStore())
            cands = []
            for K, tr in terr.items():
                lab = tuple(tr["labels"])
                if tr["k_actual"] > fleet_cap:
                    continue
                d = solve_sys_fixed_fleet(m, lab, districts(lab), [1] * tr["k_actual"], "Q")
                if d.feasible:
                    cands.append({"design": d, "k": tr["k_actual"], "K_requested": K,
                                  "provenance": f"Carlsson K={K} timeout={to * 60:g}min"})
            r = _select(vm, cands)
            if r:
                ld = _locked(f"S:X_count_to{int(to * 60)}", r[0]["design"], P, {"timeout_h": to})
                ld.timeout_h = to
                locked[ld.arm] = ld
                sens[f"count timeout {to * 60:g} min"] = {"k": r[0]["k"], "val_S": r[0]["val_S"]}
        rec["sensitivities"] = sens

    # ---- test evaluation ---------------------------------------------------------
    tests = {}
    for arm, ld in locked.items():
        ev = evaluate_locked(inst, sets["test"], ld, P)
        met = ev.metrics()
        adir = os.path.join(cdir, "locked", arm.replace(":", "_").replace(" ", "_").replace(",", "")
                            .replace("^", "").replace("+", "p"))
        _jdump(os.path.join(adir, "design.json"), ld.to_json())
        _jdump(os.path.join(adir, "test_metrics.json"), met)
        np.savez_compressed(os.path.join(adir, "scenario_metrics.npz"), **ev.scenario_arrays())
        if not arm.startswith(("C:", "S:")) and cfg.save_records:
            ev.save(adir)
        tests[arm] = {k2: met[k2] for k2 in (
            "S_sys", "J_hat", "provider_total_rate", "provider_nonfleet_rate", "user_hours_rate",
            "mean_total_h", "mean_wait_h", "p95_total_h", "p95_wait_h", "max_wait_h",
            "max_district_p95_total_h", "fleet", "k", "late_dispatch_frac",
            "pax_vehicle_delay_h", "clearance_h_mean", "utilization", "insufficient")}
        tests[arm]["dir"] = os.path.relpath(adir, out_root)
    rec["test"] = tests
    rec["runtime_s"] = time.perf_counter() - t0
    _jdump(os.path.join(cdir, "cell.json"), rec)
    _jdump(os.path.join(cdir, "status.json"), {"status": "complete", "runtime_s": rec["runtime_s"]})
    log(f"external {cell_id} done in {rec['runtime_s']:.0f}s")
    return rec


def run_posthoc_joint_S(inst, Lambda: float, wr: float, cfg: Config, out_root: str,
                        fleet_cap: int = 12, log=print) -> Dict:
    """POST-HOC arm X_joint_S, added after the primary external results were read.

    Our partition search run under the evaluation score itself (Track S, policy
    D) for k = 1..6, warm-started from both the Track M joint partition and
    Carlsson's territory with the same k, three seeds, the same budget as every
    other search; k chosen on the external validation scenarios; reported on the
    same external test scenarios.  Saved apart from the preregistered cell.
    """
    from lib.campaign.cells import e_search
    cell_id = f"{inst.name}__L{Lambda:g}__wr{wr:g}__cap{fleet_cap}"
    cdir = os.path.join(out_root, "external", cell_id)
    out_p = os.path.join(cdir, "posthoc_joint_S.json")
    if os.path.exists(out_p):
        with open(out_p) as fh:
            return json.load(fh)
    t0 = time.perf_counter()
    H = cfg.horizon_h
    P = Params(Lambda=float(Lambda), wr=float(wr), ell=cfg.ell, Q=cfg.Q, eps=cfg.eps,
               speed=cfg.speed, fleet_cap=int(fleet_cap), vmax=min(cfg.vmax, int(fleet_cap)),
               menu_min=tuple(cfg.menu_min))
    sets = {"design": make_scenarios(inst, "external-design", Lambda, H, cfg.n_design),
            "validation": make_scenarios(inst, "external-validation", Lambda, H, cfg.n_val),
            "test": make_scenarios(inst, "external-test", Lambda, H, cfg.n_test)}
    with open(os.path.join(cdir, "cell.json")) as fh:
        base = json.load(fh)
    if base["scenario_sets"]["test"]["digest"] != sets["test"].digest:
        raise RuntimeError("post-hoc arm would not share the preregistered test scenarios")
    em = EModel(inst, sets["design"], P, store=TableStore())
    vem = EModel(inst, sets["validation"], P, store=TableStore())
    cache = os.path.join(out_root, "external", "_partitions")
    cands, ledger = [], []
    for k in JOINT_K:
        if k > inst.n or k > fleet_cap:
            continue
        warm = []
        jp = joint_partition(inst, P, k, cfg, cache)
        if jp is not None and jp.get("labels") is not None:
            warm.append(tuple(jp["labels"]))
        for K in COUNT_K:
            tr = carlsson_labels(inst, K, cache)
            if tr["k_actual"] == k and all(tr["connected"]):
                warm.append(tuple(tr["labels"]))
                break
        for seed in cfg.seeds:
            if k == 1:
                d = em.solve_sys((0,) * inst.n, districts((0,) * inst.n), "D")
                if d.feasible:
                    cands.append({"design": d, "k": 1, "provenance": "k=1"})
                break
            r = e_search(em, k, "D", seed, cfg, warm=warm, objective="S")
            ledger.append({"k": k, "seed": seed, **{kk: v for kk, v in r["status"].items()
                                                    if kk != "improvements"}})
            for d in r["shortlist"]:
                cands.append({"design": d, "k": k, "provenance": f"S-search k={k} seed {seed}"})
    ranked = _select(vem, cands)
    rec = {"cell_id": cell_id, "posthoc": True, "n_candidates": len(cands), "search": ledger}
    if ranked:
        w = ranked[0]
        ld = _locked("X_joint_S", w["design"], P, {"provenance": w["provenance"], "val_S": w["val_S"],
                                                   "selection": "validation S_sys (post-hoc arm)"})
        ev = evaluate_locked(inst, sets["test"], ld, P)
        met = ev.metrics()
        adir = os.path.join(cdir, "locked", "X_joint_S")
        _jdump(os.path.join(adir, "design.json"), ld.to_json())
        _jdump(os.path.join(adir, "test_metrics.json"), met)
        np.savez_compressed(os.path.join(adir, "scenario_metrics.npz"), **ev.scenario_arrays())
        rec.update({"k": w["k"], "fleet": w["design"].fleet, "val_S": w["val_S"],
                    "test": {k2: met[k2] for k2 in ("S_sys", "J_hat", "provider_total_rate",
                                                     "mean_total_h", "p95_total_h", "fleet", "k",
                                                     "late_dispatch_frac")},
                    "dir": os.path.relpath(adir, out_root)})
    rec["runtime_s"] = time.perf_counter() - t0
    _jdump(out_p, rec)
    log(f"posthoc {cell_id} done in {rec['runtime_s']:.0f}s")
    return rec
