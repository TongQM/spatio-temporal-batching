"""One work unit of the internal campaign: (instance, Lambda, k) for every w_r.

Order of work inside a unit, matching plan section 3:

1. scenario sets (design, calibration, validation, test), partition independent;
2. workload reference P^W_k at the primary anchor and its sensitivity anchors;
3. per w_r, Track M: A = O_C, D = O_D (three seeds each, D warm-started from the
   restricted designs), B from A, R_C and R_D on the reference, U for k = 1;
4. per w_r, Track E: O_C, O_D, O_Q searches (warm-started from the reference and
   the same seed's M designs; O_D also from O_C), R_Q/R_C/R_D and U_Q/U_C exact;
5. validation selection of E shortlists (per seed and pooled);
6. locked test evaluation of every arm, plus calibrated M fleets (note B2).

Nothing here chooses a design using test scenarios.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.campaign import EVALUATOR_VERSION, MODEL_VERSION
from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.model import MModel, Params
from lib.campaign.operational import EDesign, EModel, TableStore, rank_tol
from lib.campaign.partition import (canonical, districts, enumerate_connected_partitions)
from lib.campaign.reference import WorkloadObjective
from lib.campaign.scenarios import make_scenarios
from lib.campaign.search import budgeted_search

TIE = 1e-9


@dataclass
class Config:
    horizon_h: float = 6.0
    design_ns: str = "design"
    cal_ns: str = "calibration"
    val_ns: str = "validation"
    test_ns: str = "test"
    n_design: int = 20
    n_cal: int = 20
    n_val: int = 20
    n_test: int = 50
    seeds: Tuple[int, ...] = (11, 29, 47)
    max_restarts: int = 100
    time_cap: float = 300.0
    keep_top: int = 5
    anchors: Tuple[float, ...] = (60.0, 30.0, 120.0)
    ref_seed: int = 11
    ell: float = 4.0
    Q: int = 12
    eps: float = 0.05
    speed: float = 30.0
    fleet_cap: int = 12
    vmax: int = 12
    menu_min: Tuple[float, ...] = tuple(float(x) for x in range(1, 181))
    calibrate_M: bool = True
    save_records: bool = True
    tracks: Tuple[str, ...] = ("M", "E", "S")
    exact_max_blocks: int = 12

    def params(self, Lambda, wr) -> Params:
        return Params(Lambda=float(Lambda), wr=float(wr), ell=self.ell, Q=self.Q,
                      eps=self.eps, speed=self.speed, fleet_cap=self.fleet_cap,
                      vmax=self.vmax, menu_min=tuple(self.menu_min))

    def to_json(self):
        d = asdict(self)
        d["menu_min"] = [self.menu_min[0], self.menu_min[-1], len(self.menu_min)]
        return d


def _jdump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=_default)
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(type(o))


def _rank_key(score, fleet, labels, k=None):
    return (round(float(score), 9), int(fleet), 0 if k is None else int(k), tuple(labels))


# --------------------------------------------------------------------------
# Reference partition
# --------------------------------------------------------------------------

def build_reference(inst, Lambda, k, anchor, cfg: Config, ref_dir: str) -> Dict:
    path = os.path.join(ref_dir, f"{inst.name}__{inst.geometry_hash()}__L{Lambda:g}"
                                  f"__k{k}__a{anchor:g}__s{cfg.ref_seed}_r{cfg.max_restarts}"
                                  f"_t{cfg.time_cap:g}.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    W = WorkloadObjective(inst, Lambda, anchor)
    t0 = time.perf_counter()
    if k == 1:
        lab = (0,) * inst.n
        status = {"method": "trivial"}
    elif inst.n <= cfg.exact_max_blocks:
        parts = enumerate_connected_partitions(inst.n, inst.neighbors, k)
        lab = min(parts, key=lambda p: (round(W(districts(p)), 12), p))
        status = {"method": "exact_enumeration", "n_partitions": len(parts)}
    else:
        res = budgeted_search(lambda p: (W(districts(p)), None), inst.n, inst.neighbors, k,
                              np.random.default_rng(cfg.ref_seed), max_restarts=cfg.max_restarts,
                              time_cap=cfg.time_cap)
        lab = res.best.labels
        status = {"method": "budgeted_search", "seed": cfg.ref_seed, "status": res.status,
                  "restarts": res.n_restarts, "evals": res.n_evals, "runtime_s": res.runtime_s}
    out = {"labels": list(canonical(lab)), "W": W(districts(lab)),
           "district_W": [W.district(d) for d in districts(lab)],
           "anchor_min": anchor, "Lambda": Lambda, "k": k, "instance": inst.name,
           "geometry_hash": inst.geometry_hash(), "runtime_s": time.perf_counter() - t0,
           **status}
    _jdump(path, out)
    return out


# --------------------------------------------------------------------------
# Track M
# --------------------------------------------------------------------------

def m_locked(arm, labels, sched, P: Params, meta=None) -> LockedDesign:
    return LockedDesign(arm=arm, track="M", policy=sched.policy, labels=tuple(labels),
                        c_h=[float(P.menu_h[i]) for i in sched.c_idx], V=list(sched.V),
                        meta=dict(meta or {}, M_objective=sched.J,
                                  district_h=list(sched.h)))


def m_search(inst, P, k, policy, seed, cfg: Config, warm=()):
    m = MModel(inst, P)

    def f(lab):
        s = m.schedule(districts(lab), policy)
        return s.J, s
    if k == 1:
        lab = (0,) * inst.n
        s = m.schedule(districts(lab), policy)
        return {"labels": lab, "sched": s, "status": {"status": "trivial"}, "history": []}
    res = budgeted_search(f, inst.n, inst.neighbors, k, np.random.default_rng(seed),
                          warm_starts=warm, max_restarts=cfg.max_restarts,
                          time_cap=cfg.time_cap)
    st = {"status": res.status, "restarts": res.n_restarts, "evals": res.n_evals,
          "unique": res.n_unique, "cache_hits": res.cache_hits, "runtime_s": res.runtime_s,
          "improvements": res.improvements}
    if res.best is None:
        return {"labels": None, "sched": None, "status": st, "history": res.history}
    return {"labels": res.best.labels, "sched": res.best.info, "status": st,
            "history": res.history}


def m_exact(inst, P, k, policy):
    """Exhaustive optimum for tiny instances (the 3x3 benchmark)."""
    m = MModel(inst, P)
    best = None
    for p in enumerate_connected_partitions(inst.n, inst.neighbors, k):
        s = m.schedule(districts(p), policy)
        if s.feasible and (best is None or _rank_key(s.J, s.fleet, p) < _rank_key(best[1].J, best[1].fleet, best[0])):
            best = (p, s)
    return best


def calibrate(inst, sset, design: LockedDesign, P: Params) -> LockedDesign:
    """Fleet from realised trips on independent calibration draws, then frozen."""
    from lib.campaign.sim import DistrictData
    V, flags = [], []
    for d, c in zip(districts(design.labels), design.c_h):
        dd = DistrictData(sset, d, inst.n, inst.depot_km, P.speed, P.Q)
        tr = dd.recurring(float(c))
        if tr.b_hours.size == 0:
            v = 1
        else:
            qh = float(np.quantile(tr.b_hours, 1.0 - P.eps))
            v = max(1, int(np.ceil(qh / float(c) - 1e-12)))
        if v > P.vmax:
            flags.append(f"district needs {v} > vmax {P.vmax}")
            v = P.vmax
        V.append(v)
    if sum(V) > P.fleet_cap:
        flags.append(f"total {sum(V)} exceeds fleet cap {P.fleet_cap}")
    return LockedDesign(arm=design.arm + "+cal", track="M", policy=design.policy,
                        labels=design.labels, c_h=list(design.c_h), V=V,
                        meta=dict(design.meta, calibrated_from=design.V,
                                  calibration_flags=flags, calibration_set=sset.digest))


# --------------------------------------------------------------------------
# Track E
# --------------------------------------------------------------------------

def e_locked(arm, d: EDesign, P: Params, meta=None, track="E") -> LockedDesign:
    return LockedDesign(arm=arm, track=track, policy=d.policy, labels=tuple(d.labels),
                        c_h=[None if ci < 0 else float(P.menu_h[ci]) for ci in d.c_idx],
                        V=list(d.V), batch=P.Q if d.policy == "Q" else None,
                        meta=dict(meta or {}, design_J_hat=d.J_hat, design_S_sys=d.S_sys))


def e_search(em: EModel, k, policy, seed, cfg: Config, warm=(), objective="J"):
    # a fresh table cache per (arm, seed): table construction is charged to the
    # search that uses it (plan section 3, search protocol step 5)
    em = EModel(em.inst, em.sset, em.P, batch=em.batch, timeout_h=em.timeout_h,
                store=TableStore())

    def f(lab):
        if objective == "S":
            d = em.solve_sys(lab, districts(lab), policy)
            return (d.S_sys if d.feasible else np.inf), d
        d, _ = em.solve(lab, districts(lab), policy)
        return (d.J_hat if d.feasible else np.inf), d
    res = budgeted_search(f, em.inst.n, em.inst.neighbors, k, np.random.default_rng(seed),
                          warm_starts=warm, max_restarts=cfg.max_restarts,
                          time_cap=cfg.time_cap, keep_top=cfg.keep_top)
    st = {"status": res.status, "restarts": res.n_restarts, "evals": res.n_evals,
          "unique": res.n_unique, "cache_hits": res.cache_hits, "runtime_s": res.runtime_s,
          "improvements": res.improvements}
    return {"shortlist": [c.info for c in res.top], "status": st, "history": res.history}


def validate_select(val_em: EModel, cands: Sequence[Tuple[EDesign, str]], objective="J"):
    """Score candidates on validation once; return ranked list with provenance."""
    rows = []
    seen = set()
    for d, prov in cands:
        key = d.key()
        if key in seen:
            continue
        seen.add(key)
        v = (val_em.score_design_sys(d, districts(d.labels)) if objective == "S"
             else val_em.score_design(d, districts(d.labels)))
        rows.append({"design": d, "provenance": prov, "val_J_hat": v})
    rows = [r for r in rows if np.isfinite(r["val_J_hat"])]
    return rank_tol(rows, lambda r: r["val_J_hat"],
                    lambda r: (r["design"].fleet, len(r["design"].V), tuple(r["design"].labels)))


# --------------------------------------------------------------------------
# The unit
# --------------------------------------------------------------------------

def run_unit(inst, Lambda: float, k: int, wrs: Sequence[float], cfg: Config,
             out_root: str, log=print, seeds: Optional[Sequence[int]] = None,
             phase: str = "all") -> Dict:
    """phase "search": only the searches for ``seeds`` (cached); "all": finish the cell."""
    seeds = tuple(cfg.seeds if seeds is None else seeds)
    t_unit = time.perf_counter()
    H = cfg.horizon_h
    sets = {"design": make_scenarios(inst, cfg.design_ns, Lambda, H, cfg.n_design),
            "calibration": make_scenarios(inst, cfg.cal_ns, Lambda, H, cfg.n_cal),
            "validation": make_scenarios(inst, cfg.val_ns, Lambda, H, cfg.n_val),
            "test": make_scenarios(inst, cfg.test_ns, Lambda, H, cfg.n_test)}
    set_info = {n: {"namespace": s.namespace, "seed": s.seed, "n_scen": s.n_scen,
                    "n_pax": s.n_pax, "digest": s.digest} for n, s in sets.items()}
    refs = {a: build_reference(inst, Lambda, k, a, cfg, os.path.join(out_root, "references"))
            for a in cfg.anchors}
    ref_lab = tuple(refs[cfg.anchors[0]]["labels"])
    stores = {n: TableStore() for n in ("design", "validation")}
    summary = {"cells": []}
    for wr in wrs:
        P = cfg.params(Lambda, wr)
        cell_id = f"{inst.name}__L{Lambda:g}__wr{wr:g}__k{k}"
        cdir = os.path.join(out_root, "cells", cell_id)
        _claim_cell(cdir, cell_fingerprint(inst, Lambda, wr, k, cfg, sets))
        if os.path.exists(os.path.join(cdir, "status.json")):
            log(f"skip {cell_id} (done)")
            summary["cells"].append(cell_id)
            continue
        t_cell = time.perf_counter()
        locked: Dict[str, LockedDesign] = {}
        record: Dict = {"cell_id": cell_id, "instance": inst.describe(), "Lambda": Lambda,
                        "wr": wr, "k": k, "params": P.asdict(), "config": cfg.to_json(),
                        "scenario_sets": set_info, "reference": refs,
                        "evaluator_version": EVALUATOR_VERSION,
                        "model_version": MODEL_VERSION, "M": {}, "E": {}}
        m = MModel(inst, P)
        # ---------------- Track M ----------------
        per_seed_M = {}
        if "M" in cfg.tracks:
            for pol_arm, pol in (("A", "C"), ("D", "D")):
                per_seed_M[pol_arm] = {}
            for seed in seeds:
                a = _cached(cdir, "M", seed, "A",
                            lambda: m_search(inst, P, k, "C", seed, cfg, warm=[ref_lab]))
                warm_d = [ref_lab] + ([a["labels"]] if a["labels"] is not None else [])
                d = _cached(cdir, "M", seed, "D",
                            lambda: m_search(inst, P, k, "D", seed, cfg, warm=warm_d))
                per_seed_M["A"][seed] = a
                per_seed_M["D"][seed] = d
            if phase == "search":
                pass
            def pooled(arm):
                c = [(r["sched"].J, r["sched"].fleet, r["labels"], s, r)
                     for s, r in per_seed_M[arm].items() if r["labels"] is not None]
                if not c:
                    return None
                return rank_tol(c, lambda x: x[0], lambda x: (x[1], tuple(x[2])))[0]
            M = {}
            for arm in ("A", "D"):
                best = pooled(arm)
                M[arm] = None if best is None else {
                    "labels": list(best[2]), "J": best[0], "fleet": best[1], "seed": best[3],
                    "per_seed": {s: (None if r["labels"] is None else
                                     {"J": r["sched"].J, "labels": list(r["labels"]),
                                      "status": r["status"]})
                                 for s, r in per_seed_M[arm].items()}}
                if best is not None:
                    locked[arm] = m_locked(arm, best[2], best[4]["sched"], P,
                                           {"seed": best[3], "selection": "M objective, pooled seeds"})
            if M["A"] is not None:
                a_lab = tuple(M["A"]["labels"])
                sb = m.schedule(districts(a_lab), "D")
                locked["B"] = m_locked("B", a_lab, sb, P, {"from": "A"})
                M["B"] = {"labels": list(a_lab), "J": sb.J, "fleet": sb.fleet}
                M["B_per_seed"] = {}
                for s, r in per_seed_M["A"].items():
                    if r["labels"] is not None:
                        M["B_per_seed"][s] = m.schedule(districts(r["labels"]), "D").J
            if M["D"] is not None:
                e_c = m.schedule(districts(M["D"]["labels"]), "C")
                M["E_of_D"] = {"J": e_c.J if e_c.feasible else None,
                               "search_error_flag": bool(e_c.feasible and M["A"] is not None
                                                         and e_c.J < M["A"]["J"] - TIE)}
            for anchor, ref in refs.items():
                lab = tuple(ref["labels"])
                for pol, arm in (("C", "RC_M"), ("D", "RD_M")):
                    s = m.schedule(districts(lab), pol)
                    name = arm if anchor == cfg.anchors[0] else f"{arm}@a{anchor:g}"
                    M[name] = {"J": s.J if s.feasible else None, "fleet": s.fleet if s.feasible else None,
                               "reason": s.reason}
                    if s.feasible:
                        locked[name] = m_locked(name, lab, s, P, {"reference_anchor": anchor})
            if inst.n <= cfg.exact_max_blocks and k > 1:
                ex = {}
                for pol, arm in (("C", "A"), ("D", "D")):
                    b = m_exact(inst, P, k, pol)
                    ex[arm] = None if b is None else {"J": b[1].J, "labels": list(b[0])}
                M["exact"] = ex
            record["M"] = M
            if cfg.calibrate_M:
                for arm in list(locked):
                    if locked[arm].track == "M":
                        locked[arm + "+cal"] = calibrate(inst, sets["calibration"], locked[arm], P)
        # ---------------- Track E ----------------
        if "E" in cfg.tracks:
            em = EModel(inst, sets["design"], P, store=stores["design"])
            vem = EModel(inst, sets["validation"], P, store=stores["validation"])
            E = {}
            fixed = []
            if k == 1:
                fixed = [("UQ", "Q"), ("UC_E", "C")]
                lab1 = (0,) * inst.n
                for arm, pol in fixed:
                    best, alts = em.solve(lab1, districts(lab1), pol, n_alt=cfg.keep_top - 1)
                    E[arm] = _select_and_lock(arm, [(x, "exact fixed partition") for x in [best] + alts]
                                              if best.feasible else [], vem, P, locked, per_seed=None)
            else:
                fixed_designs = {}
                for arm, pol in (("RQ", "Q"), ("RC_E", "C"), ("RD_E", "D")):
                    best, alts = em.solve(ref_lab, districts(ref_lab), pol, n_alt=cfg.keep_top - 1)
                    fixed_designs[arm] = [best] + alts if best.feasible else []
                    E[arm] = _select_and_lock(arm, [(x, "exact fixed partition") for x in [best] + alts]
                                              if best.feasible else [], vem, P, locked, per_seed=None)
                # predeclared anchor sensitivities of the reference (30 and 120 min)
                for anchor in cfg.anchors[1:]:
                    lab_a = tuple(refs[anchor]["labels"])
                    for arm, pol in (("RC_E", "C"), ("RD_E", "D")):
                        name = f"{arm}@a{anchor:g}"
                        best, alts = em.solve(lab_a, districts(lab_a), pol, n_alt=cfg.keep_top - 1)
                        E[name] = _select_and_lock(name, [(x, "exact fixed partition") for x in [best] + alts]
                                                   if best.feasible else [], vem, P, locked)
                searches = {"OC_E": {}, "OD_E": {}, "OQ": {}}
                for seed in seeds:
                    mw = [ref_lab]
                    for arm in ("A", "D"):
                        r = per_seed_M.get(arm, {}).get(seed)
                        if r is not None and r["labels"] is not None:
                            mw.append(tuple(r["labels"]))
                    oc = _cached(cdir, "E", seed, "OC_E",
                                 lambda: e_search(em, k, "C", seed, cfg, warm=mw))
                    oc_labs = [d.labels for d in oc["shortlist"][:1]]
                    od = _cached(cdir, "E", seed, "OD_E",
                                 lambda: e_search(em, k, "D", seed, cfg, warm=mw + oc_labs))
                    oq = _cached(cdir, "E", seed, "OQ",
                                 lambda: e_search(em, k, "Q", seed, cfg, warm=mw))
                    for arm, r in (("OC_E", oc), ("OD_E", od), ("OQ", oq)):
                        searches[arm][seed] = r
                if phase == "search":
                    searches = None
                # restricted candidates for nesting, flagged: every OC shortlist entry
                # is a D design, and the reference designs belong to their O classes
                restricted = {"OC_E": "RC_E", "OQ": "RQ", "OD_E": "RD_E"}
                pooled_lists = {}
                for arm in (("OC_E", "OD_E", "OQ") if searches is not None else ()):
                    per_seed = {}
                    pooled_c = []
                    for seed, r in searches[arm].items():
                        c = [(d, f"search seed {seed}") for d in r["shortlist"]]
                        if arm == "OD_E":
                            for d in searches["OC_E"][seed]["shortlist"]:
                                dd = EDesign(d.labels, "D", d.c_idx, d.V, d.district_scores,
                                             d.J_hat, d.feasible)
                                c.append((dd, f"restricted: OC_E seed {seed}"))
                        for src in (restricted[arm],):
                            for d in fixed_designs.get(src, []):
                                c.append((EDesign(d.labels, "D" if arm == "OD_E" else d.policy,
                                                  d.c_idx, d.V, d.district_scores, d.J_hat,
                                                  d.feasible), f"restricted: {src}"))
                        if arm == "OD_E":       # all of OC's candidates, RC included
                            c += [(EDesign(d.labels, "D", d.c_idx, d.V, d.district_scores, d.J_hat,
                                           d.feasible), "restricted: " + pv)
                                  for d, pv in pooled_lists.get("OC_E", [])]
                        per_seed[seed] = c
                        pooled_c += c
                    pooled_lists[arm] = pooled_c
                    E[arm] = _select_and_lock(arm, pooled_c, vem, P, locked, per_seed=per_seed,
                                              search_status={s: r["status"] for s, r in searches[arm].items()})
            record["E"] = E
        # ---------------- Track S (labelled sensitivity) ----------------
        if "S" in cfg.tracks:
            em = EModel(inst, sets["design"], P, store=stores["design"])
            vem = EModel(inst, sets["validation"], P, store=stores["validation"])
            S = {}
            if k == 1:
                lab1 = (0,) * inst.n
                for arm, pol in (("UQ_S", "Q"), ("UC_S", "C")):
                    d = em.solve_sys(lab1, districts(lab1), pol)
                    S[arm] = _select_and_lock(arm, [(d, "exact fixed partition")] if d.feasible else [],
                                              vem, P, locked, objective="S")
            else:
                fixed_S = {}
                for arm, pol in (("RQ_S", "Q"), ("RC_S", "C"), ("RD_S", "D")):
                    d = em.solve_sys(ref_lab, districts(ref_lab), pol)
                    fixed_S[arm] = [d] if d.feasible else []
                    S[arm] = _select_and_lock(arm, [(d, "exact fixed partition")] if d.feasible else [],
                                              vem, P, locked, objective="S")
                for anchor in cfg.anchors[1:]:
                    lab_a = tuple(refs[anchor]["labels"])
                    for arm, pol in (("RC_S", "C"), ("RD_S", "D")):
                        name = f"{arm}@a{anchor:g}"
                        d = em.solve_sys(lab_a, districts(lab_a), pol)
                        S[name] = _select_and_lock(name, [(d, "exact fixed partition")] if d.feasible else [],
                                                   vem, P, locked, objective="S")
                searches = {"OC_S": {}, "OD_S": {}, "OQ_S": {}}
                for seed in seeds:
                    mw = [ref_lab]
                    for arm in ("A", "D"):
                        r = per_seed_M.get(arm, {}).get(seed)
                        if r is not None and r["labels"] is not None:
                            mw.append(tuple(r["labels"]))
                    oc = _cached(cdir, "S", seed, "OC_S",
                                 lambda: e_search(em, k, "C", seed, cfg, warm=mw, objective="S"))
                    od = _cached(cdir, "S", seed, "OD_S",
                                 lambda: e_search(em, k, "D", seed, cfg,
                                                  warm=mw + [d.labels for d in oc["shortlist"][:1]],
                                                  objective="S"))
                    oq = _cached(cdir, "S", seed, "OQ_S",
                                 lambda: e_search(em, k, "Q", seed, cfg, warm=mw, objective="S"))
                    for arm, r in (("OC_S", oc), ("OD_S", od), ("OQ_S", oq)):
                        searches[arm][seed] = r
                src_of = {"OC_S": "RC_S", "OD_S": "RD_S", "OQ_S": "RQ_S"}
                pooled_S = {}
                for arm in (("OC_S", "OD_S", "OQ_S") if phase != "search" else ()):
                    per_seed, pooled_c = {}, []
                    for seed, r in searches[arm].items():
                        c = [(d, f"search seed {seed}") for d in r["shortlist"]]
                        if arm == "OD_S":
                            for d in searches["OC_S"][seed]["shortlist"]:
                                c.append((EDesign(d.labels, "D", d.c_idx, d.V, d.district_scores,
                                                  d.J_hat, d.feasible, S_sys=d.S_sys, objective="S"),
                                          f"restricted: OC_S seed {seed}"))
                        for d in fixed_S.get(src_of[arm], []):
                            c.append((EDesign(d.labels, "D" if arm == "OD_S" else d.policy, d.c_idx,
                                              d.V, d.district_scores, d.J_hat, d.feasible,
                                              S_sys=d.S_sys, objective="S"),
                                      f"restricted: {src_of[arm]}"))
                        if arm == "OD_S":
                            c += [(EDesign(d.labels, "D", d.c_idx, d.V, d.district_scores, d.J_hat,
                                           d.feasible, S_sys=d.S_sys, objective="S"), "restricted: " + pv)
                                  for d, pv in pooled_S.get("OC_S", [])]
                        per_seed[seed] = c
                        pooled_c += c
                    pooled_S[arm] = pooled_c
                    S[arm] = _select_and_lock(arm, pooled_c, vem, P, locked, per_seed=per_seed,
                                              search_status={s2: r["status"] for s2, r in searches[arm].items()},
                                              objective="S")
            record["S"] = S
        if phase == "search":
            log(f"searched {cell_id} seeds {list(seeds)}")
            continue
        # ---------------- test evaluation ----------------
        tests, design_scores = {}, {}
        for arm, ld in locked.items():
            # design-set score: the reference value that practical margins are
            # converted from (plan section 5); never a test quantity
            dm = evaluate_locked(inst, sets["design"], ld, P).metrics()
            design_scores[arm] = {"J_hat": dm["J_hat"], "S_sys": dm["S_sys"],
                                  "mean_total_h": dm["mean_total_h"],
                                  "provider_total_rate": dm["provider_total_rate"],
                                  "p95_total_h": dm["p95_total_h"]}
            ev = evaluate_locked(inst, sets["test"], ld, P)
            met = ev.metrics()
            adir = os.path.join(cdir, ld.track, "locked", arm)
            _jdump(os.path.join(adir, "design.json"), ld.to_json())
            _jdump(os.path.join(adir, "test_metrics.json"), met)
            primary = "@seed" not in arm and "@a" not in arm
            if cfg.save_records and primary:
                ev.save(adir)
            else:
                np.savez_compressed(os.path.join(adir, "scenario_metrics.npz"), **ev.scenario_arrays())
            tests[arm] = {k2: met[k2] for k2 in ("J_hat", "S_sys", "provider_total_rate",
                                                  "mean_total_h", "fleet", "k", "p95_total_h",
                                                  "late_dispatch_frac", "insufficient")}
        record["test"] = tests
        record["design_set_scores"] = design_scores
        record["burden"] = {arm: burden(inst, P, ld.labels, ld.c_h, ld.V) for arm, ld in locked.items()
                            if arm in ("A", "B", "D", "RC_M", "RD_M", "OC_E", "OD_E", "OQ",
                                       "RC_E", "RD_E", "RQ", "OC_S", "OD_S", "OQ_S")}
        if k == 1:
            record["aliases"] = {"note": "k = 1: A, B and D (and RC_M, RD_M) are one design; "
                                         "U_D = U_C. Count them once.",
                                 "U_M": "A", "U_D_E": "UC_E", "U_D_S": "UC_S"}
        record["admissible_k"] = [k]
        record["fingerprint"] = cell_fingerprint(inst, Lambda, wr, k, cfg, sets)
        record["code"] = code_state()
        record["runtime_s"] = time.perf_counter() - t_cell
        _jdump(os.path.join(cdir, "cell.json"), record)
        _jdump(os.path.join(cdir, "status.json"), {"status": "complete",
                                                    "runtime_s": record["runtime_s"],
                                                    "arms": sorted(locked)})
        log(f"done {cell_id} in {record['runtime_s']:.0f}s; arms {sorted(locked)}")
        summary["cells"].append(cell_id)
    summary["runtime_s"] = time.perf_counter() - t_unit
    return summary


def _cached(cdir, track, seed, arm, fn):
    """Search results are cached on disk so per-seed tasks can run in parallel."""
    path = os.path.join(cdir, "_search", f"{track}_{seed}_{arm}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    r = fn()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(r, fh)
    os.replace(tmp, path)
    _write_history(cdir, track, seed, arm, r)
    return r


_CODE_STATE = None


def code_state() -> Dict:
    """Revision plus a hash of the campaign sources as this process loaded them."""
    global _CODE_STATE
    if _CODE_STATE is None:
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        h = hashlib.sha256()
        for f in sorted(os.listdir(here)):
            if f.endswith(".py"):
                with open(os.path.join(here, f), "rb") as fh:
                    h.update(f.encode() + fh.read())
        try:
            rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here,
                                          stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            rev = ""
        _CODE_STATE = {"revision": rev, "campaign_sources_sha256": h.hexdigest()[:16]}
    return _CODE_STATE


class FingerprintMismatch(RuntimeError):
    pass


def cell_fingerprint(inst, Lambda, wr, k, cfg: "Config", sets) -> str:
    """Everything a cell's cached searches and results depend on."""
    blob = json.dumps({"instance": inst.geometry_hash(), "name": inst.name, "Lambda": Lambda,
                       "wr": wr, "k": k, "config": cfg.to_json(),
                       "menu": list(cfg.menu_min),
                       "sets": {n: s.digest for n, s in sets.items()},
                       "evaluator": EVALUATOR_VERSION, "model": MODEL_VERSION},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


def _claim_cell(cdir, fp):
    """Refuse to reuse a cell directory built under a different configuration."""
    path = os.path.join(cdir, "fingerprint.txt")
    if os.path.exists(path):
        with open(path) as fh:
            old = fh.read().strip()
        if old != fp:
            raise FingerprintMismatch(
                f"{cdir} was built with fingerprint {old}, this run is {fp}: scenario sets, "
                f"budget or version differ. Use a new --campaign instead of mixing results.")
        return
    os.makedirs(cdir, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        fh.write(fp)
    os.replace(tmp, path)


def burden(inst, P, labels, c_h, V) -> List[Dict]:
    """Per-district physical burdens behind a headway (plan section 3, point 1)."""
    from lib.campaign.model import district_moments
    out = []
    for d, c, v in zip(districts(labels), c_h, V):
        mom = district_moments(inst, d)
        out.append({"blocks": list(d), "mass": mom.mass,
                    "route_growth_alpha": P.beta * np.sqrt(P.Lambda) * mom.sqrt_int,
                    "access_K_km": mom.K, "odd_F": mom.F,
                    "headway_min": None if c is None else 60.0 * c, "fleet": int(v)})
    return out


def _write_history(cdir, track, seed, arm, r):
    path = os.path.join(cdir, track, str(seed), arm, "search_history.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        for h in r.get("history", []):
            fh.write(json.dumps(h, default=_default) + "\n")
    _jdump(os.path.join(os.path.dirname(path), "status.json"), r.get("status", {}))


def _select_and_lock(arm, cands, vem, P, locked, per_seed=None, search_status=None,
                     objective="J"):
    track = "S" if objective == "S" else "E"
    out = {"search_status": search_status, "objective": objective}
    if not cands:
        st = [v.get("status") for v in (search_status or {}).values()]
        out["status"] = ("no incumbent (search budget exhausted)" if st and
                         all(x in ("time_cap", "no_incumbent") for x in st)
                         else "no feasible design")
        return out
    ranked = validate_select(vem, cands, objective)
    if not ranked:
        out["status"] = "no candidate with a defined validation score"
        return out
    win = ranked[0]
    locked[arm] = e_locked(arm, win["design"], P, {"provenance": win["provenance"],
                                                   "val_score": win["val_J_hat"],
                                                   "selection": f"validation {objective}, pooled"},
                           track=track)
    out.update({"status": "selected", "val_J_hat": win["val_J_hat"],
                "design_J_hat": win["design"].J_hat, "provenance": win["provenance"],
                "shortlist": [{"val_J_hat": r["val_J_hat"], "design_J_hat": r["design"].J_hat,
                               "fleet": r["design"].fleet, "provenance": r["provenance"],
                               "labels": list(r["design"].labels), "V": r["design"].V,
                               "c_idx": r["design"].c_idx} for r in ranked]})
    if per_seed:
        out["per_seed"] = {}
        for seed, c in per_seed.items():
            rs = validate_select(vem, c, objective)
            if rs:
                w = rs[0]
                locked[f"{arm}@seed{seed}"] = e_locked(f"{arm}@seed{seed}", w["design"], P,
                                                       {"provenance": w["provenance"],
                                                        "val_score": w["val_J_hat"],
                                                        "selection": f"validation {objective}, seed {seed}"},
                                                       track=track)
                out["per_seed"][seed] = {"val_J_hat": w["val_J_hat"], "design_J_hat": w["design"].J_hat}
    return out
