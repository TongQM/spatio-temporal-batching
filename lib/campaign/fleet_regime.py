"""Fleet-regime campaign (plan fleet_regime_v1, experiment-design-fleet-regime.md).

One design, many fleets.  Every design (districts, headways or the count rule)
is optimised once WITHOUT a fleet decision and without a fleet price; the same
design is then simulated with each total fleet F of a fixed grid.  Nothing is
resized after optimisation, and every reported number is simulated on test
scenarios.

Track M, the paper's model at l = 0 and nominal demand:
    J(P, c) = max_i h_i(c_i),  h_i from lib.campaign.model.h_curve (BHH),
    capacity filter Lambda * mass_i * c_i <= lambda_bar(Q, eps) kept,
    return-time constraint dropped (the fleet is not a design decision).

Track E, the simulation-designed benchmark:
    J_hat(P, c) = max_i { km_i per hour + w_r * mean trip time_i }
on design scenarios simulated with an unlimited fleet (every departure leaves
at its nominal time), no planning filter.

Splitting F across districts (part of the design, fixed before testing):
every district gets one vehicle and each further vehicle goes to the district
with the highest design-day workload per vehicle (D'Hondt), ties to the lower
district index.  Workload = busy vehicle-hours per hour with an unlimited fleet.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.campaign.cells import _jdump, build_reference
from lib.campaign.evaluate import DesignEval, LockedDesign
from lib.campaign.model import Params, district_moments, h_curve, lambda_bar
from lib.campaign.operational import LRU, rank_tol
from lib.campaign.partition import canonical, districts
from lib.campaign.scenarios import make_scenarios
from lib.campaign.search import budgeted_search
from lib.campaign.sim import DistrictData

FLEET_GRID = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24)
UNLIMITED = "unlimited"
LATE_OK = 0.05
VERSION = "fleet_regime_v2"
E_ARMS = ("OC_E", "OD_E", "OQ", "RC_E", "RD_E", "RQ")


@dataclass
class FRConfig:
    horizon_h: float = 6.0
    design_ns: str = "design"
    val_ns: str = "validation"
    test_ns: str = "test"
    n_design: int = 20
    n_val: int = 20
    n_test: int = 400
    seeds: Tuple[int, ...] = (11, 29, 47)
    max_restarts: int = 100
    time_cap: float = 300.0
    keep_top: int = 5
    anchor: float = 60.0
    ref_seed: int = 11
    exact_max_blocks: int = 12
    Q: int = 12
    eps: float = 0.05
    speed: float = 30.0
    menu_min: Tuple[float, ...] = tuple(float(x) for x in range(1, 181))
    fleet_grid: Tuple[int, ...] = FLEET_GRID
    reuse_E: str = ""            # campaign root whose Track E designs and test results are reused

    def params(self, Lambda, wr) -> Params:
        # l = 0: no fleet price anywhere; fleet domain unused by this campaign
        return Params(Lambda=float(Lambda), wr=float(wr), ell=0.0, Q=self.Q, eps=self.eps,
                      speed=self.speed, fleet_cap=10 ** 6, vmax=10 ** 6,
                      menu_min=tuple(self.menu_min))

    def to_json(self):
        d = asdict(self)
        d["menu_min"] = [self.menu_min[0], self.menu_min[-1], len(self.menu_min)]
        return d


# --------------------------------------------------------------------------
# Fleet split rule and unlimited-fleet runs
# --------------------------------------------------------------------------

def allocate(F: int, work: Sequence[float]) -> Optional[List[int]]:
    """D'Hondt split of F vehicles by workload; one vehicle minimum per district."""
    k = len(work)
    if F < k:
        return None
    V = [1] * k
    w = [max(float(x), 0.0) for x in work]
    for _ in range(F - k):
        j = max(range(k), key=lambda i: (w[i] / V[i], -i))
        V[j] += 1
    return V


def concurrency(tr) -> int:
    """Largest number of trips of one scenario on the road at once (>= 1).

    With this many vehicles no departure is ever late, so it simulates an
    unlimited fleet exactly.
    """
    if tr.b_scen.size == 0:
        return 1
    best = 1
    for s in np.unique(tr.b_scen):
        m = tr.b_scen == s
        st = np.sort(tr.b_nom[m])
        en = np.sort(tr.b_nom[m] + tr.b_hours[m])
        # trips started at or before each start, minus trips back by then
        busy = np.arange(1, st.size + 1) - np.searchsorted(en, st, side="right")
        best = max(best, int(busy.max()))
    return best


# --------------------------------------------------------------------------
# Track M: closed-form model at l = 0
# --------------------------------------------------------------------------

class MFree:
    def __init__(self, inst, P: Params):
        self.inst, self.P = inst, P
        self.lam_cap = float(lambda_bar(np.array([float(P.Q)]), P.eps)[0])
        self._c = LRU(20000)

    def curve(self, members):
        key = tuple(sorted(int(m) for m in members))
        hit = self._c.get(key)
        if hit is None:
            mom = district_moments(self.inst, key)
            h = h_curve(mom, self.P)
            ok = self.P.Lambda * mom.mass * self.P.menu_h <= self.lam_cap * (1 + 1e-12)
            hit = np.where(ok, h, np.inf)
            self._c[key] = hit
        return hit

    def count_term(self, members) -> float:
        """BHH model of full-batch count dispatch (batch b = Q), the analogue of h_i.

        A district with arrival rate lam = Lambda * mass sends lam / b vehicles
        per hour; each runs the line-haul K_i, the ODD charge F_i and a BHH tour
        of b stops, beta * sqrt(b) * integral(sqrt(f)) / sqrt(mass).  The rider
        term follows h_i's worst-off-rider convention: the first rider of a
        batch waits (b - 1) / lam for it to fill, then rides half the
        line-haul plus the full tour.
        """
        key = ("Q",) + tuple(sorted(int(m) for m in members))
        hit = self._c.get(key)
        if hit is None:
            mom = district_moments(self.inst, key[1:])
            b, P = float(self.P.Q), self.P
            lam = P.Lambda * mom.mass
            if lam <= 0:
                hit = np.inf
            else:
                tour = P.beta * np.sqrt(b) * mom.sqrt_int / np.sqrt(mom.mass)
                provider = (lam / b) * (mom.K + mom.F + tour)
                user = mom.K / (2.0 * P.speed) + tour / P.speed + (b - 1.0) / lam
                hit = float(provider + P.wr * user)
            self._c[key] = hit
        return hit

    def schedule(self, dists, policy):
        if policy == "Q":
            v = [self.count_term(d) for d in dists]
            return (float(max(v)), [-1] * len(dists)) if np.isfinite(v).all() else (np.inf, None)
        H = np.vstack([self.curve(d) for d in dists])
        if policy == "C":
            J = H.max(axis=0)
            if not np.isfinite(J).any():
                return np.inf, None
            ci = int(np.argmin(J))
            return float(J[ci]), [ci] * len(dists)
        if not np.isfinite(H).any(axis=1).all():
            return np.inf, None
        c = [int(np.argmin(h)) for h in H]
        return float(max(H[i, ci] for i, ci in enumerate(c))), c


# --------------------------------------------------------------------------
# Track E: simulated scores with an unlimited fleet
# --------------------------------------------------------------------------

@dataclass
class Row:
    cost: np.ndarray        # km (+ODD) per hour, by headway (or one entry for Q)
    t: np.ndarray           # mean trip time, h
    work: np.ndarray        # busy vehicle-hours per hour


class ESim:
    def __init__(self, inst, sset, P: Params):
        self.inst, self.sset, self.P = inst, sset, P
        self.tables = LRU(20000)

    def data(self, members, cache=False):
        return DistrictData(self.sset, members, self.inst.n, self.inst.depot_km,
                            self.P.speed, self.P.Q, cache_trips=cache)

    @staticmethod
    def _row(dd, tr, F, denom):
        N = dd.n_pax
        wait = float((tr.b_nom * tr.b_n).sum() - dd.t.sum())
        return ((float(tr.b_km.sum()) + F * tr.b_km.size) / denom,
                (wait + float(tr.p_ride_h.sum())) / N,
                float(tr.b_hours.sum()) / denom)

    def table(self, members, policy) -> Optional[Row]:
        kind = "Q" if policy == "Q" else "R"
        key = (tuple(sorted(int(m) for m in members)), kind)
        if key in self.tables:
            return self.tables.get(key)
        dd = self.data(key[0])
        if dd.n_pax == 0:
            self.tables[key] = None
            return None
        F = self.inst.odd_cost(key[0])
        denom = self.sset.n_scen * self.sset.horizon_h
        trs = [dd.count(self.P.Q)] if kind == "Q" else [dd.recurring(float(c)) for c in self.P.menu_h]
        rows = np.array([self._row(dd, tr, F, denom) for tr in trs])
        tb = Row(rows[:, 0], rows[:, 1], rows[:, 2])
        self.tables[key] = tb
        return tb

    def schedule(self, dists, policy):
        tbs = [self.table(d, policy) for d in dists]
        if any(t is None for t in tbs):
            return np.inf, None
        S = np.vstack([t.cost + self.P.wr * t.t for t in tbs])
        if policy == "Q":
            return float(S[:, 0].max()), [-1] * len(dists)
        if policy == "C":
            J = S.max(axis=0)
            ci = int(np.argmin(J))
            return float(J[ci]), [ci] * len(dists)
        c = [int(np.argmin(s)) for s in S]
        return float(max(S[i, ci] for i, ci in enumerate(c))), c

    def score(self, labels, c_idx):
        """J_hat of a fixed design on this scenario set, unlimited fleet."""
        vals = []
        denom = self.sset.n_scen * self.sset.horizon_h
        for d, ci in zip(districts(labels), c_idx):
            dd = self.data(d)
            if dd.n_pax == 0:
                return np.nan
            tr = dd.count(self.P.Q) if ci < 0 else dd.recurring(float(self.P.menu_h[ci]))
            cost, t, _ = self._row(dd, tr, self.inst.odd_cost(d), denom)
            vals.append(cost + self.P.wr * t)
        return float(max(vals))

    def workload(self, labels, c_idx):
        denom = self.sset.n_scen * self.sset.horizon_h
        out = []
        for d, ci in zip(districts(labels), c_idx):
            dd = self.data(d)
            tr = dd.count(self.P.Q) if ci < 0 else dd.recurring(float(self.P.menu_h[ci]))
            out.append(float(tr.b_hours.sum()) / denom)
        return out

    def late_share(self, labels, c_idx, V):
        late = disp = 0.0
        for d, ci, v in zip(districts(labels), c_idx, V):
            dd = self.data(d)
            tr = dd.count(self.P.Q) if ci < 0 else dd.recurring(float(self.P.menu_h[ci]))
            r = dd.run(tr, int(v))
            late += float(r.s_late_disp.sum())
            disp += float(r.s_disp.sum())
        return late / disp if disp else 0.0


# --------------------------------------------------------------------------
# Searches
# --------------------------------------------------------------------------

def search(model, inst, k, policy, seed, cfg: FRConfig, warm=()):
    def f(lab):
        J, c = model.schedule(districts(lab), policy)
        return J, c
    if k == 1:
        lab = (0,) * inst.n
        J, c = f(lab)
        return {"best": None if c is None else (J, lab, c), "top": [] if c is None else [(J, lab, c)],
                "status": {"status": "trivial"}}
    res = budgeted_search(f, inst.n, inst.neighbors, k, np.random.default_rng(seed),
                          warm_starts=[w for w in warm if w is not None],
                          max_restarts=cfg.max_restarts, time_cap=cfg.time_cap,
                          keep_top=cfg.keep_top)
    st = {"status": res.status, "restarts": res.n_restarts, "evals": res.n_evals,
          "unique": res.n_unique, "runtime_s": round(res.runtime_s, 2)}
    best = None if res.best is None else (res.best.score, res.best.labels, res.best.info)
    return {"best": best, "top": [(c.score, c.labels, c.info) for c in res.top], "status": st}


def _design(arm, track, policy, labels, c_idx, P, extra=None):
    return {"arm": arm, "track": track, "policy": policy, "labels": list(canonical(labels)),
            "c_idx": [int(c) for c in c_idx],
            "c_min": [None if c < 0 else float(P.menu_min[c]) for c in c_idx],
            **(extra or {})}


def dkey(d):
    return json.dumps([d["policy"], d["labels"], d["c_idx"]])


# --------------------------------------------------------------------------
# Test evaluation of one design at every fleet
# --------------------------------------------------------------------------

KEEP = ("J_hat", "S_sys", "provider_nonfleet_rate", "user_hours_rate", "mean_wait_h",
        "mean_ride_h", "mean_total_h", "p95_wait_h", "p95_total_h", "late_dispatch_frac",
        "mean_dispatch_lateness_h", "deferred_frac", "insufficient", "district_score",
        "district_cost_rate", "district_mean_time_h", "V", "fleet", "k", "n_pax",
        "clearance_h_mean", "utilization")


def evaluate_fleets(inst, sset, d, work, P: Params, grid):
    """Simulate design d on sset at each F in grid (F >= k) and with an unlimited fleet."""
    dists = districts(d["labels"])
    k = len(dists)
    data, trips, F = [], [], []
    for m, ci in zip(dists, d["c_idx"]):
        dd = DistrictData(sset, m, inst.n, inst.depot_km, P.speed, P.Q)
        tr = dd.count(P.Q) if ci < 0 else dd.recurring(float(P.menu_h[ci]))
        data.append(dd)
        trips.append(tr)
        F.append(inst.odd_cost(m))
    plans = [(Fv, allocate(Fv, work)) for Fv in grid if Fv >= k]
    plans.append((UNLIMITED, [concurrency(tr) for tr in trips]))
    out, arrays = {}, {}
    for Fv, V in plans:
        lk = LockedDesign(arm=d["arm"], track=d["track"], policy=d["policy"],
                          labels=tuple(d["labels"]),
                          c_h=[None if c < 0 else float(P.menu_h[c]) for c in d["c_idx"]],
                          V=list(V), batch=P.Q if d["policy"] == "Q" else None)
        runs = [dd.run(tr, int(v)) for dd, tr, v in zip(data, trips, V)]
        ev = DesignEval(lk, runs, data, sset.n_scen, sset.horizon_h, sset.Lambda, P.wr, 0.0, F)
        ev._pid, ev._blk, ev.n_blocks = sset.pid, sset.blk, inst.n
        ev.fleet_cap, ev.vmax = 10 ** 6, 10 ** 6
        m = ev.metrics()
        out[str(Fv)] = {x: m[x] for x in KEEP}
        a = ev.scenario_arrays()
        arrays[str(Fv)] = {x: a[x].astype(np.float32) for x in ("cost", "n", "tot", "wait")}
    return out, arrays


# --------------------------------------------------------------------------
# The unit: (instance, Lambda, k) for every w_r
# --------------------------------------------------------------------------

def run_unit(inst, Lambda: float, k: int, wrs: Sequence[float], cfg: FRConfig,
             out_root: str, log=print) -> Dict:
    H = cfg.horizon_h
    sets = {"design": make_scenarios(inst, cfg.design_ns, Lambda, H, cfg.n_design),
            "validation": make_scenarios(inst, cfg.val_ns, Lambda, H, cfg.n_val),
            "test": make_scenarios(inst, cfg.test_ns, Lambda, H, cfg.n_test)}
    set_info = {n: {"namespace": s.namespace, "seed": s.seed, "n_scen": s.n_scen,
                    "n_pax": s.n_pax, "digest": s.digest} for n, s in sets.items()}
    ref = build_reference(inst, Lambda, k, cfg.anchor, cfg, os.path.join(out_root, "references"))
    ref_lab = tuple(ref["labels"])
    shared_tables = {"design": LRU(20000), "validation": LRU(20000)}
    done = []
    for wr in wrs:
        cell_id = f"{inst.name}__L{Lambda:g}__wr{wr:g}__k{k}"
        cdir = os.path.join(out_root, "cells", cell_id)
        if os.path.exists(os.path.join(cdir, "status.json")):
            log(f"skip {cell_id} (done)")
            done.append(cell_id)
            continue
        t0 = time.perf_counter()
        P = cfg.params(Lambda, wr)
        mm = MFree(inst, P)
        de = ESim(inst, sets["design"], P)
        de.tables = shared_tables["design"]
        ve = ESim(inst, sets["validation"], P)
        ve.tables = shared_tables["validation"]
        designs, searches = {}, {}

        val_rows = {}

        def validate(arm, pol, cands, track, dkey_name):
            """Score every distinct candidate on the validation days (unlimited fleet); keep the best."""
            rows, seen = [], set()
            for lab, c, prov, Jd in cands:
                key = (tuple(lab), tuple(c))
                if key in seen:
                    continue
                seen.add(key)
                v = ve.score(lab, c)
                if np.isfinite(v):
                    rows.append({"labels": lab, "c": c, "prov": prov, "J_design": Jd, "J_val": v})
            ranked = rank_tol(rows, lambda r: r["J_val"], lambda r: tuple(r["labels"]))
            val_rows[arm] = [{"labels": list(r["labels"]), "c_idx": list(r["c"]), "J_val": r["J_val"],
                              dkey_name: r["J_design"], "prov": r["prov"]} for r in ranked]
            if ranked:
                b0 = ranked[0]
                designs[arm] = _design(arm, track, pol, b0["labels"], b0["c"], P,
                                       {dkey_name: b0["J_design"], "J_val": b0["J_val"], "prov": b0["prov"],
                                        "n_candidates": len(rows)})

        # ---------------- Track M: model search -> shortlist -> validation ----------------
        seed_best = {}
        for arm, pol in (("A", "C"), ("D", "D"), ("Q", "Q")):
            cands = []
            for s in cfg.seeds:
                warm = [ref_lab]
                if arm == "D" and ("A", s) in seed_best:
                    warm.append(seed_best[("A", s)])
                r = search(mm, inst, k, pol, s, cfg, warm)
                searches[f"{arm}@{s}"] = r["status"]
                if r["best"] is not None:
                    seed_best[(arm, s)] = tuple(r["best"][1])
                cands += [(lab, c, "seed %d" % s, J) for J, lab, c in r["top"]]
                if k == 1:
                    break
            validate(arm, pol, cands, "M", "J_model")
        if "A" in designs:
            J, c = mm.schedule(districts(designs["A"]["labels"]), "D")
            if c is not None:
                designs["B"] = _design("B", "M", "D", designs["A"]["labels"], c, P,
                                       {"J_model": J, "J_val": ve.score(designs["A"]["labels"], c)})
        for arm, pol in (("R_C", "C"), ("R_D", "D"), ("R_Q", "Q")):
            J, c = mm.schedule(districts(ref_lab), pol)
            if c is not None:
                designs[arm] = _design(arm, "M", pol, ref_lab, c, P, {"J_model": J, "J_val": ve.score(ref_lab, c)})

        # ---------------- Track E (benchmark): reuse an earlier run, or search ----------------
        reused = {}
        old_dir = os.path.join(cfg.reuse_E, "cells", cell_id) if cfg.reuse_E else None
        if old_dir and os.path.exists(os.path.join(old_dir, "status.json")):
            old = json.load(open(os.path.join(old_dir, "cell.json")))
            old_arr = np.load(os.path.join(old_dir, "arrays.npz"))
            for arm in E_ARMS:
                d = old["designs"].get(arm)
                if d is None:
                    continue
                owner = d.get("same_as") or arm
                d = dict(d, same_as=None, reused_from=old_dir)
                designs[arm] = d
                reused[arm] = (old["test"][owner], {x: old_arr[x] for x in old_arr.files if x.startswith(owner + "|")}, owner)
            val_rows.update({a: v for a, v in old.get("validation_shortlists", {}).items() if a in E_ARMS})
        else:
            for arm, pol in (("OC_E", "C"), ("OD_E", "D"), ("OQ", "Q")):
                cands = []
                for s in cfg.seeds:
                    warm = [ref_lab]
                    if arm == "OD_E" and "OC_E" in designs:
                        warm.append(tuple(designs["OC_E"]["labels"]))
                    if arm == "OQ" and "OD_E" in designs:
                        warm.append(tuple(designs["OD_E"]["labels"]))
                    r = search(de, inst, k, pol, s, cfg, warm)
                    searches[f"{arm}@{s}"] = r["status"]
                    cands += [(lab, c, "seed %d" % s, J) for J, lab, c in r["top"]]
                    if k == 1:
                        break
                validate(arm, pol, cands, "E", "J_design")
            for arm, pol in (("RC_E", "C"), ("RD_E", "D"), ("RQ", "Q")):
                J, c = de.schedule(districts(ref_lab), pol)
                if c is not None:
                    designs[arm] = _design(arm, "E", pol, ref_lab, c, P,
                                           {"J_design": J, "J_val": ve.score(ref_lab, c)})

        # ---------------- fleets: workload, required fleet ----------------
        for arm, d in designs.items():
            if arm in reused:
                continue
            d["workload"] = de.workload(d["labels"], d["c_idx"])
            req = None
            for Fv in cfg.fleet_grid:
                V = allocate(Fv, d["workload"])
                if V is not None and de.late_share(d["labels"], d["c_idx"], V) <= LATE_OK:
                    req = Fv
                    break
            d["required_F_design"] = req
            d["alloc"] = {str(Fv): allocate(Fv, d["workload"]) for Fv in cfg.fleet_grid if Fv >= k}

        # ---------------- locked test evaluation ----------------
        test, arrays, by_key = {}, {}, {}
        for arm, d in designs.items():
            if arm in reused:
                t, arr, owner = reused[arm]
                test[arm] = t
                for x, v in arr.items():
                    arrays[arm + x[len(owner):]] = v
                continue
            key = dkey(d)
            if key not in by_key:
                m, a = evaluate_fleets(inst, sets["test"], d, d["workload"], P, cfg.fleet_grid)
                by_key[key] = arm
                test[arm] = m
                for Fv, arr in a.items():
                    for x, v in arr.items():
                        arrays[f"{arm}|{Fv}|{x}"] = v
            d["same_as"] = by_key[key] if by_key[key] != arm else None
        os.makedirs(cdir, exist_ok=True)
        np.savez_compressed(os.path.join(cdir, "arrays.npz"), **arrays)
        rec = {"cell_id": cell_id, "version": VERSION, "instance": inst.describe(),
               "Lambda": Lambda, "wr": wr, "k": k, "params": P.asdict(), "config": cfg.to_json(),
               "scenario_sets": set_info, "reference": ref, "designs": designs,
               "validation_shortlists": val_rows, "searches": searches, "test": test,
               "runtime_s": round(time.perf_counter() - t0, 1)}
        _jdump(os.path.join(cdir, "cell.json"), rec)
        _jdump(os.path.join(cdir, "status.json"), {"done": True, "runtime_s": rec["runtime_s"]})
        log(f"done {cell_id} in {rec['runtime_s']:.0f}s")
        done.append(cell_id)
    return {"cells": done}
