"""Plan v4 section 5.3 and the acceptance checks of section 10: exact 3x3 work.

* ``run_benchmarks``: the CSP dynamic programme against independent enumeration
  through the locked-design evaluator on small menus; the budgeted search
  against exhaustive partition enumeration with the full menu; rescoring parity;
  the exhaustive one-district library; disjoint demand streams.
* ``tight_fleet``: exact 3x3 attainability under fleet budgets {k, k+1, k+2}
  for every service pair, on design demand, separating planning (BHH and
  capacity) rejection from empirical passenger-service rejection, then the
  usual validation selection and a locked test.  An empirical infeasibility
  certificate needs every partition enumerated with defined district metrics.
"""
from __future__ import annotations

import itertools
import json
import os
import time
from typing import Dict, List

import numpy as np

from lib.campaign.csp import CSPModel, ServiceLimits, csp_arrays, csp_metrics, passes
from lib.campaign.csp_library import Library, select, u_library
from lib.campaign.csp_regime import (GRID9, LIMIT_TOL, PRUNE_WAIT_MIN, _c_min, _dump,
                                     design_key, lim_tag, locked_of, set_info)
from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.instance import synthetic_grid
from lib.campaign.model import MENU_MIN, Params, district_moments, feasibility_matrix
from lib.campaign.partition import districts, enumerate_connected_partitions
from lib.campaign.protected import ProtectedStore
from lib.campaign.scenarios import (INSPECTED_NAMESPACES, NAMESPACES, demand_key,
                                    make_scenarios, scenario_seed)


def _brute(inst, ss, P, labels, policy, lim):
    ds = districts(labels)
    opts = []
    for d in ds:
        feas = feasibility_matrix(district_moments(inst, d), P)
        cs = [-1] if policy == "Q" else range(len(P.menu_min))
        opts.append([(ci, v) for ci in cs for v in range(1, P.vmax + 1) if ci == -1 or feas[ci, v - 1]])
    best = []
    for pair in itertools.product(*opts):
        cs, vs = zip(*pair)
        if sum(vs) > P.fleet_cap or (policy == "C" and len(set(cs)) > 1):
            continue
        ld = LockedDesign("b", "t", policy, tuple(labels),
                          [None if c < 0 else P.menu_h[c] for c in cs], list(vs))
        ev = evaluate_locked(inst, ss, ld, P)
        if all(r.p_total.size and np.mean(r.p_total) * 60 <= lim.mean_total_min + LIMIT_TOL and
               np.quantile(r.p_wait, .95, method="inverted_cdf") * 60 <= lim.p95_wait_min + LIMIT_TOL
               for r in ev.runs):
            best.append((ev.metrics()["provider_total_rate"], sum(vs), cs, vs))
    return min(best) if best else None


def run_benchmarks(out_dir: str, instances=None, log=print) -> Dict:
    checks = []

    def check(name, ok, **info):
        checks.append({"check": name, "passed": bool(ok), **info})

    t0 = time.perf_counter()
    # 1. DP against enumeration through the evaluator (small menus)
    inst = synthetic_grid(3, "far")
    ss = make_scenarios(inst, "csp-v4-dev", 30.0, 1.0, 3)
    P = Params(30.0, 1.0, menu_min=(3.0, 6.0, 10.0, 15.0), vmax=4, fleet_cap=6)
    m = CSPModel(inst, ss, P)
    for k in (1, 2, 3):
        parts = enumerate_connected_partitions(9, inst.neighbors, k)
        for lab in parts[:: max(1, len(parts) // 4)][:4]:
            for pol in ("Q", "C", "D"):
                for lim in (ServiceLimits(30, 15), ServiceLimits(20, 10), ServiceLimits(15, 5)):
                    got, _ = m.solve_top(lab, pol, lim, 1)
                    ref = _brute(inst, ss, P, lab, pol, lim)
                    ok = (not got and ref is None) or (got and ref is not None and
                                                       abs(got[0].cost - ref[0]) <= 1e-9 and
                                                       got[0].fleet == ref[1])
                    check("dp_vs_enumeration", ok, k=k, labels=list(lab), policy=pol,
                          limits=lim_tag((lim.mean_total_min, lim.p95_wait_min)),
                          dp=got[0].cost if got else None, enum=ref[0] if ref else None)
    # 2. the campaign's search (two passes, 100 restarts, reciprocal starts)
    #    against exhaustive partition enumeration with the full menu
    from lib.campaign.csp_regime import best_of, two_pass
    for prof, L in (("uniform", 50.0), ("far", 100.0)):
        inst = synthetic_grid(3, prof)
        ss = make_scenarios(inst, "csp-v4-dev", L, 6.0, 5)
        P = Params(L, 1.0, menu_min=tuple(MENU_MIN.tolist()), vmax=12, fleet_cap=12)
        models = {"R": CSPModel(inst, ss, P, store=ProtectedStore(), prune_wait_min=PRUNE_WAIT_MIN),
                  "Q": CSPModel(inst, ss, P, store=ProtectedStore())}
        for k in (2, 3):
            parts = enumerate_connected_partitions(9, inst.neighbors, k)
            for li, lim in enumerate((ServiceLimits(20, 10), ServiceLimits(15, 5), ServiceLimits(30, 15))):
                buf = ServiceLimits(lim.mean_total_min * .9, lim.p95_wait_min * .9)
                res, _ = two_pass(models, ("C", "D", "Q"), k, lim, buf, [],
                                  [(50, 150.0), (50, 150.0)], 11, li, 5)
                for pol in ("C", "D", "Q"):
                    m = models["Q" if pol == "Q" else "R"]
                    ex = []
                    for lab in parts:
                        d, _ = m.solve_top(lab, pol, lim, 1)
                        if d:
                            ex.append(d[0].cost)
                    exact = min(ex) if ex else None
                    got = best_of(res, pol)
                    ok = (exact is None and got is None) or (
                        exact is not None and got is not None and abs(got - exact) <= 1e-9)
                    check("search_vs_exhaustive_partitions", ok, instance=inst.name, Lambda=L, k=k,
                          policy=pol, limits=lim_tag((lim.mean_total_min, lim.p95_wait_min)),
                          exact=exact, search=got, n_partitions=len(parts))
    # 3. rescoring parity with the locked evaluator
    inst = synthetic_grid(3, "near")
    ss = make_scenarios(inst, "csp-v4-dev", 60.0, 2.0, 4)
    P = Params(60.0, 1.0, vmax=8, fleet_cap=12)
    m = CSPModel(inst, ss, P)
    rng = np.random.default_rng(5)
    for lab in [enumerate_connected_partitions(9, inst.neighbors, 2)[i] for i in (0, 5, 11)]:
        for pol in ("Q", "D"):
            k = max(lab) + 1
            vmins = [m.m.curves(d).v for d in districts(lab)]
            cs = [-1] * k if pol == "Q" else [int(rng.choice(np.nonzero(np.isfinite(v))[0][:20]))
                                              for v in vmins]
            V = [int(rng.integers(1, 5)) if pol == "Q" else int(vmins[i][cs[i]]) + 1 for i in range(k)]
            s = m.score_designs([(lab, pol, cs, V)])[0]
            ld = LockedDesign("p", "t", pol, lab, [None if c < 0 else P.menu_h[c] for c in cs], V)
            ev = evaluate_locked(inst, ss, ld, P)
            ok = (not s["domain"]) and abs(s["cost"] - ev.metrics()["provider_total_rate"]) <= 1e-9 and \
                all(abs(a - float(np.mean(r.p_total))) <= 1e-12 for a, r in zip(s["mean_total_h"], ev.runs))
            check("rescoring_parity", ok, labels=list(lab), policy=pol)
    # 4. the one-district library is exhaustive
    inst = synthetic_grid(3, "uniform")
    ss = make_scenarios(inst, "csp-v4-dev", 25.0, 1.0, 2)
    P = Params(25.0, 1.0, fleet_cap=12, vmax=12)
    m = CSPModel(inst, ss, P)
    v = m.m.curves(tuple(range(9))).v
    want = sum(12 - int(x) + 1 for x in v if np.isfinite(x))
    check("u_library_exhaustive", len(u_library(m, "R")) == want and len(u_library(m, "Q")) == 12,
          n_recurring=len(u_library(m, "R")), expected=want)
    # 5. fresh demand streams are disjoint from every inspected stream
    from lib.campaign.csp_regime import make_instance
    specs = [{"kind": "grid", "profile": p} for p in ("uniform", "near", "far")] + \
            [{"kind": "grid", "profile": "uniform", "depot": "center"}, {"kind": "pittsburgh"},
             {"kind": "pittsburgh", "demand": "area"}]
    for sp in (instances or specs):
        inst = make_instance(sp)
        dk = demand_key(inst)
        for L in (25.0, 50.0, 100.0):
            for H in (6.0, 24.0):
                new = [scenario_seed(ns, dk, L, H) for ns in NAMESPACES if ns.startswith("csp-v4")]
                old = {scenario_seed(ns, dk, L, H) for ns in INSPECTED_NAMESPACES}
                check("fresh_streams_disjoint", len(set(new)) == len(new) and not (set(new) & old),
                      instance=inst.name, Lambda=L, horizon_h=H)
    summary = {"n_checks": len(checks), "failed": sum(not c["passed"] for c in checks),
               "runtime_s": time.perf_counter() - t0}
    rep = {"summary": summary, "checks": checks}
    _dump(os.path.join(out_dir, "benchmarks.json"), rep)
    log(f"benchmarks: {summary}")
    return rep


# ---------------------------------------------------------------------------
# tight-fleet compensation, exact 3x3 (plan 5.3)
# ---------------------------------------------------------------------------

def _planning_attainable(model, parts, pol, budget):
    """Is some partition planning-feasible within the budget, ignoring service?"""
    for lab in parts:
        vs = [model.m.curves(d).v for d in districts(lab)]
        if pol == "Q":
            if len(vs) <= budget:
                return True
            continue
        if pol == "D":
            if sum(float(np.min(v)) for v in vs) <= budget:
                return True
        else:
            tot = np.sum(np.vstack(vs), axis=0)
            if np.any(tot <= budget):
                return True
    return False


def tight_fleet(profile: str, Lambda: float, root: str, n_design=20, n_val=50, n_test=400,
                limits=GRID9, keep_top=5, log=print) -> Dict:
    rid = f"exact3__{profile}__L{Lambda:g}"
    rdir = os.path.join(root, "regimes", rid)
    path = os.path.join(rdir, "result.json")
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    t0 = time.perf_counter()
    inst = synthetic_grid(3, profile)
    ds = make_scenarios(inst, "csp-v4-design", Lambda, 6.0, n_design)
    vs = make_scenarios(inst, "csp-v4-validation", Lambda, 6.0, n_val)
    rows, lock = [], {}
    for k in (2, 3):
        parts = enumerate_connected_partitions(9, inst.neighbors, k)
        for budget in (k, k + 1, k + 2):
            P = Params(Lambda, 1.0, fleet_cap=budget, vmax=budget)
            dm = {f: CSPModel(inst, ds, P, store=ProtectedStore(),
                              prune_wait_min=PRUNE_WAIT_MIN if f == "R" else None) for f in ("R", "Q")}
            vm = {f: CSPModel(inst, vs, P, store=ProtectedStore()) for f in ("R", "Q")}
            lib = Library()
            for lab in parts:
                for pol in ("C", "D", "Q"):
                    f = "Q" if pol == "Q" else "R"
                    for (tT, tW) in limits:
                        for fac, st in ((1.0, "ordinary"), (.9, "buffered")):
                            d_, _ = dm[f].solve_top(lab, pol, ServiceLimits(tT * fac, tW * fac), keep_top)
                            for d in d_:
                                lib.add(f, d.labels, _c_min(dm[f], d.c_idx), d.V,
                                        f"exact:{pol}:{lim_tag((tT, tW))}:{st}")
            empty = any(dm["R"].data(d).n_pax == 0 for lab in parts for d in districts(lab))
            scores = {}
            for f in ("R", "Q"):
                cands = lib.view(f, [k])
                sc = vm[f].score_designs([(c.labels, "Q" if f == "Q" else "D",
                                           tuple(-1 if x is None else vm[f].menu_pos[round(x, 6)]
                                                 for x in c.c_min), c.V) for c in cands])
                scores.update({c.key: s for c, s in zip(cands, sc)})
            for (tT, tW) in limits:
                L = ServiceLimits(tT, tW)
                tag = lim_tag((tT, tW))
                row = {"k": k, "budget": budget, "limits": tag}
                for pol in ("C", "D", "Q"):
                    f = "Q" if pol == "Q" else "R"
                    best = None
                    for lab in parts:
                        d, _ = dm[f].solve_top(lab, pol, L, 1)
                        if d and (best is None or d[0].cost < best - 1e-9):
                            best = d[0].cost
                    plan = _planning_attainable(dm[f], parts, pol, budget)
                    design_status = ("attainable" if best is not None else
                                     "planning-infeasible" if not plan else
                                     "insufficient evidence" if empty else
                                     "service-infeasible (certified on design demand)")
                    view = lib.view(f, [k], equal_c=(pol == "C")) if f == "R" else lib.view(f, [k])
                    if pol == "D":
                        view = lib.view("R", [k])
                    sel = select(view, scores, L)
                    row[pol] = {"design_min_cost": best, "design_status": design_status,
                                "planning_attainable": plan, "validation": sel["status"]}
                    if sel.get("winner") is not None:
                        w = sel["winner"]
                        d = {"family": f, "labels": list(w.labels), "c_min": list(w.c_min),
                             "V": list(w.V), "policy": pol}
                        row[pol]["design"] = d
                        row[pol]["validation_cost"] = scores[w.key]["cost"]
                        lock[design_key(dict(d, budget=budget))] = (d, budget)
                rows.append(row)
    sel_out = {"rid": rid, "instance": inst.describe(), "Lambda": Lambda, "rows": rows,
               "scenario_sets": {"design": set_info(ds), "validation": set_info(vs)},
               "locked_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    _dump(os.path.join(rdir, "selection.json"), sel_out)
    ts = make_scenarios(inst, "csp-v4-test", Lambda, 6.0, n_test)   # after the lock
    tests = {}
    for dk, (d, budget) in lock.items():
        P = Params(Lambda, 1.0, fleet_cap=budget, vmax=budget)
        ld = locked_of(d, "exact", P)
        ev = evaluate_locked(inst, ts, ld, P)
        met = csp_metrics(ev)
        tests[dk] = {"provider_total_rate": met["provider_total_rate"], "fleet": met["fleet"],
                     "districts": [{kk: x[kk] for kk in ("n", "mean_total_min", "p95_wait_min")}
                                   for x in met["districts"]], "insufficient": met["insufficient"]}
    for row in rows:
        tT, tW = (float(x) for x in row["limits"].split("/"))
        for pol in ("C", "D", "Q"):
            d = row[pol].get("design")
            if d is None:
                continue
            t = tests[design_key(dict(d, budget=row["budget"]))]
            row[pol]["test_cost"] = t["provider_total_rate"]
            row[pol]["test_status"] = ("insufficient service evidence" if t["insufficient"] else
                                       "selected/test-pass" if all(
                                           x["mean_total_min"] <= tT + LIMIT_TOL and
                                           x["p95_wait_min"] <= tW + LIMIT_TOL for x in t["districts"])
                                       else "selected/test-violation")
    out = dict(sel_out, scenario_sets=dict(sel_out["scenario_sets"], test=set_info(ts)),
               runtime_s=time.perf_counter() - t0)
    _dump(path, out)
    log(f"{rid} done ({out['runtime_s']:.0f}s)")
    return out
