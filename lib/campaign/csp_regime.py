"""One plan-v4 regime: searches, frozen candidate library, validation lock, test.

A regime is an instance, an arrival rate and a horizon, run under one
configuration (district counts, service pairs, searched families, fleet cap,
search budget).  Its work is split so that nothing chooses a design with data
it should not see:

1. ``search_unit(spec, k, seed)``: design demand only.  For every service pair
   and searched family: two passes of the budgeted local search (pass 2 starts
   from the other recurring policy's pass-1 partitions), ordinary and 90%
   buffered candidates, top-5 complete designs per setting.
2. ``library_stage(spec)``: pools every candidate (searches, reference DP, the
   exhaustive one-district library, historical complete designs, B libraries
   for every A-eligible partition, Carlsson territories, audit domains), scores
   the frozen library on validation demand, selects every arm for every pair,
   and writes selection.json BEFORE any test demand exists.
3. ``test_stage(spec)``: draws the held-out test demand and evaluates each
   distinct locked design once.  No test outcome changes a selection.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import pickle
import time
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from lib.campaign.csp import (CSP_VERSION, LIMIT_TOL, PENALTY, CSPModel, ServiceLimits,
                              csp_arrays, csp_metrics, passes)
from lib.campaign.csp_library import (COUNT_FAMILIES, Cand, Library, count_variant,
                                      historical_for, is_count, legacy_starts, select,
                                      u_library)
from lib.campaign.evaluate import LockedDesign, evaluate_locked
from lib.campaign.instance import odd_map, pittsburgh, synthetic_grid
from lib.campaign.model import Params
from lib.campaign.operational import rank_tol
from lib.campaign.partition import canonical, districts
from lib.campaign.protected import ProtectedStore
from lib.campaign.scenarios import demand_key, make_scenarios
from lib.campaign.search import budgeted_search

GRID9 = tuple((float(m), float(w)) for m in (15, 20, 30) for w in (5, 10, 15))
PRUNE_WAIT_MIN = 15.0          # largest wait limit of the grid (plan 2.2)
FINE_MENU = tuple([0.5 * i for i in range(1, 361)] + [float(x) for x in range(181, 241)])
REF_BUDGET = {"restarts": 100, "time_cap": 300.0, "seed": 11}   # plan 4.1


_CODE = None
CODE_FILES = ("csp.py", "csp_library.py", "csp_regime.py", "protected.py", "sim.py", "evaluate.py",
              "operational.py", "model.py", "scenarios.py", "search.py", "partition.py",
              "instance.py", "reference.py", "cells.py", "external.py")


def code_hash() -> str:
    """Hash of every module a search, a selection or a test result depends on."""
    global _CODE
    if _CODE is None:
        h = hashlib.sha256()
        here = os.path.dirname(os.path.abspath(__file__))
        for f in CODE_FILES:
            with open(os.path.join(here, f), "rb") as fh:
                h.update(f.encode() + fh.read())
        with open(os.path.join(here, "..", "crn.py"), "rb") as fh:
            h.update(fh.read())
        _CODE = h.hexdigest()[:16]
    return _CODE


def lim_tag(lim) -> str:
    return f"{lim[0]:g}/{lim[1]:g}"


@dataclass
class RegimeSpec:
    rid: str
    module: str
    inst: Dict
    Lambda: float
    horizon_h: float = 6.0
    limits: Tuple = GRID9
    ks: Tuple[int, ...] = (1, 2, 3, 4)
    families: Tuple[str, ...] = ("C", "D", "Q")    # searched policies/count families
    fleet_cap: int = 12
    vmax: int = 12
    restarts: int = 100
    time_cap: float = 300.0
    seeds: Tuple[int, ...] = (11, 29, 47)
    anchors: Tuple[float, ...] = (60.0,)
    carlsson: bool = True
    historical: bool = True
    fine_menu: bool = False
    policy_switch: bool = False
    seed_key_of: Optional[Dict] = None              # couple demand to this instance
    buffer: float = 0.9
    keep_top: int = 5
    n_design: int = 20
    n_val: int = 50
    n_test: int = 400
    records: bool = True
    benchmark_history: bool = False                 # evaluate old designs on test
    design_ns: str = "design"                       # "dev" only in the runtime preflight
    pool_from: Optional[Dict] = None                # audit: {"rid", "limits", "seeds"} of its baseline

    def to_json(self) -> Dict:
        d = asdict(self)
        d["limits"] = [list(x) for x in self.limits]
        return d

    @staticmethod
    def from_json(d: Dict) -> "RegimeSpec":
        d = dict(d)
        d["limits"] = tuple(tuple(x) for x in d["limits"])
        for k in ("ks", "families", "seeds", "anchors"):
            d[k] = tuple(d[k])
        return RegimeSpec(**d)

    def fingerprint(self) -> str:
        blob = json.dumps({"spec": self.to_json(), "csp": CSP_VERSION}, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

def make_instance(spec: Dict):
    kind = spec["kind"]
    if kind == "grid":
        inst = synthetic_grid(spec.get("n", 5), spec["profile"], spec.get("depot", "sw"))
    elif kind == "pittsburgh":
        inst = pittsburgh()
    else:
        raise ValueError(spec)
    if spec.get("demand") == "area":
        inst = inst.with_prob(inst.area_km2, "area")
    if spec.get("odd"):
        o = spec["odd"]
        inst = inst.with_odd(odd_map(spec.get("n", 5), o["map"]), o["scale"], o["map"])
    return inst


def params(spec: RegimeSpec, menu=None) -> Params:
    from lib.campaign.model import MENU_MIN
    return Params(Lambda=float(spec.Lambda), wr=1.0, ell=4.0, Q=12, eps=0.05, speed=30.0,
                  fleet_cap=int(spec.fleet_cap), vmax=int(min(spec.vmax, spec.fleet_cap)),
                  menu_min=tuple(menu if menu is not None else MENU_MIN.tolist()))


def scenario_set(spec: RegimeSpec, inst, which: str):
    n = {"design": spec.n_design, "validation": spec.n_val, "test": spec.n_test}[which]
    seed_key = None
    if spec.seed_key_of is not None:
        seed_key = demand_key(make_instance(spec.seed_key_of))
    if spec.design_ns == "dev":
        # development dry runs never touch the v4 streams: every set comes from
        # the development namespace, split by salt
        return make_scenarios(inst, "csp-v4-dev", spec.Lambda, spec.horizon_h, n,
                              seed_key=seed_key, salt="" if which == "design" else which)
    return make_scenarios(inst, f"csp-v4-{which}", spec.Lambda, spec.horizon_h, n,
                          seed_key=seed_key)


def set_info(s) -> Dict:
    return {"namespace": s.namespace, "seed": s.seed, "n_scen": s.n_scen, "n_pax": s.n_pax,
            "digest": s.digest, "horizon_h": s.horizon_h}


def reference(inst, Lambda, k, anchor, root) -> Tuple[int, ...]:
    from lib.campaign.cells import Config, build_reference
    cfg = Config(max_restarts=REF_BUDGET["restarts"], time_cap=REF_BUDGET["time_cap"],
                 ref_seed=REF_BUDGET["seed"])
    return tuple(build_reference(inst, Lambda, k, anchor, cfg,
                                 os.path.join(root, "references"))["labels"])


def regime_dir(root, spec) -> str:
    return os.path.join(root, "regimes", spec.rid)


def _dump(path, obj, gz=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    opener = gzip.open if gz else open
    with opener(tmp, "wt") as fh:
        json.dump(obj, fh, indent=None if gz else 1, default=_default)
    os.replace(tmp, path)


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    raise TypeError(type(o))


def family_of(policy: str) -> str:
    return "R" if policy in ("C", "D") else policy


def solver_policy(policy: str) -> str:
    return policy if policy in ("C", "D") else "Q"


def _model(inst, sset, P, family, store=None, prune=True, connected=True):
    if is_count(family):
        b, t = count_variant(family)
        return CSPModel(inst, sset, P, batch=b, timeout_h=t / 60.0, store=store,
                        require_connected=connected)
    return CSPModel(inst, sset, P, store=store, prune_wait_min=PRUNE_WAIT_MIN if prune else None,
                    require_connected=connected)


def _c_idx(model, c_min) -> Tuple[int, ...]:
    return tuple(-1 if c is None else model.menu_pos.get(round(float(c), 6), -2) for c in c_min)


def _c_min(model, c_idx) -> Tuple:
    return tuple(None if ci < 0 else float(model.P.menu_min[ci]) for ci in c_idx)


# ---------------------------------------------------------------------------
# 1. search units
# ---------------------------------------------------------------------------

def run_search(model, policy: str, k: int, lim: ServiceLimits, buf: ServiceLimits,
               starts, restarts: int, time_cap: float, rng, keep_top: int = 5) -> Dict:
    """One budgeted pass; ordinary limits guide it, buffered designs ride along."""
    inst = model.inst
    pol = solver_policy(policy)
    seen = {"ordinary": {}, "buffered": {}}
    tb0, th0 = model.tables_built, model.table_hits
    best_viol = [np.inf, None]

    def f(lab):
        score, (d0, others, fail) = model.search_score(lab, pol, lim, (buf,))
        if d0 is not None:
            seen["ordinary"][lab] = d0.cost
        if others and others[0] is not None:
            seen["buffered"][lab] = others[0].cost
        if fail is not None and fail.violation < best_viol[0]:
            best_viol[0], best_viol[1] = fail.violation, fail.reason
        return score, None

    res = budgeted_search(f, inst.n, inst.neighbors, k, rng, warm_starts=starts,
                          max_restarts=restarts, time_cap=time_cap, keep_top=keep_top,
                          feasible_below=PENALTY)
    t0 = time.perf_counter()
    top = {}
    for setting, limits in (("ordinary", lim), ("buffered", buf)):
        parts = sorted(seen[setting].items(), key=lambda kv: (round(kv[1], 9), kv[0]))[:keep_top]
        found = []
        for lab, _ in parts:
            ds_, _ = model.solve_top(lab, pol, limits, keep_top)
            found += ds_
        ranked = rank_tol(found, lambda d: d.cost, lambda d: (d.fleet, d.labels, d.c_idx, d.V))
        top[setting] = [{"labels": d.labels, "c_min": _c_min(model, d.c_idx), "V": d.V,
                         "cost": d.cost} for d in ranked[:keep_top]]
    return {"status": res.status, "detail": res.detail, "restarts": res.n_restarts,
            "evals": res.n_evals, "unique": res.n_unique, "feasible_partitions": res.n_feasible,
            "cache_hits": res.cache_hits, "runtime_s": res.runtime_s,
            "final_scoring_s": time.perf_counter() - t0,
            "tables_built": model.tables_built - tb0, "table_hits": model.table_hits - th0,
            "n_starts": len(starts), "history": res.history, "improvements": res.improvements,
            "best_violation": None if not np.isfinite(best_viol[0]) else best_viol[0],
            "best_violation_reason": best_viol[1],
            "top": top,
            "top_partitions": [lab for lab, _ in sorted(seen["ordinary"].items(),
                                                        key=lambda kv: (round(kv[1], 9), kv[0]))[:3]],
            "best_cost": res.best.score if res.best is not None else None}


def two_pass(models: Dict[str, CSPModel], families, k, lim, buf, starts1, budget, seed, li,
             keep_top=5):
    """The declared search of one service pair (plan 6.2.6): pass 1 from the
    reference, legacy and random partitions; pass 2 from the other recurring
    policy's pass-1 partitions (count families from both), schedules and fleets
    reoptimised under the receiving policy.  Then the D partition under C."""
    res = {}
    p1 = {}
    for pi, pol in enumerate(families):
        rng = np.random.default_rng([seed, li, pi, 1])
        r = run_search(models[family_of(pol)], pol, k, lim, buf, starts1, budget[0][0],
                       budget[0][1], rng, keep_top)
        res[(pol, 1)] = r
        p1[pol] = r["top_partitions"]
    for pi, pol in enumerate(families):
        if pol == "C":
            recip = p1.get("D", [])
        elif pol == "D":
            recip = p1.get("C", [])
        else:
            recip = p1.get("C", []) + [x for x in p1.get("D", []) if x not in p1.get("C", [])]
        rng = np.random.default_rng([seed, li, pi, 2])
        res[(pol, 2)] = run_search(models[family_of(pol)], pol, k, lim, buf, recip, budget[1][0],
                                   budget[1][1], rng, keep_top)
    audit = None
    if "C" in families and "D" in families:
        dparts = [(res[("D", p)]["best_cost"], res[("D", p)]["top_partitions"][0]) for p in (1, 2)
                  if res[("D", p)]["best_cost"] is not None and res[("D", p)]["top_partitions"]]
        cbest = min([res[("C", p)]["best_cost"] for p in (1, 2)
                     if res[("C", p)]["best_cost"] is not None], default=None)
        if dparts:
            lab = min(dparts)[1]
            dd, _ = models["R"].solve_top(lab, "C", lim, 1)
            c_of_d = dd[0].cost if dd else None
            audit = {"D_partition": list(lab), "C_cost_of_D_partition": c_of_d,
                     "returned_C_cost": cbest,
                     "residual_C_search_error": bool(c_of_d is not None and
                                                     (cbest is None or c_of_d < cbest - 1e-9))}
    return res, audit


def best_of(res, pol):
    costs = [res[(pol, p)]["best_cost"] for p in (1, 2) if res[(pol, p)]["best_cost"] is not None]
    return min(costs) if costs else None


def unit_path(root, spec, k, seed) -> str:
    return os.path.join(regime_dir(root, spec), "search", f"k{k}_s{seed}.pkl")


def search_unit(spec: RegimeSpec, k: int, seed: int, root: str, index: Optional[Dict] = None,
                log=print) -> Dict:
    path = unit_path(root, spec, k, seed)
    if os.path.exists(path):
        with open(path, "rb") as fh:
            return pickle.load(fh)
    t_unit = time.perf_counter()
    inst = make_instance(spec.inst)
    P = params(spec)
    ds = scenario_set(spec, inst, "design")
    stores = {}
    models = {}
    for pol in spec.families:
        fam = family_of(pol)
        if fam not in models:
            stores[fam] = ProtectedStore()
            models[fam] = _model(inst, ds, P, fam, store=stores[fam])
    ref = reference(inst, spec.Lambda, k, spec.anchors[0], root)
    legacy = legacy_starts(index, inst, spec.Lambda, k) if (spec.historical and index) else []
    starts1 = [ref] + [l for l in legacy if l != ref]
    half_r = int(math.ceil(spec.restarts / 2))
    budget = [(half_r, spec.time_cap / 2.0), (spec.restarts - half_r, spec.time_cap / 2.0)]
    out = {"spec": spec.to_json(), "code": code_hash(), "k": k, "seed": seed,
           "design_set": set_info(ds),
           "reference": list(ref), "legacy_starts": [list(l) for l in legacy],
           "budget_split": budget, "searches": {}, "audit": {}}
    for li, (tT, tW) in enumerate(spec.limits):
        lim = ServiceLimits(tT, tW)
        buf = ServiceLimits(tT * spec.buffer, tW * spec.buffer)
        tag = lim_tag((tT, tW))
        res, audit = two_pass(models, spec.families, k, lim, buf, starts1, budget, seed, li,
                              spec.keep_top)
        for (pol, p), r in res.items():
            out["searches"][(pol, tag, p)] = r
        if audit is not None:
            out["audit"][tag] = audit
        log(f"{spec.rid} k{k} s{seed} {tag} done ({time.perf_counter() - t_unit:.0f}s)")
    out["runtime_s"] = time.perf_counter() - t_unit
    out["tables"] = {f: {"built": m.tables_built, "hits": m.table_hits} for f, m in models.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(out, fh)
    os.replace(tmp, path)
    hist = os.path.join(os.path.dirname(path), f"k{k}_s{seed}_history.jsonl.gz")
    with gzip.open(hist, "wt") as fh:
        for (pol, tag, p), r in out["searches"].items():
            fh.write(json.dumps({"policy": pol, "limits": tag, "pass": p,
                                 **{kk: v for kk, v in r.items() if kk not in ("top",)}},
                                default=_default) + "\n")
    return out


# ---------------------------------------------------------------------------
# 2. library, validation and lock
# ---------------------------------------------------------------------------

def _families(spec) -> List[str]:
    fams = []
    for pol in spec.families:
        f = family_of(pol)
        if f not in fams:
            fams.append(f)
    return fams


def _all_limits(spec):
    """The regime's own pairs, plus its baseline's when it pools the baseline library."""
    lims = [tuple(x) for x in spec.limits]
    if spec.pool_from:
        lims += [tuple(x) for x in spec.pool_from["limits"] if tuple(x) not in lims]
    return lims


def _settings(spec, limits=None):
    out = []
    for lim in (limits if limits is not None else _all_limits(spec)):
        l = ServiceLimits(*lim)
        out.append((l, f"{lim_tag(lim)}:ordinary"))
        out.append((ServiceLimits(lim[0] * spec.buffer, lim[1] * spec.buffer),
                    f"{lim_tag(lim)}:buffered"))
    return out


def _add_dp(lib, model, family, labels, policies, settings, tag, M=5):
    n = 0
    for pol in policies:
        for lim, stag in settings:
            ds_, _ = model.solve_top(labels, pol, lim, M)
            for d in ds_:
                lib.add(family, d.labels, _c_min(model, d.c_idx), d.V, f"{tag}:{pol}:{stag}")
                n += 1
    return n


def carlsson_territories(inst, K: int, root: str) -> Dict:
    from lib.campaign.external import carlsson_labels
    return carlsson_labels(inst, K, os.path.join(root, "carlsson"))


def build_library(spec: RegimeSpec, root: str, index: Optional[Dict], log=print):
    """Every candidate, from design demand and frozen sources only."""
    inst = make_instance(spec.inst)
    P = params(spec)
    ds = scenario_set(spec, inst, "design")
    lib = Library()
    fams = _families(spec)
    stores = {f: ProtectedStore() for f in fams}
    dm = {f: _model(inst, ds, P, f, store=stores[f]) for f in fams}
    settings = _settings(spec)
    effort = {}
    refs = {k: reference(inst, spec.Lambda, k, spec.anchors[0], root) for k in spec.ks if k >= 2}
    # searches
    search_status = {}
    codes = set()
    for k in spec.ks:
        if k < 2:
            continue
        for seed in spec.seeds:
            path = unit_path(root, spec, k, seed)
            if not os.path.exists(path):
                raise FileNotFoundError(f"missing search unit {path}")
            with open(path, "rb") as fh:
                u = pickle.load(fh)
            codes.add(u.get("code"))
            for (pol, tag, p), r in u["searches"].items():
                search_status[f"k{k}:s{seed}:{pol}:{tag}:pass{p}"] = {
                    kk: r[kk] for kk in ("status", "detail", "restarts", "evals", "unique",
                                         "feasible_partitions", "runtime_s", "tables_built",
                                         "table_hits", "best_cost", "best_violation",
                                         "best_violation_reason")}
                for setting, rows in r["top"].items():
                    for d in rows:
                        lib.add(family_of(pol), d["labels"], d["c_min"], d["V"],
                                f"search:{pol}:s{seed}:{tag}:{setting}:pass{p}")
            for tag, a in u["audit"].items():
                search_status[f"k{k}:s{seed}:audit:{tag}"] = a
            if spec.pool_from:
                # the baseline regime's own (1x) searches at every pair, pooled so the
                # expanded-budget library is a superset of the baseline library
                bpath = os.path.join(root, "regimes", spec.pool_from["rid"], "search",
                                     f"k{k}_s{seed}.pkl")
                if not os.path.exists(bpath):
                    raise FileNotFoundError(f"missing baseline search unit {bpath}")
                with open(bpath, "rb") as fh:
                    bu = pickle.load(fh)
                codes.add(bu.get("code"))
                for (pol, tag, p), r in bu["searches"].items():
                    for setting, rows in r["top"].items():
                        for d in rows:
                            lib.add(family_of(pol), d["labels"], d["c_min"], d["V"],
                                    f"base-search:{pol}:s{seed}:{tag}:{setting}:pass{p}")
    # reference designs (carried into the optimised arms, plan 6.2.5)
    t0 = time.perf_counter()
    for k, ref in refs.items():
        for f in fams:
            pols = ("C", "D") if f == "R" else ("Q",)
            _add_dp(lib, dm[f], f, ref, pols, settings, "R", spec.keep_top)
    effort["reference_dp_s"] = time.perf_counter() - t0
    # exhaustive one-district libraries
    if 1 in spec.ks:
        for f in fams:
            for lab, c, V in u_library(dm[f], f):
                lib.add(f, lab, c, V, "U")
    # historical complete designs (plan 6.2.4)
    hist_n = 0
    if spec.historical and index is not None:
        for d in historical_for(index, inst.geometry_hash(), inst.n):
            if d["family"] in fams and len(d["V"]) in spec.ks:
                lib.add(d["family"], d["labels"], d["c_min"], d["V"],
                        f"historical:{d['source']}@L{d['Lambda']:g}")
                hist_n += 1
    # B libraries for every A-eligible partition (plan 6.2.7), then carried into D
    t0 = time.perf_counter()
    b_parts = {}
    if "R" in fams:
        for k in spec.ks:
            if k < 2:
                continue
            parts = {}
            for c in lib.view("R", [k], equal_c=True):
                hist_only = all(t.startswith("historical") for t in c.tags)
                parts[c.labels] = parts.get(c.labels, True) and hist_only
            for lab, hist_only in sorted(parts.items()):
                tag = "historical-B" if hist_only else "B"
                _add_dp(lib, dm["R"], "R", lab, ("D",), settings, tag, spec.keep_top)
            b_parts[k] = len(parts)
    effort["B_closure_s"] = time.perf_counter() - t0
    effort["B_partitions"] = b_parts
    # Carlsson-inspired territories (adapted; plan 4.5)
    carl = {}
    if spec.carlsson:
        xm = {"XR": _model(inst, ds, P, "R", store=ProtectedStore(), connected=False),
              "XQ": _model(inst, ds, P, "Q", store=ProtectedStore(), connected=False)}
        for K in range(1, 13):
            if K > inst.n:
                continue
            tr = carlsson_territories(inst, K, root)
            lab = canonical(tr["labels"])
            k = max(lab) + 1
            carl[K] = {"k_actual": k, "connected": tr["connected"], "labels": list(lab)}
            if k <= 1 or k > spec.fleet_cap:
                if k == 1:
                    lib.add("X1", lab, (None,), (1,), f"X1:K{K}")
                continue
            lib.add("X1", lab, (None,) * k, (1,) * k, f"X1:K{K}")
            if K <= max(spec.ks):
                _add_dp(lib, xm["XR"], "XR", lab, ("C", "D"), settings, f"carlsson:K{K}", spec.keep_top)
                _add_dp(lib, xm["XQ"], "XQ", lab, ("Q",), settings, f"carlsson:K{K}", spec.keep_top)
        if 1 in spec.ks:
            for f, src in (("XR", "R"), ("XQ", "Q")):
                for lab, c, V in u_library(dm.get(src) or _model(inst, ds, P, src), src):
                    lib.add(f, lab, c, V, "U")
    # audit domains: other reference anchors and the finer menu
    for a in spec.anchors[1:]:
        for k in spec.ks:
            if k < 2:
                continue
            ref_a = reference(inst, spec.Lambda, k, a, root)
            _add_dp(lib, dm["R"], f"R@a{a:g}", ref_a, ("C", "D"), settings, f"R@a{a:g}", spec.keep_top)
    if spec.fine_menu:
        Pf = params(spec, FINE_MENU)
        fm = _model(inst, ds, Pf, "R", store=ProtectedStore())
        t0 = time.perf_counter()
        own = _settings(spec, [tuple(x) for x in spec.limits])
        for k in spec.ks:
            if k < 2:
                continue
            regular = lib.view("R", [k])
            for c in regular:
                lib.add("Rfine", c.labels, c.c_min, c.V, "regular-menu")
            for lab in sorted({c.labels for c in regular}):
                _add_dp(lib, fm, "Rfine", lab, ("C", "D"), own, "fine", spec.keep_top)
        effort["fine_menu_s"] = time.perf_counter() - t0
    return lib, {"search": search_status, "codes": codes, "effort": effort,
                 "historical_added": hist_n,
                 "carlsson": carl, "references": {k: list(v) for k, v in refs.items()},
                 "design_set": set_info(ds)}


def _validation_models(spec, inst, vs):
    P = params(spec)
    out = {}
    for fam in ("R", "XR", "R@a30", "R@a120") + tuple(COUNT_FAMILIES) + ("XQ", "X1"):
        conn = not fam.startswith("X")
        base = "R" if fam in ("R", "XR", "R@a30", "R@a120") else fam
        if fam in ("XQ", "X1"):
            base = "Q"
        out[fam] = _model(inst, vs, P, base, store=ProtectedStore(), prune=False, connected=conn)
    out["Rfine"] = _model(inst, vs, params(spec, FINE_MENU), "R", store=ProtectedStore(),
                          prune=False)
    return out


def score_library(lib: Library, models: Dict[str, CSPModel], families=None) -> Dict[Tuple, Dict]:
    scores = {}
    by_fam: Dict[str, List[Cand]] = {}
    for c in lib.all():
        if families is None or c.family in families:
            by_fam.setdefault(c.family, []).append(c)
    for fam, cands in by_fam.items():
        m = models[fam]
        rows = [(c.labels, "Q" if is_count(fam) else "D", _c_idx(m, c.c_min), c.V) for c in cands]
        for c, s in zip(cands, m.score_designs(rows)):
            scores[c.key] = s
    return scores


def _winner_json(res: Dict, scores, dscores=None) -> Dict:
    out = {k: v for k, v in res.items() if k not in ("winner", "runner_up")}
    w = res.get("winner")
    if w is not None:
        out["design"] = w.to_json()
        out["key"] = list(map(lambda x: list(x) if isinstance(x, tuple) else x, w.key))
        out["validation"] = scores[w.key]
        if dscores is not None:
            out["design_set"] = dscores.get(w.key)
    return out


def select_arms(spec: RegimeSpec, lib: Library, scores: Dict, refs: Dict) -> Dict:
    """Every arm of plan 4.1 for every service pair; winners are Cand objects."""
    fams = _families(spec)
    count_fams = [f for f in fams if is_count(f)]
    ks2 = [k for k in spec.ks if k >= 2]
    arms: Dict[str, Dict[str, Dict]] = {}

    def put(arm, tag, res):
        arms.setdefault(arm, {})[tag] = res

    for lim in spec.limits:
        L = ServiceLimits(*lim)
        tag = lim_tag(lim)
        for nohist in (False, True):
            sfx = "~nohist" if nohist else ""
            ex = dict(exclude_historical_only=nohist)
            if 1 in spec.ks:
                if "R" in fams:
                    put("U_C" + sfx, tag, select(lib.view("R", [1], **ex), scores, L))
                for f in count_fams:
                    put(f"U_{f}" + sfx, tag, select(lib.view(f, [1], **ex), scores, L))
            for k in ks2:
                ref = refs[k]
                if "R" in fams:
                    if not nohist:
                        put(f"R_C@k{k}", tag, select(lib.view("R", [k], partition=ref, equal_c=True,
                                                              require_tags=["R:"]), scores, L))
                        put(f"R_D@k{k}", tag, select(lib.view("R", [k], partition=ref,
                                                              require_tags=["R:"]), scores, L))
                    a = select(lib.view("R", [k], equal_c=True, **ex), scores, L)
                    put(f"A@k{k}" + sfx, tag, a)
                    if a.get("winner") is not None:
                        put(f"B@k{k}" + sfx, tag, select(lib.view("R", [k], partition=a["winner"].labels,
                                                                  **ex), scores, L))
                    else:
                        put(f"B@k{k}" + sfx, tag, {"status": "no A candidate: sequential B unavailable",
                                                   "n_candidates": 0, "n_admissible": 0})
                    put(f"D@k{k}" + sfx, tag, select(lib.view("R", [k], **ex), scores, L))
                for f in count_fams:
                    if not nohist:
                        put(f"R_{f}@k{k}", tag, select(lib.view(f, [k], partition=ref,
                                                                require_tags=["R:"]), scores, L))
                    put(f"O_{f}@k{k}" + sfx, tag, select(lib.view(f, [k], **ex), scores, L))
            allk = tuple(sorted(spec.ks))
            Ksets = [("".join(map(str, allk)), allk)] if (1 in allk and len(allk) > 1) else []
            if (1, 2) != allk and {1, 2} <= set(allk):
                Ksets.append(("12", (1, 2)))
            for Kname, K in Ksets:
                if "R" in fams:
                    put(f"O_C^K{Kname}" + sfx, tag, select(lib.view("R", K, equal_c=True, **ex), scores, L))
                    put(f"O_D^K{Kname}" + sfx, tag, select(lib.view("R", K, **ex), scores, L))
                for f in count_fams:
                    put(f"O_{f}^K{Kname}" + sfx, tag, select(lib.view(f, K, **ex), scores, L))
        if spec.carlsson:
            K = tuple(k for k in (1, 2, 3, 4) if k <= max(spec.ks))
            put("X_R^K" + "".join(map(str, K)), tag, select(lib.view("XR", K), scores, L))
            put("X_Q^K" + "".join(map(str, K)), tag, select(lib.view("XQ", K), scores, L))
            put("X_1", tag, select(lib.view("X1", range(1, 13)), scores, L))
        for a in spec.anchors[1:]:
            for k in ks2:
                fam = f"R@a{a:g}"
                put(f"R_C@a{a:g}@k{k}", tag, select(lib.view(fam, [k], equal_c=True), scores, L))
                put(f"R_D@a{a:g}@k{k}", tag, select(lib.view(fam, [k]), scores, L))
        if spec.fine_menu:
            for k in ks2:
                a = select(lib.view("Rfine", [k], equal_c=True), scores, L)
                put(f"A_fine@k{k}", tag, a)
                if a.get("winner") is not None:
                    put(f"B_fine@k{k}", tag, select(lib.view("Rfine", [k], partition=a["winner"].labels),
                                                    scores, L))
                put(f"D_fine@k{k}", tag, select(lib.view("Rfine", [k]), scores, L))
                ref = refs[k]
                put(f"R_C_fine@k{k}", tag, select(lib.view("Rfine", [k], partition=ref, equal_c=True),
                                                  scores, L))
                put(f"R_D_fine@k{k}", tag, select(lib.view("Rfine", [k], partition=ref), scores, L))
        # seed-specific diagnostics (plan 6.3): each seed's own discoveries
        for seed in spec.seeds:
            for k in ks2:
                if "R" in fams:
                    own = [f"search:C:s{seed}:", f"search:D:s{seed}:", "R:"]
                    pool = lib.view("R", [k], require_tags=own)
                    a = select([c for c in pool if c.equal_c], scores, L)
                    put(f"A@k{k}#s{seed}", tag, a)
                    parts = {c.labels for c in pool if c.equal_c}
                    bset = [c for c in lib.view("R", [k], require_tags=["B:"]) if c.labels in parts]
                    both = list({c.key: c for c in pool + bset}.values())
                    if a.get("winner") is not None:
                        wl = a["winner"].labels
                        put(f"B@k{k}#s{seed}", tag, select([c for c in both if c.labels == wl],
                                                            scores, L))
                    put(f"D@k{k}#s{seed}", tag, select(both, scores, L))
                for f in count_fams:
                    put(f"O_{f}@k{k}#s{seed}", tag,
                        select(lib.view(f, [k], require_tags=[f"search:{f}:s{seed}:", "R:"]), scores, L))
    return arms


def policy_switch_controls(spec, inst, lib, arms, scores, ds, vs, refs, root):
    """Plan 7.2, k = 3: switch dispatch on preselected partitions and fleets.

    Each control gets its own small library, generated like every other arm:
    design-demand solves under every pair of the regime, ordinary and 90%
    buffered, five cheapest each, with common-schedule designs joining D.  A
    fully fixed design (count dispatch on a frozen partition and fleet) is always
    a candidate: the design sample never vetoes it.  Validation selects with the
    declared rule; controls that stay inadmissible are recorded, not relaxed.
    """
    P = params(spec)
    out = {}
    if 3 not in spec.ks:
        return out
    dmods = {f: _model(inst, ds, P, f, store=ProtectedStore(), connected=False) for f in ("R", "Q")}
    vmods = {f: _model(inst, vs, P, f, store=ProtectedStore(), prune=False, connected=False)
             for f in ("R", "Q")}
    tr = carlsson_territories(inst, 3, root)
    lab_c = canonical(tr["labels"])
    carl_ok = max(lab_c) + 1 == 3
    settings = _settings(spec)
    for lim in spec.limits:
        L = ServiceLimits(*lim)
        tag = lim_tag(lim)
        rec = out.setdefault(tag, [])
        ours = arms.get("D@k3", {}).get(tag, {}).get("winner")
        xq = select(lib.view("XQ", [3]), scores, L).get("winner") if carl_ok else None
        controls = []
        if ours is not None:
            controls.append(("ours-partition+fleet, count", "Q", ours.labels, ours.V))
        else:
            rec.append({"name": "ours-partition+fleet, count", "policy": "Q",
                        "status": "no selected D@k3 design to switch"})
        if xq is not None:
            controls.append(("Carlsson-partition+fleet, recurring D", "D", xq.labels, xq.V))
        else:
            rec.append({"name": "Carlsson-partition+fleet, recurring D", "policy": "D",
                        "status": "no validation-admissible Carlsson count design at k=3"})
        for name, lab in (("ours", ours.labels if ours is not None else None),
                          ("Carlsson", lab_c if carl_ok else None)):
            if lab is None:
                continue
            for pol in ("Q", "C", "D"):
                controls.append((f"{name} partition, {pol}, three vehicles per district", pol, lab,
                                 (3, 3, 3)))
                controls.append((f"{name} partition, {pol}, reoptimised fleet", pol, lab, None))
        for name, pol, lab, V in controls:
            fam = "Q" if pol == "Q" else "R"
            m = dmods[fam]
            clib = Library()
            reasons = set()
            for pp in (("C", "D") if pol == "D" else (pol,)):
                for lim2, stag in settings:
                    if V is None:
                        found, fail = m.solve_top(lab, pp, lim2, spec.keep_top)
                    else:
                        d, fail = m.solve_fixed_fleet(lab, pp, V, lim2)
                        found = [d] if d is not None else []
                    if fail is not None:
                        reasons.add(fail.reason)
                    for d in found:
                        clib.add(fam, d.labels, _c_min(m, d.c_idx), d.V, f"switch:{pp}:{stag}")
            if pol == "Q" and V is not None:
                clib.add("Q", lab, (None,) * len(V), V, "switch:fixed")
            cands = clib.view(fam, [3], equal_c=(pol == "C"))
            row = {"name": name, "policy": pol, "how": "fixed fleet" if V is not None else "dp",
                   "n_candidates": len(cands)}
            if not cands:
                row["status"] = ("inadmissible on design demand at every pair and setting ("
                                 + ", ".join(sorted(reasons)) + ")")
                rec.append(row)
                continue
            sc = score_library(clib, {fam: vmods[fam]})
            res = select(cands, sc, L)
            row["status"] = res["status"]
            row["n_admissible"] = res.get("n_admissible")
            w = res.get("winner")
            if w is not None:
                row["validation"] = sc[w.key]
                row["design"] = {"family": fam, "labels": list(w.labels), "c_min": list(w.c_min),
                                 "V": list(w.V), "policy": pol}
            rec.append(row)
    return out


def library_stage(spec: RegimeSpec, root: str, index: Optional[Dict], log=print) -> Dict:
    rdir = regime_dir(root, spec)
    sel_path = os.path.join(rdir, "selection.json")
    if os.path.exists(sel_path):
        with open(sel_path) as fh:
            return json.load(fh)
    t0 = time.perf_counter()
    inst = make_instance(spec.inst)
    lib, info = build_library(spec, root, index, log)
    lib.save(os.path.join(rdir, "library.json.gz"))
    log(f"{spec.rid}: library frozen, {len(lib.all())} candidates ({time.perf_counter() - t0:.0f}s)")
    vs = scenario_set(spec, inst, "validation")
    vmods = _validation_models(spec, inst, vs)
    scores = score_library(lib, vmods)
    refs = {int(k): tuple(v) for k, v in info["references"].items()}
    arms = select_arms(spec, lib, scores, refs)
    # design-set scores of every winner: practical-margin references (plan 8.3)
    ds = scenario_set(spec, inst, "design")
    dmods = _validation_models(spec, inst, ds)
    winners = Library()
    for arm, per in arms.items():
        for res in per.values():
            w = res.get("winner")
            if w is not None:
                c = winners.add(w.family, w.labels, w.c_min, w.V, "winner")
    dscores = score_library(winners, dmods)
    switch = policy_switch_controls(spec, inst, lib, arms, scores, ds, vs, refs, root) \
        if spec.policy_switch else {}
    vh = hashlib.sha256(json.dumps(sorted((repr(k), v) for k, v in scores.items()),
                                   default=_default).encode()).hexdigest()[:20]
    out = {"version": CSP_VERSION, "regime": spec.to_json(), "fingerprint": spec.fingerprint(),
           "code": code_hash(), "search_codes": sorted(info["codes"]),
           "instance": inst.describe(), "scenario_sets": {"design": info["design_set"],
                                                           "validation": set_info(vs)},
           "library_digest": lib.digest(), "validation_digest": vh,
           "n_candidates": len(lib.all()),
           "n_by_pool": {f"{f}:k{k}": len(p) for (f, k), p in sorted(lib.pools.items())},
           "historical_added": info["historical_added"], "carlsson": info["carlsson"],
           "references": info["references"], "effort": info["effort"], "search": info["search"],
           "arms": {arm: {tag: _winner_json(res, scores, dscores) for tag, res in per.items()}
                    for arm, per in arms.items()},
           "policy_switch": switch, "locked_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "runtime_s": time.perf_counter() - t0}
    _dump(os.path.join(rdir, "validation_scores.json.gz"),
          [{"key": [list(x) if isinstance(x, tuple) else x for x in k], **v}
           for k, v in scores.items()], gz=True)
    _dump(sel_path, out)
    log(f"{spec.rid}: selection locked ({out['runtime_s']:.0f}s)")
    return out


# ---------------------------------------------------------------------------
# 3. locked test
# ---------------------------------------------------------------------------

PRIMARY_PREFIXES = ("U_", "R_", "A@", "B@", "D@", "O_", "X_", "A_fine", "B_fine", "D_fine")


def locked_of(design: Dict, arm: str, P: Params) -> LockedDesign:
    fam = design["family"]
    pol = design.get("policy")
    if pol is None:
        pol = "Q" if is_count(fam) else ("C" if len(set(design["c_min"])) == 1 and arm.startswith(
            ("A", "U_C", "R_C", "O_C")) else "D")
    b, t = (count_variant(fam) if is_count(fam) else (None, 0.0))
    return LockedDesign(arm=arm, track="CSP", policy=pol, labels=tuple(design["labels"]),
                        c_h=[None if c is None else float(c) / 60.0 for c in design["c_min"]],
                        V=list(design["V"]), batch=b, timeout_h=t / 60.0,
                        meta={"family": fam})


def design_key(design: Dict) -> str:
    return hashlib.sha1(json.dumps([design["family"], design["labels"], design["c_min"],
                                    design["V"]]).encode()).hexdigest()[:16]


def test_stage(spec: RegimeSpec, root: str, index: Optional[Dict], log=print) -> Dict:
    rdir = regime_dir(root, spec)
    out_path = os.path.join(rdir, "result.json")
    if os.path.exists(out_path):
        with open(out_path) as fh:
            return json.load(fh)
    with open(os.path.join(rdir, "selection.json")) as fh:
        sel = json.load(fh)
    if sel["fingerprint"] != spec.fingerprint():
        raise RuntimeError(f"{spec.rid}: selection was locked under another configuration")
    t0 = time.perf_counter()
    inst = make_instance(spec.inst)
    P = params(spec)
    ts = scenario_set(spec, inst, "test")          # drawn only now, after the lock
    todo: Dict[str, Tuple[Dict, List[str]]] = {}
    for arm, per in sel["arms"].items():
        for tag, res in per.items():
            if res.get("design") is not None:
                dk = design_key(res["design"])
                todo.setdefault(dk, (res["design"], []))[1].append(f"{arm}|{tag}")
    for tag, rows in sel.get("policy_switch", {}).items():
        for r in rows:
            if r.get("design") is not None:
                d = dict(r["design"])
                dk = design_key(d)
                todo.setdefault(dk, (d, []))[1].append(f"SW:{r['name']}|{tag}")
    hist_rows = []
    if spec.benchmark_history and index is not None:
        for d in historical_for(index, inst.geometry_hash(), inst.n, spec.Lambda):
            dd = {"family": d["family"], "labels": d["labels"], "c_min": d["c_min"], "V": d["V"],
                  "policy": "Q" if is_count(d["family"]) else "D"}
            dk = design_key(dd)
            todo.setdefault(dk, (dd, []))[1].append(f"HIST:{d['source']}")
            for src in d.get("sources", [d]):
                hist_rows.append({"source": src["source"], "arm": src.get("arm"),
                                  "track": src.get("track"), "design_key": dk})
    tests = {}
    for dk, (design, uses) in sorted(todo.items()):
        arm0 = uses[0].split("|")[0]
        ld = locked_of(design, arm0, P)
        ev = evaluate_locked(inst, ts, ld, P)
        met = csp_metrics(ev)
        met["within_fleet_domain"] = bool(ld.fleet <= P.fleet_cap and
                                          all(1 <= v <= P.vmax for v in ld.V))
        ddir = os.path.join(rdir, "test", dk)
        os.makedirs(ddir, exist_ok=True)
        primary = any(u.startswith(PRIMARY_PREFIXES) and "#s" not in u and "~nohist" not in u
                      for u in uses)
        if spec.records and primary:
            ev.save(ddir)
        # after the records: DesignEval.save writes its own, smaller aggregate file
        np.savez_compressed(os.path.join(ddir, "scenario_metrics.npz"), **csp_arrays(ev))
        _dump(os.path.join(ddir, "design.json"), {**ld.to_json(), "uses": uses})
        _dump(os.path.join(ddir, "test_metrics.json"), met)
        tests[dk] = {"uses": uses, "design": design, "metrics": {
            k: met[k] for k in ("provider_total_rate", "provider_nonfleet_rate", "fleet_cost_rate",
                                "fleet", "k", "mean_wait_h", "mean_ride_h", "mean_total_h",
                                "p95_wait_h", "p95_total_h", "p90_total_h",
                                "worst_district_p95_wait_min", "worst_district_mean_total_min",
                                "late_dispatch_frac", "tour_cycle_exceed_frac", "deferred_frac",
                                "clearance_h_mean", "post_closing_vehicle_h_per_scen",
                                "insufficient", "within_fleet_domain", "route", "overall_exceed")},
                       "districts": [{kk: x[kk] for kk in ("n", "V", "headway_min", "mean_total_min",
                                                           "p95_wait_min", "exceed", "late_frac",
                                                           "tour_cycle_exceed_frac")}
                                     for x in met["districts"]]}
    # status per arm and pair on the requested limits (point estimates on test)
    status = {}
    for arm, per in sel["arms"].items():
        for tag, res in per.items():
            if res.get("design") is None:
                status.setdefault(arm, {})[tag] = res.get("status")
                continue
            t = tests[design_key(res["design"])]
            tT, tW = (float(x) for x in tag.split("/"))
            if t["metrics"]["insufficient"]:
                st = "insufficient service evidence"
            else:
                okm = all(d["mean_total_min"] <= tT + LIMIT_TOL for d in t["districts"])
                okw = all(d["p95_wait_min"] <= tW + LIMIT_TOL for d in t["districts"])
                st = "selected/test-pass" if (okm and okw) else "selected/test-violation"
            status.setdefault(arm, {})[tag] = st
    out = {"version": CSP_VERSION, "regime": spec.to_json(), "fingerprint": spec.fingerprint(),
           "code": code_hash(),
           "selection_digest": {"library": sel["library_digest"],
                                "validation": sel["validation_digest"]},
           "scenario_sets": dict(sel["scenario_sets"], test=set_info(ts)),
           "tests": tests, "status": status, "historical_benchmarks": hist_rows,
           "runtime_s": time.perf_counter() - t0}
    _dump(out_path, out)
    log(f"{spec.rid}: tested {len(tests)} distinct designs ({out['runtime_s']:.0f}s)")
    return out
