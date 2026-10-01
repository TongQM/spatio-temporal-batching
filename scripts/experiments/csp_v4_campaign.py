#!/usr/bin/env python3
"""Campaign runner for experiment plan v4 (cost with service protection).

Stages (run from the repository root, in this order):

    validate    benchmark checks on tiny instances (dev demand only)
    index       historical complete designs (v3.2 M/E/S and the CSP pilot)
    preflight   runtime of representative search units on dev demand
    freeze      write the frozen configuration into manifest.json
    search      search units of a module (design demand only)
    library     frozen libraries, validation scores and the lock (no test demand)
    test        draw test demand and evaluate every locked design
    exact       exact 3x3 tight-fleet module (search, lock and test)
    status      finished and pending work

Modules: core, control, audit6, arch4x, arch24, resource, odd (or "all").
Outputs go to results/three_points/<campaign>/.  Every unit is resumable.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

from lib.campaign.csp_regime import (GRID9, RegimeSpec, library_stage, make_instance,  # noqa: E402
                                     reference, regime_dir, search_unit, test_stage, unit_path)

HIST_SOURCES = ("results/three_points/v32_main", "results/cost_service_protection/2026-09-30-pilot")
GRIDS = ("uniform", "near", "far")
RATES = (25.0, 50.0, 100.0)
AUDIT6 = [("uniform", 25.0, 4), ("uniform", 100.0, 4), ("far", 25.0, 4), ("far", 100.0, 4),
          ("pittsburgh", 25.0, 3), ("pittsburgh", 100.0, 3)]
MARGINS = {"cost_frac": 0.02, "mean_min": 1.0, "fleet": 1.0,
           "references": {"B-D": "A", "A-B": "A", "I_diff": "R_C", "I_rule": "U_Q"},
           "reference_value": "design-set provider cost of the validation-selected reference arm"}
FAMILIES = {
    "F1": "six audit cells (plan 7.1) at 20/10: B-D and I_diff of the pooled baseline selections",
    "F2": "four architecture cells (plan 7.2): I_rule and O_D^K - O_Q^K, O_D^K - X_Q^K, "
          "O_D^K - X_R^K over K = {1,2,3,4}",
}


def _grid(profile, depot="sw"):
    return {"kind": "grid", "n": 5, "profile": profile, "depot": depot}


def _pgh(demand="population"):
    return {"kind": "pittsburgh"} if demand == "population" else {"kind": "pittsburgh", "demand": "area"}


def regimes(module: str, n_test: int = 400):
    out = []
    base = dict(n_test=n_test)
    if module in ("core", "all"):
        for inst, name in [(_grid(p), p) for p in GRIDS] + [(_pgh(), "pittsburgh")]:
            for L in RATES:
                out.append(RegimeSpec(rid=f"core__{name}__L{L:g}", module="core", inst=inst, Lambda=L,
                                      benchmark_history=True, **base))
    if module in ("control", "all"):
        for L in RATES:
            out.append(RegimeSpec(rid=f"control__uniform-center__L{L:g}", module="control",
                                  inst=_grid("uniform", "center"), Lambda=L, **base))
            out.append(RegimeSpec(rid=f"control__pittsburgh-area__L{L:g}", module="control",
                                  inst=_pgh("area"), Lambda=L, seed_key_of=_pgh(), **base))
    if module in ("audit6", "all"):
        for name, L, k in AUDIT6:
            inst = _pgh() if name == "pittsburgh" else _grid(name)
            # amendment 2: the expanded-budget library pools the baseline core regime's
            # candidates at every pair, so it is a superset of the baseline library
            out.append(RegimeSpec(rid=f"audit6__{name}__L{L:g}__k{k}", module="audit6", inst=inst,
                                  Lambda=L, limits=((20.0, 10.0),), ks=(k,), restarts=400,
                                  time_cap=1200.0, anchors=(60.0, 30.0, 120.0), fine_menu=True,
                                  carlsson=False,
                                  pool_from={"rid": f"core__{name}__L{L:g}",
                                             "limits": [list(x) for x in GRID9],
                                             "seeds": [11, 29, 47]}, **base))
    if module in ("arch4x", "all"):
        for L in (25.0, 100.0):
            out.append(RegimeSpec(rid=f"arch4x__pittsburgh__L{L:g}", module="arch4x", inst=_pgh(),
                                  Lambda=L, limits=((20.0, 10.0), (20.0, 15.0)),
                                  families=("C", "D", "Q", "Qb3", "Qb6", "Qb12t15", "Qb12t30"),
                                  restarts=400, time_cap=1200.0, policy_switch=True, **base))
    if module in ("arch24", "all"):
        for L in (25.0, 100.0):
            out.append(RegimeSpec(rid=f"arch24__pittsburgh__L{L:g}", module="arch24", inst=_pgh(),
                                  Lambda=L, horizon_h=24.0, limits=((20.0, 10.0), (20.0, 15.0)),
                                  restarts=400, time_cap=1200.0, **base))
    if module in ("resource", "all"):
        for p in GRIDS:
            for L in (25.0, 100.0):
                for cap in (3, 6):
                    out.append(RegimeSpec(rid=f"resource__{p}__L{L:g}__cap{cap}", module="resource",
                                          inst=_grid(p), Lambda=L, limits=((20.0, 10.0),),
                                          ks=tuple(k for k in (1, 2, 3, 4) if k <= cap),
                                          fleet_cap=cap, carlsson=False, **base))
    if module in ("odd", "all"):
        for mp in ("contiguous", "dispersed"):
            for sc in (0.5, 2.0):
                inst = dict(_grid("uniform"), odd={"map": mp, "scale": sc})
                out.append(RegimeSpec(rid=f"odd__{mp}__s{sc:g}", module="odd", inst=inst, Lambda=50.0,
                                      ks=(3,), families=("C", "D"), carlsson=False, **base))
    return out


# ------------------------------------------------------------------ helpers
def out_root(campaign):
    return os.path.join(ROOT, "results", "three_points", campaign)


def load_index(root):
    p = os.path.join(root, "historical_index.json")
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def code_state():
    def run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, stderr=subprocess.DEVNULL).decode()
        except Exception:
            return ""
    h = hashlib.sha256()
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(ROOT, "lib", "campaign"))
                   for f in fs if f.endswith(".py"))
    files += [os.path.join(ROOT, "lib", "sim_metrics.py"), os.path.join(ROOT, "lib", "crn.py"),
              os.path.abspath(__file__)]
    per = {}
    for f in files:
        with open(f, "rb") as fh:
            b = fh.read()
        per[os.path.relpath(f, ROOT)] = hashlib.sha256(b).hexdigest()[:16]
        h.update(b)
    return {"revision": run(["git", "rev-parse", "HEAD"]).strip(),
            "dirty_files": run(["git", "status", "--short"]).splitlines(),
            "sources_sha256": h.hexdigest()[:20], "files": per}


def environment():
    import numba
    import numpy
    import scipy
    return {"python": platform.python_version(), "numpy": numpy.__version__,
            "scipy": scipy.__version__, "numba": numba.__version__, "platform": platform.platform(),
            "threads": {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                       "NUMBA_NUM_THREADS", "MKL_NUM_THREADS")},
            "gurobi": "not used (simulation-based nominal optimisation)"}


def _peak_mb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


def _search_task(a):
    spec_json, k, seed, root = a
    spec = RegimeSpec.from_json(spec_json)
    logp = os.path.join(root, "logs", f"{spec.rid}__k{k}_s{seed}.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    t0 = time.time()
    with open(logp, "a") as fh:
        def log(m):
            fh.write(f"{time.strftime('%H:%M:%S')} {m}\n")
            fh.flush()
        try:
            search_unit(spec, k, seed, root, load_index(root), log=log)
            log(f"peak RSS {_peak_mb():.0f} MB")
            return f"{spec.rid} k{k} s{seed}", f"ok (peak {_peak_mb():.0f} MB)", time.time() - t0
        except Exception:
            import traceback
            log("FAILED\n" + traceback.format_exc())
            return f"{spec.rid} k{k} s{seed}", "failed: " + traceback.format_exc()[-600:], time.time() - t0


def _stage_task(a):
    stage, spec_json, root = a
    spec = RegimeSpec.from_json(spec_json)
    logp = os.path.join(root, "logs", f"{spec.rid}__{stage}.log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    t0 = time.time()
    with open(logp, "a") as fh:
        def log(m):
            fh.write(f"{time.strftime('%H:%M:%S')} {m}\n")
            fh.flush()
        try:
            fn = library_stage if stage == "library" else test_stage
            fn(spec, root, load_index(root), log=log)
            return spec.rid, f"ok (peak {_peak_mb():.0f} MB)", time.time() - t0
        except Exception:
            import traceback
            log("FAILED\n" + traceback.format_exc())
            return spec.rid, "failed: " + traceback.format_exc()[-800:], time.time() - t0


def _exact_task(a):
    profile, L, root, n_test = a
    from lib.campaign.csp_exact import tight_fleet
    t0 = time.time()
    try:
        tight_fleet(profile, L, root, n_test=n_test, log=lambda m: None)
        return f"exact3 {profile} L{L:g}", "ok", time.time() - t0
    except Exception:
        import traceback
        return f"exact3 {profile} L{L:g}", "failed: " + traceback.format_exc()[-800:], time.time() - t0


def run_pool(fn, tasks, jobs, label):
    t0 = time.time()
    failed = []
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        futs = {ex.submit(fn, a): a for a in tasks}
        for f in as_completed(futs):
            try:
                name, st, dt = f.result()
            except Exception as e:           # a worker killed by the OS
                name, st, dt = str(futs[f][:3]), f"lost: {e!r}", 0.0
            if not st.startswith("ok"):
                failed.append(futs[f])
            print(f"[{label}] {name}: {st} ({dt:.0f}s, elapsed {time.time() - t0:.0f}s)", flush=True)
    return failed


def check_frozen(root, specs):
    p = os.path.join(root, "manifest.json")
    if not os.path.exists(p):
        raise SystemExit("run the freeze stage first")
    with open(p) as fh:
        man = json.load(fh)
    frozen = {r["rid"]: r["fingerprint"] for r in man["frozen"]["regimes"]}
    for s in specs:
        if frozen.get(s.rid) != s.fingerprint():
            raise SystemExit(f"{s.rid} differs from the frozen configuration; use a new campaign")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["validate", "index", "preflight", "freeze", "amend", "search",
                                      "library", "test", "exact", "status"])
    ap.add_argument("--note", default="")
    ap.add_argument("--campaign", default="v4_csp_main")
    ap.add_argument("--module", default="all")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--n_test", type=int, default=400)
    args = ap.parse_args()
    root = out_root(args.campaign)
    os.makedirs(root, exist_ok=True)
    try:
        os.setpgrp()                 # one process group: kill -- -<pgid> stops every worker
    except OSError:
        pass
    with open(os.path.join(root, "runner.pgid"), "w") as fh:
        fh.write(str(os.getpgrp()))
    specs = regimes(args.module, args.n_test)

    if args.stage == "validate":
        from lib.campaign.csp_exact import run_benchmarks
        rep = run_benchmarks(os.path.join(root, "validation"))
        print(json.dumps(rep["summary"], indent=1))
        return
    if args.stage == "index":
        from lib.campaign.csp_library import build_historical_index
        idx = build_historical_index(ROOT, HIST_SOURCES)
        with open(os.path.join(root, "historical_index.json"), "w") as fh:
            json.dump(idx, fh)
        print(f"{len(idx['designs'])} historical designs from {len(idx['files'])} files "
              f"(digest {idx['files_digest']}); skipped {len(idx['skipped'])}")
        return
    if args.stage == "preflight":
        run_preflight(root, args.jobs)
        return
    if args.stage == "freeze":
        freeze(root, args.n_test)
        return
    if args.stage == "amend":
        amend(root, args.n_test, args.note)
        return
    if args.stage == "status":
        for s in regimes("all", args.n_test):
            units = [(k, sd) for k in s.ks if k >= 2 for sd in s.seeds]
            done = sum(os.path.exists(unit_path(root, s, k, sd)) for k, sd in units)
            lib = os.path.exists(os.path.join(regime_dir(root, s), "selection.json"))
            tst = os.path.exists(os.path.join(regime_dir(root, s), "result.json"))
            print(f"{s.rid:45s} search {done}/{len(units)}  locked {lib}  tested {tst}")
        return
    check_frozen(root, specs)
    if args.stage == "search":
        # references first, here: deterministic, cached, never raced
        seen = set()
        for s in specs:
            inst = make_instance(s.inst)
            for k in s.ks:
                if k < 2:
                    continue
                for a in s.anchors:
                    key = (inst.geometry_hash(), s.Lambda, k, a)
                    if key not in seen:
                        seen.add(key)
                        reference(inst, s.Lambda, k, a, root)
        print(f"[search] {len(seen)} references ready", flush=True)
        tasks = [(s.to_json(), k, sd, root) for s in specs for k in s.ks if k >= 2 for sd in s.seeds
                 if not os.path.exists(unit_path(root, s, k, sd))]
        # heavy first: 24-hour and 4x units, then larger k
        tasks.sort(key=lambda a: (-a[0]["horizon_h"], -a[0]["restarts"], -a[1]))
        jobs = args.jobs
        for attempt in range(3):
            print(f"[search] attempt {attempt + 1}: {len(tasks)} units, jobs={jobs}", flush=True)
            tasks = run_pool(_search_task, tasks, jobs, "search")
            if not tasks:
                break
            jobs = max(1, jobs // 2)
        return
    if args.stage in ("library", "test"):
        fname = "selection.json" if args.stage == "library" else "result.json"
        tasks = [(args.stage, s.to_json(), root) for s in specs
                 if not os.path.exists(os.path.join(regime_dir(root, s), fname))]
        tasks.sort(key=lambda a: (-a[1]["horizon_h"], -len(a[1]["limits"])))
        failed = run_pool(_stage_task, tasks, args.jobs, args.stage)
        if failed:
            print(f"[{args.stage}] {len(failed)} failed", flush=True)
        return
    if args.stage == "exact":
        tasks = [(p, L, root, args.n_test) for p in ("uniform", "far") for L in RATES]
        run_pool(_exact_task, tasks, args.jobs, "exact")
        return


# ------------------------------------------------------------------ preflight and freeze
def run_preflight(root, jobs):
    """Development-only runtime of representative units (plan 6.1 and 10)."""
    pre = os.path.join(root, "preflight")
    picks = [("core__uniform__L25", 4), ("core__pittsburgh__L100", 4), ("core__far__L100", 3),
             ("arch24__pittsburgh__L100", 3), ("arch4x__pittsburgh__L100", 3)]
    specs = {s.rid: s for s in regimes("all")}
    tasks = []
    from dataclasses import replace
    for rid, k in picks:
        s = specs[rid]
        lims = ((20.0, 10.0), (15.0, 5.0)) if len(s.limits) > 2 else s.limits
        s = replace(s, rid="preflight__" + rid, design_ns="dev", limits=lims, seeds=(11,))
        tasks.append((s.to_json(), k, 11, pre))
    seen = set()
    for s_json, k, _, _ in tasks:
        s = RegimeSpec.from_json(s_json)
        inst = make_instance(s.inst)
        reference(inst, s.Lambda, k, 60.0, pre)
    t0 = time.time()
    run_pool(_search_task, tasks, jobs, "preflight")
    import pickle
    rows = []
    for s_json, k, sd, _ in tasks:
        s = RegimeSpec.from_json(s_json)
        with open(unit_path(pre, s, k, sd), "rb") as fh:
            u = pickle.load(fh)
        per = [dict(policy=p, limits=t, pass_=ps, runtime_s=r["runtime_s"], restarts=r["restarts"],
                    status=r["status"], evals=r["evals"]) for (p, t, ps), r in u["searches"].items()]
        rows.append({"unit": f"{s.rid} k{k}", "n_limits": len(s.limits), "runtime_s": u["runtime_s"],
                     "per_limit_s": u["runtime_s"] / len(s.limits), "searches": per})
    with open(os.path.join(pre, "preflight.json"), "w") as fh:
        json.dump({"elapsed_s": time.time() - t0, "units": rows}, fh, indent=1)
    for r in rows:
        caps = sum(1 for x in r["searches"] if x["status"] == "time_cap")
        print(f"{r['unit']:45s} {r['runtime_s']:7.0f}s total, {r['per_limit_s']:6.0f}s per pair, "
              f"{caps}/{len(r['searches'])} passes hit the time cap")


def amend(root, n_test, note):
    """Record a versioned amendment; refused once any validation or test set exists."""
    p = os.path.join(root, "manifest.json")
    with open(p) as fh:
        man = json.load(fh)
    locked = [s.rid for s in regimes("all", n_test)
              if os.path.exists(os.path.join(regime_dir(root, s), "selection.json"))]
    if locked:
        raise SystemExit(f"validation already accessed for {locked[:3]}...; amendments are closed")
    old = {r["rid"]: r["fingerprint"] for r in man["frozen"]["regimes"]}
    specs = regimes("all", n_test)
    changed = [s.rid for s in specs if old.get(s.rid) != s.fingerprint()]
    man.setdefault("amendments", []).append({
        "at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "code": code_state(),
        "regimes_changed": [{"rid": r, "old": old.get(r),
                             "new": next(s.fingerprint() for s in specs if s.rid == r)} for r in changed],
        "validation_or_test_accessed": False})
    man["frozen"]["regimes"] = [dict(s.to_json(), fingerprint=s.fingerprint()) for s in specs]
    with open(p, "w") as fh:
        json.dump(man, fh, indent=1, default=str)
    print(f"amendment {len(man['amendments'])} recorded; {len(changed)} regime fingerprints changed")


def freeze(root, n_test):
    p = os.path.join(root, "manifest.json")
    man = {}
    if os.path.exists(p):
        with open(p) as fh:
            man = json.load(fh)
        if "frozen" in man:
            raise SystemExit("already frozen; a new configuration needs a new campaign")
    idx = load_index(root)
    if idx is None:
        raise SystemExit("run the index stage first")
    val = os.path.join(root, "validation", "benchmarks.json")
    if not os.path.exists(val):
        raise SystemExit("run the validate stage first")
    with open(val) as fh:
        bench = json.load(fh)["summary"]
    if bench["failed"]:
        raise SystemExit(f"benchmark checks failed: {bench}")
    pre = os.path.join(root, "preflight", "preflight.json")
    specs = regimes("all", n_test)
    man.update({
        "plan": "experiment-design-three-points.md, v4 (three_points_plan_v4_csp, 2026-09-30)",
        "validation_note": "experiment-design-v4-validation.md",
        "code": code_state(), "environment": environment(),
        "frozen": {
            "at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "regimes": [dict(s.to_json(), fingerprint=s.fingerprint()) for s in specs],
            "namespaces": {"design": "csp-v4-design", "validation": "csp-v4-validation",
                           "test": "csp-v4-test", "development": "csp-v4-dev",
                           "inference_audit": "csp-v4-inference"},
            "counts": {"design": 20, "validation": 50, "test": n_test},
            "historical": {"sources": list(HIST_SOURCES), "files_digest": idx["files_digest"],
                           "n_designs": len(idx["designs"]), "n_files": len(idx["files"])},
            "benchmarks": bench,
            "preflight": json.load(open(pre)) if os.path.exists(pre) else None,
            "objective": "ell * sum V + sum_i nonfleet_i per horizon hour; phi(depot) = 0; "
                         "ell = 4 per vehicle-hour, 1 per km, 30 km/h",
            "service": "every district: pooled mean total <= tau_T and inverted-CDF p95 wait <= tau_W; "
                       "tolerance 1e-9 min",
            "grid": [list(x) for x in GRID9], "central_pair": [20.0, 10.0],
            "planning": "recurring: Poisson capacity and BHH return filters, eps 0.05, cycle c*V; "
                        "count: physical capacity and vehicle availability",
            "search": "per arm, exact k, pair and seed: 100 restarts or 300 s, split evenly into two "
                      "passes; pass 2 starts from the other recurring policy's pass-1 partitions "
                      "(count families from both); penalty descent through infeasible partitions",
            "candidates": "top-5 complete designs per arm/seed/pair/setting (ordinary, 90% buffered); "
                          "pooled across seeds and all pairs before validation",
            "margins": MARGINS, "families": FAMILIES,
            "inference": {"bootstrap": 2000, "cost_level": 0.95,
                          "service_levels": {"mean": 0.975, "exceedance": 0.975},
                          "bands": "max absolute centred deviation over the declared family",
                          "labels": ["observed violation", "observed pass, uncertainty unresolved",
                                     "supported at the declared simultaneous level",
                                     "insufficient service evidence"]},
            "tie_rule": "absolute cost tolerance 1e-9, then smaller fleet, smaller k, canonical design",
        }})
    with open(p, "w") as fh:
        json.dump(man, fh, indent=1, default=str)
    print(f"frozen {len(specs)} regimes")


if __name__ == "__main__":
    main()
