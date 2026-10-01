#!/usr/bin/env python3
"""Campaign runner for experiment plan v3.2 (three research points).

Stages (run from the repository root):

    validate     3x3 exact benchmark and comparability checks
    pilot        eight-scenario pilot on the six audit cells, runtime estimate
    synthetic    5x5 internal grid: 3 profiles x Lambda {25,100} x w {1,10} x k {1..4}
    pittsburgh   25-group footprint: Lambda {25,50,100} x w {1,3,10} x k {1..4}
    odd          constraint-compensation extension (5x5, Lambda 50, w 3, k 3)
    feasibility  exact 3x3 fleet-budget feasibility classification
    status       list finished and pending units

Outputs go to results/three_points/<campaign_id>/ as the plan's section 5 lays out.
Every unit is resumable: a finished cell has cells/<cell_id>/status.json.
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

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402

from lib.campaign.cells import Config, run_unit  # noqa: E402
from lib.campaign.instance import odd_map, pittsburgh, synthetic_grid  # noqa: E402

AUDIT_CELLS = [  # plan section 3, search-attribution audit (frozen)
    ({"kind": "grid", "n": 5, "profile": "uniform"}, 100.0, 1.0, 4),
    ({"kind": "grid", "n": 5, "profile": "uniform"}, 100.0, 10.0, 4),
    ({"kind": "grid", "n": 5, "profile": "far"}, 100.0, 1.0, 4),
    ({"kind": "grid", "n": 5, "profile": "far"}, 100.0, 10.0, 4),
    ({"kind": "pittsburgh"}, 25.0, 3.0, 3),
    ({"kind": "pittsburgh"}, 100.0, 3.0, 3),
]
MARGINS = {  # provisional practical margins (plan section 5), frozen before test inspection
    "score_frac": 0.02, "provider_frac": 0.02, "mean_user_min": 1.0,
    "p95_user_min": 5.0, "fleet": 1.0,
    "references": {"B-D": "A", "A-B": "A", "I_diff": "R_C", "I_rule": "U_Q"},
    "reference_source": "pilot/design values of the reference arm",
}


def make_instance(spec):
    if spec["kind"] == "grid":
        inst = synthetic_grid(spec["n"], spec["profile"], spec.get("depot", "sw"))
    elif spec["kind"] == "pittsburgh":
        inst = pittsburgh()
    else:
        raise ValueError(spec)
    if spec.get("odd"):
        o = spec["odd"]
        inst = inst.with_odd(odd_map(spec["n"], o["map"]), o["scale"], o["map"])
    return inst


def unit_id(spec, L, k, tag="", cfg=None):
    s = json.dumps(spec, sort_keys=True)
    c = "" if cfg is None else "_c" + hashlib.sha1(json.dumps(cfg.to_json(), sort_keys=True,
                                                              default=str).encode()).hexdigest()[:6]
    return f"{tag}{hashlib.sha1(s.encode()).hexdigest()[:8]}_L{L:g}_k{k}{c}"


def _worker(args):
    spec, L, k, wrs, cfg_dict, out_root, uid, seeds, phase = args
    import io
    cfg = Config(**cfg_dict)
    logp = os.path.join(out_root, "logs", uid + ".log")
    os.makedirs(os.path.dirname(logp), exist_ok=True)
    fh = open(logp, "a")

    def log(msg):
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        fh.flush()
    t0 = time.time()
    try:
        inst = make_instance(spec)
        log(f"start {phase} {inst.name} L={L} k={k} wrs={wrs} seeds={seeds}")
        s = run_unit(inst, L, k, wrs, cfg, out_root, log=log, seeds=seeds, phase=phase)
        with open(os.path.join(out_root, "units", uid + ".done"), "w") as d:
            json.dump({"spec": spec, "Lambda": L, "k": k, "wrs": wrs,
                       "runtime_s": time.time() - t0, **s}, d)
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20  # macOS: bytes
        log(f"peak RSS {peak:.0f} MB")
        return uid, f"ok (peak {peak:.0f} MB)", time.time() - t0
    except Exception as e:  # keep the pool alive; record the failure
        import traceback
        log("FAILED\n" + traceback.format_exc())
        with open(os.path.join(out_root, "units", uid + ".failed"), "w") as d:
            d.write(traceback.format_exc())
        return uid, f"failed: {e!r}", time.time() - t0
    finally:
        fh.close()


def code_fingerprint():
    def run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, stderr=subprocess.DEVNULL).decode()
        except Exception:
            return ""
    rev = run(["git", "rev-parse", "HEAD"]).strip()
    diff = run(["git", "diff"])
    untracked = run(["git", "ls-files", "--others", "--exclude-standard"])
    h = hashlib.sha256()
    h.update(diff.encode())
    for f in sorted(untracked.split()):
        if f.endswith(".py"):
            try:
                h.update(open(os.path.join(ROOT, f), "rb").read())
            except OSError:
                pass
    return {"revision": rev, "dirty_fingerprint": h.hexdigest()[:16],
            "dirty_files": [l for l in run(["git", "status", "--short"]).splitlines()]}


def environment():
    import numba
    import scipy
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "numba": numba.__version__,
            "platform": platform.platform(),
            "threads": {k: os.environ.get(k) for k in
                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS")},
            "gurobi": "not used by the campaign (closed-form radius-0 objective)"}


def write_manifest(out_root, stage, cfg, units, extra=None):
    os.makedirs(out_root, exist_ok=True)
    path = os.path.join(out_root, "manifest.json")
    man = json.load(open(path)) if os.path.exists(path) else {"stages": {}}
    man.update({"plan": "experiment-design-three-points.md v3.2 (2026-09-29)",
                "validation_note": "experiment-design-v3.2-validation.md",
                "code": code_fingerprint(), "environment": environment(),
                "declared": {
                    "distance": "Euclidean centroid km in design and simulation (note B1)",
                    "calibrated_M_fleet_sensitivity": "on, label +cal (note B2)",
                    "E_physical_sensitivity": "off (note B11)",
                    "phi_depot_cost": 0.0, "wv_cost_per_km": 1.0, "beta": 0.7120,
                    "walk": "zero for all internal arms",
                    "tie_tolerance": 1e-9,
                    "tie_rules": "scores within 1e-9 are tied; prefer smaller total fleet, then "
                                 "smaller k, then canonical labels. Within a threshold, each district "
                                 "takes its least fleet, then its own best score (its own optimum).",
                    "shortlist": "5 lowest design-score distinct designs per exact-k E arm and seed",
                    "reference_anchors_min": list(cfg.anchors),
                    "odd_maps": {"contiguous": "(row,col) (1,3),(1,4),(2,3),(2,4)",
                                 "dispersed": "(row,col) (0,4),(4,0),(2,2),(3,3)"},
                    "audit_cells": AUDIT_CELLS, "practical_margins": MARGINS,
                    "inference": {"bootstrap": 2000, "level": 0.95,
                                  "formal": "projection of simultaneous component bands",
                                  "family": "six audit cells: B-D and I_diff, per score track",
                                  "diagnostic": "percentile intervals"},
                    "horizon_sensitivity": "24 h on Pittsburgh L25 and L100, w3, k3"}})
    man["stages"][stage] = {"config": cfg.to_json(), "n_units": len(units),
                            "started": time.strftime("%Y-%m-%d %H:%M:%S"), **(extra or {})}
    with open(path, "w") as fh:
        json.dump(man, fh, indent=1, default=str)


def _write_input(inst, out_root):
    """inputs/: footprint, demand masses, exposure map, hashes (plan section 5)."""
    d = os.path.join(out_root, "inputs")
    os.makedirs(d, exist_ok=True)
    rec = {**inst.describe(), "block_ids": list(inst.block_ids),
           "full_ids": inst.full_ids, "pos_km": inst.pos_km.tolist(),
           "area_km2": inst.area_km2.tolist(), "prob": inst.prob.tolist(),
           "omega": inst.omega.tolist(), "odd_scale": inst.odd_scale,
           "neighbors": inst.neighbors}
    with open(os.path.join(d, f"{inst.name.replace('|', '_')}.json"), "w") as fh:
        json.dump(rec, fh, default=str)


def run_units(units, cfg, out_root, jobs, stage):
    """Two waves: per-(cell, seed) searches in parallel, then per-unit selection/test."""
    os.makedirs(os.path.join(out_root, "units"), exist_ok=True)
    done = lambda uid: os.path.exists(os.path.join(out_root, "units", uid + ".done"))
    search, final = [], []
    for spec, L, k, wrs in units:
        uid = unit_id(spec, L, k, tag=stage + "_", cfg=cfg)
        if done(uid):
            continue
        if k > 1:
            for wr in wrs:
                for seed in cfg.seeds:
                    sid = f"{uid}_wr{wr:g}_s{seed}.search"
                    if not done(sid):
                        search.append((spec, L, k, [wr], cfg.__dict__.copy(), out_root, sid,
                                       [seed], "search"))
        final.append((spec, L, k, list(wrs), cfg.__dict__.copy(), out_root, uid, None, "all"))
    t0 = time.time()
    # references first, in this process: deterministic, fast, and never raced
    from lib.campaign.cells import build_reference
    seen = set()
    for spec, L, k, wrs in units:
        key = (json.dumps(spec, sort_keys=True), L, k)
        if key in seen:
            continue
        seen.add(key)
        inst = make_instance(spec)
        for a in cfg.anchors:
            build_reference(inst, L, k, a, cfg, os.path.join(out_root, "references"))
        _write_input(inst, out_root)
    print(f"[{stage}] references ready ({time.time() - t0:.0f}s)", flush=True)
    for wave, todo in (("search", search), ("final", final)):
        for attempt in range(3):
            todo = [a for a in todo if not done(a[6])]
            if not todo:
                break
            print(f"[{stage}] wave {wave} attempt {attempt + 1}: {len(todo)} tasks, jobs={jobs}",
                  flush=True)
            todo.sort(key=lambda a: (-a[2], a[0]["kind"] != "pittsburgh"))
            try:
                with ProcessPoolExecutor(max_workers=jobs) as ex:
                    futs = {ex.submit(_worker, a): a for a in todo}
                    for f in as_completed(futs):
                        try:
                            uid, st, dt = f.result()
                        except Exception as e:     # e.g. a worker killed by the OS
                            uid, st, dt = futs[f][6], f"lost: {e!r}", 0.0
                        print(f"[{stage}] {uid}: {st} ({dt:.0f}s, elapsed {time.time() - t0:.0f}s)",
                              flush=True)
            except Exception as e:
                print(f"[{stage}] pool failed: {e!r}; retrying unfinished tasks", flush=True)
            jobs = max(1, jobs // 2) if any(not done(a[6]) for a in todo) else jobs


def units_for(stage):
    if stage == "pilot":
        out = []
        for spec, L, wr, k in AUDIT_CELLS:
            out.append((spec, L, k, [wr]))
            out.append((spec, L, 1, [wr]))
        # merge duplicates of (spec, L, k)
        merged = {}
        for spec, L, k, wrs in out:
            key = (json.dumps(spec, sort_keys=True), L, k)
            merged.setdefault(key, (spec, L, k, []))[3].extend(w for w in wrs if w not in merged[key][3])
        return list(merged.values())
    if stage == "synthetic":
        return [({"kind": "grid", "n": 5, "profile": p}, L, k, [1.0, 10.0])
                for p in ("uniform", "near", "far") for L in (25.0, 100.0) for k in (1, 2, 3, 4)]
    if stage == "pittsburgh":
        return [({"kind": "pittsburgh"}, L, k, [1.0, 3.0, 10.0])
                for L in (25.0, 50.0, 100.0) for k in (1, 2, 3, 4)]
    if stage == "odd":
        u = [({"kind": "grid", "n": 5, "profile": "uniform"}, 50.0, 3, [3.0])]
        for mp in ("contiguous", "dispersed"):
            for s in (0.5, 2.0):
                u.append(({"kind": "grid", "n": 5, "profile": "uniform",
                           "odd": {"map": mp, "scale": s}}, 50.0, 3, [3.0]))
        return u
    raise ValueError(stage)


# ------------------------------------------------------------------ external
EXTERNAL_AUDIT = [(25.0, 1.0), (25.0, 10.0), (100.0, 1.0), (100.0, 10.0)]


def _ext_worker(a):
    spec, L, wr, cap, audit, tag, H, cfg_dict, out_root = a
    from lib.campaign.external import run_external_cell
    cfg = Config(**cfg_dict)
    t0 = time.time()
    try:
        inst = make_instance(spec)
        run_external_cell(inst, L, wr, cfg, out_root, fleet_cap=cap, audit=audit, tag=tag,
                          horizon_h=H, log=lambda m: None)
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        return f"{spec.get('profile', spec['kind'])} L{L:g} w{wr:g} cap{cap}{tag}", f"ok (peak {peak:.0f} MB)", time.time() - t0
    except Exception:
        import traceback
        return f"{spec} L{L} w{wr} cap{cap}{tag}", "failed: " + traceback.format_exc()[-800:], time.time() - t0


def external_tasks(stage, cfg, out_root):
    tasks = []
    d = cfg.__dict__.copy()
    if stage == "external":
        pg = {"kind": "pittsburgh"}
        for L in (25.0, 50.0, 100.0):
            for wr in (1.0, 3.0, 10.0):
                audit = (L, wr) in EXTERNAL_AUDIT
                tasks.append((pg, L, wr, 12, audit, "", None, d, out_root))
        for L, wr in EXTERNAL_AUDIT:            # 24-hour closing-time sensitivity
            d24 = dict(d, n_test=max(50, cfg.n_test // 4))
            tasks.append((pg, L, wr, 12, False, "__H24", 24.0, d24, out_root))
        # 4x search budget for the joint architecture's partition search
        d4 = dict(d, max_restarts=4 * cfg.max_restarts, time_cap=4 * cfg.time_cap)
        for L, wr in EXTERNAL_AUDIT:
            tasks.append((pg, L, wr, 12, False, "__budget4x", None, d4, out_root))
    else:
        for prof in ("uniform", "near", "far"):
            for L in (25.0, 100.0):
                for wr in (1.0, 10.0):
                    for cap in (3, 6):
                        tasks.append(({"kind": "grid", "n": 5, "profile": prof}, L, wr, cap,
                                      False, "", None, d, out_root))
        for prof in ("uniform", "near", "far"):   # central-depot geometry sensitivity
            for wr in (1.0, 10.0):
                tasks.append(({"kind": "grid", "n": 5, "profile": prof, "depot": "center"},
                              100.0, wr, 6, False, "", None, d, out_root))
    return tasks


def run_external_stage(stage, cfg, out_root, jobs):
    tasks = external_tasks(stage, cfg, out_root)
    write_manifest(out_root, stage, cfg, tasks, {"external_audit_cells": EXTERNAL_AUDIT})
    # partitions first, serially per footprint: Carlsson cuts and joint searches are cached
    t0 = time.time()
    print(f"[{stage}] {len(tasks)} external cells, jobs={jobs}", flush=True)
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for f in as_completed([ex.submit(_ext_worker, a) for a in tasks]):
            name, st, dt = f.result()
            print(f"[{stage}] {name}: {st} ({dt:.0f}s, elapsed {time.time() - t0:.0f}s)", flush=True)


# --------------------------------------------------------------- audits
def _audit_worker(a):
    spec, L, wr, k, seed, cfg_dict, pilot_root, out_root = a
    from lib.campaign.audit import search_audit_seed
    from lib.campaign.cells import _jdump
    import pickle
    cfg = Config(**cfg_dict)
    inst = make_instance(spec)
    cid = f"{inst.name}__L{L:g}__wr{wr:g}__k{k}"
    base = os.path.join(pilot_root, "cells", cid, "_search")
    A = pickle.load(open(os.path.join(base, f"M_{seed}_A.pkl"), "rb"))["labels"]
    D = pickle.load(open(os.path.join(base, f"M_{seed}_D.pkl"), "rb"))["labels"]
    cell = json.load(open(os.path.join(pilot_root, "cells", cid, "cell.json")))
    ref = tuple(cell["reference"][str(cfg.anchors[0])]["labels"]) if str(cfg.anchors[0]) in cell["reference"] \
        else tuple(cell["reference"][list(cell["reference"])[0]]["labels"])
    P = cfg.params(L, wr)
    r = search_audit_seed(inst, P, k, seed, A, D, ref, cfg)
    r.update({"cell_id": cid})
    from lib.campaign.audit import menu_audit
    r["menu_audit_primary_designs"] = menu_audit(inst, P, A, D)
    _jdump(os.path.join(out_root, "audit", "search", f"{cid}__s{seed}.json"), r)
    return cid, seed, r["runtime_s"]


def _posthoc_worker(a):
    spec, L, wr, cfg_dict, out_root = a
    from lib.campaign.external import run_posthoc_joint_S
    r = run_posthoc_joint_S(make_instance(spec), L, wr, Config(**cfg_dict), out_root,
                            log=lambda m: None)
    return f"posthoc L{L:g} w{wr:g}: k={r.get('k')} S={r.get('test', {}).get('S_sys')} ({r['runtime_s']:.0f}s)"


def run_search_audit(cfg, out_root, jobs):
    tasks = []
    for spec, L, wr, k in AUDIT_CELLS:
        for seed in cfg.seeds:
            tasks.append((spec, L, wr, k, seed, cfg.__dict__.copy(), out_root, out_root))
    write_manifest(out_root, "audit", cfg, tasks)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        for f in as_completed([ex.submit(_audit_worker, a) for a in tasks]):
            cid, seed, dt = f.result()
            print(f"[audit] {cid} seed {seed}: {dt:.0f}s (elapsed {time.time() - t0:.0f}s)", flush=True)


def _cov_worker(a):
    kind, case, S, n_data = a
    from lib.campaign.audit import coverage_case, coverage_tail
    return coverage_tail(S=S, n_data=n_data) if kind == "tail" else coverage_case(case, S=S, n_data=n_data)


def run_coverage(out_root, jobs, S=None):
    from lib.campaign.cells import _jdump
    man = json.load(open(os.path.join(out_root, "manifest.json")))
    S = S or man.get("frozen", {}).get("n_test", 400)
    tasks = [("case", c, S, 1000) for c in ("distinct", "near_tied", "tied")] + [("tail", None, S, 1000)]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        res = list(ex.map(_cov_worker, tasks))
    _jdump(os.path.join(out_root, "audit", "coverage.json"), res)
    for r in res:
        print(r["case"], {k: round(v["coverage"], 3) for k, v in r["results"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["validate", "pilot", "synthetic", "pittsburgh", "odd",
                                      "feasibility", "external", "external-synth", "audit",
                                      "coverage", "external-posthoc", "status"])
    ap.add_argument("--campaign", default="v32_main")
    ap.add_argument("--jobs", type=int, default=9)
    ap.add_argument("--time_cap", type=float, default=300.0)
    ap.add_argument("--max_restarts", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=50)
    args = ap.parse_args()
    out_root = os.path.join(ROOT, "results", "three_points", args.campaign)
    # One process group for the runner and its workers, so `kill -- -<pgid>`
    # stops all of them; spawned workers do not carry the script name, and a
    # pkill on it left the first pilot's workers running.
    try:
        os.setpgrp()
    except OSError:
        pass
    os.makedirs(out_root, exist_ok=True)
    with open(os.path.join(out_root, "runner.pgid"), "w") as fh:
        fh.write(str(os.getpgrp()))

    if args.stage == "validate":
        from lib.campaign.benchmark import run_validation
        rep = run_validation(os.path.join(out_root, "validation"))
        print(json.dumps(rep["summary"], indent=1))
        return
    if args.stage == "feasibility":
        from lib.campaign.benchmark import run_feasibility
        rep = run_feasibility(os.path.join(out_root, "feasibility"))
        print(json.dumps(rep["summary"], indent=1))
        return
    if args.stage == "status":
        d = os.path.join(out_root, "units")
        done = [f for f in os.listdir(d) if f.endswith(".done")] if os.path.isdir(d) else []
        failed = [f for f in os.listdir(d) if f.endswith(".failed")] if os.path.isdir(d) else []
        print(f"{len(done)} done, {len(failed)} failed")
        return

    cfg = Config(time_cap=args.time_cap, max_restarts=args.max_restarts, n_test=args.n_test)
    if args.stage in ("external", "external-synth"):
        run_external_stage(args.stage, cfg, out_root, args.jobs)
        return
    if args.stage == "audit":
        run_search_audit(cfg, out_root, args.jobs)
        return
    if args.stage == "external-posthoc":
        tasks = [({"kind": "pittsburgh"}, L, wr, cfg.__dict__.copy(), out_root)
                 for L in (25.0, 50.0, 100.0) for wr in (1.0, 3.0, 10.0)]
        man = json.load(open(os.path.join(out_root, "manifest.json")))
        man.setdefault("posthoc", {})["X_joint_S"] = (
            "added after the preregistered external results were read: our partition search under "
            "S_sys (Track S, policy D), k 1..6, warm-started from the Track M joint partition and "
            "Carlsson's territory with the same k; same budget and external scenario sets. "
            "Exploratory; the preregistered comparison is unchanged.")
        json.dump(man, open(os.path.join(out_root, "manifest.json"), "w"), indent=1, default=str)
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for r in ex.map(_posthoc_worker, tasks):
                print(r, flush=True)
        return
    if args.stage == "coverage":
        run_coverage(out_root, args.jobs)
        return
    if args.stage == "pilot":
        cfg = Config(design_ns="pilot-design", cal_ns="pilot", val_ns="pilot-validation",
                     test_ns="pilot-eval", n_design=8, n_val=8, n_test=8, n_cal=8,
                     time_cap=args.time_cap, max_restarts=args.max_restarts)
    units = units_for(args.stage)
    write_manifest(out_root, args.stage, cfg, units)
    run_units(units, cfg, out_root, args.jobs, args.stage)


if __name__ == "__main__":
    main()
