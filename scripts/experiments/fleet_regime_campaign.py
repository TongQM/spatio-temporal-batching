#!/usr/bin/env python3
"""Runner for plan fleet_regime_v1 (experiment-design-fleet-regime.md).

Stages (run from the repository root):

    pilot        two cells, pilot namespaces, few scenarios: timing and sanity
    synthetic    5x5 grids: uniform/near/far x Lambda {25,100} x w {1,10} x k {1..4}
    pittsburgh   25 block groups: Lambda {25,50,100} x w {1,3,10} x k {1..4}
    status       finished and failed units

Outputs go to results/fleet_regime/<campaign>/.  A finished cell has
cells/<cell_id>/status.json and is skipped on rerun.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from lib.campaign.fleet_regime import FRConfig, run_unit  # noqa: E402
from three_point_campaign import code_fingerprint, environment, make_instance  # noqa: E402


def units_for(stage):
    if stage == "synthetic":
        return [({"kind": "grid", "n": 5, "profile": p}, L, k, (1.0, 10.0))
                for p in ("uniform", "near", "far") for L in (25.0, 100.0) for k in (1, 2, 3, 4)]
    if stage == "pittsburgh":
        return [({"kind": "pittsburgh"}, L, k, (1.0, 3.0, 10.0))
                for L in (25.0, 50.0, 100.0) for k in (1, 2, 3, 4)]
    if stage == "pilot":
        return [({"kind": "grid", "n": 5, "profile": "far"}, 100.0, 3, (1.0,)),
                ({"kind": "pittsburgh"}, 50.0, 3, (3.0,))]
    raise ValueError(stage)


def uid(spec, L, k):
    tag = spec.get("profile", spec["kind"])
    return f"{tag}_L{L:g}_k{k}"


def _worker(args):
    spec, L, k, wrs, cfg_dict, out_root = args
    cfg = FRConfig(**cfg_dict)
    u = uid(spec, L, k)
    os.makedirs(os.path.join(out_root, "logs"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "units"), exist_ok=True)
    fh = open(os.path.join(out_root, "logs", u + ".log"), "a")

    def log(msg):
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        fh.flush()
    t0 = time.time()
    try:
        inst = make_instance(spec)
        log(f"start {inst.name} L={L} k={k} wrs={wrs}")
        s = run_unit(inst, L, k, wrs, cfg, out_root, log=log)
        with open(os.path.join(out_root, "units", u + ".done"), "w") as d:
            json.dump({"spec": spec, "Lambda": L, "k": k, "wrs": wrs, "runtime_s": time.time() - t0, **s}, d)
        return u, "ok", time.time() - t0
    except Exception as e:
        log("FAILED\n" + traceback.format_exc())
        with open(os.path.join(out_root, "units", u + ".failed"), "w") as d:
            d.write(traceback.format_exc())
        return u, f"failed: {e!r}", time.time() - t0
    finally:
        fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "synthetic", "pittsburgh", "status"])
    ap.add_argument("--campaign", default="fr_main")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--time_cap", type=float, default=300.0)
    ap.add_argument("--max_restarts", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--reuse_E", default="", help="campaign name whose Track E designs and test results are reused")
    args = ap.parse_args()
    out_root = os.path.join(ROOT, "results", "fleet_regime", args.campaign)
    os.makedirs(out_root, exist_ok=True)
    if args.stage == "status":
        d = os.path.join(out_root, "units")
        fs = os.listdir(d) if os.path.isdir(d) else []
        print(sum(f.endswith(".done") for f in fs), "done,", sum(f.endswith(".failed") for f in fs), "failed")
        return
    try:
        os.setpgrp()
    except OSError:
        pass
    with open(os.path.join(out_root, "runner.pgid"), "w") as fh:
        fh.write(str(os.getpgrp()))
    reuse = os.path.join(ROOT, "results", "fleet_regime", args.reuse_E) if args.reuse_E else ""
    cfg = FRConfig(time_cap=args.time_cap, max_restarts=args.max_restarts, n_test=args.n_test, reuse_E=reuse)
    if args.stage == "pilot":
        cfg = FRConfig(design_ns="pilot-design", val_ns="pilot-validation", test_ns="pilot-eval",
                       n_design=8, n_val=8, n_test=args.n_test, time_cap=args.time_cap,
                       max_restarts=args.max_restarts)
    units = units_for(args.stage)
    man_p = os.path.join(out_root, "manifest.json")
    man = json.load(open(man_p)) if os.path.exists(man_p) else {}
    man[args.stage] = {"config": cfg.to_json(), "units": [uid(u[0], u[1], u[2]) for u in units],
                       "started": time.strftime("%Y-%m-%d %H:%M:%S"), "code": code_fingerprint(),
                       "environment": environment(), "plan": "experiment-design-fleet-regime.md (fleet_regime_v1)"}
    json.dump(man, open(man_p, "w"), indent=1, default=str)
    tasks = [(spec, L, k, wrs, cfg.__dict__.copy(), out_root) for spec, L, k, wrs in units]
    # longest units first: Pittsburgh and large k
    tasks.sort(key=lambda t: (-(t[0]["kind"] == "pittsburgh"), -t[2], -t[1]))
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for f in as_completed(futs):
            u, msg, dt = f.result()
            print(f"{time.strftime('%H:%M:%S')} {u}: {msg} ({dt / 60:.1f} min)", flush=True)
    man = json.load(open(man_p))
    man[args.stage]["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(man, open(man_p, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
