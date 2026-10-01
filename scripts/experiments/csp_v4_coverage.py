#!/usr/bin/env python3
"""Plan v4 section 8.2: coverage of the implemented intervals on 1,000 independent
datasets per frozen synthetic inference case, with known targets.

    python scripts/experiments/csp_v4_coverage.py --campaign v4_csp_main --jobs 2
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def _case(a):
    case, n_data, S = a
    from lib.campaign.csp_stats import coverage_case
    t0 = time.time()
    r = coverage_case(case, n_data=n_data, S=S)
    r["runtime_s"] = time.time() - t0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="v4_csp_main")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--n_data", type=int, default=1000)
    ap.add_argument("--S", type=int, default=400)
    a = ap.parse_args()
    from lib.campaign.csp_stats import COVERAGE_CASES
    out = os.path.join(ROOT, "results", "three_points", a.campaign, "audit", "coverage.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        res = list(ex.map(_case, [(c, a.n_data, a.S) for c in COVERAGE_CASES]))
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
    for r in res:
        print(r["case"], {k: round(v["rate"], 3) for k, v in r["coverage"].items()},
              f"{r['runtime_s']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
