#!/usr/bin/env python3
"""Plan v4 analysis: results.json, report.md and the six figures.

    python scripts/experiments/csp_v4_analyze.py --campaign v4_csp_main
"""
import argparse
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="v4_csp_main")
    ap.add_argument("--no-figures", action="store_true")
    a = ap.parse_args()
    from lib.campaign.csp_report import build
    root = os.path.join(ROOT, "results", "three_points", a.campaign)
    res = build(root)
    print(f"{res['n_regimes']} regimes, {len(res['main'])} main rows -> {root}/analysis/")
    if not a.no_figures:
        from lib.campaign.csp_figures import build_figures
        for p in build_figures(root, res):
            print(p)


if __name__ == "__main__":
    main()
