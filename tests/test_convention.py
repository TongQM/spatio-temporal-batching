#!/usr/bin/env python3
"""Provider cost must be a TOTAL across the region in every evaluator.

Cross-mode comparison is part of this paper's contribution, so every service
mode has to report provider travel in the same units.  base.py previously
weighted its provider terms by district demand mass while fully_od, vcc,
carlsson and fr_detour all reported totals, which understated the joint
methods' provider cost by roughly the district count and reversed at least one
published comparison (Joint vs SP-Lit).

Run:  python tests/test_convention.py
"""
import os, re, sys, pathlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

_fail = []


def check(name, fn):
    try:
        fn(); print(f"  PASS  {name}")
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}"); _fail.append(name)


def test_base_provider_terms_are_not_demand_weighted():
    src = pathlib.Path("lib/baselines/base.py").read_text()
    for term in ("acc_linehaul", "acc_in_district", "acc_odd", "acc_fleet"):
        m = re.search(rf"^\s*{term}\s*=\s*(.+)$", src, re.M)
        assert m, f"{term} not found"
        line = m.group(1)
        assert "p_dist" not in line, (
            f"{term} is demand-weighted: {line.strip()}. Provider quantities are "
            f"totals across the region; other evaluators report totals.")


def test_base_user_terms_stay_demand_weighted():
    """User time is an average over users, so it MUST stay weighted."""
    src = pathlib.Path("lib/baselines/base.py").read_text()
    for term in ("acc_wait", "acc_invehicle"):
        m = re.search(rf"^\s*{term}\s*=\s*(.+)$", src, re.M)
        assert m and "p_dist" in m.group(1), f"{term} must stay demand-weighted"


def test_per_scenario_matches_reported_quantity():
    """SE replicates must be in the same units as the reported cost."""
    src = pathlib.Path("lib/baselines/base.py").read_text()
    m = re.search(r"_in_district_per_scen = \((.*?)\)\.sum\(axis=1\)", src, re.S)
    assert m, "_in_district_per_scen not found"
    assert "p_dist" not in m.group(1), (
        "per-scenario replicates are demand-weighted but the reported "
        "in_district_cost is a total; the standard error would not match.")


if __name__ == "__main__":
    print("provider/user aggregation convention")
    check("base provider terms are totals", test_base_provider_terms_are_not_demand_weighted)
    check("base user terms stay weighted", test_base_user_terms_stay_demand_weighted)
    check("SE replicates match reported units", test_per_scenario_matches_reported_quantity)
    print()
    if _fail:
        print(f"FAILED {len(_fail)}: {', '.join(_fail)}"); sys.exit(1)
    print("All passed.")
