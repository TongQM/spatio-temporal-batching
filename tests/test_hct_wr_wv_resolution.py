#!/usr/bin/env python3
"""Regression test: real_case HCT evaluation must resolve wr/wv from geodata.

Background
----------
Before the wr/wv threading refactor, `Partition._CQCP_benders` took no wr/wv
arguments and always read `self.geodata.wr_kmh` / `wv_kmh`.  The four
`evaluate_partition_objective(...)` call sites in `real_case/experiment.py`
passed hardcoded `wr=0.0` / `wr=1.0` and `wv=10.0`, which were silently
discarded.

After the refactor those arguments are forwarded into `_CQCP_benders`, so:
  * `wr=0.0` -> ZeroDivisionError at `wv/wr` (real_case/experiment.py:87, :605)
  * `wr=1.0` -> no crash, but different numbers than the published Nov-2025 run
    (real_case/experiment.py:538, :554)

This test pins the intended behaviour: the HCT path resolves wr/wv to the
geodata speeds, matching the pre-refactor run the paper reports.

Run:  python tests/test_hct_wr_wv_resolution.py
"""
import os
import re
import sys
import pathlib

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

import numpy as np

WALK_KMH = 5.04
VEHICLE_KMH = 18.710765208297367

_failures = []


def check(name, fn):
    try:
        fn()
        print(f"  PASS  {name}")
        return True
    except AssertionError as e:
        print(f"  FAIL  {name}: {e}")
        _failures.append(name)
        return False


def _resolve_wr_wv(geodata, wr, wv):
    """Mirror _CQCP_benders' resolution of caller-supplied wr/wv."""
    if wr is None:
        wr = getattr(geodata, "wr_kmh", None)
        if wr is None:
            wr = getattr(geodata, "wr", 1.0)
        wv = getattr(geodata, "wv_kmh", None)
        if wv is None:
            wv = getattr(geodata, "wv", 10.0)
    return wr, wv


class _FakeGeo:
    wr_kmh = WALK_KMH
    wv_kmh = VEHICLE_KMH


def test_none_resolves_to_geodata_speeds():
    wr, wv = _resolve_wr_wv(_FakeGeo(), None, None)
    assert abs(wr - WALK_KMH) < 1e-12, f"wr resolved to {wr}, expected {WALK_KMH}"
    assert abs(wv - VEHICLE_KMH) < 1e-12, f"wv resolved to {wv}, expected {VEHICLE_KMH}"


def test_zero_wr_survives_resolution_and_divides_by_zero():
    """Documents the bug mechanism: 0.0 is not None, so it is honoured."""
    wr, wv = _resolve_wr_wv(_FakeGeo(), 0.0, 10.0)
    assert wr == 0.0, "wr=0.0 should survive resolution (this is the bug)"
    try:
        np.sqrt(max(1.0, min(10.0, wv / wr)))
    except ZeroDivisionError:
        return
    raise AssertionError("expected ZeroDivisionError from wv/wr with wr=0.0")


def test_no_call_site_hardcodes_wr_wv():
    src = pathlib.Path("real_case/experiment.py").read_text()

    bad_kw = re.findall(r"wr=0\.0,\s*wv=10\.0", src)
    assert not bad_kw, f"{len(bad_kw)} call site(s) still hardcode wr=0.0, wv=10.0"

    bad_pos = re.findall(r"prob,\s*1\.0,\s*1\.0,\s*10\.0,\s*0\.7120", src)
    assert not bad_pos, f"{len(bad_pos)} call site(s) still pass positional 1.0, 1.0, 10.0"


def test_geodata_carries_published_speeds():
    from real_case.inputs import load_geodata, set_geodata_speeds
    geodata = load_geodata()
    wv_kmh, wr_kmh = set_geodata_speeds(
        geodata, "data/hct_routes.json",
        walk_kmh=WALK_KMH, vehicle_kmh=VEHICLE_KMH, compute_from_routes=False,
    )
    assert abs(wr_kmh - WALK_KMH) < 1e-12, f"wr_kmh={wr_kmh}"
    assert abs(wv_kmh - VEHICLE_KMH) < 1e-12, f"wv_kmh={wv_kmh}"
    assert abs(geodata.wr_kmh - WALK_KMH) < 1e-12
    assert abs(geodata.wv_kmh - VEHICLE_KMH) < 1e-12


if __name__ == "__main__":
    print("wr/wv resolution regression tests")
    check("none_resolves_to_geodata_speeds", test_none_resolves_to_geodata_speeds)
    check("zero_wr_divides_by_zero (bug mechanism)", test_zero_wr_survives_resolution_and_divides_by_zero)
    check("geodata_carries_published_speeds", test_geodata_carries_published_speeds)
    check("no_call_site_hardcodes_wr_wv", test_no_call_site_hardcodes_wr_wv)

    print()
    if _failures:
        print(f"FAILED: {len(_failures)} -> {', '.join(_failures)}")
        sys.exit(1)
    print("All passed.")
