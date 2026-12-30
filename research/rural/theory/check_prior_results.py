"""Recompute the historical evidence quoted on page 1 from the local V4 campaign.
Usage from this directory: python3 check_prior_results.py [path/to/results.json]
"""

import json
from pathlib import Path
from statistics import median
import sys

source = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).resolve().parents[3]
    / "results/three_points/v4_csp_main/analysis/results.json"
)
data = json.loads(source.read_text())
rows = [r for r in data["main"] if r["module"] == "core"]
arm = {(r["regime"], r["limits"], r["arm"]): r for r in rows}
assert len(arm) == len(rows)
for k, expected in [(2, 16.2), (3, 19.6), (4, 20.2)]:
    gains = []
    for (regime, limits, a), r in arm.items():
        if a != f"A@k{k}":
            continue
        base = arm[regime, limits, f"R_C@k{k}"]
        if r["status"] == base["status"] == "selected/test-pass":
            gains.append(100 * (1 - r["provider_cost"] / base["provider_cost"]))
    print(k, len(gains), round(median(gains), 1))
    assert round(median(gains), 1) == expected
pairs = [
    r
    for r in data["contrasts"]["RQ1"]
    if r["regime"].startswith("core__")
    and r["contrast"].startswith("B-D")
    and r["status"] == "admissible"
]
n = sum(r["verdict_pointwise"] == "practically equivalent" for r in pairs)
print("B-D, practical equivalence (pointwise)", n, "of", len(pairs))
assert (n, len(pairs)) == (285, 303)
