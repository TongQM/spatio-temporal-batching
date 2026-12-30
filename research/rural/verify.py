"""Run offline checks on fresh copies, without replacing any prior study outputs."""

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def verify_backbone(folder):
    """Check all subsets and the two-sided fit relative to the five reference panels."""
    # Bounds are rounded *up* in percentage points. The tolerance is for floating point.
    limits = {
        "Woodward": (8, 1.077),
        "Montgomery": (10, 4.124),
        "Sanilac": (10, 3.376),
        "Tillamook": (10, 0.000001),
        "Esmeralda": (5, 0.009),
    }
    bounds = json.loads((folder / "bounds.json").read_text())
    with (folder / "districts.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    expected = {(county, mask) for county, (n, _) in limits.items() for mask in range(1, 2**n)}
    observed = {(r["county"], int(r["district_mask"])) for r in rows}
    if len(rows) != len(expected) or observed != expected or bounds.keys() != limits.keys():
        raise ValueError("Incomplete county or gateway coverage")
    for county, (_, limit) in limits.items():
        rho = bounds[county]["rho"]
        if not 0 < rho <= 1 + 1e-10 or 100 * (1 - rho) / (1 + rho) > limit:
            raise ValueError(f"Unexpected backbone approximation error for {county}")
    print(f"Verified {len(rows):,} nonempty gateway sets.", flush=True)


def main():
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        sys.exit("Run with Python assertions enabled.")
    with TemporaryDirectory(prefix="rural-tests-") as temp:
        scratch = Path(temp)
        env = dict(
            os.environ,
            MPLBACKEND="Agg",
            MPLCONFIGDIR=str(scratch / "mpl"),
            NUMBA_CACHE_DIR=str(scratch / "numba"),
        )
        checks = {
            "backbone": ["check.py", "fit.py", "witness.py"],
            "experiments/network-ca": ["tests.py"],
            "ride-models/analytic-rides": ["test_analytical.py"],
            "theory": ["check_district_count.py", "check_worst_district.py", "check_two_roads.py"],
            "batching/partition-overlap-interactive/controlled": ["test_model.py"],
        }
        for folder, scripts in checks.items():
            work = scratch / folder
            work.mkdir(parents=True)
            for pattern in ("*.py", "matrices.json", "panels.json"):
                for source in (ROOT / folder).glob(pattern):
                    shutil.copyfile(source, work / source.name)
            for name in scripts:
                print(f"Checking {folder}/{name}", flush=True)
                cmd = [sys.executable]
                if name == "test_model.py":
                    cmd.extend(["-m", "unittest"])
                subprocess.run([*cmd, name], check=True, cwd=work, env=env)
            if folder == "backbone":
                verify_backbone(work)
    print("Offline rural checks passed.")


if __name__ == "__main__":
    main()
