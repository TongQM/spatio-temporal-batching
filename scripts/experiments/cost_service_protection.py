#!/usr/bin/env python3
"""Run one fresh, reproducible CSP pilot unit. Existing output is never replaced."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lib.campaign.instance import pittsburgh, synthetic_grid
from lib.campaign.protected import ServiceLimits
from lib.campaign.protected_pilot import PilotConfig, run_pilot


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--instance", choices=("uniform", "pittsburgh"), required=True)
    p.add_argument("--arrival-rate", type=float, required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--baseline-root", default="results/three_points/v32_main")
    p.add_argument("--districts", type=int, nargs="+", default=[1, 3])
    p.add_argument("--mean-limits", type=float, nargs="+", default=[15, 20, 30])
    p.add_argument("--wait-limits", type=float, nargs="+", default=[5, 10, 15])
    p.add_argument("--design-scenarios", type=int, default=20)
    p.add_argument("--validation-scenarios", type=int, default=50)
    p.add_argument("--test-scenarios", type=int, default=200)
    p.add_argument("--restarts", type=int, default=5)
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=[11])
    p.add_argument("--no-records", action="store_true")
    a = p.parse_args()
    if a.arrival_rate <= 0:
        p.error("arrival rate must be positive")
    cfg = PilotConfig(ks=tuple(a.districts), n_design=a.design_scenarios,
                      n_validation=a.validation_scenarios, n_test=a.test_scenarios,
                      seeds=tuple(a.seeds), max_restarts=a.restarts,
                      time_cap=a.seconds, save_records=not a.no_records)
    limits = [ServiceLimits(m, w) for m in a.mean_limits for w in a.wait_limits]
    inst = synthetic_grid(5) if a.instance == "uniform" else pittsburgh()
    run_pilot(inst, a.arrival_rate, limits, cfg, a.output,
              baseline_root=a.baseline_root, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
