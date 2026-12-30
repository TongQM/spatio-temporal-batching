# Experiment guide

Run the main experiments from the repository root. Use the [rural study index](../research/rural/) for the standalone road, batching, dispatch and equity calculations.

| Task | Start here | Related files |
|---|---|---|
| Compare transit designs | [Baseline sweep](../scripts/experiments/baseline_cloud_sweep.py) | [Sweep methods](../.claude/rules/baseline_sweep.md), [service models](../lib/baselines/) |
| Examine arrival rates | [Arrival sweep](../scripts/experiments/arrival_sweep.py) | [Report](../scripts/experiments/arrival_sweep_report.py), [rider tails](../scripts/experiments/arrival_sweep_worst_user.py) |
| Change fleet size | [Fleet campaign](../scripts/experiments/fleet_regime_campaign.py) | [District replay](../lib/district_replay.py), [tour-based checks](../scripts/experiments/arrival_sweep_tours_fleet.py) |
| Change demand concentration | [Regime pilot](../scripts/experiments/regime_pilot.py) | [Rural footprints](../scripts/experiments/build_rural_footprints.py), [figures](../scripts/plots/) |
| Change spatial resolution | [Map comparison](../scripts/experiments/map_resolution.py) | [Report](../scripts/experiments/map_resolution_report.py) |
| Inspect service protection | [Cost and service](cost-service-protection.md) | [Campaign models](../lib/campaign/), [worst-user statistics](../lib/campaign/csp_worst_user.py) |
| Reproduce East Pittsburgh measures | [Scope](../scripts/experiments/east_pgh_scope.py) | Supply a design JSON with `--designs` and a local monthly boardings CSV with `--boardings`. |

## How to interpret results

The design layer can use approximations such as BHH and district surrogates. The shared [evaluation layer](../lib/baselines/base.py) applies the service rules to realized demand. [Simulation metrics](../lib/sim_metrics.py) and the replay routines track the fleet that actually runs. Keep the units, service policy, queue assumptions and cost components attached to each reported outcome.

City identifiers and aggregate populations are versioned in `data/city_bg_lists` and `data/city_bg_populations`. Real-case runs also require local geographic and ridership files. Keep generated campaign outputs under `results/`. Each runner has its own options and dependencies.

## Checks

```sh
python -m unittest discover -s tests -v
python research/rural/verify.py
```

Set `SLOW_TESTS=1` to include the longer district comparison. The Pittsburgh projection check needs the Census shapefiles. Optimization tests require a working Gurobi installation and license.
