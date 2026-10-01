# Cost with service protection (CSP)

This experimental track minimizes **total provider cost per arrival-horizon hour**, including all districts, fleet charges, and post-closing route completion. User time is protected by constraints rather than added to provider cost with a weight.

For every district, require a passenger-pooled mean total trip time no larger than `mean_total_min` and a pooled empirical 95th-percentile wait no larger than `p95_wait_min`. Percentiles use the inverted empirical CDF, matching the campaign evaluator. Empty districts have insufficient evidence and are rejected. These are empirical constraints, not finite-sample probability certificates.

## Implementation

- `lib/campaign/protected.py`: `ServiceLimits`, `ProtectedModel`, `ProtectedStore`, and `ProtectedDesign`. The fixed-partition solver filters operational options by both service limits, then uses an additive-cost dynamic program under the shared fleet cap. It handles common recurring intervals (`C`), differentiated recurring intervals (`D`), and count batches (`Q`). It is exact over the specified finite options for a fixed partition.
- `lib/campaign/protected_pilot.py`: connected-partition local search, validation selection, locked testing, and frozen legacy benchmarks.
- `scripts/experiments/cost_service_protection.py`: reproducible CLI for synthetic uniform and Pittsburgh cases.

Recurring candidates retain the existing Poisson capacity and **BHH return-time planning filters**. Count dispatch retains its existing physical capacity and vehicle-availability rules. Route construction, passenger queues, return times, and cost accounting are unchanged. The objective uses realized operational costs, as in the existing E/S tracks; this does not rewrite the manuscript's analytical LBBD model.

`ProtectedStore` can be shared across service limits for the same instance, scenarios, and planning configuration. It checks provenance to prevent reuse across incompatible inputs. Cached data are unweighted district costs, mean times, and p95 waits. Fixed designs can be rescored without changing their fleets.

## Reproduce the exploratory pilot

Run from the code repository with the `optimization` environment:

```bash
python scripts/experiments/cost_service_protection.py \
  --instance uniform --arrival-rate 100 \
  --output results/cost_service_protection/my-run/uniform_L100
```

Repeat with `--instance pittsburgh` and arrival rates 25 and 100. Output directories must be new. The default baseline root is `results/three_points/v32_main`; its geometry hash must match before legacy partitions are imported.

Defaults: district counts 1 and 3; mean limits 15/20/30 minutes crossed with p95-wait limits 5/10/15 minutes; 20 design, 50 validation, and 200 test six-hour scenarios; fleet cap 12; capacity 12; fleet price 4; headways 1–180 minutes. Search uses seed 11, five restarts and an eight-second cap per arm. These pilot search budgets do not establish global partition optimality.

CLI options expose thresholds, district counts, scenario counts, search seeds/budgets, and output path. Smaller count batches and timeouts are supported by `ProtectedModel` but are **not swept in this pilot**.

## Selection and interpretation

Fresh `protected-design`, `protected-validation`, and `protected-test` namespaces keep these draws disjoint from the old campaign. Demand is shared across policies, district counts, and thresholds within a regime. Imported old designs supply starting partitions; schedules and fleets are reoptimized. All imported partitions are scored separately from the local-search time cap, with effort recorded. Option caches are shared across thresholds and policies, so runtime comparisons are not algorithm benchmarks.

Design-set limits at 100% and 90% of the requested thresholds supply ordinary and buffered candidates. The 90% buffer is an exploratory candidate-generation device, not a confidence correction. Known candidates satisfying subsequent limits on design data are retained. Common-schedule candidates are included in the differentiated candidate pool. Partition search is heuristic, so different arms can discover different partitions even when their selected intervals coincide.

The cheapest validation-feasible fixed candidate is locked before test scenarios are generated. Test data never resize fleets, change thresholds, or choose candidates. Outcomes distinguish no design candidate found, validation rejection, measured test violation, and insufficient test evidence. Full frozen M/E/S designs are independently re-evaluated on the same test scenarios, with fleet-domain flags. A legacy design that looks better on test does not retroactively replace the validation-selected CSP design.

Each run saves `manifest.json` (configuration and source hashes), `selection.json` (before test), `result.json`, a report, candidate validation outcomes, and selected passenger/dispatch records. Repeated threshold cells often select identical designs and are not independent replications. The output is an exploratory comparison, not a certified Pareto frontier, a statistical service guarantee, or evidence of universal policy superiority.

## Verification

`test_campaign_protected.py` checks hand-calculated passenger metrics, percentile boundaries, every-district protection, exact fixed-partition solutions against exhaustive enumeration, evaluator parity, planning constraints, and cache provenance. `test_protected_pilot.py` checks fresh draws, validation/test separation, explicit no-candidate outcomes, frozen fleets after test violations, and empty held-out demand.

```bash
python -m unittest discover -s tests -p 'test_campaign_protected.py' -v
python -m unittest discover -s tests -p 'test_protected_pilot.py' -v
```
