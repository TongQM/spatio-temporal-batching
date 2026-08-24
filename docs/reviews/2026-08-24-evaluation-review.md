# Code review: evaluation layer, 2026-08-24

Range reviewed: afd3d44..38507ce on `fix/fleet-sizing-and-lambda-consistency`.
Verified independently against the source before acting; all CRITICAL findings hold.

## Critical

| id | finding | site | status |
|----|---------|------|--------|
| C1 | `get_K` always returns 0, so the dispatch interval is solved with no linehaul term. `compute_K_for_all_blocks` has zero call sites, and the failure is hidden by `except -> 0.0`. | `lib/evaluate.py:522`, `lib/data.py:333` | |
| C2 | BHH `alpha` omits the `beta*sqrt(Lambda)` prefactor in two of three solves, so SP-Lit's dispatch interval does not respond to demand at all while Joint's does. | `lib/evaluate.py:531`, `lib/baselines/base.py:185` vs `lib/algorithm.py:458` | |
| C3 | `simulate_design` double-counted depot access: `_nn_tsp_length` already routes depot->points->depot, and `K_dist` was charged on top. The round-trip fix doubled the error. | `lib/baselines/base.py` | FIXED 687bf8e |
| C4 | `K_i` is one-way in the heuristic path while the MILP in the same file uses `2*d`. | `lib/algorithm.py:1252` vs `:685` | |
| C5 | Fleet-sizing delegation is unreachable: all five callers are positional, the guard needs six keywords. No fleet number changed. | `lib/baselines/base.py:346` | |
| C6 | CRN has no callers outside its test and would raise on real geodata: `_pos_km` probes accessors no class defines (`GeoData` exposes `.pos`). | `lib/crn.py:198` | |
| C7 | The horizon invariant is caught by `except Exception` at its only real call site and converted to `None`. | `real_case/experiment.py:159-165` | |

## Important

- I1 Three vehicle speeds in one figure: 18.71 (real_case), 30.0 hardcoded (baselines), `--wv` default 1.0.
- I2 Capacity clip applies to Joint but not SP-Lit, handicapping Joint by a constraint the model applies to both.
- I3 CRN block indices can misalign with district indices under refined geodata.
- I4 `window(s, 0, T_d)` truncates silently when `T_d > horizon_h`.
- I5 `separated_from` assumes independence, discarding the variance reduction CRN exists to provide; NaN pair reports as "separated".
- I6 `provider_cost_se` is only the in-district component; correct under the shipped default fleet rate, wrong under `fleet_cost_rate=4.0`.
- I7 Non-`base` modes report `provider_cost_se = 0.0`, indistinguishable from "no noise".
- I8 `hct_service_modes.py` swallows mode failures; the figure renders with a silently missing arm.
- I9 `relocate_roots_to_depot_closest` called twice, both `except: pass`. It is what makes `K_i = 2*d(root,depot)` legitimate.

## Duplication inventory

| computation | sites | agree | correct |
|---|---|---|---|
| `K_i` linehaul | 9 | no, 3 conventions + one returning 0 | `2*min d(x,D)` |
| Newton solve for `C_i` | 4 | formulas identical, bounds/clip/alpha differ | `algorithm.py` |
| BHH `alpha` prefactor | 3 | no, factor `beta*sqrt(Lambda)` | `algorithm.py:458` |
| in-district tour | 3 conventions | no, depot-inclusive vs BHH | both valid, must not mix |
| provider aggregation | 7 | units agree post-7e3a2f5 | `evaluate_design` |
| in-vehicle time | 5 | no | tex:742 |
| fleet counting | 4 | no, 3 vs 5 vehicles | `optimal_fleet_from_moments` |
| demand sampling | 7 | no, >=3 seeds | none shared |
| vehicle speed | 3 | no | 18.7108 |

## Plan

Phase 0 freeze golden tests before changing numbers.
Phase 1 one-line numeric fixes, each independently verifiable: C1, C2, C4, carlsson, C3 (done), speeds.
Phase 2 make dead paths live: C5, C6, C7, I3, I4, I5.
Phase 3 extract shared functions into `lib/model_terms.py`, guarded by the golden test.
Do NOT restructure `fully_od`, `vcc`, `temporal_only`, `fr_detour`: they have no districts,
no linehaul and no interval solve. They should share INPUTS (demand, speed), not logic.
