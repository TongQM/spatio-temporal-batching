#!/usr/bin/env bash
# Full per-city regime sweep with population-weighted demand.
# Runs all 7 baselines (fast 5 + Multi-FR + reduced-grid Temporal-only).
# Resumable: per-setting JSON cache means restarts don't lose progress.
#
# Compatible with macOS bash 3.x (no associative arrays).

set -euo pipefail

source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
# conda's gdal activate hook reads an unset GDAL_DATA, which `set -u`
# turns into an immediate exit before a single city runs.
set +u
conda activate optimization
set -u

ALL_SERVICES="${SERVICES:-joint_nom joint_dro sp_lit od vcc multi_fr tp_lit}"

# Arrival rates.  The old 50/150/300 grid was set before the shared capacity
# screen existed: at Lambda=300 a 12-seat vehicle cannot serve a district on any
# interval long enough to be worth batching, so most of the grid was infeasible
# rather than informative.  25/50/100 spans light to heavy on the same fleet.
LAMBDAS="${LAMBDAS:-25 50 100}"

# Fresh output root per evaluation standard.  --resume matches on the SETTING
# only, so pointing a re-run at a directory written by an older evaluator would
# silently reuse numbers produced under different rules.
OUT_ROOT="${OUT_ROOT:-results/baseline_clouds/cities_queueing}"

# `| tail -10` used to stand where the grep below does.  It threw away every
# capacity warning the sweep printed, so a cell where the screen rejected the
# whole grid -- the row is then an INFEASIBLE design, not a service -- looked
# exactly like a clean result in the log.  Keep the full output on disk and let
# the warnings through.

run_city() {
  local CITY="$1"
  local SHAPEFILE="$2"
  local SUBSET_SIZE="${3:-25}"
  echo "========================================"
  echo "  CITY: $CITY  (subset_size=$SUBSET_SIZE, population-weighted demand)"
  echo "========================================"
  local OUT="${OUT_ROOT}/${CITY}"
  python scripts/experiments/baseline_cloud_sweep.py \
    --view regime \
    --mode real \
    --road_network \
    --shapefile "$SHAPEFILE" \
    --geoid_list "data/city_bg_lists/${CITY}.txt" \
    --real_subset_size "$SUBSET_SIZE" \
    --real_use_population_prob \
    --population_json "data/city_bg_populations/${CITY}.json" \
    --regime_lambdas $LAMBDAS \
    --regime_wrs 1 3 10 \
    --epsilon 0.5 \
    --fleet_cost_rate 4.0 \
    --services $ALL_SERVICES \
    --jobs 1 \
    --resume \
    --out_dir "$OUT" 2>&1 | tee "${OUT_ROOT}/${CITY}.full.log" | \
      grep -E "capacity\]|ERROR|Traceback|Saved baseline|INFEASIBLE" || true
  echo ""
}

# Manhattan uses 50 BGs (~2.4 km^2): the original 25-BG Midtown footprint
# (~1 km^2) was too small for FR-Detour candidate-line library to produce
# feasible trips. The other cities stay at 25 BGs.
run_city pittsburgh "data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp"  25
run_city chicago    "data/tiger_2023/tl_2023_17_bg/tl_2023_17_bg.shp"                    25
run_city manhattan  "data/tiger_2023/tl_2023_36_bg/tl_2023_36_bg.shp"                    50
run_city la         "data/tiger_2023/tl_2023_06_bg/tl_2023_06_bg.shp"                    25

echo "Done. Results in ${OUT_ROOT}/"
