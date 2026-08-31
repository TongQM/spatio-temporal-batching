#!/usr/bin/env bash
# Per-city regime sweep, one process per city, run concurrently.
#
# The cities are independent: separate geodata, separate road-network cache
# entries (keyed by bbox), separate --out_dir. Nothing is shared and written,
# so they can run at the same time. run_per_city_full.sh does the same work
# sequentially; on a 10-core machine this is roughly a 4x wall-clock saving.
#
# NEVER point this and the sequential launcher at the same OUT_ROOT at once:
# two processes writing one city's setting_NN.json will interleave partial
# files, and --resume will then read them back as finished work.
#
# Compatible with macOS bash 3.x (no associative arrays, no `wait -n`).

set -euo pipefail

source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
# conda's gdal activate hook reads an unset GDAL_DATA, which `set -u`
# turns into an immediate exit before a single city runs.
set +u
conda activate optimization
set -u

ALL_SERVICES="${SERVICES:-joint_nom joint_dro sp_lit tp_lit}"
LAMBDAS="${LAMBDAS:-25 50 100}"
WRS="${WRS:-1 3 10}"
OUT_ROOT="${OUT_ROOT:-results/baseline_clouds/cities_parallel}"

mkdir -p "$OUT_ROOT"

start_city() {
  local CITY="$1"
  local SHAPEFILE="$2"
  local SUBSET_SIZE="${3:-25}"
  local OUT="${OUT_ROOT}/${CITY}"
  local LOG="${OUT_ROOT}/${CITY}.log"
  echo "starting ${CITY} (subset ${SUBSET_SIZE}) -> ${LOG}"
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
    --regime_wrs $WRS \
    --epsilon 0.5 \
    --fleet_cost_rate 4.0 \
    --services $ALL_SERVICES \
    --jobs 1 \
    --resume \
    --out_dir "$OUT" > "$LOG" 2>&1 &
  # The pid is left in $! for the caller to read. It is NOT echoed and captured
  # with $(...): that runs the function in a subshell, the python process
  # becomes the subshell's child, and `wait` in the main shell then fails with
  # "not a child of this shell" -- so every city would look finished the instant
  # it started.
}

# Manhattan uses 50 BGs (~2.4 km^2): the original 25-BG Midtown footprint
# (~1 km^2) was too small for the FR-Detour candidate-line library to produce
# feasible trips. The other cities stay at 25 BGs.
PIDS=""
CITIES=""
for spec in \
  "pittsburgh|data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp|25" \
  "chicago|data/tiger_2023/tl_2023_17_bg/tl_2023_17_bg.shp|25" \
  "manhattan|data/tiger_2023/tl_2023_36_bg/tl_2023_36_bg.shp|50" \
  "la|data/tiger_2023/tl_2023_06_bg/tl_2023_06_bg.shp|25" ; do
  CITY="${spec%%|*}"
  REST="${spec#*|}"
  SHP="${REST%%|*}"
  N="${REST##*|}"
  start_city "$CITY" "$SHP" "$N"
  PIDS="$PIDS $!"
  CITIES="$CITIES $CITY"
done

echo "running: $CITIES"
echo "pids:   $PIDS"

# Report each city's exit status rather than only the last one: `wait` without
# checking would let a city that died on the first cell look like a city that
# finished, and --resume would then treat its empty output as complete.
FAILED=""
set -- $CITIES
for PID in $PIDS; do
  CITY="$1"; shift
  if wait "$PID"; then
    echo "done: ${CITY}"
  else
    echo "FAILED: ${CITY} (see ${OUT_ROOT}/${CITY}.log)"
    FAILED="$FAILED $CITY"
  fi
done

echo ""
for CITY in $CITIES; do
  N=$(find "${OUT_ROOT}/${CITY}" -name 'setting_*.json' 2>/dev/null | wc -l | tr -d ' ')
  echo "  ${CITY}: ${N} settings"
done

if [ -n "$FAILED" ]; then
  echo ""
  echo "cities that failed:$FAILED"
  exit 1
fi
echo ""
echo "All cities done. Results in ${OUT_ROOT}/"
