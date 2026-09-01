#!/usr/bin/env bash
# Corner-mode regime sweep: one process per (city, service), all concurrent.
#
# The corner modes are the ones the introduction calls corners -- fixed route
# (Multi-FR), fully on-demand (OD) and virtual checkpoints (VCC). They are not
# part of the joint-vs-one-sided verdict; they establish that the ends of the
# frontier stay where the argument says they stay.
#
# Split by SERVICE as well as by city because Multi-FR dominates the wall clock
# (about 27 min per regime cell against seconds for OD): running the three
# services of one city in one process would make every city as slow as its
# Multi-FR. Twelve processes means the total is set by the slowest single
# (city, service) pair rather than by a sum.
#
# Output goes UNDER the partition sweep's city directories, in a per-pair
# subdirectory, so each process owns its own experiment.json and aggregate
# files while two_panel_report still reads every service of a city together:
#     <OUT_ROOT>/<city>/_corner_<service>/<service>/setting_NN.json
#
# Compatible with macOS bash 3.x (no associative arrays, no `wait -n`).

set -euo pipefail

source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
# conda's gdal activate hook reads an unset GDAL_DATA, which `set -u`
# turns into an immediate exit before a single city runs.
set +u
conda activate optimization
set -u

SERVICES_LIST="${SERVICES:-multi_fr od vcc}"
LAMBDAS="${LAMBDAS:-25 50 100}"
WRS="${WRS:-1 3 10}"
OUT_ROOT="${OUT_ROOT:-results/baseline_clouds/cities_v3}"

# VCC runs at its OWN vehicle capacity (3, the pooled car of Zhang et al.), not
# the shared van capacity of 12. --vehicle_capacity exists to constrain services
# with no capacity concept of their own; VCC models capacity explicitly as route
# feasibility, so imposing 12 swapped its vehicle rather than adding a missing
# constraint -- and incidentally made cells 1-2.5 h, because the feasibility
# check that ends most candidate insertions cheaply stopped firing.
# Its own default grid is 5x3 = 15 combos a cell. Cutting it for runtime is
# tempting and was a mistake: cut to [10,30], VCC chose 10 in all 36 cells
# because 10 was the floor it was offered, and carried 40 of provider cost it had
# no way to avoid. Every other method gets 25-30 combos a cell. The default here
# is now the method's own, and the banner prints the real size -- a silent cut
# reads as coverage.
VCC_FLEET="${VCC_FLEET:-5 10 20 30 50}"
VCC_WALK="${VCC_WALK:-0.1 0.3 0.5}"

# One BLAS thread per process for the same reason gurobi.env pins Threads 1:
# the parallelism here is across processes, and letting each grab the machine
# turns twelve cooperating runs into twelve competing ones.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

mkdir -p "$OUT_ROOT"
echo "services:      $SERVICES_LIST"
echo "regime grid:   Lambda in {$LAMBDAS} x wr in {$WRS}"
VCC_N=$(( $(echo $VCC_FLEET | wc -w) * $(echo $VCC_WALK | wc -w) ))
echo "VCC grid:      fleet {$VCC_FLEET} x walk {$VCC_WALK} = ${VCC_N} combos per cell"
if [ "$VCC_N" -lt 15 ]; then
  echo "               NOTE: below the 5x3 default of the method itself -- coverage is reduced."
fi
echo ""

start_pair() {
  local CITY="$1"
  local SHAPEFILE="$2"
  local SUBSET_SIZE="$3"
  local SVC="$4"
  local OUT="${OUT_ROOT}/${CITY}/_corner_${SVC}"
  local LOG="${OUT_ROOT}/${CITY}.${SVC}.log"
  mkdir -p "$OUT"
  echo "starting ${CITY}/${SVC} -> ${LOG}"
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
    --vcc_fleet_grid $VCC_FLEET \
    --vcc_walk_grid $VCC_WALK \
    --services "$SVC" \
    --jobs 1 \
    --resume \
    --out_dir "$OUT" > "$LOG" 2>&1 &
  # pid left in $! for the caller; capturing it with $(...) would run this in a
  # subshell and `wait` would then reject the pid as not its child.
}

# Manhattan uses 50 BGs (~2.4 km^2): the original 25-BG Midtown footprint was
# too small for the FR-Detour candidate-line library to produce feasible trips.
PIDS=""
PAIRS=""
for spec in \
  "pittsburgh|data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp|25" \
  "chicago|data/tiger_2023/tl_2023_17_bg/tl_2023_17_bg.shp|25" \
  "manhattan|data/tiger_2023/tl_2023_36_bg/tl_2023_36_bg.shp|50" \
  "la|data/tiger_2023/tl_2023_06_bg/tl_2023_06_bg.shp|25" ; do
  CITY="${spec%%|*}"; REST="${spec#*|}"; SHP="${REST%%|*}"; N="${REST##*|}"
  for SVC in $SERVICES_LIST; do
    start_pair "$CITY" "$SHP" "$N" "$SVC"
    PIDS="$PIDS $!"
    PAIRS="$PAIRS ${CITY}/${SVC}"
  done
done

echo ""
echo "launched $(echo $PAIRS | wc -w | tr -d ' ') processes"

# Each pair's status separately: waiting without checking would let a pair that
# died on its first cell look like one that finished, and --resume would then
# treat its empty output as complete work.
FAILED=""
set -- $PAIRS
for PID in $PIDS; do
  PAIR="$1"; shift
  if wait "$PID"; then
    echo "done: ${PAIR}"
  else
    echo "FAILED: ${PAIR}"
    FAILED="$FAILED $PAIR"
  fi
done

echo ""
for PAIR in $PAIRS; do
  CITY="${PAIR%%/*}"; SVC="${PAIR##*/}"
  N=$(find "${OUT_ROOT}/${CITY}/_corner_${SVC}" -name 'setting_*.json' 2>/dev/null | wc -l | tr -d ' ')
  echo "  ${PAIR}: ${N} settings"
done

if [ -n "$FAILED" ]; then
  echo ""
  echo "pairs that failed:$FAILED"
  exit 1
fi
echo ""
echo "All corner-mode runs done. Results under ${OUT_ROOT}/<city>/_corner_<service>/"
