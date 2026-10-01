#!/usr/bin/env bash
# One tiny sweep cell across every service, then the checks the full run's
# output is read through.  Minutes, not hours.
#
# What this is for.  Between the unit tests (1.4 s, single functions) and a
# four-city sweep (about a day) there was nothing, so every plumbing defect this
# project has hit -- a service crashing into an empty result dir, an infeasible
# design scored as a win, a candidate grid the report needs and cannot find, a
# wait that never cleared the horizon -- cost a full run to discover.  This
# closes that gap: same code path, same evaluator, same report, one cell.
#
# What it does NOT tell you.  Whether the FRONTIER is right.  A 4x4 synthetic
# grid has different geometry from Pittsburgh and will order the methods
# differently; that is not a regression, it is a different instance.  Read the
# checks, not the ranking.
#
#   ./scripts/experiments/run_smoke.sh            # synthetic, ~minutes
#   ./scripts/experiments/run_smoke.sh --real     # one real city, ~tens of minutes
#
# --real is the slower tier and worth it before a city sweep: shapefile
# loading, the road network, population-weighted demand and the refined-geodata
# capacity screen only exist on that path, and more than one bug has lived there
# and nowhere else.

set -euo pipefail

source "$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")/etc/profile.d/conda.sh"
set +u
conda activate optimization
set -u

MODE="synthetic"
if [ "${1:-}" = "--real" ]; then MODE="real"; fi

ROOT="${OUT:-results/baseline_clouds/smoke_${MODE}}"
# two_panel_report.py reads each SUBDIRECTORY of its root as a city, so the
# sweep writes one level down and the report is pointed at the parent. Passing
# it the sweep dir directly makes every service look like its own city with no
# methods to compare against, and every cell prints as incomplete.
OUT="${ROOT}/smoke"
SERVICES="${SERVICES:-joint_nom joint_dro sp_lit_count tp_lit vcc od multi_fr multi_fr_detour}"
LAMBDA="${LAMBDA:-25}"
WR="${WR:-1}"
HORIZON="${HORIZON:-1.0}"

rm -rf "$ROOT"
mkdir -p "$OUT"

# One (Lambda, wr) cell, one interval multiplier, one VCC combo, one
# Temporal-only design, a short horizon and a tenth of the search iterations.
# Every one of these is a fidelity cut and none of them changes which code runs.
#
# Temporal-only's grid is the one that matters here: 6 intervals x 5 fleet sizes
# is 30 APT LPs per cell, which makes it the critical path of every sweep it is
# in -- Manhattan's took 14 hours.  Cutting it to one design is what keeps this
# tier in minutes.  Never cut it in a real run: its width is the search-budget
# fairness fix, and narrowing it is what the fix undid.
# The 2x2's temporal lever, off unless asked for: it costs one extra simulation
# per (K, c_bar) and the smoke tier is meant to stay short.
# The uniform-headway policy lives inside the partition search now, so it is
# selected by naming the *_one_headway services rather than by a flag.
COMMON_ARGS=()
if [ -n "${SP_T_GRID:-}" ]; then
  COMMON_ARGS+=(--sp_t_grid $SP_T_GRID)
fi
if [ -n "${COMMON_GRID:-}" ]; then
  COMMON_ARGS+=(--common_interval_grid $COMMON_GRID)
fi

COMMON=(
  --view regime
  --regime_lambdas "$LAMBDA"
  --regime_wrs "$WR"
  --epsilon 0.5
  --fleet_cost_rate 4.0
  --horizon_h "$HORIZON"
  --rs_iters 10
  --joint_t_multipliers ${T_MULTS:-1.0}
  --vcc_fleet_grid 5
  --vcc_walk_grid 0.3
  --tp_t_grid 0.3
  --tp_fleet_grid 5
  --fr_t_max "$HORIZON"
  --services $SERVICES
  --jobs 1
  --out_dir "$OUT"
)

if [ "$MODE" = "synthetic" ]; then
  EXTRA=(--mode synthetic --grid_size 4 --districts 2)
else
  # Pittsburgh, and the smallest footprint the full sweep actually uses, so the
  # geodata and road-network paths are the ones a city run will take.
  EXTRA=(
    --mode real --road_network
    --shapefile data/2023_shape_files/census_shape_block_group/tl_2023_42_bg.shp
    --geoid_list data/city_bg_lists/pittsburgh.txt
    --real_subset_size 25
    --real_use_population_prob
    --population_json data/city_bg_populations/pittsburgh.json
    --districts 3
  )
fi

echo "smoke (${MODE}): Lambda=${LAMBDA}, wr=${WR}, horizon=${HORIZON}h -> ${OUT}"
SECONDS=0
python scripts/experiments/baseline_cloud_sweep.py "${EXTRA[@]}" "${COMMON[@]}" \
  ${COMMON_ARGS[@]+"${COMMON_ARGS[@]}"} \
  > "${OUT}/smoke.log" 2>&1 || {
    echo "SWEEP FAILED -- last 40 lines of ${OUT}/smoke.log:"
    tail -40 "${OUT}/smoke.log"
    exit 1
  }
echo "sweep finished in ${SECONDS}s"

N_SERVICES=$(echo $SERVICES | wc -w | tr -d ' ')
echo ""
# `set -e` would abort here on a failing check, before the report runs. The
# report is the more informative half, so record the status and keep going.
STATUS=0
python scripts/experiments/check_sweep_sanity.py "$OUT" \
  --expect-services "$N_SERVICES" --max-wait-h "$HORIZON" || STATUS=$?

echo ""
echo "=== two-panel report (does it run end to end?) ==="
python scripts/experiments/two_panel_report.py "$ROOT" || {
  echo "REPORT FAILED"
  exit 1
}

exit $STATUS
