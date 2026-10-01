#!/bin/bash
# Full plan v3.2 campaign after the pilot: internal grids, audits, external stage.
# Usage: scripts/experiments/run_three_point_campaign.sh [campaign] [jobs]
set -u
cd "$(dirname "$0")/../.."
C=${1:-v32_main}
J=${2:-8}
PY=~/miniconda3/envs/optimization/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for stage in synthetic pittsburgh odd audit coverage external external-synth; do
  echo "=== $stage $(date '+%H:%M:%S')"
  $PY scripts/experiments/three_point_campaign.py $stage --campaign $C --jobs $J --n_test 400 || echo "stage $stage exited $?"
done
echo "=== all stages finished $(date '+%H:%M:%S')"
