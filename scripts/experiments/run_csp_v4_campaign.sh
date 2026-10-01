#!/bin/bash
# Plan v4 campaign, in the order the plan requires (run from the repository root):
# searches on design demand, then frozen libraries and validation locks, then
# test demand and locked evaluation, then the exact 3x3 module.
set -u
PY=${PY:-~/miniconda3/envs/optimization/bin/python}
C=${CAMPAIGN:-v4_csp_main}
J=${JOBS:-8}
$PY scripts/experiments/csp_v4_campaign.py search --campaign "$C" --jobs "$J" || exit 1
$PY scripts/experiments/csp_v4_campaign.py library --campaign "$C" --jobs "$J" || exit 1
$PY scripts/experiments/csp_v4_campaign.py test --campaign "$C" --jobs "$J" || exit 1
$PY scripts/experiments/csp_v4_campaign.py exact --campaign "$C" --jobs 6 || exit 1
$PY scripts/experiments/csp_v4_campaign.py status --campaign "$C"
