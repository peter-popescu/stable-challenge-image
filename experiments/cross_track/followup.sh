#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
previous=${1:?Provide the first allocation output}
output="$previous/combined-followup"
status=0
CROSS_TRACK_GROUP=torch CROSS_TRACK_RUNTIME_CACHE="$previous/runtime-cache" \
  bash experiments/cross_track/slurm.sh "$output" --only dino-initial dino-final swav-initial swav-final random-dino32 \
  --tasks dtd pet spatial clevr cifar100 challenge || status=$?
export MPLCONFIGDIR="$previous/runtime-cache/matplotlib"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m experiments.cross_track.report --output "$output" \
  --previous-output "$previous" --paper "$output/paper"
exit "$status"
