#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
mode=${1:?Provide r18, r9, or ensemble}
training=${2:?Provide a training run directory}
output=${3:?Provide a candidate output directory}
target_epoch=${4:?Provide the target epoch}
runner=experiments/lejepa/downstream/slurm.sh

checkpoint=$(readlink -e "$training/checkpoints/last.ckpt") || {
    echo "No recovery checkpoint for $training" >&2
    exit 1
}
filename=${checkpoint##*/}
if [[ ! $filename =~ ^epoch=([0-9]+)-step=[0-9]+\.ckpt$ ]]; then
    echo "Unexpected checkpoint name: $filename" >&2
    exit 1
fi
completed=$(( ${BASH_REMATCH[1]} + 1 ))
if (( completed != target_epoch )); then
    output="$output-epoch$completed"
fi
bash "$runner" experiments.lejepa.degradation_round.candidates "$mode" "$output" --checkpoint "$checkpoint"
