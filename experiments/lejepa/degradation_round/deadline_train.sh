#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
config=${1:?Provide the resolved config}
output=${2:?Provide a new run directory}
cadence=${3:?Provide the milestone interval}
shift 3
runner=experiments/lejepa/downstream/slurm.sh
if [[ -e "$output/resolved.json" && "${1:-}" != "--resume" ]]; then
    echo "Training directory already initialized: $output" >&2
    exit 1
fi
bash "$runner" experiments.lejepa.main --config "$config" --data data/train.parquet \
    --output "$output" --accelerator gpu --checkpoint-every "$cadence" --probe-every "$cadence" "$@"
