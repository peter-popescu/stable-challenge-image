#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"

output=${1:?Provide a new NBU run directory}
runner=experiments/lejepa/downstream/slurm.sh
config=experiments/lejepa/degradation_round/resnet18-400.json

bash "$runner" experiments.lejepa.degradation_round.preflight "$config" "$output"
bash "$runner" experiments.lejepa.main --config "$config" --data data/train.parquet \
    --output "$output" --accelerator gpu --retain-every 100
bash "$runner" experiments.lejepa.degradation_round.evaluate "$output"
