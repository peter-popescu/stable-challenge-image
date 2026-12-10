#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
umask 077
output=${1:?Provide a new output directory}
runner=experiments/lejepa/downstream/slurm.sh
module=experiments.lejepa.degradation_round.post_deadline_teacher
initial=/nbu/people/ppopescu/stable-challenge-image-next-round/dec04/baseline/retained-epoch-399-step-23200.ckpt
mkdir "$output"
bash "$runner" "$module" prepare "$output"
bash "$runner" experiments.lejepa.main --config "$output/config.json" --data data/train.parquet \
  --output "$output/training" --accelerator gpu --initialize "$initial" \
  --checkpoint-every 25 --probe-every 50
bash "$runner" "$module" finish "$output"
