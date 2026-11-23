#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"

runner=experiments/lejepa/vit_transfer/slurm.sh
arm=vit-multicrop-1600
status=0

bash "$runner" r18 --final || status=1
if bash "$runner" train "$arm"; then
    for epoch in 800 1200 1600; do
        bash "$runner" evaluate "$arm" --epoch "$epoch" || status=1
    done
else
    status=1
fi
bash "$runner" final_report || status=1
exit "$status"
