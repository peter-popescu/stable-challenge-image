#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
exec bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.cnn_round."$@"
