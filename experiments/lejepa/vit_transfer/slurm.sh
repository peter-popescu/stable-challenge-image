#!/usr/bin/env bash
set -euo pipefail
exec bash experiments/lejepa/downstream/slurm.sh experiments.lejepa.vit_transfer."$@"
