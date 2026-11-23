#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
root=experiment_outputs/next-round/vit-locale
export SPT_CACHE_DIR="$PWD/experiment_outputs/cache/stable-pretraining"
export HF_HOME="$PWD/experiment_outputs/cache/huggingface"
export XDG_CACHE_HOME="$PWD/experiment_outputs/cache/xdg"
export MPLCONFIGDIR="$PWD/experiment_outputs/cache/matplotlib"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python=.venv/bin/python
if [[ "$1" == downstream ]]; then
    exec "$python" -m experiments.lejepa.vit_locale.downstream "$2"
fi
if [[ "$1" == report ]]; then
    exec "$python" -m experiments.lejepa.vit_locale.report
fi
if [[ "$1" == tests ]]; then
    exec "$python" -m pytest -qs tests/test_vit_locale.py tests/test_lejepa.py tests/test_cross_validate.py --basetemp="$root/tests-$SLURM_JOB_ID"
fi
if [[ "$1" == historical ]]; then
    exec "$python" -m experiments.lejepa.vit_locale.class_disjoint "$root/historical"
fi
run="$root/$1"
config="experiments/lejepa/vit_locale/$1.json"
data=data/train.parquet
folds=experiment_outputs/validation/stratified-5fold-seed42.json
mkdir -p "$run"
if [[ ! -e "$run/preflight.json" ]]; then
    "$python" -m experiments.lejepa.vit_locale.preflight "$config" "$run"
fi
"$python" -m experiments.lejepa.vit_locale.train_round "$config" "$run" --data "$data" --folds "$folds"
