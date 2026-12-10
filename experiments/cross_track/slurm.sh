#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run through Slurm}"
output=${1:?Provide NBU output directory}
shift
export XDG_CACHE_HOME="${CROSS_TRACK_RUNTIME_CACHE:-$output/runtime-cache}"
mkdir -p "$XDG_CACHE_HOME"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export SPT_CACHE_DIR="$XDG_CACHE_HOME/spt"
export HF_HOME="$XDG_CACHE_HOME/hf"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8 NVIDIA_TF32_OVERRIDE=0
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
if [[ -n ${CROSS_TRACK_GROUP:-} ]]; then
  exec .venv/bin/python -u -m experiments.cross_track.run --output "$output" --group "$CROSS_TRACK_GROUP" "$@"
fi
.venv/bin/python -u -m experiments.cross_track.run --output "$output" --group onnx "$@" > "$output/onnx-$SLURM_JOB_ID.log" 2>&1 &
onnx_pid=$!
status=0
.venv/bin/python -u -m experiments.cross_track.run --output "$output" --group torch "$@" || status=$?
wait "$onnx_pid" || status=1
exit "$status"
