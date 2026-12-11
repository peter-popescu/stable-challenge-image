#!/bin/bash
#SBATCH --job-name=shared-shifts
#SBATCH --partition=compute
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00

set -euo pipefail
repo=$1
pascal=$2
storage=$3
handoff=$4
output=$5
data=${6:-$repo/data/train.parquet}
uv=${UV_BIN:-$HOME/.local/bin/uv}
dir=$repo/experiments/lejepa/shared_shift
commit=b029ef19c123f6ff3a8aca855fcba0335ff6744e
mkdir -p "$output"/{scores,logs,cache}
export XDG_CACHE_HOME="$output/cache"
export HF_HOME="$output/cache/hf"
export HF_DATASETS_OFFLINE=1
export HF_HUB_OFFLINE=1
export SPT_CACHE_DIR="$output/cache/spt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export UV_PROJECT_ENVIRONMENT="$repo/.venv" UV_NO_PROGRESS=1
export PYTHONDONTWRITEBYTECODE=1

test "$(git -C "$pascal" rev-parse HEAD)" = "$commit"
git -C "$pascal" diff --exit-code "$commit"
git -C "$pascal" ls-files --error-unmatch shift_score.py challenge_score.py evaluate.py training.py uv.lock >/dev/null
printf '%s  %s\n' a5da94e1e90b6c62ce325706c8e9046bb3bd94231a621754d6eb76952fe367e4 "$data" | sha256sum -c
(
    cd "$pascal"
    "$uv" run --offline --locked --no-sync python -c '
import importlib.metadata as m, json, platform
from contextlib import redirect_stdout
import sys
with redirect_stdout(sys.stderr):
    import shift_score
print(json.dumps({"python": platform.python_version(), **{p: m.version(p) for p in ("numpy","pillow","datasets","onnx","onnxruntime","torch","torchvision","stable-pretraining","pyarrow")}}, indent=2))
'
) > "$output/software.json"
(
    cd "$repo"
    "$repo/.venv/bin/python" -m experiments.lejepa.shared_shift.export_patrick "$handoff" "$output/exports"
) > "$output/logs/export.log" 2>&1 &
export_pid=$!

score() {
    local id=$1 model=$2 sha=$3 score=$output/scores/$1.json provenance=$output/scores/$1.sha256
    local fingerprint
    fingerprint=$(sha256sum "$model" | cut -d' ' -f1) || return 1
    if [ "$sha" != derived ]; then
        test "$sha" = "$fingerprint" || return 1
    fi
    local key="$commit $fingerprint a5da94e1e90b6c62ce325706c8e9046bb3bd94231a621754d6eb76952fe367e4"
    if [ -s "$score" ] && [ -f "$provenance" ] && [ "$(cat "$provenance")" = "$key" ]; then
        return
    fi
    (
        cd "$pascal"
        exec srun --ntasks=1 --cpus-per-task=4 --exact --exclusive --mem=10G --cpu-bind=cores \
            "$uv" run --offline --locked --no-sync shift_score.py "$model" --data "$data" --out "$score.tmp"
    ) > "$output/logs/$id.log" 2>&1 || return 1
    mv "$score.tmp" "$score"
    printf '%s\n' "$key" > "$provenance"
}

status=0
pids=()
while IFS=$'\t' read -r id model sha; do
    model=${model//\{repo\}/$repo}
    model=${model//\{storage\}/$storage}
    model=${model//\{handoff\}/$handoff}
    model=${model//\{output\}/$output}
    if [ "$sha" = derived ]; then
        wait "$export_pid" || { status=1; continue; }
    fi
    score "$id" "$model" "$sha" &
    pids+=("$!")
    if [ "${#pids[@]}" = 4 ]; then
        for pid in "${pids[@]}"; do wait "$pid" || status=1; done
        pids=()
    fi
done < <(tail -n +2 "$dir/models.tsv")
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
