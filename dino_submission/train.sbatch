#!/bin/bash
#SBATCH --job-name=dino-best
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --output=dino-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the extracted package directory}"
test -f train.py && test -x .venv/bin/python || {
    echo 'Run uv sync --locked --python 3.12, then submit from this package directory.' >&2; exit 2;
}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
srun .venv/bin/python train.py --accelerator gpu --precision 16-mixed --workers 4 \
    --output "runs/dino-${SLURM_JOB_ID:?}" "$@"
