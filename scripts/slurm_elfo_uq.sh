#!/bin/bash
#SBATCH --job-name=elfo-uq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --output=elfo-uq-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

python scripts/run_elfo_uq.py all \
  --model Ref \
  --hours 72 \
  --n-mc 20000 \
  --n-femc 150 \
  --workers 32 \
  --out output/elfo_uq \
  --resume

python scripts/run_elfo_uq.py postprocess --out output/elfo_uq
