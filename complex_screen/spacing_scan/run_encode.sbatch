#!/bin/bash
#SBATCH --job-name=sp-encode
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24g
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# sbatch run_encode.sbatch RUN_DIR
set -euo pipefail
RUN=${1:?run dir}
/work/users/d/y/dyy12/conda/envs/tf-spacing/bin/python encode_replicate.py --run-dir "$RUN" --cache encode_cache --cpus "$SLURM_CPUS_PER_TASK"
