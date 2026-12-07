#!/bin/bash
#SBATCH --job-name=sp-merge
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=48g
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# sbatch run_merge.sbatch RUN_DIR
set -euo pipefail
RUN=${1:?run dir}
/work/users/d/y/dyy12/conda/envs/tf-spacing/bin/python scan_pairs.py merge --run-dir "$RUN" --cpus "$SLURM_CPUS_PER_TASK"
