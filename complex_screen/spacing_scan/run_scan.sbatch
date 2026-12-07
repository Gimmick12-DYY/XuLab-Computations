#!/bin/bash
#SBATCH --job-name=sp-scan
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=12g
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
# sbatch --array=0-N%40 run_scan.sbatch RUN_DIR
set -euo pipefail
RUN=${1:?run dir}
export TASK_OFFSET=${TASK_OFFSET:-0}
/work/users/d/y/dyy12/conda/envs/tf-spacing/bin/python scan_pairs.py scan --run-dir "$RUN" --cpus "$SLURM_CPUS_PER_TASK"
