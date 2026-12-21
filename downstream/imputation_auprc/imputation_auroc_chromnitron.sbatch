#!/bin/bash
#SBATCH --job-name=imp_auroc_cn
#SBATCH --array=1-43
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/results_chromnitron/logs/%x-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/results_chromnitron/logs/%x-%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-cistopic}"
D=/work/users/d/y/dyy12/XuLab/downstream/imputation_auprc
TF=$(ls /users/x/u/xujie/HEK293T_SA | sed -n "${SLURM_ARRAY_TASK_ID}p")
python "$D/imputation_auroc_chromnitron.py" "$TF" "$D/results_chromnitron"
