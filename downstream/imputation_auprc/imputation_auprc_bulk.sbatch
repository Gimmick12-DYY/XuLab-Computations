#!/bin/bash
#SBATCH --job-name=imp_auprc
#SBATCH --output=/work/users/d/y/dyy12/XuLab/results_293T_analysis/imputation_auprc/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/results_293T_analysis/imputation_auprc/logs/%x-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=4:00:00
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV:-cistopic}"
python /work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/imputation_auprc_bulk.py /work/users/d/y/dyy12/XuLab/results_293T_analysis/imputation_auprc
