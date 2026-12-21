#!/bin/bash
#SBATCH --job-name=imp_auroc_cn1
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/results_chromnitron/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/results_chromnitron/logs/%x-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --time=00:45:00
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cistopic
for TF in $(ls /users/x/u/xujie/HEK293T_SA); do
  python /work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/imputation_auroc_chromnitron.py "$TF" /work/users/d/y/dyy12/XuLab/downstream/imputation_auprc/results_chromnitron
done
