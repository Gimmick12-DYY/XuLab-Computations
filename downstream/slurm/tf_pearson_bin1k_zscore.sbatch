#!/bin/bash
#SBATCH --job-name=tf_pearson_1kb_z
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

# 1 kb imputed-vs-pred Pearson on all bins, then column / row / column-then-row z-scores of the
# coefficients and SpQN. Reads the cached columns from tf_pearson_bin1k.sbatch; writes
# downstream/tf_hitag_pearson/bin1k_zscore/.
#
#   cd /work/users/d/y/dyy12/XuLab
#   sbatch downstream/slurm/tf_pearson_bin1k_zscore.sbatch

set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
"${PY}" build_bin1k_zscore.py
echo "[$(date)] done"
