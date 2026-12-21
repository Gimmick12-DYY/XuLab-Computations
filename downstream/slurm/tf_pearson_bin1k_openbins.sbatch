#!/bin/bash
#SBATCH --job-name=tf_pearson_1kb_open
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00

# 1 kb raw / imputed vs Chromnitron restricted to the ATAC-open bins the imputer may fill
# (HEK293T_ATAC_union3). Pearson (plain, enrichment) and AUROC specificity. Reads cached columns from
# tf_pearson_bin1k.sbatch; writes downstream/tf_hitag_pearson/bin1k_openbins/.
#
#   cd /work/users/d/y/dyy12/XuLab
#   sbatch downstream/slurm/tf_pearson_bin1k_openbins.sbatch

set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
"${PY}" build_bin1k_openbins.py
echo "[$(date)] done"