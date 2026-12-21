#!/bin/bash
#SBATCH --job-name=tf_pearson_1kb_enr
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00

# 1 kb raw-vs-imputed and imputed-vs-pred with the compartment enrichment normalization
# (per-million per TF, then each bin / its across-TF mean). Reads the cached columns from
# tf_pearson_bin1k.sbatch; writes downstream/tf_hitag_pearson/bin1k_enrichment/.
#
#   cd /work/users/d/y/dyy12/XuLab
#   sbatch downstream/slurm/tf_pearson_bin1k_enrichment.sbatch

set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
"${PY}" build_bin1k_enrichment.py
echo "[$(date)] done"