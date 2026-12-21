#!/bin/bash
#SBATCH --job-name=tf_pearson_1kb_topbins
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=04:00:00

# Correlate 1 kb raw / imputed / Chromnitron tracks over each TF's top bins (0.1%, 1%, 5%),
# by own signal and by TF-specific signal. Writes bin1k_topbins/.
#
#   cd /work/users/d/y/dyy12/XuLab
#   sbatch downstream/slurm/tf_pearson_bin1k_topbins.sbatch

set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
"${PY}" build_bin1k_topbins.py
echo "[$(date)] done"
