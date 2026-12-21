#!/bin/bash
#SBATCH --job-name=tf_pearson_1kb_seq
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00

# Regress promoter distance, CpG density and GC (then + OmniATAC) out of every 1 kb track, then correlate.
# Builds 1 kb covariates once (bin1k/columns/covariates/), writes bin1k_seq_regress/
#
#   cd /work/users/d/y/dyy12/XuLab
#   sbatch downstream/slurm/tf_pearson_bin1k_seq_regress.sbatch

set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
"${PY}" build_bin1k_seq_regress.py
echo "[$(date)] done"
