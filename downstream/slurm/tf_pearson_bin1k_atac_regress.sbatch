#!/bin/bash
#SBATCH --job-name=tf_pearson_1kb_atac
#SBATCH --output=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson/bin1k/logs/%x-%j.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00

# Regress HEK293T OmniATAC out of every 1 kb raw / imputed / Chromnitron track, then correlate.
# Scores the ATAC bigWig onto the 1 kb bins once (bin1k/columns/atac/), writes bin1k_atac_regress/.
#
#   cd /work/users/d/y/dyy12/XuLab
#   sbatch downstream/slurm/tf_pearson_bin1k_atac_regress.sbatch

set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/tf_hitag_pearson
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-local}"
"${PY}" build_bin1k_atac_regress.py
echo "[$(date)] done"
