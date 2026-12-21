#!/bin/bash
#SBATCH --job-name=rbbp4_perm
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_perm-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_perm-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --mail-type=FAIL
#
# Permutation and >25 kb columns for the RBBP4 slide.
# Wang gold pairs and the Our Run (k=50, cap 10,000, seed 555, 1 Mb).
# Same-chromosome null (each pair / clique shifted as one block on its own chromosome).
# N_PERM draws (default 10,000); output goes to slide_table_pad30kb_perm<N_PERM>.

set -euo pipefail

XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
PY_ENV="/work/users/d/y/dyy12/conda/envs/cobinding"
mkdir -p "${XULAB}/cobinding/logs"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${PY_ENV}"
N_PERM="${N_PERM:-10000}"
python "${XULAB}/hic/scripts/fill_slide_loop_table.py" --n-perm "${N_PERM}" --seed 1 \
  --out-dir "${XULAB}/hic/work/loops/union_5k_10k_0.5/slide_table_pad30kb_perm${N_PERM}"
echo "[$(date)] done"
