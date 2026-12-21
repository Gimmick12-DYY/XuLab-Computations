#!/bin/bash
#SBATCH --job-name=rbbp4_win_met
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_win_met-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_win_met-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --mail-type=FAIL
#
# Loop metrics and same-chromosome permutation for RBBP4 pairs selected both by the
# 1 Mb Our Run and by a wider second Cicero search. Generalizes
# run_rbbp4_w2mb_metrics.sbatch to any window run.
#
#   TAG=RBBP4_sweep_k50_i10000_s555_w2mb N_PERM=10000 sbatch cobinding/slurm/run_rbbp4_window_metrics.sbatch
#   TAG=RBBP4_sweep_k50_i10000_s555_w5mb sbatch --dependency=afterok:<5 Mb job> cobinding/slurm/run_rbbp4_window_metrics.sbatch

set -euo pipefail

XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
COB="${XULAB}/cobinding"
PY_ENV="/work/users/d/y/dyy12/conda/envs/cobinding"
TAG="${TAG:?set TAG to the window run, e.g. RBBP4_sweep_k50_i10000_s555_w5mb}"
N_PERM="${N_PERM:-10000}"
EDGES="${COB}/work/${TAG}/RBBP4.peak_edges.both_windows.tsv"
CLIQUES="${COB}/results/${TAG}/cliques.tsv"
OUT="${COB}/results/${TAG}/slide_perm${N_PERM}"
mkdir -p "${COB}/logs" "${OUT}"

[[ -s "${EDGES}" ]] || { echo "missing ${EDGES}" >&2; exit 1; }
[[ -s "${CLIQUES}" ]] || { echo "missing ${CLIQUES}" >&2; exit 1; }

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${PY_ENV}"
python "${XULAB}/hic/scripts/fill_slide_loop_table.py" \
  --n-perm "${N_PERM}" --seed 1 \
  --label both_windows --edges "${EDGES}" --cliques "${CLIQUES}" \
  --out-dir "${OUT}"
echo "[$(date)] done"
