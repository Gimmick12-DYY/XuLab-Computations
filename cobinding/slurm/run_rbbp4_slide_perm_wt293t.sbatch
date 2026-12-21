#!/bin/bash
#SBATCH --job-name=slide_perm_wt
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/slide_perm_wt-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/slide_perm_wt-%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#
# RBBP4 slide-16 loop table on the wild-type HEK293T Hi-C loops (GSE216399).
# Same as run_rbbp4_slide_perm.sbatch (±30 kb, >25 kb, same-chromosome null),
# but Peakachu 5 kb ∪ 10 kb at CUTOFF (default 0.9) from hic/work_wt293t.
# Array: 0 = Dr. Wang pairs, 1 = New Run (k=50, 1 Mb), 2 = 2nd step (5 Mb combined).
#
#   sbatch --array=0-2 cobinding/slurm/run_rbbp4_slide_perm_wt293t.sbatch
set -euo pipefail
XULAB="${XULAB:-/work/users/d/y/dyy12/XuLab}"
COB="${XULAB}/cobinding"
LOOPS="${XULAB}/hic/work_wt293t/loops"
CUTOFF="${CUTOFF:-0.9}"
N_PERM="${N_PERM:-10000}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/cobinding

S5="${COB}/work/RBBP4_sweep_k50_i10000_s555_stage2_w5mb"
case "${SLURM_ARRAY_TASK_ID:?submit with --array=0-2}" in
  0) LAB=wang; ED="${COB}/work/RBBP4.peak_edges.tsv"; CL="${COB}/results/RBBP4/cliques.tsv" ;;
  1) LAB=new; ED="${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv"; CL="${COB}/results/RBBP4_sweep_k50_i10000_s555/cliques.tsv" ;;
  2) LAB=combined5mb; ED="${S5}/RBBP4.peak_edges.combined.tsv"; CL="${COB}/results/RBBP4_sweep_k50_i10000_s555_stage2_w5mb/combined/cliques.tsv" ;;
esac

python "${XULAB}/hic/scripts/fill_slide_loop_table_loops.py" \
  --fine "${LOOPS}/peakachu_5000.loops.${CUTOFF}.bedpe" \
  --coarse "${LOOPS}/peakachu_10000.loops.${CUTOFF}.bedpe" \
  --n-perm "${N_PERM}" --seed 1 --label "${LAB}" --edges "${ED}" --cliques "${CL}" \
  --out-dir "${LOOPS}/slide_table_${CUTOFF}_pad30kb_perm${N_PERM}/${LAB}"
echo "[$(date)] done ${LAB}"
