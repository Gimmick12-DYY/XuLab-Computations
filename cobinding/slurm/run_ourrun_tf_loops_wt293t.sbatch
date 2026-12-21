#!/bin/bash
#SBATCH --job-name=ourrun_wt_loops
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/ourrun_wt_loops-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/ourrun_wt_loops-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#
# Our Run (1st-step Cicero, 1 Mb) for every TF + RBBP4: pairs and cliques scored
# against the wild-type HEK293T Hi-C loops (Peakachu 5 kb ∪ 10 kb, score >= CUTOFF,
# ±30 kb), with and without pairs <= 25 kb. Observed only (no shuffles).
set -euo pipefail
XULAB=/work/users/d/y/dyy12/XuLab
COB=${XULAB}/cobinding
L=${XULAB}/hic/work_wt293t/loops
CUTOFF=${CUTOFF:-0.7}
OUT=${L}/ourrun_tf_loops_${CUTOFF}_pad30kb
mkdir -p "${OUT}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/cobinding
ARGS=(--label RBBP4 --edges ${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv
      --cliques ${COB}/results/RBBP4_sweep_k50_i10000_s555/cliques.tsv)
for TF in $(cat ${COB}/configs/ourrun_tfs.txt); do
  E=${COB}/work/ourrun_k50/${TF}/${TF}.peak_edges.tsv
  C=${COB}/results/ourrun_k50/${TF}/cliques.tsv
  [[ -s ${E} && -s ${C} ]] || { echo "skip ${TF}: no 1st-step pairs/cliques"; continue; }
  ARGS+=(--label ${TF} --edges ${E} --cliques ${C})
done
python ${XULAB}/hic/scripts/fill_slide_loop_table_loops.py \
  --fine ${L}/peakachu_5000.loops.${CUTOFF}.bedpe --coarse ${L}/peakachu_10000.loops.${CUTOFF}.bedpe \
  --n-perm 0 "${ARGS[@]}" --out-dir ${OUT} > ${OUT}/all_tfs.log
echo "[$(date)] done -> ${OUT}"
