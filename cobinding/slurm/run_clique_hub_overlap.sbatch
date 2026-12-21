#!/bin/bash
#SBATCH --job-name=clique_hubs
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/clique_hubs-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/clique_hubs-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#
# Overlap of Our Run (1st-step Cicero) cliques across TFs: multi-TF hub regions and
# clique hubs, with a control that draws each TF's regions from its own peak set
# (accessibility-matched). Flags hub regions on wild-type Hi-C loop anchors (0.7).
#   sbatch cobinding/slurm/run_clique_hub_overlap.sbatch                 # all regions
#   BLACKLIST=1 sbatch cobinding/slurm/run_clique_hub_overlap.sbatch     # ENCODE blacklist removed
#   BLACKLIST=1 LOOP_EDGES=1 sbatch ...   # only clique edges on a 0.7 loop (±30 kb); anchor-proximal control
set -euo pipefail
XULAB=/work/users/d/y/dyy12/XuLab
COB=${XULAB}/cobinding
L=${XULAB}/hic/work_wt293t/loops
OUT=${COB}/results/ourrun_k50_clique_hubs
EXTRA=()
if [[ "${BLACKLIST:-0}" == 1 ]]; then
  OUT=${OUT}_blacklist_removed
  EXTRA=(--exclude ${XULAB}/downstream/cache/hg38-blacklist.v2.bed.gz)
fi
if [[ "${LOOP_EDGES:-0}" == 1 ]]; then
  OUT=${OUT}_loop_edges
  EXTRA+=(--edge-loops ${L}/peakachu_5000.loops.0.7.bedpe ${L}/peakachu_10000.loops.0.7.bedpe --edge-slop 30000)
fi
mkdir -p ${OUT}
T=${OUT}/inputs.tsv
printf "RBBP4\t%s\t%s\n" ${COB}/results/RBBP4_sweep_k50_i10000_s555/cliques.tsv ${COB}/work/RBBP4_labpmat/cicero/mm/regions.tsv.gz > ${T}
for TF in $(cat ${COB}/configs/ourrun_tfs.txt); do
  C=${COB}/results/ourrun_k50/${TF}/cliques.tsv
  P=${COB}/work/ourrun_k50/${TF}/cicero/mm/regions.tsv.gz
  [[ -s ${C} && -s ${P} ]] && [[ $(wc -l < ${C}) -gt 1 ]] && printf "%s\t%s\t%s\n" ${TF} ${C} ${P} >> ${T}
done
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/cobinding
python ${COB}/scripts/clique_hub_overlap.py --table ${T} --n-null ${N_NULL:-200} --out-dir ${OUT} \
  --loops ${L}/peakachu_5000.loops.0.7.bedpe ${L}/peakachu_10000.loops.0.7.bedpe "${EXTRA[@]}"
echo "[$(date)] done -> ${OUT}"
