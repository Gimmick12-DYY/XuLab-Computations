#!/bin/bash
#SBATCH --job-name=hub_robust
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/hub_robust-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/hub_robust-%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#
# Robustness of the cross-TF clique hubs (blacklist removed).
#   tasks 0-2: every TF's selected pairs subsampled to N_PAIRS (default 2000; seeds 1-3),
#              cliques rebuilt with the same cluster_peaks settings
#   task 3:    full pairs, stricter clique edge cutoff (FDR <= 0.01 instead of 0.05)
# Then clique_hub_overlap.py with the accessibility-matched null (100 draws).
#   sbatch --array=0-3 cobinding/slurm/run_clique_hub_robustness.sbatch
set -euo pipefail
XULAB=/work/users/d/y/dyy12/XuLab
COB=${XULAB}/cobinding
L=${XULAB}/hic/work_wt293t/loops
N_PAIRS=${N_PAIRS:-2000}
TID=${SLURM_ARRAY_TASK_ID:?}
if (( TID < 3 )); then VAR=sub${N_PAIRS}_s$((TID + 1)); QV=0.05; else VAR=fdr0.01; QV=0.01; fi
W=${COB}/work/clique_hub_robustness/${VAR}
OUT=${COB}/results/clique_hub_robustness/${VAR}
mkdir -p ${W} ${OUT}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/cobinding
T=${OUT}/inputs.tsv; : > ${T}
declare -A EDGES POOL
EDGES[RBBP4]=${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv
POOL[RBBP4]=${COB}/work/RBBP4_labpmat/cicero/mm/regions.tsv.gz
for TF in $(cat ${COB}/configs/ourrun_tfs.txt); do
  EDGES[$TF]=${COB}/work/ourrun_k50/${TF}/${TF}.peak_edges.tsv
  POOL[$TF]=${COB}/work/ourrun_k50/${TF}/cicero/mm/regions.tsv.gz
done
for TF in "${!EDGES[@]}"; do
  E=${EDGES[$TF]}; P=${POOL[$TF]}
  [[ -s ${E} && -s ${P} ]] || continue
  mkdir -p ${W}/${TF}
  if (( TID < 3 )); then
    python - "${E}" "${W}/${TF}/${TF}.peak_edges.tsv" "${N_PAIRS}" "$((TID + 1))" <<'PY'
import sys, pandas as pd
src, dst, n, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
d = pd.read_csv(src, sep="\t")
d = d[d.qval <= 0.05]
if len(d) > n:
    d = d.sample(n=n, random_state=seed)
d.to_csv(dst, sep="\t", index=False)
PY
    EE=${W}/${TF}/${TF}.peak_edges.tsv
  else
    EE=${E}
  fi
  python ${COB}/scripts/cluster_peaks.py --edges ${EE} --out-dir ${W}/${TF} \
    --qval ${QV} --coaccess-min 0 --min-support 1 --min-clique 3 --share 2 --net-min-comp 3 --net-big 10 \
    --max-dist 1000000 > ${W}/${TF}/cluster.log 2>&1 || { echo "cluster failed ${TF}"; continue; }
  C=${W}/${TF}/cliques.tsv
  [[ -s ${C} ]] && [[ $(wc -l < ${C}) -gt 1 ]] && printf "%s\t%s\t%s\n" ${TF} ${C} ${P} >> ${T}
done
echo "${VAR}: $(wc -l < ${T}) TFs with cliques"
python ${COB}/scripts/clique_hub_overlap.py --table ${T} --n-null ${N_NULL:-100} --out-dir ${OUT} \
  --exclude ${XULAB}/downstream/cache/hg38-blacklist.v2.bed.gz \
  --loops ${L}/peakachu_5000.loops.0.7.bedpe ${L}/peakachu_10000.loops.0.7.bedpe
echo "[$(date)] done ${VAR}"
