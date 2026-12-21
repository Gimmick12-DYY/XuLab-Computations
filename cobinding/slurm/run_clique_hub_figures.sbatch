#!/bin/bash
#SBATCH --job-name=hub_figs
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/hub_figs-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/hub_figs-%j.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#
# Figures for the cross-TF clique hub analysis (run after run_clique_hub_overlap.sbatch,
# with and without BLACKLIST=1). STRING v12.5 interactions in cobinding/data_external/.
set -euo pipefail
XULAB=/work/users/d/y/dyy12/XuLab
COB=${XULAB}/cobinding
A=${COB}/results/ourrun_k50_clique_hubs
F=${A}_blacklist_removed
OUT=${COB}/results/ourrun_k50_clique_hub_figures
FA=${XULAB}/downstream/cache/hg38.fa
mkdir -p ${OUT}
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/cobinding
python ${COB}/scripts/plot_clique_hub_figures.py --all ${A} --filtered ${F} --fasta ${FA} \
  --tss ${XULAB}/atac_omniatac/genome/files/tss__ENCFF766FGL.bed.gz --out-dir ${OUT}
python ${COB}/scripts/plot_tf_sharing_network.py --hub-dir ${F} \
  --string-map ${COB}/data_external/string_map.tsv --string-net ${COB}/data_external/string_network.tsv \
  --min-ratio ${MIN_RATIO:-5} --out ${OUT}/fig7_tf_sharing_network
conda activate /work/users/d/y/dyy12/conda/envs/hic
for R in 0 1; do
  python ${COB}/scripts/plot_hub_locus.py --hub-dir ${F} --rank ${R} --inputs ${F}/inputs.tsv \
    --mcool ${XULAB}/hic/work_wt293t/coolers-hg38/HEK293TWT-MboI-R1-filtered.mcool \
    --loops-dir ${XULAB}/hic/work_wt293t/loops --fasta ${FA} --out ${OUT}/fig5_hub_locus_rank${R}
done
echo "[$(date)] done -> ${OUT}"
