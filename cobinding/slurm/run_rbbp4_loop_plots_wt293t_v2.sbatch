#!/bin/bash
#SBATCH --job-name=rbbp4_wt_plots2
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_wt_plots2-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_wt_plots2-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#
# Slide revisions of the wild-type loop plots (run after run_rbbp4_loop_plots_wt293t.sbatch):
# network without the non-clique loop bows, circos with TF edges on top of the loops,
# and chromosome tracks for clique edges only (plain + highlight).
set -euo pipefail
XULAB=/work/users/d/y/dyy12/XuLab
COB=${XULAB}/cobinding
S=${XULAB}/hic/scripts
L=${XULAB}/hic/work_wt293t/loops
ED=${COB}/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv
RES=${COB}/results/RBBP4_sweep_k50_i10000_s555
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /work/users/d/y/dyy12/conda/envs/cobinding
cd "${S}"
for CUT in ${CUTS:-0.7 0.5}; do
  OUT=${L}/union_5k_10k_${CUT}/RBBP4_sweep_k50_i10000_s555_pad30kb
  P=${OUT}/publication_plots_v2
  mkdir -p "${P}"
  LAB="Wild-type HEK293T Hi-C · Peakachu 5 kb ∪ 10 kb, score ≥${CUT}, ±30 kb"
  python plot_clique_network_loops_v2.py --clique-loops-only --edges ${ED} --cliques ${RES}/cliques.tsv \
    --nodes ${RES}/nodes.tsv --loop-pairs ${OUT}/RBBP4_pairs_as_loops.${CUT}.tsv --out-dir ${P} \
    --title "RBBP4 co-binding clusters with Peakachu loop support (wild-type Hi-C, 5 kb ∪ 10 kb, score ≥${CUT}, ±30 kb)" \
    --subtitle "Pink = clique edge that sits on a Hi-C loop."
  python plot_clique_circos_tf_top.py --cliques ${RES}/cliques.tsv \
    --loop-edges ${OUT}/RBBP4_clique_edges_as_loops.${CUT}.tsv \
    --out ${P}/RBBP4_clique_loop_edges_circos_tf_top.png --subtitle "${LAB}"
  for MODE in plain highlight; do
    EXTRA=(); [[ ${MODE} == highlight ]] && EXTRA=(--highlight)
    python plot_pairs_vs_loops_chromosomes_v2.py --pairs ${OUT}/RBBP4_clique_edges_all.${CUT}.tsv \
      --matched-pairs ${OUT}/RBBP4_clique_edges_as_loops.${CUT}.tsv \
      --fine ${L}/peakachu_5000.loops.${CUT}.bedpe --coarse ${L}/peakachu_10000.loops.${CUT}.bedpe \
      --label "wild-type Hi-C · score ≥${CUT}" --what "clique edges" --item "clique edges" "${EXTRA[@]}" \
      --out ${P}/RBBP4_clique_edges_above_loops_below_chromosomes.${MODE}.png
  done
done
echo "[$(date)] done"
