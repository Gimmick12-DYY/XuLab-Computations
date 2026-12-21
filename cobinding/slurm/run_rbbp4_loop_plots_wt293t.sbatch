#!/bin/bash
#SBATCH --job-name=rbbp4_wt_plots
#SBATCH --output=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_wt_plots-%j.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/cobinding/logs/rbbp4_wt_plots-%j.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#
# RBBP4 New Run (k=50, cap 10k, seed 555) loop plots on the wild-type HEK293T Hi-C
# loops (GSE216399): pair/clique-edge tables, clique network, circos, chromosome tracks.
# Peakachu 5 kb ∪ 10 kb, ±30 kb, cutoffs in CUTS (default "0.7 0.5").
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
  P=${OUT}/publication_plots
  mkdir -p "${P}"
  LAB="Wild-type HEK293T Hi-C · Peakachu 5 kb ∪ 10 kb, score ≥${CUT}, ±30 kb"
  python compare_union_pairs_and_clique_edges.py --fine ${L}/peakachu_5000.loops.${CUT}.bedpe \
    --coarse ${L}/peakachu_10000.loops.${CUT}.bedpe --edges ${ED} --cliques ${RES}/cliques.tsv \
    --cutoff ${CUT} --slop 30000 --out-dir ${OUT}
  cat ${OUT}/summary_pairs_and_clique_edges.${CUT}.txt
  python plot_cicero_loop_cliques.py --cliques ${RES}/cliques.tsv --nodes ${RES}/nodes.tsv \
    --loop-edges ${OUT}/RBBP4_clique_edges_as_loops.${CUT}.tsv \
    --all-pairs ${ED} --pair-loop-edges ${OUT}/RBBP4_pairs_as_loops.${CUT}.tsv \
    --out-dir ${P} --subtitle "${LAB}"
  python plot_clique_network_loops.py --edges ${ED} --cliques ${RES}/cliques.tsv --nodes ${RES}/nodes.tsv \
    --loop-pairs ${OUT}/RBBP4_pairs_as_loops.${CUT}.tsv --out-dir ${P} \
    --title "RBBP4 co-binding clusters with Peakachu loop support (wild-type Hi-C, 5 kb ∪ 10 kb, score ≥${CUT}, ±30 kb)" \
    --subtitle "Pink = loop-supported clique edge; gold/teal bows = other loop-supported co-binding pairs."
  for MODE in plain highlight; do
    EXTRA=(); [[ ${MODE} == highlight ]] && EXTRA=(--highlight)
    python plot_pairs_vs_loops_chromosomes_v2.py --pairs ${ED} \
      --matched-pairs ${OUT}/RBBP4_pairs_as_loops.${CUT}.tsv \
      --fine ${L}/peakachu_5000.loops.${CUT}.bedpe --coarse ${L}/peakachu_10000.loops.${CUT}.bedpe \
      --label "wild-type Hi-C · score ≥${CUT}" "${EXTRA[@]}" \
      --out ${P}/RBBP4_pairs_above_loops_below_chromosomes.${MODE}.png
  done
done
echo "[$(date)] done"
