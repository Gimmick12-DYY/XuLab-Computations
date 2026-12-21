#!/bin/bash
#SBATCH --job-name=rank_hg38
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/hg38_pmat_rerun/logs/%x-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/hg38_pmat_rerun/logs/%x-%A_%a.err
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#
# Runs the unchanged motif_analysis/slurm/rank_motifs.sbatch for the 45 TFs.
#   WHICH=new -> candidates from the hg38-lifted rerun  -> $OUT/ranked/
#   WHICH=old -> candidates from the original hg19 run (read only) -> $OUT/ranked_old_hg19/
# (no rank outputs of the old run existed, so both are ranked here the same way)
#   sbatch --array=0-44 --export=ALL,WHICH=new run_rank_hg38.sbatch
set -euo pipefail
OUT=/work/users/d/y/dyy12/XuLab/results_293T_analysis/motif_pmat_hg38
X=/work/users/d/y/dyy12/XuLab
export TMPDIR=$OUT/tmp; mkdir -p "$TMPDIR"
export TFS="rbbp4 xpa rbbp7 znf507 nme2 mbd3 znf703 glyr1 safb mtf2 hoxb9 flywch1 dr1 pa2g4 znf512b znf644 znf367 ezh2 srcap stag2 wiz znf777 znf746 champ1 pogk thap6 zufsp dnmt1 znf512 zbtb43 adnp trafd1 zbtb40 sox12 akap8l znf581 neurod4 nr1d2 hp1 znf606 znf79 pcgf6 znf503 setdb1 hoxc4"
export MOTIF_DIR=$X/motif_analysis DOWN_DIR=$X/downstream ROOT_DIR=$X
case "${WHICH:?set WHICH=new|old}" in
  new) export DENOVO_ROOT=$OUT OUT_ROOT=$OUT/ranked ;;
  old) export DENOVO_ROOT=$X/motif_analysis/motif_pmat OUT_ROOT=$OUT/ranked_old_hg19 ;;
  *) echo "bad WHICH" >&2; exit 1 ;;
esac
bash $X/motif_analysis/slurm/rank_motifs.sbatch
