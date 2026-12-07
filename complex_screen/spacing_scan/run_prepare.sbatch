#!/bin/bash
#SBATCH --job-name=sp-prepare
#SBATCH --partition=general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24g
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# sbatch run_prepare.sbatch RUN_DIR   (from complex_screen/spacing_scan)
set -euo pipefail
RUN=${1:?run dir}
X=/work/users/d/y/dyy12/XuLab
PY=/work/users/d/y/dyy12/conda/envs/tf-spacing/bin/python
$PY select_motifs.py --lookup lookup_full/pair_motif_lookup.tsv \
  --homer /nas/longleaf/rhel9/apps/homer/5.1/data/knownTFs/vertebrates/known.motifs \
  --meme $X/downstream/cache/HOCOMOCOv11_full_HUMAN_mono_meme_format.meme \
  --artifacts $X/motif_analysis/denovo_macs2/out/audit/artdrop/artifacts_drop.meme --out motifs_all3081.tsv
$PY scan_pairs.py prepare --run-dir "$RUN" --cpus 4 --motifs motifs_all3081.tsv \
  --candidates $X/complex_screen/candidates_frozen_v2/candidates_frozen_v2.tsv \
  --all-pairs $X/complex_screen/candidates_frozen_v2/candidates_all3081.tsv \
  --triple $X/complex_screen/funnel_v2_20261120/pair_funnel_v2_20261120_triple.tsv \
  --peaks-dir /vast/som/xujie_lab/TAGATG-293T/bigwig/peaks --genome $X/downstream/cache/hg38.fa \
  --repeats ref/rmsk.txt.gz --homer /nas/longleaf/rhel9/apps/homer/5.1/data/knownTFs/vertebrates/known.motifs \
  --meme $X/downstream/cache/HOCOMOCOv11_full_HUMAN_mono_meme_format.meme --extra-pairs NFYA-RBBP4,FOXK1-MLX,HOXD10-SREBF2,MLX-MSX2
