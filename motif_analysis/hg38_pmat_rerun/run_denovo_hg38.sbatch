#!/bin/bash
#SBATCH --job-name=denovo_hg38
#SBATCH --output=/work/users/d/y/dyy12/XuLab/motif_analysis/hg38_pmat_rerun/logs/%x-%A_%a.out
#SBATCH --error=/work/users/d/y/dyy12/XuLab/motif_analysis/hg38_pmat_rerun/logs/%x-%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#
# Rerun of motif_analysis/slurm/motif_denovo_pmat.sbatch (unchanged script, same
# parameters and 45 TFs) on hg38-lifted pmat peaks (lift_pmat_peaks.py).
# The lifted BEDs already exist in OUT_ROOT, so the script skips extraction.
#   sbatch --array=0-44 run_denovo_hg38.sbatch
set -euo pipefail
OUT=/work/users/d/y/dyy12/XuLab/results_293T_analysis/motif_pmat_hg38
export TMPDIR=$OUT/tmp; mkdir -p "$TMPDIR/cwd"
export OUT_ROOT=$OUT
export MOTIF_DIR=/work/users/d/y/dyy12/XuLab/motif_analysis
export DOWN_DIR=/work/users/d/y/dyy12/XuLab/downstream
export ROOT_DIR=$TMPDIR/cwd   # only used for the script's cd; inputs come from MOTIF_DIR/DOWN_DIR
bash /work/users/d/y/dyy12/XuLab/motif_analysis/slurm/motif_denovo_pmat.sbatch
