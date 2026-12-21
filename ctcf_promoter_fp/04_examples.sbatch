#!/bin/bash
#SBATCH -J ctcf_fig
#SBATCH -p general
#SBATCH -t 1:00:00
#SBATCH -c 1
#SBATCH --mem=24g
#SBATCH -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/logs/fig_%j.out
# hand-picked examples: CHIC1, PATZ1 (bulk-negative, no motif, pan-TF) and DRC3 (bulk-positive, motif)
set -euo pipefail
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
S=/work/users/d/y/dyy12/XuLab/ctcf_promoter_fp
R=/work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/results_minreads3
rm -f "$R"/fig_example_*.png
$PY "$S/04_figures.py" --res "$R" --examples chrX:73563000,chr22:31347000,chr17:17972000
