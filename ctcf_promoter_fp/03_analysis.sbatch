#!/bin/bash
#SBATCH -J ctcf_fp_an
#SBATCH -p general
#SBATCH -t 4:00:00
#SBATCH -c 2
#SBATCH --mem=80g
#SBATCH -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/logs/analysis_%j.out
# usage: sbatch 03_analysis.sbatch <min_reads>
set -euo pipefail
MR=${1:-10}
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
S=/work/users/d/y/dyy12/XuLab/ctcf_promoter_fp
R=/work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/results_minreads$MR
$PY "$S/03_analysis.py" --min-reads "$MR" --out "$R"
$PY "$S/04_figures.py" --res "$R"
