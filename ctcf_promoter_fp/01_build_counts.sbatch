#!/bin/bash
#SBATCH -J ctcf_counts
#SBATCH -p general
#SBATCH -t 6:00:00
#SBATCH -c 2
#SBATCH --mem=48g
#SBATCH -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/logs/counts_%j.out
set -euo pipefail
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
S=/work/users/d/y/dyy12/XuLab/ctcf_promoter_fp
$PY "$S/01_build_counts.py" --out /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/counts
