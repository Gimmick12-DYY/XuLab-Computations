#!/bin/bash
#SBATCH -J ctcf_hub
#SBATCH -p general
#SBATCH -t 1:00:00
#SBATCH -c 1
#SBATCH --mem=32g
#SBATCH -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/logs/hub_%j.out
set -euo pipefail
PY=/nas/longleaf/home/dyy12/.conda/envs/cistopic/bin/python
S=/work/users/d/y/dyy12/XuLab/ctcf_promoter_fp
$PY "$S/05_hub_cores.py" --res /work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp/results_minreads3
