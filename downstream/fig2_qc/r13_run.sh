#!/bin/bash
#SBATCH -J r13 -p general -t 6:00:00 --mem=96g -c 4 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r13_%j.log
set -euo pipefail
module load bedtools/2.31.1
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
PY=~/.conda/envs/cistopic/bin/python
$PY r13a_chip_q1e5.py
$PY r13b_ourdiff.py
cd /work/users/d/y/dyy12/XuLab/paper_figures/fig2
$PY make_fig2.py k_tornado13
