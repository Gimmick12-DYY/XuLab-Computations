#!/bin/bash
#SBATCH -J r17b -p general -t 6:00:00 --mem=32g -c 2 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r17b_%j.log
set -euo pipefail
module load bedtools/2.31.1 samtools/1.21
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
PY=~/.conda/envs/cistopic/bin/python
$PY r17b_input.py
cd /work/users/d/y/dyy12/XuLab/paper_figures/fig2
$PY make_fig2.py p_tornado17
