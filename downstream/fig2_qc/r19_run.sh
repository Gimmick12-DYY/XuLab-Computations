#!/bin/bash
#SBATCH -J r19 -p general -t 12:00:00 --mem=128g -c 2 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r19_%j.log
set -euo pipefail
module load bedtools/2.31.1 meme/5.5.7
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
~/.conda/envs/cistopic/bin/python -u r19_variants.py
