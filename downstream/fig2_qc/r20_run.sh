#!/bin/bash
#SBATCH -J r20 -p general -t 16:00:00 --mem=160g -c 2 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r20_%j.log
set -euo pipefail
module load bedtools/2.31.1 meme/5.5.7
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
~/.conda/envs/cistopic/bin/python -u r20_angles.py
