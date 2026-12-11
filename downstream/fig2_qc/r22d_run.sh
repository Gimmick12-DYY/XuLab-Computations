#!/bin/bash
#SBATCH -J r22d -p general -t 8:00:00 --mem=96g -c 1 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r22d_%j.log
set -euo pipefail
module load bedtools/2.31.1 meme/5.5.7 samtools
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
~/.conda/envs/cistopic/bin/python -u r22d_maz.py
