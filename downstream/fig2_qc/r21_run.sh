#!/bin/bash
#SBATCH -J r21 -p general -t 12:00:00 --mem=128g -c 1 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r21_%j.log
set -euo pipefail
module load bedtools/2.31.1 meme/5.5.7 samtools
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
~/.conda/envs/cistopic/bin/python -u r21_motif.py
