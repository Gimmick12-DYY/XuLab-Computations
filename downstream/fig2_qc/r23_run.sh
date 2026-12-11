#!/bin/bash
#SBATCH -J r23 -p general -t 24:00:00 --mem=160g -c 1 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r23_%j.log
set -euo pipefail
module load bedtools/2.31.1 meme/5.5.7 samtools ucsctools/320
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
~/.conda/envs/cistopic/bin/python -u r23_21tf.py
