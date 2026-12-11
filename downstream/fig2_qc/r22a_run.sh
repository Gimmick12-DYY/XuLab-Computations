#!/bin/bash
#SBATCH -J r22a -p general -t 12:00:00 --mem=48g -c 2 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r22a_%j.log
set -euo pipefail
module load samtools
export PATH=~/.conda/envs/cistopic/bin:$PATH
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
python -u r22a_callpeaks.py
