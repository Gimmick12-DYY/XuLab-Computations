#!/bin/bash
#SBATCH -J r22a -p general -t 0:30:00 --mem=8g -c 1 -o /work/users/d/y/dyy12/XuLab/results_293T_analysis/fig2_qc/round13/r22a_%j.log
set -euo pipefail
cd /work/users/d/y/dyy12/XuLab/downstream/fig2_qc
~/.conda/envs/cistopic/bin/python -u r22a_idr.py
