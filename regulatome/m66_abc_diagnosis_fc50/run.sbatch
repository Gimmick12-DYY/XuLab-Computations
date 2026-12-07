#!/bin/bash
#SBATCH -J m66diag
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m66_abc_diagnosis_fc50/out/m66_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m66_abc_diagnosis_fc50
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m66.py
