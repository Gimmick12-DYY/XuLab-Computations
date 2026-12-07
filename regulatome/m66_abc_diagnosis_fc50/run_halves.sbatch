#!/bin/bash
#SBATCH -J m66half
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=72G
#SBATCH -t 08:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m66_abc_diagnosis_fc50/out/m66_halves_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m66_abc_diagnosis_fc50
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python -I m66_halves.py
