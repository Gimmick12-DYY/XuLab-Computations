#!/bin/bash
#SBATCH -J m70linksq
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m70_before_after_z2/out/m70linksq_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m70_before_after_z2
M70L_QUICK=1 /work/users/d/y/dyy12/conda/envs/cobinding/bin/python m70_links.py
