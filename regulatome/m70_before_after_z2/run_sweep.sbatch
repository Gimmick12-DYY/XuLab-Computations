#!/bin/bash
#SBATCH -J m70sweep
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=48G
#SBATCH -t 08:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m70_before_after_z2/out/m70sweep_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m70_before_after_z2
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m70_sweep.py
