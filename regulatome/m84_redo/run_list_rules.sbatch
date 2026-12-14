#!/bin/bash
#SBATCH -J m84rules
#SBATCH -p general
#SBATCH -c 12
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/m84rules_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m84_redo
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m84_list_rules.py
