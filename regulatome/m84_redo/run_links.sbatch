#!/bin/bash
#SBATCH -J m84links
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=32G
#SBATCH -t 0:20:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/m84links_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m84_redo
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m84_links.py "$@"
