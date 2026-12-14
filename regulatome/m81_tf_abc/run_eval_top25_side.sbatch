#!/bin/bash
#SBATCH -J m81side
#SBATCH -p general
#SBATCH -c 12
#SBATCH --mem=40G
#SBATCH -t 3:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/out/m81side_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m81_eval.py
