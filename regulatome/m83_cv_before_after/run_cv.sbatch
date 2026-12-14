#!/bin/bash
#SBATCH -J m83cv
#SBATCH -p general
#SBATCH -c 12
#SBATCH --mem=24G
#SBATCH -t 2:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m83_cv_before_after/out/m83cv_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m83_cv_before_after
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m83_cv.py "$@"
