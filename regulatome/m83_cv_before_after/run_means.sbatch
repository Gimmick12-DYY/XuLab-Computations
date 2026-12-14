#!/bin/bash
#SBATCH -J m83means
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=120G
#SBATCH -t 3:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m83_cv_before_after/out/m83means_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m83_cv_before_after
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python -I m83_means.py
