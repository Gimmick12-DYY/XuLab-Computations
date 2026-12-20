#!/bin/bash
#SBATCH -p general
#SBATCH -c 20
#SBATCH --mem=120G
#SBATCH -t 02:00:00
#SBATCH -J m88
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m88_example_search/out/%x_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m88_example_search
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python -u "$@"
