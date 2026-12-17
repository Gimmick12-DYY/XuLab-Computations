#!/bin/bash
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 01:30:00
#SBATCH -J m87
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m87_locus_examples/out/%x_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m87_locus_examples
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python ${1:-m87_screen.py}
