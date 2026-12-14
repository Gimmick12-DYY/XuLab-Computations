#!/bin/bash
#SBATCH -J m82bench
#SBATCH -p general
#SBATCH -c 6
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m82_all_cell_benchmark/out/m82bench_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m82_all_cell_benchmark
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m82_benchmark.py
