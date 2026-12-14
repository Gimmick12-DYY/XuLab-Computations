#!/bin/bash
#SBATCH -J m77plt
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model/out/m77plt_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m77_all_cells.py plots
