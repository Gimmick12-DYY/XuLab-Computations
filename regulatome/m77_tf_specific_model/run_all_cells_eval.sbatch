#!/bin/bash
#SBATCH -J m77evalAC
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 3:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model/out/all_cells/m77eval_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m77_all_cells.py eval
