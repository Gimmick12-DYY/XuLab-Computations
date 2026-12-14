#!/bin/bash
#SBATCH -J m77A
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model/out/m77A_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m77_partA.py
