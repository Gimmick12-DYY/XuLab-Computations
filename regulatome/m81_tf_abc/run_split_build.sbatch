#!/bin/bash
#SBATCH -J m81splitbuild
#SBATCH -p general
#SBATCH -c 12
#SBATCH --mem=96G
#SBATCH -t 3:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/out/m81splitbuild_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m81_split_build.py
