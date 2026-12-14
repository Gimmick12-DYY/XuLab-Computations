#!/bin/bash
#SBATCH -J m81edgehic
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=72G
#SBATCH -t 1:30:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/out/m81edgehic_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m81_hub_edges_hic.py "$@"
