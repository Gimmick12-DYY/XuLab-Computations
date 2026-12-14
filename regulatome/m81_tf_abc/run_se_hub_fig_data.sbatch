#!/bin/bash
#SBATCH -J m81sefig
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=32G
#SBATCH -t 0:20:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/out/m81sefig_%j.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m81_se_hub_fig_data.py
