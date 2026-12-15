#!/bin/bash
#SBATCH -p general
# one array task of m84_p_draws.py, snapatac2 env
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python -u /work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_p_draws.py $SLURM_ARRAY_TASK_ID
