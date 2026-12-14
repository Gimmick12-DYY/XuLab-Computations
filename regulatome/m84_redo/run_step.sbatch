#!/bin/bash
#SBATCH -p general
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out/own_top1000/logs/%x_%A_%a.log
# arguments: cob | boltz, then script and its arguments; an array task adds its number
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 M84_LINKS=${M84_LINKS:-own_top1000}
cd /work/users/d/y/dyy12/XuLab/regulatome/m84_redo
e=$1; shift
if [ $e = boltz ]; then export PYTHONPATH=/work/users/d/y/dyy12/envs/m7_pydeps; py=/work/users/d/y/dyy12/envs/boltz/bin/python; else py=/work/users/d/y/dyy12/conda/envs/cobinding/bin/python; fi
$py "$@" $SLURM_ARRAY_TASK_ID
