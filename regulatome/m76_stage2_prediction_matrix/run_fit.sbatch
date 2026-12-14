#!/bin/bash
#SBATCH -J m76fit
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH --array=0-1
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m76_stage2_prediction_matrix/out/m76fit_%A_%a.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m76_stage2_prediction_matrix
export PYTHONPATH=/work/users/d/y/dyy12/envs/m7_pydeps
/work/users/d/y/dyy12/envs/boltz/bin/python m76_fit.py $SLURM_ARRAY_TASK_ID
