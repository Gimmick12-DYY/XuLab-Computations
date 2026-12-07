#!/bin/bash
#SBATCH -J m64fit
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 12:00:00
#SBATCH --array=0-15
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml/out/m64_fit_%A_%a.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml
export PYTHONPATH=/work/users/d/y/dyy12/envs/m7_pydeps
/work/users/d/y/dyy12/envs/boltz/bin/python m64_fit.py $SLURM_ARRAY_TASK_ID ${LABEL:-z2}
