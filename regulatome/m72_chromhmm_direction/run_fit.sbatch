#!/bin/bash
#SBATCH -J m72fit
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 6:00:00
#SBATCH --array=0-23
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m72_chromhmm_direction/out/m72_fit_%A_%a.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m72_chromhmm_direction
export PYTHONPATH=/work/users/d/y/dyy12/envs/m7_pydeps
/work/users/d/y/dyy12/envs/boltz/bin/python m72_fit.py $SLURM_ARRAY_TASK_ID
