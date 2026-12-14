#!/bin/bash
#SBATCH -J m77fit
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 8:00:00
#SBATCH --array=0-63%24
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model/out/fit/m77fit_%A_%a.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model
export PYTHONPATH=/work/users/d/y/dyy12/envs/m7_pydeps
/work/users/d/y/dyy12/envs/boltz/bin/python m77_panel_fit.py $SLURM_ARRAY_TASK_ID
