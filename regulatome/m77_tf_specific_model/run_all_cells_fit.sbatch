#!/bin/bash
#SBATCH -J m77fitAC
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 8:00:00
#SBATCH --array=0-63%16
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model/out/all_cells/m77fit_%A_%a.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model
export PYTHONPATH=/work/users/d/y/dyy12/envs/m7_pydeps
/work/users/d/y/dyy12/envs/boltz/bin/python m77_all_cells.py fit $SLURM_ARRAY_TASK_ID
