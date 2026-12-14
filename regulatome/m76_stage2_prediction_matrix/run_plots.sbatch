#!/bin/bash
#SBATCH -J m76plt
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 2:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m76_stage2_prediction_matrix/out/m76plt_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m76_stage2_prediction_matrix
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m76_plots.py
