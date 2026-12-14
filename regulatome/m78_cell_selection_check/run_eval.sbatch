#!/bin/bash
#SBATCH -J m78eval
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 8:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check/out/m78eval_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m78_eval.py
