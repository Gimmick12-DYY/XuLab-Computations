#!/bin/bash
#SBATCH -J m78controls_eval
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check/out/m78controls_eval_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m78_controls_eval.py
