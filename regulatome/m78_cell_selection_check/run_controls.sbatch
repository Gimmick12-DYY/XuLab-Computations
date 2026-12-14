#!/bin/bash
#SBATCH -J m78controls
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=60G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check/out/m78controls_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m78_cell_selection_check
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python -I m78_controls.py
