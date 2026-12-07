#!/bin/bash
#SBATCH -J m65 -p general -c 2 --mem=48G -t 03:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m65_fc15_cv/out/m65_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m65_fc15_cv
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m65.py
