#!/bin/bash
#SBATCH -J m70dump
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 01:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m70_before_after_z2/out/m70dump_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m70_before_after_z2
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m70_panel_dump.py
