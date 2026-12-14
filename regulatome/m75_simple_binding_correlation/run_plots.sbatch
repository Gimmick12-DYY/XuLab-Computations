#!/bin/bash
#SBATCH -J m75plt
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 1:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation/out/m75_plots_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m75_plots.py
