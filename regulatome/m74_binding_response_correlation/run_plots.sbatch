#!/bin/bash
#SBATCH -J m74plt
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m74_binding_response_correlation/out/m74_plots_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m74_binding_response_correlation
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m74_plots.py
