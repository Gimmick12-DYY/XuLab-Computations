#!/bin/bash
#SBATCH -J m74cor
#SBATCH -p general
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m74_binding_response_correlation/out/m74_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m74_binding_response_correlation
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m74_corr.py $1
