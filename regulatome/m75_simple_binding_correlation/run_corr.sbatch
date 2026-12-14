#!/bin/bash
#SBATCH -J m75corr
#SBATCH -p general
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation/out/m75corr_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m75_corr.py
