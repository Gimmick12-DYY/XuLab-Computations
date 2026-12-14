#!/bin/bash
#SBATCH -J m75resp
#SBATCH -p general
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation/out/m75resp_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python -I m75_response.py
