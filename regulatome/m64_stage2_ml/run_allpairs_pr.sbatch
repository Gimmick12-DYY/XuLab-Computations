#!/bin/bash
#SBATCH -J m64appr
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 2:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml/out/m64_allpairs_pr_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m64_allpairs_pr.py
