#!/bin/bash
#SBATCH -J m64sum
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml/out/m64_summary_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m64_summary.py ${LABEL:-z2}
