#!/bin/bash
#SBATCH -J m69q
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=48G
#SBATCH -t 01:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m69_tf_specific_response/out/m69_quick_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m69_tf_specific_response
M69_QUICK=1 /work/users/d/y/dyy12/conda/envs/cobinding/bin/python m69.py
