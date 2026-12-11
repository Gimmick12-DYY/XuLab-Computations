#!/bin/bash
#SBATCH -J m69
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m69_tf_specific_response/out/m69_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m69_tf_specific_response
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m69.py
