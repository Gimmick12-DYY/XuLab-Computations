#!/bin/bash
#SBATCH -J m68
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m68_stage1_fc125_centred/out/m68_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m68_stage1_fc125_centred
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m68.py
