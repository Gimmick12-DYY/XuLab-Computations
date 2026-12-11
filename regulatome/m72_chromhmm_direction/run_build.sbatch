#!/bin/bash
#SBATCH -J m72build
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=48G
#SBATCH -t 6:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m72_chromhmm_direction/out/m72_build_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m72_chromhmm_direction
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m72_build.py
