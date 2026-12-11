#!/bin/bash
#SBATCH -J m72sum
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=24G
#SBATCH -t 2:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m72_chromhmm_direction/out/m72_summary_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m72_chromhmm_direction
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m72_summary.py
