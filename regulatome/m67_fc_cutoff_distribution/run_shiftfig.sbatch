#!/bin/bash
#SBATCH -J m67sf
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution/out/m67_shiftfig_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m67_shiftfig.py
