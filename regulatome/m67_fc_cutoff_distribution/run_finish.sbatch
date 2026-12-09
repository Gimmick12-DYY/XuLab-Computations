#!/bin/bash
#SBATCH -J m67fin
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 00:30:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution/out/m67_finish_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m67.py && /work/users/d/y/dyy12/conda/envs/cobinding/bin/python m67_noise.py finish
