#!/bin/bash
#SBATCH -J m67noise
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution/out/m67_noise_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python m67_noise.py || exit 1
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m67_noise.py finish
