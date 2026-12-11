#!/bin/bash
#SBATCH -J m67large
#SBATCH -p general
#SBATCH -c 2
#SBATCH --mem=120G
#SBATCH -t 08:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution/out/m67_large_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m67_fc_cutoff_distribution
/work/users/d/y/dyy12/conda/envs/snapatac2/bin/python m67_large.py || exit 1
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m67_large.py finish
