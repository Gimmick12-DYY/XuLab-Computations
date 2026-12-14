#!/bin/bash
#SBATCH -J m79allcells
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 1:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m79_tf_network_overview/out/m79allcells_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m79_tf_network_overview
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m79_all_cells.py
