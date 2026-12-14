#!/bin/bash
#SBATCH -J m77feat
#SBATCH -p general
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 2:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model/out/m77feat_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m77_tf_specific_model
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m77_panel_features.py
