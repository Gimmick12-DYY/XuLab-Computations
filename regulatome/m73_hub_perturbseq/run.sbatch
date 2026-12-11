#!/bin/bash
#SBATCH -J m73
#SBATCH -p general
#SBATCH -c 1
#SBATCH --mem=24G
#SBATCH -t 06:00:00
#SBATCH -o /work/users/d/y/dyy12/XuLab/regulatome/m73_hub_perturbseq/out/m73_%j.log
cd /work/users/d/y/dyy12/XuLab/regulatome/m73_hub_perturbseq
/work/users/d/y/dyy12/conda/envs/cobinding/bin/python m73.py
